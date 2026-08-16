"""
Production Gatekeeper Training Pipeline v11 – EfficientNetBN 3D
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🔥 АРХИТЕКТУРА: MONAI EfficientNetBN-B0 3D (from scratch)

🆕 ИЗМЕНЕНИЯ в v11 vs v10.1:
   • Новый датасет (dataset_gatekeeper_v11):
     - RandRotate90d УБРАН → RandAffined (±10°, ±5px, ±5% scale)
     - RandCoarseDropoutd ДОБАВЛЕН (симулирует CT артефакты)
   • Новый манифест: gatekeeper_manifest_merged.csv (новый пайплайн crop 280→256)
   • BF16 autocast явно (RTX 5090 Blackwell — BF16 нативный, быстрее FP16)
   • torch.compile() с fallback для +15-20% throughput на PyTorch 2.x

✅ СОХРАНЕНО из v10.1:
   • EfficientNetBN-B0 с Gradient Checkpointing
   • Pre-flight checks, gradient health, training health monitor
   • CUDA OOM guard, graceful shutdown (Ctrl+C)
   • Bootstrap CI для best model
   • Warmup + CosineAnnealingLR
   • SWA на последних 20 эпохах
   • Atomic checkpoint saves
   • pos_weight=1.0, label_smoothing=0.05
"""

import os
import sys
import time
import signal
import warnings
import gc
import json
import logging
import random
from datetime import datetime
from typing import Tuple, Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.utils.checkpoint import checkpoint
from torch.utils.tensorboard import SummaryWriter

from monai.networks.nets import EfficientNetBN
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve
from tqdm import tqdm
import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(__file__))
import dataset_gatekeeper_v11 as dataset

warnings.filterwarnings("ignore")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = False  # deterministic=True несовместим с benchmark=True

VERSION = "v11.0"

# ══════════════════════════════════════════════════════════════════════
# MODEL CONFIG
# ══════════════════════════════════════════════════════════════════════
DEFAULT_MODEL_CONFIG = {
    "arch": "EfficientNetBN-B0",
    "spatial_dims": 3,
    "in_channels": 4,
    "out_channels": 1,
}


class CheckpointedEfficientNet(nn.Module):
    """EfficientNetBN-B0 3D с gradient checkpointing для экономии VRAM."""

    def __init__(self, in_channels: int = 4, num_classes: int = 1):
        super().__init__()
        self.backbone = EfficientNetBN(
            model_name="efficientnet-b0",
            spatial_dims=3,
            in_channels=in_channels,
            num_classes=num_classes,
            pretrained=False,
        )
        self.backbone._dropout = nn.Dropout(p=0.4)
        nn.init.xavier_uniform_(self.backbone._fc.weight)
        if self.backbone._fc.bias is not None:
            nn.init.constant_(self.backbone._fc.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            return self._forward_checkpointed(x)
        return self.backbone(x)

    def _forward_checkpointed(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone._conv_stem(x)
        x = self.backbone._bn0(x)
        x = self.backbone._swish(x)

        blocks = self.backbone._blocks
        group_size = 4
        for i in range(0, len(blocks), group_size):
            block_group = blocks[i:i + group_size]

            def make_fn(bg):
                bg = list(bg)
                def fn(inp):
                    for blk in bg:
                        inp = blk(inp)
                    return inp
                return fn

            x = checkpoint(make_fn(block_group), x, use_reentrant=False, preserve_rng_state=True)

        x = self.backbone._conv_head(x)
        x = self.backbone._bn1(x)
        x = self.backbone._swish(x)
        x = self.backbone._avg_pooling(x)
        x = x.flatten(start_dim=1)
        x = self.backbone._dropout(x)
        x = self.backbone._fc(x)
        return x


def build_model(model_config: Dict) -> nn.Module:
    assert model_config["arch"] == "EfficientNetBN-B0", \
        f"Unknown arch: {model_config['arch']}"
    return CheckpointedEfficientNet(
        in_channels=model_config["in_channels"],
        num_classes=model_config["out_channels"],
    )


# ══════════════════════════════════════════════════════════════════════
# LABEL SMOOTHING LOSS
# ══════════════════════════════════════════════════════════════════════
class LabelSmoothedBCE(nn.Module):
    def __init__(self, pos_weight: torch.Tensor, smoothing: float = 0.05):
        super().__init__()
        self.smoothing = smoothing
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.smoothing > 0:
            targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing
        return self.bce(inputs, targets)


# ══════════════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════════════
def setup_logging(log_dir: str):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logger = logging.getLogger('gatekeeper_v11')
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', '%Y-%m-%d %H:%M:%S')
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger, log_file


# ══════════════════════════════════════════════════════════════════════
# PRE-FLIGHT
# ══════════════════════════════════════════════════════════════════════
def preflight_checks(checkpoint_dir: str, logger) -> bool:
    logger.info("🔍 Pre-flight checks:")
    all_ok = True
    logger.info(f"  PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            free_gb = (props.total_memory - torch.cuda.memory_allocated(i)) / 1e9
            total_gb = props.total_memory / 1e9
            # v11: определяем поддержку BF16
            bf16_support = props.major >= 8  # Ampere+
            logger.info(f"  GPU[{i}]: {props.name} | {total_gb:.1f}GB total, {free_gb:.1f}GB free | BF16={'✅' if bf16_support else '❌'}")
    else:
        logger.warning("  ⚠️  CUDA недоступна!")
        all_ok = False
    try:
        os.makedirs(checkpoint_dir, exist_ok=True)
        test_file = os.path.join(checkpoint_dir, '.write_test')
        with open(test_file, 'w') as f:
            f.write('ok')
        os.remove(test_file)
        logger.info(f"  ✅ Checkpoint dir OK: {checkpoint_dir}")
    except Exception as e:
        logger.error(f"  🔴 Cannot write: {e}")
        all_ok = False
    try:
        import monai
        logger.info(f"  MONAI: {monai.__version__} ✅")
    except ImportError:
        logger.error("  🔴 MONAI не установлен!")
        all_ok = False
    logger.info(f"  Pre-flight: {'✅ ALL OK' if all_ok else '⚠️  ЕСТЬ ПРОБЛЕМЫ'}")
    return all_ok


# ══════════════════════════════════════════════════════════════════════
# CHECKPOINT UTILS
# ══════════════════════════════════════════════════════════════════════
def verify_checkpoint(path: str, current_model_config: Dict, logger) -> Tuple[bool, bool]:
    try:
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
    except Exception as e:
        logger.error(f"  🔴 Checkpoint corrupt: {e}")
        return False, False
    required_keys = ['epoch', 'model_state_dict', 'model_config']
    missing = [k for k in required_keys if k not in ckpt]
    if missing:
        logger.warning(f"  ⚠️  Missing keys: {missing}")
        if 'model_state_dict' not in ckpt or 'epoch' not in ckpt:
            return False, False
        return True, False
    epoch = ckpt['epoch']
    ckpt_config = ckpt.get('model_config', {})
    config_matches = (ckpt_config == current_model_config)
    logger.info(f"  Checkpoint: epoch={epoch}, arch={ckpt_config.get('arch', '?')}")
    if not config_matches:
        logger.error(f"  🔴 Config mismatch! ckpt={ckpt_config} current={current_model_config}")
    else:
        logger.info(f"  ✅ Config OK | {len(ckpt['model_state_dict'])} param tensors")
    return True, config_matches


# ══════════════════════════════════════════════════════════════════════
# GRADIENT HEALTH
# ══════════════════════════════════════════════════════════════════════
def check_gradient_health(model: nn.Module, logger) -> bool:
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        g = param.grad.data
        if torch.isnan(g).any():
            logger.warning(f"  🔴 NaN grad: {name}")
            return False
        if torch.isinf(g).any():
            logger.warning(f"  🔴 Inf grad: {name}")
            return False
    return True


def check_gradient_flow(model: nn.Module, device: torch.device, logger) -> bool:
    try:
        dummy = torch.randn(2, 4, 64, 128, 128, device=device)
        out = model(dummy)
        if isinstance(out, tuple):
            out = out[0]
        out.mean().backward()
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in model.parameters())
        logger.info(f"  ✅ Gradient flow OK (has_grad={has_grad})")
        model.zero_grad()
        return has_grad
    except Exception as e:
        logger.error(f"  🔴 Gradient flow check failed: {e}")
        return False


# ══════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════
def safe_roc_threshold(y_true, y_pred, target_specificity=0.95) -> Tuple[float, float, float, bool]:
    logger = logging.getLogger('gatekeeper_v11')
    if len(y_true) < 50 or len(np.unique(y_true)) < 2:
        return 0.5, 0.5, 0.5, False
    if not np.isfinite(y_pred).all():
        return 0.5, 0.5, 0.5, False
    try:
        fpr, tpr, thresholds = roc_curve(y_true, y_pred)
        valid_idx = np.where((1 - fpr) >= target_specificity)[0]
        if len(valid_idx) == 0:
            idx = np.argmax(tpr[1:]) + 1
            logger.warning(f"  ⚠️  Spec {target_specificity:.2f} недостижима")
        else:
            idx = valid_idx[np.argmax(tpr[valid_idx])]
        return float(thresholds[idx]), float(tpr[idx]), float(1 - fpr[idx]), True
    except Exception as e:
        logger.error(f"  🔴 ROC failed: {e}")
        return 0.5, 0.5, 0.5, False


def compute_bootstrap_ci(y_true, y_pred, n_bootstraps=1000, target_specificity=0.95, num_workers=8):
    logger = logging.getLogger('gatekeeper_v11')
    cpus = max(1, (os.cpu_count() or 4) - max(2, num_workers) - 1)
    rng = np.random.RandomState(42)
    idx_list = [rng.randint(0, len(y_pred), len(y_pred)) for _ in range(n_bootstraps)]

    def _one(idx):
        yt, yp = y_true[idx], y_pred[idx]
        if len(np.unique(yt)) < 2:
            return np.nan, np.nan
        try:
            auc = roc_auc_score(yt, yp)
            fpr, tpr, _ = roc_curve(yt, yp)
            vi = np.where((1 - fpr) >= target_specificity)[0]
            sens = tpr[vi[-1]] if len(vi) > 0 else np.max(tpr)
            return auc, sens
        except Exception:
            return np.nan, np.nan

    t0 = time.time()
    results = Parallel(n_jobs=cpus, verbose=0)(delayed(_one)(i) for i in idx_list)
    aucs, senss = zip(*results)
    aucs = np.array([x for x in aucs if not np.isnan(x)])
    senss = np.array([x for x in senss if not np.isnan(x)])
    if len(aucs) < 10:
        return (0.5, 0.5), (0.0, 0.0), False
    logger.info(f"  Bootstrap: {len(aucs)} iters за {time.time() - t0:.1f}s")
    return (
        (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))),
        (float(np.percentile(senss, 2.5)), float(np.percentile(senss, 97.5))),
        True
    )


# ══════════════════════════════════════════════════════════════════════
# UTILS
# ══════════════════════════════════════════════════════════════════════
def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score: Optional[float] = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
        return self.early_stop

    def state_dict(self):
        return {'counter': self.counter, 'best_score': self.best_score, 'early_stop': self.early_stop}

    def load_state_dict(self, d):
        self.counter = d['counter']
        self.best_score = d['best_score']
        self.early_stop = d['early_stop']


# ══════════════════════════════════════════════════════════════════════
# GRACEFUL SHUTDOWN
# ══════════════════════════════════════════════════════════════════════
_shutdown_requested = False


def _signal_handler(sig, frame):
    global _shutdown_requested
    print("\n⚠️  Shutdown. Дожидаемся конца эпохи...")
    _shutdown_requested = True


signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


# ══════════════════════════════════════════════════════════════════════
# MAIN TRAIN
# ══════════════════════════════════════════════════════════════════════
def train(
        manifest_csv: str,
        checkpoint_dir: str,
        tensorboard_dir: str,
        batch_size: int = 8,
        num_workers: int = 8,
        num_epochs: int = 100,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        early_stop_patience: int = 15,
        target_specificity: float = 0.95,
        warmup_epochs: int = 5,
        swa_start_epoch: int = 80,
        gradient_check_every: int = 10,
        label_smoothing: float = 0.05,
        use_compile: bool = True,
        model_config: Optional[Dict] = None,
):
    global _shutdown_requested

    logger, log_file = setup_logging(checkpoint_dir)
    logger.info("=" * 80)
    logger.info(f"🚀 Gatekeeper Training Pipeline {VERSION} — EfficientNetBN-B0 3D")
    logger.info("=" * 80)

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(tensorboard_dir, exist_ok=True)

    if model_config is None:
        model_config = DEFAULT_MODEL_CONFIG.copy()

    logger.info(f"  Model config: {model_config}")
    logger.info(f"  Label smoothing: {label_smoothing}")

    if not preflight_checks(checkpoint_dir, logger):
        logger.warning("⚠️  Pre-flight issues. Продолжаем...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"  Device: {device}\n")

    # v11: определяем dtype для autocast
    # RTX 5090 (Blackwell, SM_100) — BF16 быстрее FP16 и не требует GradScaler
    autocast_dtype = torch.bfloat16
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        if props.major < 8:  # до Ampere — FP16
            autocast_dtype = torch.float16
    logger.info(f"  AMP dtype: {autocast_dtype} ({'BF16 ✅ Blackwell/Ampere' if autocast_dtype == torch.bfloat16 else 'FP16'})")

    seed_everything(42)

    # === DATA ===
    logger.info("📂 Loading dataset...")
    train_loader, val_loader, pos_weight = dataset.get_dataloaders(
        csv_path=manifest_csv,
        batch_size=batch_size,
        num_workers=num_workers,
        strict_mode=False,
        timeout=None,
        use_weighted_sampler=False,
        check_environment_resources=True,
    )

    logger.info(f"  Dataset pos_weight={pos_weight:.4f} (NOT USED — overridden to 1.0)")
    pos_weight = 1.0
    logger.info(f"  Effective pos_weight={pos_weight:.4f} ✅")
    logger.info(f"  Train batches: {len(train_loader)} | Val batches: {len(val_loader)}\n")

    # === MODEL ===
    logger.info("🧠 Initializing EfficientNetBN-B0 3D...")
    model = build_model(model_config).to(device)
    model = model.to(memory_format=torch.channels_last_3d)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  Params: {n_params:,} total")

    # v11: torch.compile() для PyTorch 2.x (+15-20% throughput на Blackwell)
    if use_compile:
        try:
            # mode="default" — совместим с AveragedModel/SWA
            # reduce-overhead использует CUDA graphs, ломается при смене eval_model → swa_model
            model = torch.compile(model, mode="default")
            logger.info("  ✅ torch.compile() enabled (mode=default)")
        except Exception as e:
            logger.warning(f"  ⚠️  torch.compile() failed, продолжаем без компиляции: {e}")

    logger.info("  Gradient flow check:")
    if not check_gradient_flow(model, device, logger):
        raise RuntimeError("Gradient flow check failed!")

    # === SWA ===
    swa_model = AveragedModel(model)
    swa_started = False

    # === OPTIMIZER & SCHEDULER ===
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    warmup_scheduler = LinearLR(optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_epochs)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs - warmup_epochs, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
                              milestones=[warmup_epochs])
    swa_scheduler = SWALR(optimizer, swa_lr=5e-5)

    pos_weight_tensor = torch.tensor([pos_weight], device=device)
    criterion = LabelSmoothedBCE(pos_weight=pos_weight_tensor, smoothing=label_smoothing)

    # v11: BF16 не нуждается в GradScaler (нет overflow), но держим для FP16 совместимости
    scaler = torch.amp.GradScaler('cuda', enabled=(autocast_dtype == torch.float16))

    writer = SummaryWriter(tensorboard_dir)
    early_stopping = EarlyStopping(patience=early_stop_patience)

    # === STATE ===
    best_sens = 0.0
    best_epoch = 0
    best_threshold = 0.5
    start_epoch = 1
    history = {
        'epoch': [], 'train_loss': [], 'train_auc': [],
        'val_loss': [], 'val_auc': [], 'val_sens': [], 'val_spec': [],
        'threshold': [], 'roc_valid': [], 'lr': [],
    }

    # === RESUME ===
    last_ckpt_path = os.path.join(checkpoint_dir, "last_checkpoint.pth")
    if os.path.exists(last_ckpt_path):
        logger.info(f"\n🔄 Найден checkpoint: {last_ckpt_path}")
        is_valid, config_ok = verify_checkpoint(last_ckpt_path, model_config, logger)
        if is_valid and config_ok:
            try:
                ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
                model.load_state_dict(ckpt['model_state_dict'])
                optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                scheduler.load_state_dict(ckpt['scheduler_state_dict'])
                scaler.load_state_dict(ckpt.get('scaler_state_dict', scaler.state_dict()))
                if 'early_stopping' in ckpt:
                    early_stopping.load_state_dict(ckpt['early_stopping'])
                    early_stopping.early_stop = False
                    early_stopping.counter = 0
                start_epoch = ckpt['epoch'] + 1
                best_sens = ckpt.get('best_sens', 0.0)
                best_threshold = ckpt.get('best_threshold', 0.5)
                if 'history' in ckpt:
                    history = ckpt['history']
                logger.info(f"✅ Resume с эпохи {start_epoch} | best_sens={best_sens:.4f}")
            except Exception as e:
                logger.error(f"🔴 Resume failed: {e} — стартуем с нуля")
        else:
            logger.warning("⚠️  Checkpoint несовместим — стартуем с нуля")

    logger.info("\n" + "=" * 80)
    logger.info("🏋️  TRAINING START")
    logger.info(f"    Normalization: /255.0")
    logger.info(f"    AMP dtype: {autocast_dtype}")
    logger.info(f"    pos_weight: {pos_weight}")
    logger.info(f"    label_smoothing: {label_smoothing}")
    logger.info(f"    Augmentations: RandAffine + RandCoarseDropout (v11)")
    logger.info("=" * 80 + "\n")

    consecutive_bad = 0

    for epoch in range(start_epoch, num_epochs + 1):
        if _shutdown_requested:
            break

        epoch_start = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        # ══════════ TRAIN ══════════
        model.train()
        train_loss = 0.0
        train_batches = 0
        all_train_preds, all_train_labels = [], []

        for batch in tqdm(train_loader, desc=f"E{epoch:03d} [Train]", leave=False):
            if _shutdown_requested:
                break
            if batch is None:
                continue

            images = batch["image"].to(device, memory_format=torch.channels_last_3d, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True).unsqueeze(1)

            if not torch.isfinite(images).all():
                consecutive_bad += 1
                if consecutive_bad > 20:
                    raise RuntimeError("Слишком много плохих батчей!")
                continue
            consecutive_bad = 0

            optimizer.zero_grad(set_to_none=True)

            try:
                with torch.amp.autocast('cuda', dtype=autocast_dtype):
                    outputs = model(images)
                    if isinstance(outputs, tuple):
                        outputs = outputs[0]
                    loss = criterion(outputs, labels)

                if not torch.isfinite(loss):
                    continue

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                if epoch % gradient_check_every == 0:
                    if not check_gradient_health(model, logger):
                        optimizer.zero_grad(set_to_none=True)
                        scaler.update()
                        continue

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

            except torch.cuda.OutOfMemoryError:
                logger.error(f"  🔴 CUDA OOM E{epoch}!")
                try:
                    del outputs, loss
                except NameError:
                    pass
                gc.collect()
                torch.cuda.empty_cache()
                optimizer.zero_grad(set_to_none=True)
                continue

            train_batches += 1
            train_loss += loss.item()
            probs = torch.sigmoid(outputs).detach().float().cpu().numpy().ravel()
            all_train_preds.extend(probs)
            all_train_labels.extend(labels.float().cpu().numpy().ravel())

        train_loss = train_loss / train_batches if train_batches > 0 else float('nan')
        y_train = np.array(all_train_labels)
        y_train_pred = np.array(all_train_preds)
        train_auc = roc_auc_score(y_train, y_train_pred) if len(np.unique(y_train)) > 1 else 0.5

        if epoch >= swa_start_epoch:
            swa_model.update_parameters(model)
            swa_scheduler.step()
            swa_started = True
            eval_model = swa_model
        else:
            scheduler.step()
            eval_model = model

        current_lr = optimizer.param_groups[0]['lr']

        # ══════════ VALIDATION ══════════
        eval_model.eval()
        val_loss = 0.0
        val_batches = 0
        all_val_preds, all_val_labels = [], []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"E{epoch:03d} [Val]", leave=False):
                if batch is None:
                    continue
                images = batch["image"].to(device, memory_format=torch.channels_last_3d, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True).unsqueeze(1)
                if not torch.isfinite(images).all():
                    continue
                try:
                    with torch.amp.autocast('cuda', dtype=autocast_dtype):
                        outputs = eval_model(images)
                        if isinstance(outputs, tuple):
                            outputs = outputs[0]
                        loss = criterion(outputs, labels)
                except torch.cuda.OutOfMemoryError:
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue
                if not torch.isfinite(loss):
                    continue
                val_batches += 1
                val_loss += loss.item()
                probs = torch.sigmoid(outputs).float().cpu().numpy().ravel()
                all_val_preds.extend(probs)
                all_val_labels.extend(labels.float().cpu().numpy().ravel())

        val_loss = val_loss / val_batches if val_batches > 0 else float('nan')
        y_val = np.array(all_val_labels)
        y_val_pred = np.array(all_val_preds)

        val_auc = roc_auc_score(y_val, y_val_pred) if len(np.unique(y_val)) > 1 else 0.5
        threshold, sens, spec, roc_valid = safe_roc_threshold(y_val, y_val_pred, target_specificity)

        if roc_valid:
            y_bin = (y_val_pred >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_val, y_bin, labels=[0, 1]).ravel()
        else:
            tn = fp = fn = tp = 0

        elapsed = time.time() - epoch_start

        history['epoch'].append(epoch)
        history['train_loss'].append(float(train_loss))
        history['train_auc'].append(float(train_auc))
        history['val_loss'].append(float(val_loss))
        history['val_auc'].append(float(val_auc))
        history['val_sens'].append(float(sens))
        history['val_spec'].append(float(spec))
        history['threshold'].append(float(threshold))
        history['roc_valid'].append(bool(roc_valid))
        history['lr'].append(float(current_lr))

        writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("AUC", {"train": train_auc, "val": val_auc}, epoch)
        writer.add_scalar("LR", current_lr, epoch)
        if autocast_dtype == torch.float16:
            current_scale = scaler.get_scale()
            if current_scale < 4096:
                logger.warning(f"  ⚠️  GradScaler scale низкий: {current_scale:.0f}")
            writer.add_scalar("GradScaler_scale", current_scale, epoch)
        if roc_valid:
            writer.add_scalar("Sens_at_Spec", sens, epoch)
        if torch.cuda.is_available():
            writer.add_scalar("GPU_peak_GB", torch.cuda.max_memory_allocated() / 1e9, epoch)

        swa_tag = " [SWA]" if swa_started else ""
        logger.info(f"\nEpoch {epoch}/{num_epochs}{swa_tag} ({elapsed:.0f}s) | LR={current_lr:.2e}")
        logger.info(f"  Train: AUC={train_auc:.4f} Loss={train_loss:.4f} ({train_batches} batches)")
        logger.info(f"  Val:   AUC={val_auc:.4f} Loss={val_loss:.4f} ({val_batches} batches)")
        if roc_valid:
            logger.info(f"  Sens@{spec*100:.0f}%Spec={sens:.4f} | Thr={threshold:.4f} | TP={tp} FP={fp} TN={tn} FN={fn}")
        if torch.cuda.is_available():
            logger.info(f"  GPU peak: {torch.cuda.max_memory_allocated() / 1e9:.2f}GB")

        # ══════════ BEST MODEL ══════════
        if roc_valid and sens > best_sens:
            best_sens = sens
            best_epoch = epoch
            best_threshold = threshold

            save_state = swa_model.module.state_dict() if swa_started else model.state_dict()
            best_ckpt = {
                'model_state_dict': save_state,
                'model_config': model_config,
                'epoch': epoch,
                'threshold': float(threshold),
                'sensitivity': float(sens),
                'specificity': float(spec),
                'val_auc': float(val_auc),
                'swa': swa_started,
                'version': VERSION,
            }
            best_path = os.path.join(checkpoint_dir, "best_model.pth")
            torch.save(best_ckpt, best_path)

            logger.info("  📊 Bootstrap CI...")
            ci_auc, ci_sens, boot_ok = compute_bootstrap_ci(
                y_val, y_val_pred, n_bootstraps=1000,
                target_specificity=target_specificity, num_workers=num_workers,
            )
            if boot_ok:
                logger.info(
                    f"  🏆 NEW BEST (E{epoch}):\n"
                    f"    Sens: {sens:.4f}  CI=({ci_sens[0]:.4f}–{ci_sens[1]:.4f})\n"
                    f"    AUC:  {val_auc:.4f}  CI=({ci_auc[0]:.4f}–{ci_auc[1]:.4f})"
                )
                best_ckpt['ci_auc'] = list(ci_auc)
                best_ckpt['ci_sens'] = list(ci_sens)
                torch.save(best_ckpt, best_path)

        if roc_valid and epoch >= swa_start_epoch and early_stopping(sens):
            logger.warning(
                f"\n🛑 Early Stopping E{epoch} "
                f"(patience={early_stop_patience}, best E{best_epoch} sens={best_sens:.4f})"
            )
            break

        last_ckpt = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'model_config': model_config,
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'early_stopping': early_stopping.state_dict(),
            'best_sens': best_sens,
            'best_threshold': best_threshold,
            'history': history,
            'version': VERSION,
        }
        tmp_path = last_ckpt_path + ".tmp"
        torch.save(last_ckpt, tmp_path)
        os.replace(tmp_path, last_ckpt_path)
        logger.info(f"  💾 Checkpoint saved (E{epoch})")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if _shutdown_requested:
            break

    # SWA BatchNorm update
    if swa_started:
        logger.info("\n🔄 Обновляем BatchNorm статистику для SWA...")
        swa_model.train()
        with torch.no_grad():
            for batch in tqdm(train_loader, desc="BN update", leave=False):
                if batch is None:
                    continue
                images = batch["image"].to(device, memory_format=torch.channels_last_3d, non_blocking=True)
                swa_model(images)
        swa_model.eval()
        logger.info("  ✅ BatchNorm обновлён")
        swa_path = os.path.join(checkpoint_dir, "swa_model_final.pth")
        torch.save({
            'model_state_dict': swa_model.module.state_dict(),
            'model_config': model_config,
            'version': VERSION,
        }, swa_path)
        logger.info(f"  💾 SWA model saved: {swa_path}")

    writer.close()
    with open(os.path.join(checkpoint_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    logger.info("\n" + "=" * 80)
    logger.info("🎉 Done!")
    logger.info(f"  Best: E{best_epoch} | Sens={best_sens:.4f} | Thr={best_threshold:.4f}")
    logger.info(f"  Best model: {os.path.join(checkpoint_dir, 'best_model.pth')}")
    logger.info("=" * 80)


if __name__ == "__main__":
    train(
        manifest_csv="/data/gatekeeper_manifest_merged.csv",
        checkpoint_dir="artifacts/checkpoints_v11",
        tensorboard_dir="artifacts/logs_v11",
        batch_size=8,
        num_workers=8,
        num_epochs=100,
        learning_rate=1e-4,
        weight_decay=1e-4,
        early_stop_patience=15,
        target_specificity=0.95,
        warmup_epochs=5,
        swa_start_epoch=80,
        label_smoothing=0.05,
        use_compile=True,
    )
