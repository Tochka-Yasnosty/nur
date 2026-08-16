"""
Production Gatekeeper Dataset v11 – Augmentation Update
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🆕 ИЗМЕНЕНИЯ в v11 vs v8.9:
  ✅ RandRotate90d УБРАН — 90° поворот мозга нереалистичен
  ✅ RandAffined ДОБАВЛЕН — малые повороты ±10°, сдвиги ±5% (реалистично)
  ✅ RandCoarseDropoutd ДОБАВЛЕН — симулирует CT артефакты/выпавшие слайсы

✅ СОХРАНЕНО из v8.9:
  • img / 255.0 нормализация (CRITICAL FIX v8.9)
  • GroupShuffleSplit, CSV validation, prefetch fix
  • retry logic, dtype guard, shape/NaN checks
"""

import os
import gc
import logging
import shutil
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import monai.transforms as mt
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from typing import Optional, Tuple, Dict, List
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════
EXPECTED_SHAPE = (4, 128, 256, 256)
EXPECTED_DTYPE_FAMILY = "float"
MIN_DISK_GB = 5.0
MIN_RAM_GB = 8.0
INTENSITY_MAX = 255.0


# ══════════════════════════════════════════════════════════════════════
# ENVIRONMENT CHECKS
# ══════════════════════════════════════════════════════════════════════

def check_environment(data_dir: Optional[str] = None) -> Dict[str, bool]:
    results = {}
    try:
        import psutil
        ram_gb = psutil.virtual_memory().available / 1e9
        results['ram_ok'] = ram_gb >= MIN_RAM_GB
        if not results['ram_ok']:
            logger.warning(f"⚠️  Low RAM: {ram_gb:.1f}GB available (need {MIN_RAM_GB}GB)")
        else:
            logger.info(f"  RAM: {ram_gb:.1f}GB available ✅")
    except ImportError:
        results['ram_ok'] = True

    if data_dir:
        try:
            disk = shutil.disk_usage(data_dir)
            disk_gb = disk.free / 1e9
            results['disk_ok'] = disk_gb >= MIN_DISK_GB
            if not results['disk_ok']:
                logger.warning(f"⚠️  Low disk space: {disk_gb:.1f}GB free in {data_dir}")
            else:
                logger.info(f"  Disk: {disk_gb:.1f}GB free ✅")
        except Exception as e:
            logger.warning(f"  Disk check failed: {e}")
            results['disk_ok'] = True

    results['cuda_available'] = torch.cuda.is_available()
    if results['cuda_available']:
        logger.info(f"  CUDA: {torch.cuda.get_device_name(0)} ✅")
    else:
        logger.warning("  CUDA not available — будет использован CPU (очень медленно!)")

    cpu_count = os.cpu_count() or 1
    results['cpu_count'] = cpu_count
    logger.info(f"  CPUs: {cpu_count}")

    return results


# ══════════════════════════════════════════════════════════════════════
# CSV VALIDATION
# ══════════════════════════════════════════════════════════════════════

def validate_csv(csv_path: str, check_files: bool = True,
                 file_check_limit: int = 100) -> Tuple[pd.DataFrame, Dict]:
    report = {
        'total': 0, 'missing_files': [], 'bad_labels': [],
        'duplicate_paths': [], 'nan_rows': [], 'shape_errors': [],
        'warnings': [], 'passed': False
    }

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    report['total'] = len(df)
    logger.info(f"📋 Validating CSV: {csv_path} ({len(df)} rows)")

    required_cols = ['image', 'label']
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}. Found: {list(df.columns)}")
    logger.info(f"  ✅ Columns OK: {list(df.columns)}")

    nan_mask = df[required_cols].isnull().any(axis=1)
    if nan_mask.sum() > 0:
        report['nan_rows'] = df[nan_mask].index.tolist()
        logger.warning(f"  ⚠️  {nan_mask.sum()} rows with NaN values — будут удалены")
        df = df[~nan_mask].reset_index(drop=True)

    valid_labels = {0, 1}
    bad_label_mask = ~df['label'].isin(valid_labels)
    if bad_label_mask.sum() > 0:
        report['bad_labels'] = df[bad_label_mask]['label'].unique().tolist()
        logger.error(f"  🔴 Invalid labels found: {report['bad_labels']} (expected 0 or 1)")
        df = df[~bad_label_mask].reset_index(drop=True)

    label_counts = df['label'].value_counts().sort_index()
    logger.info(f"  Class balance: {dict(label_counts)}")
    for lbl, cnt in label_counts.items():
        if cnt == 0:
            raise ValueError(f"Class {lbl} has 0 samples!")
    ratio = label_counts.get(0, 0) / max(label_counts.get(1, 1), 1)
    if ratio > 10 or ratio < 0.1:
        logger.warning(f"  ⚠️  Extreme class imbalance (ratio={ratio:.1f}x)")
        report['warnings'].append(f"Extreme imbalance: {ratio:.1f}x")

    dup_mask = df['image'].duplicated(keep=False)
    if dup_mask.sum() > 0:
        report['duplicate_paths'] = df[dup_mask]['image'].unique().tolist()[:20]
        logger.warning(f"  ⚠️  {dup_mask.sum()} duplicate image paths found!")

    if check_files:
        check_count = min(file_check_limit, len(df))
        sample_idx = np.random.choice(len(df), check_count, replace=False)
        missing = [df.iloc[idx]['image'] for idx in sample_idx if not os.path.exists(df.iloc[idx]['image'])]
        report['missing_files'] = missing
        if missing:
            logger.error(f"  🔴 {len(missing)}/{check_count} sampled files NOT FOUND!")
            for p in missing[:5]:
                logger.error(f"      {p}")
        else:
            logger.info(f"  ✅ File existence: {check_count} sampled files OK")

    if 'patient_id' not in df.columns:
        logger.warning(
            "\n⚠️  DATA LEAKAGE RISK: нет 'patient_id' в CSV!\n"
            "    Один пациент может попасть и в train, и в val.\n"
            "    Метрики могут быть завышены на 5-10%."
        )
        report['warnings'].append("No patient_id — potential data leakage")
    else:
        patient_counts = df.groupby('patient_id').size()
        multi = (patient_counts > 1).sum()
        if multi > 0:
            logger.info(f"  patient_id OK | {multi} patients have multiple studies → GroupShuffleSplit")

    report['passed'] = len(report['missing_files']) == 0 and len(report['bad_labels']) == 0
    logger.info(f"  CSV validation {'✅ PASSED' if report['passed'] else '⚠️  PASSED WITH WARNINGS'}")

    return df, report


# ══════════════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════════════

class GatekeeperNpyDataset(Dataset):
    """
    v11: Updated augmentations
    Нормализация /255.0 (v8.9 fix сохранён)
    """

    def __init__(self, df: pd.DataFrame, transform=None, strict_mode: bool = False,
                 io_retries: int = 2):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.strict_mode = strict_mode
        self.io_retries = io_retries
        self.failed_samples: List[Dict] = []
        self._load_stats = {'total': 0, 'success': 0, 'failed': 0, 'retried': 0}

    def __len__(self):
        return len(self.df)

    def _load_npy(self, path: str) -> np.ndarray:
        last_exc = None
        for attempt in range(self.io_retries + 1):
            try:
                arr = np.load(path)
                if attempt > 0:
                    self._load_stats['retried'] += 1
                return arr
            except (IOError, OSError) as e:
                last_exc = e
                if attempt < self.io_retries:
                    import time; time.sleep(0.1 * (attempt + 1))
        raise IOError(f"Failed after {self.io_retries + 1} attempts: {last_exc}")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["image"]
        patient_id = str(row.get("patient_id", f"unknown_{idx}"))
        label = float(row["label"])

        self._load_stats['total'] += 1

        try:
            img_np = self._load_npy(img_path)

            if not img_np.flags.writeable:
                img_np = np.array(img_np, copy=True)

            if img_np.dtype != np.float32:
                img_np = img_np.astype(np.float32)

            if img_np.shape != EXPECTED_SHAPE:
                raise ValueError(f"Shape mismatch: expected {EXPECTED_SHAPE}, got {img_np.shape}")

            if np.all(img_np == 0):
                raise ValueError("Image is all zeros (likely corrupted)")

            if not np.isfinite(img_np).all():
                n_bad = (~np.isfinite(img_np)).sum()
                raise ValueError(f"Image contains {n_bad} NaN/Inf values")

            # Нормализация [0,255] → [0,1]  (v8.9 fix)
            img_np = img_np / INTENSITY_MAX
            img_np = np.clip(img_np, 0.0, 1.0)

            vmin, vmax = img_np.min(), img_np.max()
            if vmax == vmin:
                raise ValueError(f"Image is constant (min=max={vmin:.4f}) — corrupted")

            img_tensor = torch.from_numpy(np.ascontiguousarray(img_np)).float()

            data = {
                "image": img_tensor,
                "label": torch.tensor(label, dtype=torch.float32),
                "patient_id": patient_id
            }

            if self.transform:
                data = self.transform(data)

            self._load_stats['success'] += 1
            return data

        except Exception as e:
            self._load_stats['failed'] += 1
            self.failed_samples.append({
                'patient_id': patient_id, 'path': img_path,
                'error': str(e), 'index': idx
            })

            if self.strict_mode:
                raise RuntimeError(f"[STRICT MODE] Cannot load sample {idx} ({patient_id}): {e}")
            else:
                logger.warning(f"⚠️  Skipping [{idx}] {patient_id}: {e}")
                return None

    def report_failures(self):
        stats = self._load_stats
        logger.info(f"  Dataset load stats: total={stats['total']}, "
                    f"success={stats['success']}, failed={stats['failed']}, "
                    f"retried={stats['retried']}")
        if not self.failed_samples:
            logger.info("  ✅ All samples loaded successfully")
            return
        fail_rate = len(self.failed_samples) / max(stats['total'], 1)
        logger.warning(f"  ⚠️  Failed: {len(self.failed_samples)} ({fail_rate * 100:.1f}%)")
        for fail in self.failed_samples[:10]:
            logger.warning(f"    [{fail['index']}] {fail['patient_id']}: {fail['error']}")
        if fail_rate > 0.05:
            logger.error(f"  🔴 CRITICAL: >5% samples failed ({fail_rate * 100:.1f}%)")


# ══════════════════════════════════════════════════════════════════════
# COLLATE
# ══════════════════════════════════════════════════════════════════════

def collate_fn_skip_none(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    return torch.utils.data.default_collate(batch)


# ══════════════════════════════════════════════════════════════════════
# SPLIT
# ══════════════════════════════════════════════════════════════════════

def split_dataset(df: pd.DataFrame, val_split: float = 0.2,
                  random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if 'patient_id' in df.columns:
        logger.info("  Splitting by patient_id (GroupShuffleSplit) — data leakage prevented ✅")
        gss = GroupShuffleSplit(n_splits=1, test_size=val_split, random_state=random_state)
        train_idx, val_idx = next(gss.split(df, groups=df['patient_id']))
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        overlap = set(train_df['patient_id']) & set(val_df['patient_id'])
        if overlap:
            logger.error(f"🔴 Patient overlap detected ({len(overlap)} patients)!")
        else:
            logger.info(f"  ✅ No patient overlap")
    else:
        logger.info("  Splitting by sample (StratifiedShuffleSplit) — no patient_id")
        train_df, val_df = train_test_split(
            df, test_size=val_split, random_state=random_state,
            stratify=df["label"], shuffle=True
        )
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)

    logger.info(f"  Train: {len(train_df)} | Val: {len(val_df)}")
    return train_df, val_df


# ══════════════════════════════════════════════════════════════════════
# TRANSFORMS v11
# ══════════════════════════════════════════════════════════════════════

def build_train_transforms() -> mt.Compose:
    """
    v11 аугментации для CT мозга:

    УБРАНО vs v8.9:
      - RandRotate90d: 90° поворот мозга нереалистичен

    ДОБАВЛЕНО vs v8.9:
      - RandAffined: малые повороты ±10°, сдвиги ±5% — анатомически реалистично
      - RandCoarseDropoutd: выпадение прямоугольных регионов — симулирует CT артефакты

    СОХРАНЕНО:
      - RandFlip по всем трём осям
      - RandZoom ±10%
      - RandShiftIntensity, RandScaleIntensity
      - RandGaussianNoise, RandGaussianSmooth
    """
    return mt.Compose([
        # Флипы по всем осям (анатомически оправданы)
        mt.RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
        mt.RandFlipd(keys=["image"], prob=0.5, spatial_axis=1),
        mt.RandFlipd(keys=["image"], prob=0.5, spatial_axis=2),

        # v11: малые аффинные трансформации вместо 90° поворотов
        # ±10° в аксиальной плоскости, ±5% сдвиг — реалистично для CT
        mt.RandAffined(
            keys=["image"],
            prob=0.35,
            rotate_range=(0.0, 0.0, 0.175),   # ±10° только по Z (аксиальная плоскость)
            translate_range=(5, 5, 0),          # ±5px XY, без Z-сдвига
            scale_range=(0.05, 0.05, 0.0),      # ±5% масштаб XY
            mode="bilinear",
            padding_mode="zeros",
        ),

        # Зум ±10%
        mt.RandZoomd(keys=["image"], prob=0.3, min_zoom=0.9, max_zoom=1.1,
                     mode="trilinear", align_corners=False, keep_size=True),

        # v11: выпадение регионов — симулирует CT артефакты, движение пациента
        mt.RandCoarseDropoutd(
            keys=["image"],
            holes=4,
            spatial_size=(8, 16, 16),   # (Z, H, W) — небольшие прямоугольники
            dropout_holes=True,
            fill_value=0.0,
            prob=0.2,
        ),

        # Смещение и масштаб интенсивности (симулирует разные сканеры)
        mt.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.3),
        mt.RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.3),

        # Гауссовый шум
        mt.RandGaussianNoised(keys=["image"], prob=0.2, mean=0.0, std=0.05),

        # Гауссовое сглаживание (симулирует разное качество реконструкции)
        mt.RandGaussianSmoothd(keys=["image"], sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0),
                               sigma_z=(0.5, 1.0), prob=0.15),
    ])


# ══════════════════════════════════════════════════════════════════════
# DATALOADER FACTORY
# ══════════════════════════════════════════════════════════════════════

def get_dataloaders(csv_path: str,
                   batch_size: int = 8,
                   num_workers: int = 8,
                   val_split: float = 0.2,
                   random_state: int = 42,
                   strict_mode: bool = False,
                   timeout: Optional[int] = None,
                   use_weighted_sampler: bool = False,
                   check_environment_resources: bool = True,
                   validate_csv_files: bool = True,
                   file_check_limit: int = 100) -> Tuple[DataLoader, DataLoader, float]:
    logger.info("=" * 70)
    logger.info("🔧 GatekeeperDataset v11 — Updated Augmentations Init")
    logger.info("=" * 70)

    if check_environment_resources:
        data_dir = str(Path(csv_path).parent)
        logger.info("🖥️  Environment check:")
        env = check_environment(data_dir)
        if not env.get('cuda_available', True):
            logger.warning("  Training on CPU will be extremely slow!")

    logger.info("📋 CSV validation:")
    df, csv_report = validate_csv(csv_path, check_files=validate_csv_files,
                                  file_check_limit=file_check_limit)
    logger.info(f"  After validation: {len(df)} samples")

    logger.info("✂️  Dataset split:")
    train_df, val_df = split_dataset(df, val_split=val_split, random_state=random_state)

    logger.info("📊 Class distribution:")
    for split_name, split_df in [("Train", train_df), ("Val", val_df)]:
        counts = split_df["label"].value_counts().sort_index()
        neg = int(counts.get(0, 0))
        pos = int(counts.get(1, 0))
        ratio = neg / max(pos, 1)
        logger.info(f"  {split_name:6} | Neg:{neg:6d} Pos:{pos:6d} | Ratio: {ratio:.2f}x")
        if neg == 0 or pos == 0:
            raise ValueError(f"{split_name} split is missing one class!")

    counts = train_df["label"].value_counts()
    pos_weight = float(counts.get(0, 1) / max(counts.get(1, 1), 1))
    if pos_weight <= 0 or not np.isfinite(pos_weight):
        raise ValueError(f"Invalid pos_weight: {pos_weight}")
    logger.info(f"  pos_weight = {pos_weight:.4f}")

    train_transforms = build_train_transforms()
    val_transforms = None  # нет аугментаций на val

    train_ds = GatekeeperNpyDataset(train_df, transform=train_transforms, strict_mode=strict_mode)
    val_ds = GatekeeperNpyDataset(val_df, transform=val_transforms, strict_mode=strict_mode)

    train_sampler = None
    if use_weighted_sampler:
        class_weights = 1.0 / torch.tensor([counts.get(0, 1), counts.get(1, 1)], dtype=torch.float)
        sample_weights = class_weights[torch.tensor(train_df["label"].values, dtype=torch.long)]
        train_sampler = WeightedRandomSampler(
            weights=sample_weights, num_samples=len(train_df), replacement=True
        )
        logger.info("  ✅ WeightedRandomSampler enabled")
    else:
        logger.info("  ℹ️  WeightedRandomSampler DISABLED (balanced dataset ~55/45)")

    base_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": collate_fn_skip_none,
    }

    if num_workers > 0:
        base_kwargs["prefetch_factor"] = 2
        base_kwargs["persistent_workers"] = True
        if timeout is not None:
            base_kwargs["timeout"] = timeout
        logger.info(f"  DataLoader: num_workers={num_workers}, prefetch=2, persistent=True")
    else:
        base_kwargs["prefetch_factor"] = None
        base_kwargs["persistent_workers"] = False
        logger.info("  DataLoader: num_workers=0 (single-process mode)")

    train_loader = DataLoader(
        train_ds,
        sampler=train_sampler if use_weighted_sampler else None,
        shuffle=(not use_weighted_sampler),
        drop_last=True,
        **base_kwargs
    )
    val_loader = DataLoader(
        val_ds, shuffle=False, drop_last=False,
        **base_kwargs
    )

    train_ds.report_failures()
    val_ds.report_failures()

    logger.info("✅ DataLoaders ready")
    logger.info(f"   Train batches: ~{len(train_loader)}")
    logger.info(f"   Val batches:   ~{len(val_loader)}")
    logger.info("=" * 70)

    return train_loader, val_loader, pos_weight
