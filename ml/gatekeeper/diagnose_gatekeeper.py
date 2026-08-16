"""
Gatekeeper Diagnostic Script v1.0
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Анализ предсказаний модели:
  1. Гистограмма sigmoid(outputs) по классам — проверка калибровки
  2. ROC-кривая + оптимальный threshold
  3. Статистика предсказаний (mean, std, median, overlap)
  4. Reliability diagram (калибровка)
  5. Confusion matrix при разных thresholds
  6. Проверка двойной нормализации (анализ входных данных)

Использование:
  python diagnose_gatekeeper.py \
      --checkpoint /path/to/best_model.pth \
      --csv /path/to/manifest.csv \
      --output_dir /path/to/diagnostics \
      --batch_size 4 \
      --num_workers 4
"""

import os
import sys
import argparse
import logging
import json
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    precision_recall_curve, average_precision_score,
)
try:
    from sklearn.calibration import calibration_curve
except ImportError:
    from sklearn.metrics import calibration_curve
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path

# ══════════════════════════════════════════════════════════════════════
# Импорт из твоего проекта — поправь пути если нужно
# ══════════════════════════════════════════════════════════════════════
# Добавляем директорию скрипта в path для импорта dataset
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════
# CONSTANTS (должны совпадать с train_gatekeeper_v10)
# ══════════════════════════════════════════════════════════════════════
EXPECTED_SHAPE = (4, 128, 256, 256)


# ══════════════════════════════════════════════════════════════════════
# MODEL (копия из train_gatekeeper_v10 — чтобы скрипт был автономным)
# ══════════════════════════════════════════════════════════════════════
from monai.networks.nets import EfficientNetBN


class CheckpointedEfficientNet(nn.Module):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def load_model(checkpoint_path: str, device: torch.device) -> nn.Module:
    """Загрузка модели из checkpoint"""
    logger.info(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_config = ckpt.get('model_config', {})
    logger.info(f"  Model config: {model_config}")
    logger.info(f"  Checkpoint epoch: {ckpt.get('epoch', '?')}")
    logger.info(f"  Checkpoint sens: {ckpt.get('sensitivity', '?')}")
    logger.info(f"  Checkpoint spec: {ckpt.get('specificity', '?')}")
    logger.info(f"  Checkpoint AUC: {ckpt.get('val_auc', '?')}")
    logger.info(f"  Checkpoint threshold: {ckpt.get('threshold', '?')}")

    model = CheckpointedEfficientNet(
        in_channels=model_config.get('in_channels', 4),
        num_classes=model_config.get('out_channels', 1),
    )
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)
    model.eval()
    logger.info(f"  Model loaded OK ✅")
    return model, ckpt


# ══════════════════════════════════════════════════════════════════════
# SIMPLE DATASET (без transforms — чистая диагностика)
# ══════════════════════════════════════════════════════════════════════
class DiagnosticDataset(torch.utils.data.Dataset):
    """Минимальный dataset для диагностики — без augmentations"""

    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["image"]
        label = float(row["label"])
        patient_id = str(row.get("patient_id", f"unknown_{idx}"))

        try:
            img_np = np.load(img_path)
            if not img_np.flags.writeable:
                img_np = np.array(img_np, copy=True)
            if img_np.dtype != np.float32:
                img_np = img_np.astype(np.float32)

            # Собираем сырую статистику ДО нормализации
            raw_min = float(img_np.min())
            raw_max = float(img_np.max())
            raw_mean = float(img_np.mean())
            raw_std = float(img_np.std())

            # Нормализация как в оригинальном dataset
            img_np = img_np / 255.0
            img_np = np.clip(img_np, 0.0, 1.0)

            img_tensor = torch.from_numpy(np.ascontiguousarray(img_np)).float()

            return {
                "image": img_tensor,
                "label": torch.tensor(label, dtype=torch.float32),
                "patient_id": patient_id,
                "raw_min": raw_min,
                "raw_max": raw_max,
                "raw_mean": raw_mean,
                "raw_std": raw_std,
            }
        except Exception as e:
            logger.warning(f"  Skip [{idx}] {patient_id}: {e}")
            return None


def collate_skip_none(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None

    # Отделяем скалярные метаданные
    meta_keys = ["raw_min", "raw_max", "raw_mean", "raw_std"]
    meta = {k: [b[k] for b in batch] for k in meta_keys}

    # Стандартный collate для тензоров
    tensor_batch = [{k: v for k, v in b.items() if k not in meta_keys} for b in batch]
    collated = torch.utils.data.default_collate(tensor_batch)

    # Добавляем метаданные
    for k, v in meta.items():
        collated[k] = v

    return collated


# ══════════════════════════════════════════════════════════════════════
# INFERENCE
# ══════════════════════════════════════════════════════════════════════
@torch.no_grad()
def run_inference(model, dataloader, device):
    """Прогон модели и сбор всех предсказаний + метаданных"""
    all_preds = []
    all_labels = []
    all_logits = []
    all_patient_ids = []
    raw_stats = {"min": [], "max": [], "mean": [], "std": []}

    for batch in tqdm(dataloader, desc="Inference"):
        if batch is None:
            continue

        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].numpy().ravel()

        with torch.amp.autocast('cuda', enabled=device.type == 'cuda'):
            logits = model(images)
            if isinstance(logits, tuple):
                logits = logits[0]

        probs = torch.sigmoid(logits).cpu().numpy().ravel()
        logits_np = logits.cpu().numpy().ravel()

        all_preds.extend(probs)
        all_labels.extend(labels)
        all_logits.extend(logits_np)
        all_patient_ids.extend(batch["patient_id"])

        for k in ["min", "max", "mean", "std"]:
            raw_stats[k].extend(batch[f"raw_{k}"])

    return (
        np.array(all_preds),
        np.array(all_labels),
        np.array(all_logits),
        all_patient_ids,
        {k: np.array(v) for k, v in raw_stats.items()},
    )


# ══════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════
def plot_full_diagnostic(y_true, y_pred, y_logits, raw_stats, output_dir, ckpt_info):
    """Генерирует полный набор диагностических графиков"""

    os.makedirs(output_dir, exist_ok=True)

    mask_neg = y_true == 0
    mask_pos = y_true == 1

    # ════════════════════════════════════════════
    # FIGURE 1: Главная диагностика (2x3 grid)
    # ════════════════════════════════════════════
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle(
        f"Gatekeeper Diagnostic — Epoch {ckpt_info.get('epoch', '?')} | "
        f"AUC={ckpt_info.get('val_auc', 0):.4f}",
        fontsize=16, fontweight='bold'
    )
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3)

    # ── 1. Гистограмма предсказаний (sigmoid) ──
    ax1 = fig.add_subplot(gs[0, 0])
    bins = np.linspace(0, 1, 51)
    ax1.hist(y_pred[mask_neg], bins=bins, alpha=0.6, color='#2196F3',
             label=f'Normal (n={mask_neg.sum()})', density=True, edgecolor='white')
    ax1.hist(y_pred[mask_pos], bins=bins, alpha=0.6, color='#F44336',
             label=f'Pathology (n={mask_pos.sum()})', density=True, edgecolor='white')

    # Показываем mean каждого класса
    ax1.axvline(y_pred[mask_neg].mean(), color='#1565C0', ls='--', lw=2,
                label=f'Neg mean={y_pred[mask_neg].mean():.3f}')
    ax1.axvline(y_pred[mask_pos].mean(), color='#C62828', ls='--', lw=2,
                label=f'Pos mean={y_pred[mask_pos].mean():.3f}')

    ax1.set_xlabel('Predicted Probability (sigmoid)')
    ax1.set_ylabel('Density')
    ax1.set_title('🔍 Prediction Distribution by Class')
    ax1.legend(fontsize=8, loc='upper center')
    ax1.set_xlim(0, 1)

    # Overlap zone annotation
    overlap = _compute_overlap(y_pred[mask_neg], y_pred[mask_pos])
    ax1.text(0.02, 0.95, f'Overlap: {overlap:.1f}%', transform=ax1.transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))

    # ── 2. ROC кривая ──
    ax2 = fig.add_subplot(gs[0, 1])
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)
    ax2.plot(fpr, tpr, color='#E91E63', lw=2, label=f'ROC (AUC={auc:.4f})')
    ax2.plot([0, 1], [0, 1], 'k--', alpha=0.3)

    # Отмечаем точки для разных target spec
    for target_spec, color, marker in [(0.90, '#4CAF50', 's'), (0.95, '#FF9800', 'D'), (0.99, '#9C27B0', '^')]:
        valid_idx = np.where((1 - fpr) >= target_spec)[0]
        if len(valid_idx) > 0:
            idx = valid_idx[np.argmax(tpr[valid_idx])]
            ax2.plot(fpr[idx], tpr[idx], marker, color=color, markersize=10,
                     label=f'Spec≥{target_spec:.0%}: Sens={tpr[idx]:.3f}, Thr={thresholds[idx]:.3f}')

    ax2.set_xlabel('False Positive Rate (1 - Specificity)')
    ax2.set_ylabel('True Positive Rate (Sensitivity)')
    ax2.set_title('📈 ROC Curve')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # ── 3. Logits distribution ──
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.hist(y_logits[mask_neg], bins=50, alpha=0.6, color='#2196F3',
             label='Normal', density=True, edgecolor='white')
    ax3.hist(y_logits[mask_pos], bins=50, alpha=0.6, color='#F44336',
             label='Pathology', density=True, edgecolor='white')
    ax3.axvline(0, color='black', ls='-', lw=1, alpha=0.5, label='Decision boundary (logit=0)')
    ax3.set_xlabel('Raw Logit')
    ax3.set_ylabel('Density')
    ax3.set_title('📊 Logit Distribution (pre-sigmoid)')
    ax3.legend(fontsize=8)

    logit_sep = abs(y_logits[mask_pos].mean() - y_logits[mask_neg].mean())
    ax3.text(0.02, 0.95, f'Separation: {logit_sep:.2f}', transform=ax3.transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))

    # ── 4. Reliability diagram (калибровка) ──
    ax4 = fig.add_subplot(gs[1, 0])
    try:
        prob_true, prob_pred = calibration_curve(y_true, y_pred, n_bins=10, strategy='uniform')
        ax4.plot(prob_pred, prob_true, 'o-', color='#E91E63', lw=2, label='Model')
        ax4.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Perfect calibration')
        ax4.set_xlabel('Mean Predicted Probability')
        ax4.set_ylabel('Fraction of Positives')
        ax4.set_title('📐 Reliability Diagram (Calibration)')
        ax4.legend(fontsize=8)
        ax4.grid(True, alpha=0.3)

        # ECE
        ece = np.mean(np.abs(prob_true - prob_pred))
        ax4.text(0.02, 0.95, f'ECE: {ece:.4f}', transform=ax4.transAxes,
                 fontsize=10, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))
    except Exception as e:
        ax4.text(0.5, 0.5, f'Calibration failed:\n{e}', transform=ax4.transAxes,
                 ha='center', va='center')

    # ── 5. Confusion matrices при разных thresholds ──
    ax5 = fig.add_subplot(gs[1, 1])
    thresholds_to_show = [0.3, 0.4, 0.5, 0.6, 0.7]
    results = []
    for thr in thresholds_to_show:
        y_bin = (y_pred >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_bin, labels=[0, 1]).ravel()
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        results.append((thr, sens, spec, tp, fp, tn, fn))

    ax5.axis('off')
    table_data = [['Threshold', 'Sens', 'Spec', 'TP', 'FP', 'TN', 'FN']]
    for r in results:
        table_data.append([f'{r[0]:.2f}', f'{r[1]:.3f}', f'{r[2]:.3f}',
                           str(r[3]), str(r[4]), str(r[5]), str(r[6])])
    table = ax5.table(cellText=table_data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.6)

    # Подсветка header
    for j in range(len(table_data[0])):
        table[0, j].set_facecolor('#E3F2FD')
        table[0, j].set_text_props(fontweight='bold')

    ax5.set_title('📋 Metrics at Different Thresholds', pad=20)

    # ── 6. Сырая статистика входных данных ──
    ax6 = fig.add_subplot(gs[1, 2])
    for stat_name, color in [('min', '#4CAF50'), ('max', '#F44336'),
                              ('mean', '#2196F3'), ('std', '#FF9800')]:
        vals = raw_stats[stat_name]
        ax6.hist(vals, bins=50, alpha=0.5, color=color, label=stat_name,
                 density=True, edgecolor='white')
    ax6.set_xlabel('Value')
    ax6.set_ylabel('Density')
    ax6.set_title('🔬 Raw Input Statistics (pre-normalize)')
    ax6.legend(fontsize=8)

    # Проверка двойной нормализации
    pct_in_01 = np.mean((raw_stats['min'] >= 0) & (raw_stats['max'] <= 1.0)) * 100
    pct_needs_clip = np.mean((raw_stats['min'] < 0) | (raw_stats['max'] > 1.0)) * 100
    ax6.text(0.02, 0.95,
             f'Already [0,1]: {pct_in_01:.1f}%\nNeeds clip: {pct_needs_clip:.1f}%',
             transform=ax6.transAxes, fontsize=9, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))

    plt.savefig(os.path.join(output_dir, 'diagnostic_main.png'), dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"  ✅ Saved: diagnostic_main.png")

    # ════════════════════════════════════════════
    # FIGURE 2: Подробная гистограмма + violin
    # ════════════════════════════════════════════
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))
    fig2.suptitle('Prediction Distribution Detail', fontsize=14, fontweight='bold')

    # Кумулятивная гистограмма
    ax = axes2[0]
    ax.hist(y_pred[mask_neg], bins=100, alpha=0.6, color='#2196F3',
            label='Normal', cumulative=True, density=True, histtype='step', lw=2)
    ax.hist(y_pred[mask_pos], bins=100, alpha=0.6, color='#F44336',
            label='Pathology', cumulative=True, density=True, histtype='step', lw=2)
    ax.set_xlabel('Predicted Probability')
    ax.set_ylabel('Cumulative Fraction')
    ax.set_title('CDF of Predictions')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Box plot
    ax = axes2[1]
    bp = ax.boxplot([y_pred[mask_neg], y_pred[mask_pos]],
                    labels=['Normal', 'Pathology'],
                    patch_artist=True, widths=0.5,
                    showfliers=True, flierprops=dict(markersize=2))
    bp['boxes'][0].set_facecolor('#BBDEFB')
    bp['boxes'][1].set_facecolor('#FFCDD2')
    ax.set_ylabel('Predicted Probability')
    ax.set_title('Box Plot of Predictions')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'diagnostic_detail.png'), dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"  ✅ Saved: diagnostic_detail.png")

    # ════════════════════════════════════════════
    # FIGURE 3: Двойная нормализация — детальная проверка
    # ════════════════════════════════════════════
    if pct_in_01 > 90:
        fig3, ax3 = plt.subplots(1, 1, figsize=(10, 5))
        fig3.suptitle('⚠️  DOUBLE NORMALIZATION WARNING', fontsize=14, fontweight='bold', color='red')

        # Показываем что ScaleIntensityd делает с уже нормализованными данными
        sample_range = raw_stats['max'] - raw_stats['min']
        ax3.hist(sample_range, bins=50, color='#FF9800', alpha=0.7, edgecolor='white')
        ax3.set_xlabel('Range (max - min) per sample')
        ax3.set_ylabel('Count')
        ax3.set_title(
            f'{pct_in_01:.0f}% samples already in [0,1]\n'
            'ScaleIntensityd will RE-NORMALIZE these → destroys contrast!'
        )
        ax3.axvline(1.0, color='red', ls='--', lw=2, label='Full range (1.0)')
        mean_range = sample_range.mean()
        ax3.axvline(mean_range, color='blue', ls='--', lw=2, label=f'Mean range ({mean_range:.3f})')
        ax3.legend()

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'diagnostic_double_norm.png'), dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"  ✅ Saved: diagnostic_double_norm.png")
        logger.warning(
            f"\n{'='*60}\n"
            f"⚠️  DOUBLE NORMALIZATION DETECTED!\n"
            f"   {pct_in_01:.1f}% of samples are already in [0,1]\n"
            f"   Mean range: {mean_range:.4f}\n"
            f"   ScaleIntensityd перемасштабирует [min,max] → [0,1]\n"
            f"   Это УНИЧТОЖАЕТ контраст между патологией и нормой!\n"
            f"   FIX: Убери ScaleIntensityd из transforms\n"
            f"{'='*60}"
        )


def _compute_overlap(arr1, arr2, bins=100):
    """Вычисляет процент перекрытия двух распределений"""
    range_min = min(arr1.min(), arr2.min())
    range_max = max(arr1.max(), arr2.max())
    bin_edges = np.linspace(range_min, range_max, bins + 1)
    h1, _ = np.histogram(arr1, bins=bin_edges, density=True)
    h2, _ = np.histogram(arr2, bins=bin_edges, density=True)
    bin_width = bin_edges[1] - bin_edges[0]
    overlap = np.sum(np.minimum(h1, h2)) * bin_width * 100
    return overlap


# ══════════════════════════════════════════════════════════════════════
# TEXT REPORT
# ══════════════════════════════════════════════════════════════════════
def print_text_report(y_true, y_pred, y_logits, raw_stats, ckpt_info):
    """Текстовый отчёт в консоль"""
    mask_neg = y_true == 0
    mask_pos = y_true == 1

    print("\n" + "=" * 70)
    print("📊 GATEKEEPER DIAGNOSTIC REPORT")
    print("=" * 70)

    print(f"\n📁 Checkpoint: epoch {ckpt_info.get('epoch', '?')}")
    print(f"   Samples: {len(y_true)} (Neg={mask_neg.sum()}, Pos={mask_pos.sum()})")

    print(f"\n📈 AUC: {roc_auc_score(y_true, y_pred):.4f}")

    print(f"\n🔍 Prediction Statistics (sigmoid probabilities):")
    print(f"   {'':12s} {'Mean':>8s} {'Std':>8s} {'Median':>8s} {'Min':>8s} {'Max':>8s}")
    print(f"   {'Normal':12s} {y_pred[mask_neg].mean():8.4f} {y_pred[mask_neg].std():8.4f} "
          f"{np.median(y_pred[mask_neg]):8.4f} {y_pred[mask_neg].min():8.4f} {y_pred[mask_neg].max():8.4f}")
    print(f"   {'Pathology':12s} {y_pred[mask_pos].mean():8.4f} {y_pred[mask_pos].std():8.4f} "
          f"{np.median(y_pred[mask_pos]):8.4f} {y_pred[mask_pos].min():8.4f} {y_pred[mask_pos].max():8.4f}")

    sep = abs(y_pred[mask_pos].mean() - y_pred[mask_neg].mean())
    overlap = _compute_overlap(y_pred[mask_neg], y_pred[mask_pos])
    print(f"\n   Class separation (mean diff): {sep:.4f}")
    print(f"   Distribution overlap: {overlap:.1f}%")

    if sep < 0.2:
        print(f"   ⚠️  ПРОБЛЕМА: предсказания слишком близко! Модель плохо разделяет классы.")
    elif sep < 0.4:
        print(f"   ⚠️  Умеренное разделение. Есть потенциал для улучшения.")
    else:
        print(f"   ✅ Хорошее разделение классов.")

    print(f"\n📊 Logit Statistics (pre-sigmoid):")
    print(f"   {'Normal':12s} mean={y_logits[mask_neg].mean():+.4f} std={y_logits[mask_neg].std():.4f}")
    print(f"   {'Pathology':12s} mean={y_logits[mask_pos].mean():+.4f} std={y_logits[mask_pos].std():.4f}")

    print(f"\n📋 Metrics at Different Thresholds:")
    print(f"   {'Thr':>5s} {'Sens':>8s} {'Spec':>8s} {'TP':>6s} {'FP':>6s} {'TN':>6s} {'FN':>6s}")
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        y_bin = (y_pred >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_bin, labels=[0, 1]).ravel()
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        marker = " ← best" if abs(thr - 0.5) < 0.01 else ""
        print(f"   {thr:5.2f} {sens:8.4f} {spec:8.4f} {tp:6d} {fp:6d} {tn:6d} {fn:6d}{marker}")

    # Optimal threshold (Youden's J)
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_thr = thresholds[best_idx]
    print(f"\n   Optimal threshold (Youden's J): {best_thr:.4f}")
    print(f"   → Sens={tpr[best_idx]:.4f}, Spec={1-fpr[best_idx]:.4f}")

    # Двойная нормализация
    pct_in_01 = np.mean((raw_stats['min'] >= 0) & (raw_stats['max'] <= 1.0)) * 100
    mean_range = (raw_stats['max'] - raw_stats['min']).mean()
    print(f"\n🔬 Input Data Check:")
    print(f"   Samples already in [0,1]: {pct_in_01:.1f}%")
    print(f"   Mean intensity range: {mean_range:.4f}")
    if pct_in_01 > 90:
        print(f"   ⚠️  ДВОЙНАЯ НОРМАЛИЗАЦИЯ! ScaleIntensityd поверх уже нормализованных данных!")
        print(f"   → Убери ScaleIntensityd из train_transforms и val_transforms")

    print("\n" + "=" * 70)


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Gatekeeper Model Diagnostics")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to best_model.pth")
    parser.add_argument("--csv", type=str, required=True,
                        help="Path to manifest CSV")
    parser.add_argument("--output_dir", type=str, default="./diagnostics",
                        help="Directory for output plots")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_only", action="store_true",
                        help="Run only on validation split (20%)")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit number of samples (for quick test)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Load model
    model, ckpt = load_model(args.checkpoint, device)

    # Load data
    logger.info(f"Loading CSV: {args.csv}")
    df = pd.read_csv(args.csv)
    logger.info(f"  Total: {len(df)} samples")

    # Убираем NaN и невалидные labels
    df = df.dropna(subset=['image', 'label'])
    df = df[df['label'].isin([0, 1])].reset_index(drop=True)
    logger.info(f"  After cleanup: {len(df)} samples")

    # Split — как в оригинальном коде
    if args.val_only:
        if 'patient_id' in df.columns:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            _, val_idx = next(gss.split(df, groups=df['patient_id']))
            df = df.iloc[val_idx].reset_index(drop=True)
        else:
            _, df = train_test_split(df, test_size=0.2, random_state=42,
                                     stratify=df['label'], shuffle=True)
            df = df.reset_index(drop=True)
        logger.info(f"  Val split: {len(df)} samples")

    if args.max_samples:
        df = df.head(args.max_samples).reset_index(drop=True)
        logger.info(f"  Limited to: {len(df)} samples")

    logger.info(f"  Class balance: {dict(df['label'].value_counts())}")

    # Dataset & Loader
    ds = DiagnosticDataset(df)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=device.type == 'cuda',
        collate_fn=collate_skip_none,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
    )

    # Run inference
    logger.info("Running inference...")
    y_pred, y_true, y_logits, patient_ids, raw_stats = run_inference(model, loader, device)
    logger.info(f"  Collected {len(y_pred)} predictions")

    # Text report
    ckpt_info = {k: ckpt.get(k) for k in ['epoch', 'val_auc', 'sensitivity', 'specificity', 'threshold']}
    print_text_report(y_true, y_pred, y_logits, raw_stats, ckpt_info)

    # Plots
    logger.info("Generating plots...")
    plot_full_diagnostic(y_true, y_pred, y_logits, raw_stats, args.output_dir, ckpt_info)

    # Save raw predictions for further analysis
    pred_df = pd.DataFrame({
        'patient_id': patient_ids,
        'label': y_true,
        'pred_prob': y_pred,
        'logit': y_logits,
    })
    pred_path = os.path.join(args.output_dir, 'predictions.csv')
    pred_df.to_csv(pred_path, index=False)
    logger.info(f"  ✅ Saved: predictions.csv ({len(pred_df)} rows)")

    logger.info(f"\n✅ All outputs saved to: {args.output_dir}")
    logger.info("Done!")


if __name__ == "__main__":
    main()