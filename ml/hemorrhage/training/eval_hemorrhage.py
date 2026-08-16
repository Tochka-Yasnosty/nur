"""
Full evaluation of HemorrhageNet on the validation split.

Computes per-subtype and macro metrics:
  - AUC-ROC + 95% CI (bootstrap)
  - AUC-PR (average precision)
  - Optimal threshold (Youden index)
  - Sensitivity, Specificity, PPV, NPV at optimal threshold
  - Sensitivity at fixed 90% / 95% specificity
  - F1, Precision, Recall at optimal threshold
  - Confusion matrix per subtype
  - Calibration: Expected Calibration Error (ECE)

Usage:
    python ml/hemorrhage/training/eval_hemorrhage.py \
        --checkpoint ml/hemorrhage/training/checkpoints/best_model.pth \
        --manifest /data/rsna_npy/hemorrhage_manifest.csv
"""

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    roc_curve, confusion_matrix, f1_score,
    precision_score, recall_score
)

from ml.hemorrhage.training.dataset_hemorrhage_v1 import split_dataset, HemorrhageNpyDataset
from ml.hemorrhage.training.models import HemorrhageNet
from ml.hemorrhage.preprocessing.hemorrhage_config import SUBTYPES

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Bootstrap AUC CI
# ──────────────────────────────────────────────

def bootstrap_auc(y_true, y_score, n_boot=1000, ci=0.95, seed=42):
    rng = np.random.RandomState(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yt, ys = y_true[idx], y_score[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        aucs.append(roc_auc_score(yt, ys))
    alpha = (1 - ci) / 2
    return np.percentile(aucs, [alpha * 100, (1 - alpha) * 100])


# ──────────────────────────────────────────────
# Sensitivity at fixed specificity
# ──────────────────────────────────────────────

def sensitivity_at_specificity(y_true, y_score, target_spec):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    spec = 1 - fpr
    # Find highest threshold where spec >= target
    mask = spec >= target_spec
    if not mask.any():
        return 0.0, float('nan')
    idx = np.where(mask)[0][-1]
    return float(tpr[idx]), float(thresholds[idx])


# ──────────────────────────────────────────────
# Optimal threshold (Youden index)
# ──────────────────────────────────────────────

def youden_threshold(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j = tpr - fpr
    idx = np.argmax(j)
    return float(thresholds[idx])


# ──────────────────────────────────────────────
# Expected Calibration Error
# ──────────────────────────────────────────────

def ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ece_val = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.sum() == 0:
            continue
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece_val += mask.sum() / n * abs(acc - conf)
    return ece_val


# ──────────────────────────────────────────────
# Main evaluation
# ──────────────────────────────────────────────

TTA_FLIPS = [
    [],          # original
    [2],         # flip D
    [3],         # flip H
    [4],         # flip W (LR — most useful for brain)
    [2, 3],
    [2, 4],
    [3, 4],
    [2, 3, 4],
]


def run_inference(model, val_loader, device, use_tta: bool = False):
    all_probs = []
    all_labels = []

    flips = TTA_FLIPS if use_tta else [[]]
    desc = f"Inference (TTA x{len(flips)})" if use_tta else "Inference"

    model.eval()
    with torch.no_grad():
        for batch in tqdm(val_loader, desc=desc):
            if batch is None:
                continue
            images = batch['image'].to(device)
            if hasattr(images, 'as_tensor'):
                images = images.as_tensor()
            labels = batch['labels'].numpy()

            # Accumulate predictions over TTA variants
            batch_probs = []
            for axes in flips:
                img = images
                for ax in axes:
                    img = torch.flip(img, dims=[ax])
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    logits = model(img)
                batch_probs.append(torch.sigmoid(logits).float().cpu().numpy())

            probs = np.mean(batch_probs, axis=0)
            all_probs.append(probs)
            all_labels.append(labels)

    return np.vstack(all_probs), np.vstack(all_labels)


def evaluate(probs, labels):
    """
    probs:  (N, 5) float in [0,1]
    labels: (N, 5) binary int
    Returns dict of results.
    """
    results = {}

    per_subtype_aucs = []

    for i, name in enumerate(SUBTYPES):
        yt = labels[:, i].astype(int)
        ys = probs[:, i]

        if yt.sum() == 0:
            logger.warning(f"  {name}: no positive samples in val set — skipping")
            continue

        auc = roc_auc_score(yt, ys)
        ap = average_precision_score(yt, ys)
        ci_lo, ci_hi = bootstrap_auc(yt, ys)

        thresh = youden_threshold(yt, ys)
        yhat = (ys >= thresh).astype(int)

        tn, fp, fn, tp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv  = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        f1   = f1_score(yt, yhat, zero_division=0)

        sens_at_90spec, _ = sensitivity_at_specificity(yt, ys, 0.90)
        sens_at_95spec, _ = sensitivity_at_specificity(yt, ys, 0.95)

        ece_val = ece(yt.astype(float), ys)

        n_pos = int(yt.sum())
        n_neg = int((1 - yt).sum())
        prevalence = n_pos / len(yt)

        results[name] = {
            'n_pos': n_pos, 'n_neg': n_neg, 'prevalence': prevalence,
            'auc_roc': auc, 'auc_roc_ci': (ci_lo, ci_hi),
            'auc_pr': ap,
            'optimal_threshold': thresh,
            'sensitivity': sens, 'specificity': spec,
            'ppv': ppv, 'npv': npv, 'f1': f1,
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'sens_at_90spec': sens_at_90spec,
            'sens_at_95spec': sens_at_95spec,
            'ece': ece_val,
        }
        per_subtype_aucs.append(auc)

    # Macro metrics
    if per_subtype_aucs:
        macro_auc = np.mean(per_subtype_aucs)
        results['macro'] = {'macro_auc_roc': macro_auc}

    return results


def print_results(results):
    logger.info("\n" + "=" * 80)
    logger.info("HEMORRHAGE CLASSIFIER — EVALUATION RESULTS")
    logger.info("=" * 80)

    # Summary table
    logger.info(f"\n{'Subtype':<20} {'N+':<6} {'Prev%':<7} {'AUC-ROC':<10} {'95% CI':<18} {'AUC-PR':<9} {'ECE':<7}")
    logger.info("-" * 80)
    for name in SUBTYPES:
        if name not in results:
            continue
        r = results[name]
        ci = r['auc_roc_ci']
        logger.info(f"{name:<20} {r['n_pos']:<6} {r['prevalence']*100:<7.1f} "
                    f"{r['auc_roc']:<10.4f} [{ci[0]:.4f}, {ci[1]:.4f}]  "
                    f"{r['auc_pr']:<9.4f} {r['ece']:.4f}")

    if 'macro' in results:
        logger.info("-" * 80)
        logger.info(f"{'MACRO':<20} {'':6} {'':7} {results['macro']['macro_auc_roc']:.4f}")

    # Per-subtype detailed
    for name in SUBTYPES:
        if name not in results:
            continue
        r = results[name]
        logger.info(f"\n── {name.upper()} ──")
        logger.info(f"  Threshold (Youden): {r['optimal_threshold']:.3f}")
        logger.info(f"  Sensitivity:        {r['sensitivity']*100:.1f}%")
        logger.info(f"  Specificity:        {r['specificity']*100:.1f}%")
        logger.info(f"  PPV (Precision):    {r['ppv']*100:.1f}%")
        logger.info(f"  NPV:                {r['npv']*100:.1f}%")
        logger.info(f"  F1:                 {r['f1']:.4f}")
        logger.info(f"  Sens @ 90% spec:    {r['sens_at_90spec']*100:.1f}%")
        logger.info(f"  Sens @ 95% spec:    {r['sens_at_95spec']*100:.1f}%")
        logger.info(f"  Confusion matrix:   TP={r['tp']} FP={r['fp']} TN={r['tn']} FN={r['fn']}")


def save_csv(results, output_path: Path):
    rows = []
    for name in SUBTYPES:
        if name not in results:
            continue
        r = results[name]
        rows.append({
            'subtype': name,
            'n_pos': r['n_pos'], 'n_neg': r['n_neg'],
            'prevalence': round(r['prevalence'], 4),
            'auc_roc': round(r['auc_roc'], 4),
            'auc_roc_ci_lo': round(r['auc_roc_ci'][0], 4),
            'auc_roc_ci_hi': round(r['auc_roc_ci'][1], 4),
            'auc_pr': round(r['auc_pr'], 4),
            'ece': round(r['ece'], 4),
            'optimal_threshold': round(r['optimal_threshold'], 3),
            'sensitivity': round(r['sensitivity'], 4),
            'specificity': round(r['specificity'], 4),
            'ppv': round(r['ppv'], 4),
            'npv': round(r['npv'], 4),
            'f1': round(r['f1'], 4),
            'tp': r['tp'], 'fp': r['fp'], 'tn': r['tn'], 'fn': r['fn'],
            'sens_at_90spec': round(r['sens_at_90spec'], 4),
            'sens_at_95spec': round(r['sens_at_95spec'], 4),
        })
    pd.DataFrame(rows).to_csv(output_path, index=False)
    logger.info(f"\nSaved results to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                        default='ml/hemorrhage/training/checkpoints/best_model.pth')
    parser.add_argument('--manifest', type=str,
                        default='/data/rsna_npy/hemorrhage_manifest.csv')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--output-csv', type=str,
                        default='ml/hemorrhage/training/eval_results.csv')
    parser.add_argument('--tta', action='store_true', help="Test Time Augmentation (8x flips)")
    args = parser.parse_args()

    device = torch.device(args.device)

    logger.info("Loading manifest...")
    df = pd.read_csv(args.manifest)
    _, val_df = split_dataset(df, val_split=0.15, random_state=42)
    logger.info(f"Validation set: {len(val_df)} samples")
    logger.info(f"Positives per subtype: { {s: int(val_df[s].sum()) for s in SUBTYPES} }")

    logger.info("\nLoading model...")
    model = HemorrhageNet(in_channels=4, use_checkpointing=False).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    epoch = ckpt.get('epoch', '?')
    logger.info(f"Checkpoint epoch: {epoch}")

    val_dataset = HemorrhageNpyDataset(val_df, transform=None, strict_mode=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    logger.info(f"\nRunning inference{' + TTA (8x flips)' if args.tta else ''}...")
    probs, labels = run_inference(model, val_loader, device, use_tta=args.tta)
    logger.info(f"Collected {len(probs)} samples")

    logger.info("\nComputing metrics (bootstrap CI = 1000 iterations)...")
    results = evaluate(probs, labels)

    print_results(results)
    save_csv(results, Path(args.output_csv))

    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
