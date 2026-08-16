"""Evaluate v11 SSL gatekeeper.

Computes:
- False reject rate on val healthy samples (always available)
- AUROC / sensitivity / specificity if val contains pathological samples (label=1)

Usage:
    python ml/gatekeeper/training/v11_ssl/eval.py \
        --pretext_run /data/experiments/v11_ssl/pretext/nnclr-resnet18/default/version_0 \
        --patch_manifest /data/patches_v11/patch_manifest.csv \
        --model_name "GMM 1 Comp"
"""
import argparse
import os

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm

from ml.gatekeeper.training.v11_ssl.dataset_ssl import BrainDataModule4ch
from ml.gatekeeper.training.v11_ssl.latent_gen.gmm_gatekeeper import (
    GaussianMixtureOOD,
    load_gatekeeper_threshold,
)
from ml.gatekeeper.training.v11_ssl.train_gatekeeper import extract_latents, load_best_encoder


def patient_level_aggregation(
    patch_scores: np.ndarray, patient_ids: list, labels: np.ndarray, method: str = "mean"
) -> tuple[np.ndarray, np.ndarray, list]:
    """Aggregate patch scores to patient level.

    method='mean' (default): mean score — robust to isolated noisy patches.
    method='max': max score — very sensitive, not recommended (high FRR).
    """
    from collections import defaultdict
    pat_scores: dict = defaultdict(list)
    pat_labels: dict = {}
    for score, pid, lbl in zip(patch_scores, patient_ids, labels):
        pat_scores[pid].append(float(score))
        pat_labels[pid] = int(lbl)
    pids = sorted(pat_scores.keys())
    agg = np.mean if method == "mean" else max
    scores = np.array([agg(pat_scores[p]) for p in pids])
    lbls = np.array([pat_labels[p] for p in pids])
    return scores, lbls, pids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pretext_run", required=True)
    p.add_argument("--patch_manifest", required=True)
    p.add_argument("--model_name", type=str, default="GMM 1 Comp")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = os.path.join(args.pretext_run, "gatekeeper", args.model_name)

    # ── load encoder + GMM ──────────────────────────────────────────────────
    encoder = load_best_encoder(args.pretext_run, device)
    ood = GaussianMixtureOOD.load_model(model_path)
    threshold_info = load_gatekeeper_threshold(model_path)
    threshold = threshold_info["threshold"]
    print(f"Model: {args.model_name}  threshold={threshold:.4f}")

    # ── data ────────────────────────────────────────────────────────────────
    dm = BrainDataModule4ch(
        patch_manifest=args.patch_manifest,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        step="eval",
    )
    dm.setup()

    # Extract latents + gather patient IDs from val loader
    val_latents, val_labels, val_pids = [], [], []
    encoder.eval()
    with torch.no_grad():
        for batch in tqdm(dm.val_dataloader(), desc="Val inference"):
            x = batch["data"]
            if isinstance(x, (list, tuple)):
                x = x[0]
            z = encoder.encode(x.float().to(device)).cpu().numpy()
            val_latents.append(z)
            val_labels.append(batch["label"].numpy())
            val_pids.extend(batch["patient_name"])

    z_val = np.concatenate(val_latents)
    y_val = np.concatenate(val_labels)

    patch_scores = ood.get_score(z_val)
    patch_decisions = patch_scores > threshold

    # ── patient-level results ────────────────────────────────────────────────
    pat_scores, pat_labels, pat_ids = patient_level_aggregation(patch_scores, val_pids, y_val)
    pat_decisions = pat_scores > threshold

    # ── recalibrate threshold at patient level ───────────────────────────────
    target_specificity = threshold_info.get("target_specificity", 0.95)
    healthy_mask = pat_labels == 0
    n_healthy = healthy_mask.sum()
    if n_healthy > 0:
        patient_threshold = float(np.quantile(pat_scores[healthy_mask], target_specificity))
    else:
        patient_threshold = threshold
    pat_decisions = pat_scores > patient_threshold

    # ── metrics ─────────────────────────────────────────────────────────────
    results = {}
    frr = float(pat_decisions[healthy_mask].mean()) if n_healthy > 0 else float("nan")
    results["n_val_healthy_patients"] = int(n_healthy)
    results["patient_level_threshold"] = patient_threshold
    results["patch_level_threshold"] = threshold
    results["false_reject_rate"] = frr
    print(f"\nVal healthy patients: {n_healthy}")
    print(f"Patient-level threshold (recalibrated): {patient_threshold:.4f}")
    print(f"False reject rate (patient-level): {frr:.3f}")

    pathology_mask = pat_labels == 1
    n_path = pathology_mask.sum()
    if n_path > 0:
        try:
            auc = float(roc_auc_score(pat_labels, pat_scores))
            sensitivity = float(pat_decisions[pathology_mask].mean())
            specificity = float((~pat_decisions)[healthy_mask].mean()) if n_healthy > 0 else float("nan")
            results.update({
                "n_val_pathology_patients": int(n_path),
                "auroc": auc,
                "sensitivity": sensitivity,
                "specificity": specificity,
            })
            print(f"AUROC: {auc:.4f}")
            print(f"Sensitivity: {sensitivity:.3f}  Specificity: {specificity:.3f}")
        except Exception as e:
            print(f"Could not compute AUROC: {e}")

    out_path = os.path.join(model_path, "eval_results.yaml")
    with open(out_path, "w") as f:
        yaml.safe_dump(results, f)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
