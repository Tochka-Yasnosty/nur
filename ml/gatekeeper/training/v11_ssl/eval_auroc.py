"""Combine healthy val patches + pathological patches → run AUROC eval.

Usage:
    python ml/gatekeeper/training/v11_ssl/eval_auroc.py \
        --pretext_run /data/experiments/v11_ssl/pretext/nnclr-resnet18/default/version_7 \
        --healthy_manifest /data/patches_v11/patch_manifest.csv \
        --pathological_manifest /data/patches_v11_pathological/patch_manifest.csv \
        --model_name "GMM 8 Comp"
"""
import argparse
import os
import tempfile

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from ml.gatekeeper.training.v11_ssl.dataset_ssl import BrainDataModule4ch
from ml.gatekeeper.training.v11_ssl.latent_gen.gmm_gatekeeper import (
    GaussianMixtureOOD,
    load_gatekeeper_threshold,
)
from ml.gatekeeper.training.v11_ssl.train_gatekeeper import load_best_encoder


def patient_level_aggregation(patch_scores, patient_ids, labels, method="mean"):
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
    p.add_argument("--healthy_manifest", required=True)
    p.add_argument("--pathological_manifest", required=True)
    p.add_argument("--model_name", type=str, default="GMM 8 Comp")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = os.path.join(args.pretext_run, "gatekeeper", args.model_name)

    # ── load encoder + GMM ──────────────────────────────────────────────────
    encoder = load_best_encoder(args.pretext_run, device)
    ood = GaussianMixtureOOD.load_model(model_path)
    threshold_info = load_gatekeeper_threshold(model_path)
    patch_threshold = threshold_info["threshold"]
    target_specificity = threshold_info.get("target_specificity", 0.95)
    print(f"Model: {args.model_name}  patch_threshold={patch_threshold:.4f}")

    # ── build combined eval manifest ────────────────────────────────────────
    healthy_df = pd.read_csv(args.healthy_manifest)
    # Only val split from healthy
    val_healthy = healthy_df[healthy_df["split"] == "val"].copy()
    print(f"Val healthy patches: {len(val_healthy)}")

    path_df = pd.read_csv(args.pathological_manifest)
    # Keep original splits so BrainDataModule uses split column properly.
    # val_dataloader will pick split=="val" rows from both healthy and pathological.
    print(f"Pathological patches (all splits): {len(path_df)}")
    print(f"  val: {(path_df['split']=='val').sum()}")

    combined = pd.concat([val_healthy, path_df], ignore_index=True)

    # Write to temp manifest
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
        combined.to_csv(f, index=False)
        tmp_manifest = f.name
    print(f"Combined eval manifest: {len(combined)} patches → {tmp_manifest}")

    # ── data ────────────────────────────────────────────────────────────────
    dm = BrainDataModule4ch(
        patch_manifest=tmp_manifest,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        step="eval",
    )
    dm.setup()

    # ── extract latents ──────────────────────────────────────────────────────
    val_latents, val_labels, val_pids = [], [], []
    encoder.eval()
    with torch.no_grad():
        for batch in tqdm(dm.val_dataloader(), desc="Inference"):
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

    # ── patient-level aggregation ────────────────────────────────────────────
    pat_scores, pat_labels, pat_ids = patient_level_aggregation(patch_scores, val_pids, y_val)
    healthy_mask = pat_labels == 0
    pathology_mask = pat_labels == 1

    # Recalibrate threshold at patient level (on healthy patients)
    patient_threshold = float(np.quantile(pat_scores[healthy_mask], target_specificity))
    pat_decisions = pat_scores > patient_threshold

    # ── metrics ─────────────────────────────────────────────────────────────
    frr = float(pat_decisions[healthy_mask].mean())
    sensitivity = float(pat_decisions[pathology_mask].mean()) if pathology_mask.any() else float("nan")
    specificity = float((~pat_decisions)[healthy_mask].mean())

    try:
        auroc = float(roc_auc_score(pat_labels, pat_scores))
    except Exception as e:
        auroc = float("nan")
        print(f"AUROC error: {e}")

    print(f"\n{'='*50}")
    print(f"Model: {args.model_name}")
    print(f"Val healthy patients:     {healthy_mask.sum()}")
    print(f"Pathological patients:    {pathology_mask.sum()}")
    print(f"Patient threshold:        {patient_threshold:.4f}")
    print(f"False reject rate (FRR):  {frr:.3f}")
    print(f"Sensitivity (TPR):        {sensitivity:.3f}")
    print(f"Specificity (TNR):        {specificity:.3f}")
    print(f"AUROC:                    {auroc:.4f}")

    results = {
        "model_name": args.model_name,
        "n_val_healthy_patients": int(healthy_mask.sum()),
        "n_pathological_patients": int(pathology_mask.sum()),
        "patient_level_threshold": patient_threshold,
        "patch_level_threshold": float(patch_threshold),
        "false_reject_rate": frr,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "auroc": auroc,
    }
    out_path = os.path.join(model_path, "eval_auroc_results.yaml")
    with open(out_path, "w") as f:
        yaml.safe_dump(results, f)
    print(f"\nResults saved to: {out_path}")

    os.unlink(tmp_manifest)


if __name__ == "__main__":
    main()
