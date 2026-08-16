"""Inference: run v11 gatekeeper on new studies.

Aggregates patch-level scores to patient level (max score strategy).
Output CSV columns: patient_id, score, threshold, decision

Usage:
    python ml/gatekeeper/training/v11_ssl/predict.py \
        --pretext_run /data/experiments/v11_ssl/pretext/nnclr-resnet18/default/version_0 \
        --patch_manifest /data/patches_v11/patch_manifest.csv \
        --split test \
        --model_name "GMM 1 Comp" \
        --output_csv /data/experiments/v11_ssl/predictions.csv
"""
import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from ml.gatekeeper.training.v11_ssl.dataset_ssl import BrainDataModule4ch, HeadCTPatchDataset4ch, _WrappedDataset4ch, get_transforms, load_patch_manifest, _records_from_df
from ml.gatekeeper.training.v11_ssl.latent_gen.gmm_gatekeeper import (
    GaussianMixtureOOD,
    load_gatekeeper_threshold,
)
from ml.gatekeeper.training.v11_ssl.train_gatekeeper import load_best_encoder
from torch.utils.data import DataLoader


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pretext_run", required=True)
    p.add_argument("--patch_manifest", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--model_name", default="GMM 1 Comp")
    p.add_argument("--output_csv", required=True)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = os.path.join(args.pretext_run, "gatekeeper", args.model_name)

    # ── load models ─────────────────────────────────────────────────────────
    encoder = load_best_encoder(args.pretext_run, device)
    ood = GaussianMixtureOOD.load_model(model_path)
    threshold_info = load_gatekeeper_threshold(model_path)
    threshold = threshold_info["threshold"]

    # ── data ────────────────────────────────────────────────────────────────
    df = load_patch_manifest(args.patch_manifest)
    split_df = df[df["split"] == args.split].copy()
    if split_df.empty:
        print(f"No records for split='{args.split}'. Available: {df['split'].unique().tolist()}")
        return
    records = _records_from_df(split_df)
    transform = get_transforms(mode="val", double_headed=False)
    dataset = _WrappedDataset4ch(HeadCTPatchDataset4ch(records), transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)

    # ── inference ────────────────────────────────────────────────────────────
    encoder.eval()
    pat_scores: dict = defaultdict(list)
    pat_labels: dict = {}

    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference"):
            x = batch["data"]
            if isinstance(x, (list, tuple)):
                x = x[0]
            z = encoder.encode(x.float().to(device)).cpu().numpy()
            scores = ood.get_score(z)
            for pid, score, lbl in zip(batch["patient_name"], scores, batch["label"].numpy()):
                pat_scores[pid].append(float(score))
                pat_labels[pid] = int(lbl)

    # ── patient-level aggregation ────────────────────────────────────────────
    rows = []
    for pid in sorted(pat_scores.keys()):
        score = max(pat_scores[pid])
        decision = "reject" if score > threshold else "pass"
        rows.append({
            "patient_id": pid,
            "score": score,
            "threshold": threshold,
            "decision": decision,
            "label": pat_labels[pid],
            "n_patches": len(pat_scores[pid]),
        })

    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    out_df.to_csv(args.output_csv, index=False)
    print(f"\n{len(out_df)} patients → {args.output_csv}")
    print(out_df["decision"].value_counts().to_string())


if __name__ == "__main__":
    main()
