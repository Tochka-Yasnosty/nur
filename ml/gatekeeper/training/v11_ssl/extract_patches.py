"""Extract 50x50x50 patches from existing [4,128,256,256] uint8 NPY files.

Usage:
    python ml/gatekeeper/training/v11_ssl/extract_patches.py \
        --manifest /data/combined_manifest.csv \
        --output_dir /data/patches_v11 \
        --patch_size 50 \
        --min_nonzero 0.05 \
        --workers 8

Only processes label=0 (healthy) samples by default (--healthy_only flag).
Generates patch_manifest.csv with patient-level train/val/test splits.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm


def _extract_patches_from_volume(
    npy_path: str,
    output_dir: str,
    patient_id: str,
    study_id: str,
    label: int,
    patch_size: int = 50,
    min_nonzero: float = 0.05,
) -> list[dict]:
    """Extract non-overlapping patches from a [4, D, H, W] uint8 volume."""
    vol = np.load(npy_path)  # uint8 [4, 128, 256, 256]
    if vol.dtype != np.uint8:
        vol = vol.astype(np.uint8)

    C, D, H, W = vol.shape
    records = []
    patch_idx = 0
    min_nonzero_voxels = min_nonzero * (patch_size ** 3)

    for zi in range(D // patch_size):
        for yi in range(H // patch_size):
            for xi in range(W // patch_size):
                z0 = zi * patch_size
                y0 = yi * patch_size
                x0 = xi * patch_size
                patch = vol[:, z0:z0 + patch_size, y0:y0 + patch_size, x0:x0 + patch_size]

                if np.count_nonzero(patch[0]) < min_nonzero_voxels:
                    continue

                safe_study_id = study_id.replace("/", "_").replace("\\", "_")
                fname = f"{safe_study_id}_{patch_idx:04d}.npz"
                out_path = os.path.join(output_dir, fname)
                np.savez_compressed(out_path, image=patch)

                records.append({
                    "patient_id": patient_id,
                    "study_id": study_id,
                    "path": out_path,
                    "label": label,
                    "patch_id": str(patch_idx),
                    "location": zi,
                    "coordinates": f"{zi},{yi},{xi}",
                })
                patch_idx += 1

    return records


def _worker(args: tuple) -> list[dict]:
    npy_path, output_dir, patient_id, study_id, label, patch_size, min_nonzero = args
    try:
        return _extract_patches_from_volume(
            npy_path, output_dir, patient_id, study_id, label, patch_size, min_nonzero
        )
    except Exception as e:
        print(f"[WARN] Failed {npy_path}: {e}")
        return []


def add_splits(df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.05) -> pd.DataFrame:
    """Patient-level GroupShuffleSplit into train/val/test."""
    patients = df["patient_id"].unique()
    rng = np.random.RandomState(42)

    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=42)
    train_val_idx, test_idx = next(gss_test.split(df, groups=df["patient_id"]))

    df_train_val = df.iloc[train_val_idx]
    val_frac_adj = val_frac / (1 - test_frac)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_frac_adj, random_state=42)
    train_idx, val_idx = next(gss_val.split(df_train_val, groups=df_train_val["patient_id"]))

    splits = pd.Series("train", index=df.index)
    splits.iloc[train_val_idx[val_idx]] = "val"
    splits.iloc[test_idx] = "test"
    df = df.copy()
    df["split"] = splits.values
    return df


def main():
    parser = argparse.ArgumentParser(description="Extract 4-channel patches from NPY volumes.")
    parser.add_argument("--manifest", required=True, help="Path to combined_manifest.csv")
    parser.add_argument("--output_dir", required=True, help="Directory for output NPZ files")
    parser.add_argument("--patch_size", type=int, default=50)
    parser.add_argument("--min_nonzero", type=float, default=0.05,
                        help="Min fraction of non-zero voxels in brain channel to keep patch")
    parser.add_argument("--healthy_only", action=argparse.BooleanOptionalAction, default=True,
                        help="Only process label=0 samples (for SSL training)")
    parser.add_argument("--label", type=int, default=None,
                        help="Filter to a specific label (0=healthy, 1=pathological). Overrides --healthy_only.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Max volumes to process (for testing)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.manifest)
    if args.label is not None:
        df = df[df["label"] == args.label].copy()
    elif args.healthy_only:
        df = df[df["label"] == 0].copy()
    if args.limit:
        df = df.head(args.limit)

    # Infer patient_id and study_id from manifest columns
    if "patient_id" not in df.columns:
        df["patient_id"] = df.get("id", df.index.astype(str))
    if "study_id" not in df.columns:
        df["study_id"] = df.get("id", df.index.astype(str))

    tasks = [
        (
            str(row.image),
            args.output_dir,
            str(row.patient_id),
            str(row.study_id),
            int(row.label),
            args.patch_size,
            args.min_nonzero,
        )
        for row in df.itertuples(index=False)
        if os.path.exists(str(row.image))
    ]

    print(f"Processing {len(tasks)} volumes with {args.workers} workers...")
    all_records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_worker, t): t[0] for t in tasks}
        for future in tqdm(as_completed(futures), total=len(futures)):
            all_records.extend(future.result())

    if not all_records:
        print("No patches extracted. Check input paths.")
        return

    patch_df = pd.DataFrame(all_records)
    patch_df = add_splits(patch_df)

    manifest_path = os.path.join(args.output_dir, "patch_manifest.csv")
    patch_df.to_csv(manifest_path, index=False)
    print(f"\nDone. {len(patch_df)} patches → {manifest_path}")
    print(patch_df.groupby(["split", "label"]).size().to_string())


if __name__ == "__main__":
    main()
