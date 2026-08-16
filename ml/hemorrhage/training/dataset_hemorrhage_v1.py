"""
Hemorrhage Dataset v1.0 – Multi-label classification

Adapted from dataset_gatekeeper_v8_9.py for 5-label hemorrhage classification.

KEY CHANGES:
- Loads 5 label columns (epidural, intraparenchymal, intraventricular, subarachnoid, subdural)
- Returns labels as FloatTensor(5,) instead of scalar
- All integrity checks and normalization same as v8.9
- GroupShuffleSplit on patient_id to prevent leakage
"""

import os
import gc
import logging
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import monai.transforms as mt
from sklearn.model_selection import GroupShuffleSplit, train_test_split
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
INTENSITY_MAX = 255.0
MIN_DISK_GB = 5.0
MIN_RAM_GB = 8.0

SUBTYPES = ['epidural', 'intraparenchymal', 'intraventricular', 'subarachnoid', 'subdural']
NUM_SUBTYPES = len(SUBTYPES)


# ══════════════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════════════

class HemorrhageNpyDataset(Dataset):
    """
    Multi-label hemorrhage dataset.

    Returns:
        image: (4, 128, 256, 256) float32 tensor
        labels: (5,) float32 tensor — one label per subtype
        patient_id: str
        study_id: str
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
        """Load .npy with retry logic."""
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
                    logger.debug(f"IO retry {attempt + 1}/{self.io_retries}: {path}")
                    import time
                    time.sleep(0.1 * (attempt + 1))
        raise IOError(f"Failed after {self.io_retries + 1} attempts: {last_exc}")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["npy_path"]
        patient_id = str(row.get("patient_id", f"unknown_{idx}"))
        study_id = str(row.get("study_id", f"unknown_{idx}"))

        self._load_stats['total'] += 1

        try:
            img_np = self._load_npy(img_path)

            # Writable copy guard
            if not img_np.flags.writeable:
                img_np = np.array(img_np, copy=True)

            # dtype coercion
            if img_np.dtype != np.float32:
                if img_np.dtype in (np.float16, np.float64):
                    logger.debug(f"dtype coercion {img_np.dtype} → float32")
                img_np = img_np.astype(np.float32)

            # Shape check
            if img_np.shape != EXPECTED_SHAPE:
                raise ValueError(f"Shape mismatch: expected {EXPECTED_SHAPE}, got {img_np.shape}")

            # All-zero check
            if np.all(img_np == 0):
                raise ValueError("Image is all zeros (corrupted)")

            # NaN/Inf check
            if not np.isfinite(img_np).all():
                n_bad = (~np.isfinite(img_np)).sum()
                raise ValueError(f"Contains {n_bad} NaN/Inf values")

            # ═══════════════════════════════════════════════════════
            # NORMALIZATION: [0, 255] → [0, 1]
            # ═══════════════════════════════════════════════════════
            img_np = img_np / INTENSITY_MAX
            img_np = np.clip(img_np, 0.0, 1.0)

            # Constant image check
            vmin, vmax = img_np.min(), img_np.max()
            if vmax == vmin:
                raise ValueError(f"Image is constant (min=max={vmin:.4f})")

            img_tensor = torch.from_numpy(np.ascontiguousarray(img_np)).float()

            # Load 5 labels
            labels = torch.tensor([
                float(row['epidural']),
                float(row['intraparenchymal']),
                float(row['intraventricular']),
                float(row['subarachnoid']),
                float(row['subdural']),
            ], dtype=torch.float32)

            data = {
                "image": img_tensor,
                "labels": labels,
                "patient_id": patient_id,
                "study_id": study_id,
            }

            if self.transform:
                data = self.transform(data)

            self._load_stats['success'] += 1
            return data

        except Exception as e:
            self._load_stats['failed'] += 1
            self.failed_samples.append({
                'patient_id': patient_id,
                'path': img_path,
                'error': str(e),
                'index': idx
            })

            if self.strict_mode:
                raise RuntimeError(f"[STRICT MODE] Cannot load {idx} ({patient_id}): {e}")
            else:
                logger.warning(f"⚠️  Skipping [{idx}] {patient_id}: {e}")
                return None

    def report_failures(self):
        """Log load statistics."""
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
        if len(self.failed_samples) > 10:
            logger.warning(f"    ... and {len(self.failed_samples) - 10} more")

        if fail_rate > 0.05:
            logger.error(f"  🔴 CRITICAL: >5% samples failed. Check data before training!")


# ══════════════════════════════════════════════════════════════════════
# COLLATE
# ══════════════════════════════════════════════════════════════════════

def collate_fn_skip_none(batch):
    """Skip None items (corrupted files)."""
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    return torch.utils.data.default_collate(batch)


# ══════════════════════════════════════════════════════════════════════
# SPLIT
# ══════════════════════════════════════════════════════════════════════

def split_dataset(df: pd.DataFrame, val_split: float = 0.15,
                  random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split by patient_id (GroupShuffleSplit) to prevent leakage.

    For hemorrhage: use 85/15 split (more training data for rare subtypes).
    """
    if 'patient_id' not in df.columns:
        raise ValueError("patient_id column required for leak-free split")

    logger.info("  Splitting by patient_id (GroupShuffleSplit) — data leakage prevented ✅")
    gss = GroupShuffleSplit(n_splits=1, test_size=val_split, random_state=random_state)
    train_idx, val_idx = next(gss.split(df, groups=df['patient_id']))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    # Verify no overlap
    train_patients = set(train_df['patient_id'])
    val_patients = set(val_df['patient_id'])
    overlap = train_patients & val_patients
    if overlap:
        logger.error(f"🔴 Patient overlap! {len(overlap)} patients in both sets!")
    else:
        logger.info(f"  ✅ No patient overlap: {len(train_patients)} train / {len(val_patients)} val patients")

    logger.info(f"  Train: {len(train_df)} | Val: {len(val_df)}")
    return train_df, val_df


# ══════════════════════════════════════════════════════════════════════
# DATALOADER FACTORY
# ══════════════════════════════════════════════════════════════════════

def get_dataloaders(
    manifest_csv: str,
    batch_size: int = 8,
    num_workers: int = 8,
    val_split: float = 0.15,
    random_state: int = 42,
    strict_mode: bool = False,
    use_weighted_sampler: bool = True,
    sampler_ratio: float = 3.0,
) -> Tuple[DataLoader, DataLoader, Dict]:
    """
    Build train/val dataloaders for hemorrhage classification.

    Args:
        manifest_csv: Path to hemorrhage_manifest.csv
        batch_size: Batch size
        num_workers: DataLoader workers
        val_split: Validation split ratio
        random_state: Random seed
        strict_mode: Raise on load error vs. skip
        use_weighted_sampler: Use WeightedRandomSampler for any_hemorrhage balance
        sampler_ratio: Ratio for sampler (e.g. 3.0 = 1:3 hemorrhage:normal)

    Returns:
        (train_loader, val_loader, metadata_dict)
    """
    logger.info("=" * 70)
    logger.info("🔧 HemorrhageDataset v1.0 – Multi-label Classification Init")
    logger.info("=" * 70)

    if not os.path.exists(manifest_csv):
        raise FileNotFoundError(f"Manifest not found: {manifest_csv}")

    df = pd.read_csv(manifest_csv)
    logger.info(f"📋 Loaded {len(df)} samples from {manifest_csv}")

    # Split
    logger.info("✂️  Dataset split:")
    train_df, val_df = split_dataset(df, val_split=val_split, random_state=random_state)

    # Label distribution
    logger.info("📊 Subtype distribution (training set):")
    for subtype in SUBTYPES:
        pos = int(train_df[subtype].sum())
        total = len(train_df)
        pct = 100 * pos / total
        logger.info(f"  {subtype:20s}: {pos:6d}/{total:6d} ({pct:5.2f}%)")

    any_pos = int(train_df['any_hemorrhage'].sum())
    logger.info(f"  {'any_hemorrhage':20s}: {any_pos:6d}/{len(train_df):6d} ({100*any_pos/len(train_df):5.2f}%)")

    # Transforms
    logger.info("🎨 Augmentation transforms:")
    train_transforms = mt.Compose([
        mt.RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
        mt.RandFlipd(keys=["image"], prob=0.5, spatial_axis=1),
        mt.RandFlipd(keys=["image"], prob=0.5, spatial_axis=2),
        mt.RandRotate90d(keys=["image"], prob=0.3, max_k=3, spatial_axes=(1, 2)),
        mt.RandZoomd(keys=["image"], prob=0.3, min_zoom=0.9, max_zoom=1.1,
                     mode="trilinear", align_corners=False, keep_size=True),
        mt.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.3),
        mt.RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.3),
        mt.RandGaussianNoised(keys=["image"], prob=0.2, mean=0.0, std=0.05),
        mt.RandGaussianSmoothd(keys=["image"], prob=0.15, sigma_x=(0.5, 1.0)),
    ])
    logger.info("  ✅ Transforms ready")

    val_transforms = None  # No augmentation on validation

    # Datasets
    logger.info("🗂️  Creating datasets...")
    train_dataset = HemorrhageNpyDataset(train_df, transform=train_transforms, strict_mode=strict_mode)
    val_dataset = HemorrhageNpyDataset(val_df, transform=val_transforms, strict_mode=strict_mode)

    # Sampler (WeightedRandomSampler on any_hemorrhage for balance)
    sampler = None
    if use_weighted_sampler:
        logger.info(f"⚖️  WeightedRandomSampler (ratio={sampler_ratio:.1f}x):")
        neg_count = (train_df['any_hemorrhage'] == 0).sum()
        pos_count = (train_df['any_hemorrhage'] == 1).sum()

        # Weight to achieve desired ratio
        # positive samples get higher weight
        weights = []
        for idx, row in train_df.iterrows():
            if row['any_hemorrhage'] == 1:
                weights.append(sampler_ratio)  # More weight to positive
            else:
                weights.append(1.0)

        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(weights),
            replacement=True,
        )
        logger.info(f"  neg={neg_count} (weight=1.0x) | pos={pos_count} (weight={sampler_ratio:.1f}x)")

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        collate_fn=collate_fn_skip_none,
        drop_last=False,
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn_skip_none,
        drop_last=False,
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )

    logger.info(f"🚀 DataLoaders ready: {len(train_loader)} train batches, {len(val_loader)} val batches")

    # Report any failures
    logger.info("\n📊 Load statistics:")
    train_dataset.report_failures()
    val_dataset.report_failures()

    metadata = {
        'num_train_samples': len(train_dataset),
        'num_val_samples': len(val_dataset),
        'num_subtypes': NUM_SUBTYPES,
        'subtypes': SUBTYPES,
        'input_shape': EXPECTED_SHAPE,
    }

    return train_loader, val_loader, metadata
