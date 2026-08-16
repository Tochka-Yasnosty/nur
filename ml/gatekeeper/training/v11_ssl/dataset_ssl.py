"""4-channel patch dataset for v11 SSL pipeline.

Loads [4, 50, 50, 50] uint8 NPZ patches and applies batchgenerators augmentations.
Normalization: uint8 / 255.0 → float32 in [0, 1], consistent with v10.1.
"""
import os
from dataclasses import dataclass
from typing import Optional

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from batchgenerators.transforms.abstract_transforms import AbstractTransform, Compose
from batchgenerators.transforms.color_transforms import BrightnessMultiplicativeTransform
from batchgenerators.transforms.noise_transforms import GaussianBlurTransform, GaussianNoiseTransform
from batchgenerators.transforms.spatial_transforms import MirrorTransform, Rot90Transform
from batchgenerators.transforms.utility_transforms import NumpyToTensor
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset


PATCH_SHAPE = (4, 50, 50, 50)
REQUIRED_COLUMNS = {"patient_id", "path", "label", "split"}


# ─────────────────────────── Manifest helpers ─────────────────────────────────

def load_patch_manifest(manifest_path: str) -> pd.DataFrame:
    df = pd.read_csv(manifest_path, dtype={"patient_id": str, "study_id": str, "patch_id": str})
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    df["label"] = df["label"].astype(int)
    df["split"] = df["split"].str.lower()
    if "location" not in df.columns:
        df["location"] = 0
    return df


# ─────────────────────────── Data record ──────────────────────────────────────

@dataclass(frozen=True)
class PatchRecord:
    patient_id: str
    study_id: str
    path: str
    label: int
    split: str
    patch_id: str
    location: int  # z-index of patch (used as anatomical location in NNCLR)


def _records_from_df(df: pd.DataFrame) -> list[PatchRecord]:
    records = []
    for row in df.itertuples(index=False):
        records.append(PatchRecord(
            patient_id=str(row.patient_id),
            study_id=str(getattr(row, "study_id", row.patient_id)),
            path=str(row.path),
            label=int(row.label),
            split=str(row.split),
            patch_id=str(getattr(row, "patch_id", "")),
            location=int(getattr(row, "location", 0)),
        ))
    return records


# ─────────────────────────── Dataset ──────────────────────────────────────────

class HeadCTPatchDataset4ch(Dataset):
    """Loads 4-channel [4, 50, 50, 50] uint8 NPZ patches, normalizes to float32 [0,1]."""

    def __init__(self, records: list[PatchRecord], n_items: Optional[int] = None):
        if not records:
            raise ValueError("No patch records provided.")
        self.records = records
        self.n_items = len(records) if n_items is None else int(n_items)

    def __len__(self):
        return self.n_items

    def _load(self, path: str) -> np.ndarray:
        if path.endswith(".npz"):
            loaded = np.load(path, allow_pickle=False)
            for key in ("image", "data", "arr_0"):
                if key in loaded:
                    return loaded[key]
            raise KeyError(f"{path}: expected key 'image', 'data', or 'arr_0'")
        if path.endswith(".npy"):
            return np.load(path)
        raise ValueError(f"Unsupported format: {path}")

    def __getitem__(self, idx: int) -> dict:
        record = self.records[idx % len(self.records)]
        raw = self._load(record.path)  # uint8, shape (4, 50, 50, 50)
        data = raw.astype(np.float32) / 255.0  # → [0, 1]
        return {
            "data": data,
            "label": np.array(record.label, dtype=np.int64),
            "patient_name": record.patient_id,
            "study_id": record.study_id,
            "patch_num": np.array(int(record.patch_id) if record.patch_id.isdigit() else idx, dtype=np.int64),
            "metadata": {
                "location": np.array(record.location, dtype=np.int64),
                "patch_id": record.patch_id,
                "split": record.split,
            },
        }


# ─────────────────── Dimension wrapper for batchgenerators ────────────────────

class _WrappedDataset4ch(Dataset):
    """Wraps dataset to add/remove a batch dim around batchgenerators transforms.

    Data shape flow:
        (4, 50, 50, 50)  →  add dim  →  (1, 4, 50, 50, 50)
        → transforms (batchgenerators expects (B, C, D, H, W))
        → remove dim → (4, 50, 50, 50)  [or tuple of two for double-headed]
    """

    def __init__(self, dataset: Dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict:
        item = self.dataset[idx]
        # Add batch dim for batchgenerators: (4, D, H, W) → (1, 4, D, H, W)
        item = {k: v[None] if isinstance(v, np.ndarray) and v.ndim == 4 else v for k, v in item.items()}
        item = self.transform(**item)
        # Remove batch dim
        item = self._squeeze_batch(item)
        return item

    @staticmethod
    def _squeeze_batch(item: dict) -> dict:
        result = {}
        for k, v in item.items():
            if isinstance(v, tuple):
                # DoubleHeadedTransform: tuple of (1, 4, D, H, W) tensors → (4, D, H, W)
                result[k] = tuple(t[0] if (torch.is_tensor(t) and t.ndim == 5) else t for t in v)
            elif torch.is_tensor(v) and v.ndim == 5:
                result[k] = v[0]
            elif isinstance(v, np.ndarray) and v.ndim == 5:
                result[k] = v[0]
            else:
                result[k] = v
        return result


# ─────────────────────────── Augmentation pipeline ────────────────────────────

class DoubleHeadedTransform(AbstractTransform):
    """Applies two independent transforms to same data_dict and merges as tuple."""

    def __init__(self, t_i, t_j):
        super().__init__()
        self.t_i = t_i
        self.t_j = t_j

    def __call__(self, **data_dict):
        out_i = self.t_i(**data_dict)
        out_j = self.t_j(**data_dict)
        out_i["data"] = (out_i["data"], out_j["data"])
        return out_i


def get_transforms(mode: str = "train", double_headed: bool = False):
    """Batchgenerators transforms for 4-channel [0,1] CT patches.

    Clip range is [0, 1.1] (slightly above 1 to tolerate small brightness augmentation).
    """
    from batchgenerators.transforms.color_transforms import ClipValueRange

    tr = []
    if mode == "train":
        tr.append(MirrorTransform(axes=(2,)))
        tr.append(BrightnessMultiplicativeTransform(multiplier_range=(0.95, 1.1), per_channel=True))
        tr.append(GaussianNoiseTransform(noise_variance=(0.0, 0.05)))
        tr.append(GaussianBlurTransform(blur_sigma=(0.5, 1.5), different_sigma_per_channel=True))
        tr.append(Rot90Transform(p_per_sample=0.3))

    tr.append(ClipValueRange(min=0.0, max=1.1))
    tr.append(NumpyToTensor())

    base = Compose(tr)
    if double_headed:
        return DoubleHeadedTransform(base, base)
    return base


# ──────────────────────── PyTorch Lightning DataModule ────────────────────────

class BrainDataModule4ch(pl.LightningDataModule):
    """DataModule for v11 SSL.

    step='pretext'     → double-headed augmentation, train+val, label=any
    step='fitting_gmm' → no augmentation, train+val, label=0 only
    step='eval'        → no augmentation, val split, all labels
    """

    def __init__(
        self,
        patch_manifest: str,
        batch_size: int = 8,
        num_workers: int = 8,
        val_split: float = 0.15,
        step: str = "pretext",
        n_items: Optional[int] = None,
        **_,
    ):
        super().__init__()
        self.manifest_path = patch_manifest
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_split = val_split
        self.step = step
        self.n_items = n_items
        self._train_records: list[PatchRecord] = []
        self._val_records: list[PatchRecord] = []

    def setup(self, stage: Optional[str] = None):
        df = load_patch_manifest(self.manifest_path)

        if "split" in df.columns and df["split"].nunique() > 1:
            train_df = df[df["split"] == "train"].copy()
            val_df = df[df["split"] == "val"].copy()
        else:
            # Create patient-level split on the fly
            patients = df["patient_id"].values
            gss = GroupShuffleSplit(n_splits=1, test_size=self.val_split, random_state=42)
            train_idx, val_idx = next(gss.split(df, groups=patients))
            train_df = df.iloc[train_idx].copy()
            val_df = df.iloc[val_idx].copy()

        if self.step in ("fitting_gmm", "latent_fit"):
            train_df = train_df[train_df["label"] == 0]
            val_df = val_df[val_df["label"] == 0]

        self._train_records = _records_from_df(train_df)
        self._val_records = _records_from_df(val_df)

    def _make_loader(self, records: list[PatchRecord], mode: str, shuffle: bool) -> DataLoader:
        double = (self.step == "pretext")
        transform = get_transforms(mode=mode, double_headed=double)
        dataset = _WrappedDataset4ch(
            HeadCTPatchDataset4ch(records, n_items=self.n_items),
            transform,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=(mode == "train"),
            persistent_workers=(self.num_workers > 0),
        )

    def train_dataloader(self):
        return self._make_loader(self._train_records, mode="train", shuffle=True)

    def val_dataloader(self):
        return self._make_loader(self._val_records, mode="val", shuffle=False)

    def get_num_train_samples(self) -> int:
        return len(self._train_records)
