"""
Build multi-label hemorrhage manifest from RSNA stage_2_train.csv

Converts slice-level binary labels (6 rows per slice) into volume-level
multi-label classification manifest for training HemorrhageNet.

Usage:
    python -m ml.hemorrhage.preprocessing.build_subtype_labels
    python ml/hemorrhage/preprocessing/build_subtype_labels.py --help
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_paths() -> Tuple[Path, Path, Path, Path]:
    """Setup input/output paths."""
    proj_root = Path(__file__).parent.parent.parent.parent
    rsna_dir = Path("/data/rsna")
    rsna_npy_dir = Path("/data/rsna_npy")

    labels_csv = rsna_dir / "stage_2_train.csv"
    dicom_map_csv = proj_root / "ml" / "gatekeeper" / "dataset_review" / "rsna_study_map.csv"

    rsna_npy_dir.mkdir(parents=True, exist_ok=True)
    output_csv = rsna_npy_dir / "hemorrhage_manifest.csv"

    return labels_csv, dicom_map_csv, rsna_npy_dir, output_csv


def parse_labels(labels_csv: Path) -> pd.DataFrame:
    """Load and parse stage_2_train.csv into wide format."""
    logger.info(f"Loading labels from {labels_csv}")
    df = pd.read_csv(labels_csv)

    # Parse ID into scan_id and subtype
    parts = df['ID'].str.rsplit('_', n=1, expand=True)
    df['scan_id'] = parts[0]
    df['subtype'] = parts[1]

    logger.info(f"Loaded {len(df)} slice-level labels for {df['scan_id'].nunique()} unique scans")

    # Pivot: rows=scan_id, cols=subtype, values=Label
    # For each scan_id and subtype, take max (any positive label → positive)
    pivot = df.pivot_table(
        index='scan_id',
        columns='subtype',
        values='Label',
        aggfunc='max',
        fill_value=0
    )

    # Drop 'any' column (we'll recompute it)
    if 'any' in pivot.columns:
        pivot = pivot.drop(columns=['any'])

    # Add any_hemorrhage as logical OR
    pivot['any_hemorrhage'] = pivot.max(axis=1)

    logger.info(f"Pivoted to {len(pivot)} unique scans with {len(pivot.columns)} label columns")
    logger.info(f"Subtype prevalences:\n{pivot[['epidural', 'intraparenchymal', 'intraventricular', 'subarachnoid', 'subdural']].sum()}")

    return pivot


def load_dicom_map(dicom_map_csv: Path) -> pd.DataFrame:
    """Load DICOM map (contains StudyID and voxel spacing info)."""
    if not dicom_map_csv.exists():
        logger.warning(f"DICOM map not found: {dicom_map_csv}")
        logger.warning("Run: python -m ml.gatekeeper.preprocessing.generate_rsna_map")
        return None

    logger.info(f"Loading DICOM map from {dicom_map_csv}")
    df = pd.read_csv(dicom_map_csv)

    # filename is like ID_12cadc6af.dcm → extract ID_12cadc6af as scan_id
    df['scan_id'] = df['filename'].str.replace('.dcm', '', regex=False)

    logger.info(f"Loaded map for {len(df)} DICOM files, {df['StudyID'].nunique()} unique studies")

    return df[['scan_id', 'StudyID', 'PixelSpacingX', 'PixelSpacingY', 'SliceThickness']]


def group_by_study(labels_pivot: pd.DataFrame, dicom_map: pd.DataFrame) -> pd.DataFrame:
    """
    Group slice-level labels by StudyID (3D volume).

    For each study and subtype, take max across all slices in that study.
    """
    logger.info("Joining labels with DICOM map...")
    merged = dicom_map.merge(labels_pivot, on='scan_id', how='left')

    logger.info("Grouping by StudyID and computing volume-level labels...")

    # Group by study and take max of each subtype
    grouped = merged.groupby('StudyID').agg({
        'epidural': 'max',
        'intraparenchymal': 'max',
        'intraventricular': 'max',
        'subarachnoid': 'max',
        'subdural': 'max',
        'any_hemorrhage': 'max',
        'PixelSpacingX': 'median',  # Use median for per-study spacing
        'PixelSpacingY': 'median',
        'SliceThickness': 'median',
    }).reset_index()

    # Rename StudyID to study_id
    grouped['study_id'] = grouped['StudyID']
    grouped = grouped.drop(columns=['StudyID'])

    logger.info(f"Created {len(grouped)} volume-level entries from {merged['StudyID'].nunique()} studies")
    logger.info(f"Volume-level prevalences:\n{grouped[['epidural', 'intraparenchymal', 'intraventricular', 'subarachnoid', 'subdural']].sum()}")

    return grouped


def find_npy_files(rsna_npy_dir: Path, manifest_df: pd.DataFrame) -> Dict[str, str]:
    """
    Find existing NPY files and map by scan_id.

    Assumes NPY files are named like ID_12cadc6af.npy in rsna_npy_dir.
    """
    logger.info(f"Searching for NPY files in {rsna_npy_dir}")
    npy_files = list(rsna_npy_dir.glob("ID_*.npy"))
    logger.info(f"Found {len(npy_files)} NPY files")

    npy_map = {}
    for npy_path in npy_files:
        scan_id = npy_path.stem  # ID_12cadc6af
        npy_map[scan_id] = str(npy_path)

    return npy_map


def build_final_manifest(
    volume_labels: pd.DataFrame,
    dicom_map: pd.DataFrame,
    npy_map: Dict[str, str],
    rsna_npy_dir: Path
) -> pd.DataFrame:
    """
    Build final hemorrhage manifest with NPY paths.

    NPY files are named by StudyID (preprocess_rsna.py saves as {study_id}.npy),
    so we look up npy_map directly by study_id.
    """
    logger.info("Building final manifest...")

    manifest = []
    missing_npy = []

    for _, row in volume_labels.iterrows():
        study_id = row['study_id']

        npy_path = npy_map.get(study_id)
        if npy_path is None:
            missing_npy.append(study_id)
            continue

        manifest.append({
            'npy_path': npy_path,
            'study_id': study_id,
            'patient_id': study_id,  # Use StudyID as patient_id for GroupShuffleSplit
            'epidural': int(row['epidural']),
            'intraparenchymal': int(row['intraparenchymal']),
            'intraventricular': int(row['intraventricular']),
            'subarachnoid': int(row['subarachnoid']),
            'subdural': int(row['subdural']),
            'any_hemorrhage': int(row['any_hemorrhage']),
            'pixel_spacing_x': float(row['PixelSpacingX']),
            'pixel_spacing_y': float(row['PixelSpacingY']),
            'slice_thickness': float(row['SliceThickness']),
        })

    df_manifest = pd.DataFrame(manifest)

    if missing_npy:
        logger.warning(f"Missing NPY files for {len(missing_npy)} scan_ids (expected if preprocessing not done)")
        logger.warning(f"  First few: {missing_npy[:5]}")

    logger.info(f"Final manifest has {len(df_manifest)} entries")

    return df_manifest


def main():
    parser = argparse.ArgumentParser(
        description="Build multi-label hemorrhage manifest from RSNA stage_2_train.csv"
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help="Output CSV path (default: /data/rsna_npy/hemorrhage_manifest.csv)"
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help="Build manifest but don't save"
    )

    args = parser.parse_args()

    # Setup paths
    labels_csv, dicom_map_csv, rsna_npy_dir, output_csv = setup_paths()
    if args.output:
        output_csv = Path(args.output)

    logger.info(f"{'='*70}")
    logger.info(f"Building hemorrhage manifest")
    logger.info(f"{'='*70}")
    logger.info(f"Labels CSV:   {labels_csv}")
    logger.info(f"DICOM map:    {dicom_map_csv}")
    logger.info(f"NPY dir:      {rsna_npy_dir}")
    logger.info(f"Output:       {output_csv}")
    logger.info(f"{'='*70}\n")

    # Step 1: Parse slice-level labels
    labels_pivot = parse_labels(labels_csv)

    # Step 2: Load DICOM map
    dicom_map = load_dicom_map(dicom_map_csv)
    if dicom_map is None:
        logger.error("Cannot proceed without DICOM map. Please run generate_rsna_map first.")
        return 1

    # Step 3: Group to volume level
    volume_labels = group_by_study(labels_pivot, dicom_map)

    # Step 4: Find NPY files
    npy_map = find_npy_files(rsna_npy_dir, volume_labels)

    # Step 5: Build final manifest
    manifest = build_final_manifest(volume_labels, dicom_map, npy_map, rsna_npy_dir)

    # Save
    if args.dry_run:
        logger.info("DRY RUN: not saving")
        logger.info("\nFirst 5 rows of manifest:")
        print(manifest.head())
    else:
        manifest.to_csv(output_csv, index=False)
        logger.info(f"\n✅ Manifest saved: {output_csv}")
        logger.info(f"Shape: {manifest.shape}")
        logger.info(f"\nLabel distribution:")
        for col in ['epidural', 'intraparenchymal', 'intraventricular', 'subarachnoid', 'subdural', 'any_hemorrhage']:
            pos = manifest[col].sum()
            total = len(manifest)
            pct = 100 * pos / total
            logger.info(f"  {col:20s}: {pos:6d}/{total:6d} ({pct:5.2f}%)")

    return 0


if __name__ == '__main__':
    sys.exit(main())
