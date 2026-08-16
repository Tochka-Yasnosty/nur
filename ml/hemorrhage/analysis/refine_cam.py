"""
Intensity-guided CAM refinement for hemorrhage localization.

Pipeline:
  1. Load raw GradCAM heatmap + NPY scan
  2. Dilate top-N% CAM voxels → coarse ROI
  3. Within ROI, threshold Blood channel (Ch1) for bright voxels (blood = high HU)
  4. Keep connected components above min_voxels
  5. Save refined NIfTI mask

Usage:
    python -m ml.hemorrhage.analysis.refine_cam --study-id ID_002f5c67a3 --subtype subdural
    python -m ml.hemorrhage.analysis.refine_cam --all
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GRADCAM_DIR = Path("/data/rsna_npy/gradcam_results")
NPY_DIR = Path("/data/rsna_npy")
AFFINE = np.diag([1.5, 1.5, 1.5, 1.0])


def load_nifti(path: Path) -> np.ndarray:
    return nib.load(path).get_fdata().astype(np.float32)


def load_npy_blood_channel(study_id: str) -> np.ndarray | None:
    """Load Blood window channel (Ch1) from NPY, returns shape (H,W,D) to match NIfTI axes."""
    candidates = list(NPY_DIR.glob(f"{study_id}*.npy"))
    if not candidates:
        logger.warning(f"NPY not found for {study_id}")
        return None
    npy = np.load(candidates[0]).astype(np.float32) / 255.0  # (4, D, H, W)
    blood = npy[1]  # Ch1 = Blood window
    return np.transpose(blood, (1, 2, 0))  # (H, W, D) — match NIfTI axes


def refine_cam(cam_heatmap: np.ndarray, blood_channel: np.ndarray,
               cam_top_pct: float = 5.0,
               blood_threshold: float = 0.45,
               min_voxels: int = 50,
               dilation_iter: int = 4) -> np.ndarray:
    """
    Args:
        cam_heatmap:     (H,W,D) CAM values in [0,1]
        blood_channel:   (H,W,D) Blood window values in [0,1]
        cam_top_pct:     keep top N% of CAM voxels as coarse ROI seed
        blood_threshold: Blood channel value above which = likely blood
        min_voxels:      minimum connected component size to keep
        dilation_iter:   dilation of CAM seed before intersecting with blood
    Returns:
        refined_mask: (H,W,D) binary float32
    """
    # Step 1: coarse ROI from CAM top-N%
    cam_thresh = np.percentile(cam_heatmap[cam_heatmap > 0], 100 - cam_top_pct) if cam_top_pct < 100 else 0.0
    coarse_roi = cam_heatmap >= cam_thresh

    # Dilate ROI to capture nearby blood that CAM might have missed
    coarse_roi = ndimage.binary_dilation(coarse_roi, iterations=dilation_iter)

    # Step 2: blood intensity mask — bright on Blood window = hemorrhage
    blood_mask = blood_channel >= blood_threshold

    # Step 3: intersection — blood pixels within CAM region
    combined = coarse_roi & blood_mask

    # Step 4: connected components, keep those above min_voxels
    labeled, n_components = ndimage.label(combined)
    refined = np.zeros_like(combined, dtype=np.float32)
    for comp_id in range(1, n_components + 1):
        comp = labeled == comp_id
        if comp.sum() >= min_voxels:
            refined[comp] = 1.0

    return refined


def process_pair(study_id: str, subtype: str, output_dir: Path,
                 cam_top_pct: float = 5.0,
                 blood_threshold: float = 0.45) -> bool:
    cam_path = GRADCAM_DIR / f"{study_id}_{subtype}_cam_heatmap.nii.gz"
    if not cam_path.exists():
        logger.warning(f"CAM not found: {cam_path}")
        return False

    cam = load_nifti(cam_path)
    blood = load_npy_blood_channel(study_id)
    if blood is None:
        return False

    if cam.shape != blood.shape:
        logger.warning(f"Shape mismatch: cam={cam.shape}, blood={blood.shape}")
        return False

    refined = refine_cam(cam, blood, cam_top_pct=cam_top_pct, blood_threshold=blood_threshold)

    n_voxels = int(refined.sum())
    volume_ml = n_voxels * (1.5 ** 3) / 1000
    logger.info(f"  {study_id}/{subtype}: {n_voxels} voxels → {volume_ml:.1f} ml")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{study_id}_{subtype}_refined_mask.nii.gz"
    nib.save(nib.Nifti1Image(refined, affine=AFFINE), out_path)
    logger.info(f"  Saved: {out_path}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study-id', type=str, default=None)
    parser.add_argument('--subtype', type=str, default=None)
    parser.add_argument('--all', action='store_true', help="Process all CAM files in gradcam_results/")
    parser.add_argument('--output-dir', type=str, default=str(GRADCAM_DIR))
    parser.add_argument('--cam-top-pct', type=float, default=5.0,
                        help="Keep top N%% of CAM as coarse ROI (default 5)")
    parser.add_argument('--blood-threshold', type=float, default=0.45,
                        help="Blood channel threshold [0,1] (default 0.45)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    if args.all:
        cam_files = sorted(GRADCAM_DIR.glob("*_cam_heatmap.nii.gz"))
        processed = 0
        for f in cam_files:
            # Parse study_id and subtype from filename
            stem = f.name.replace("_cam_heatmap.nii.gz", "")
            # study_id is everything before the last underscore-separated subtype
            from ml.hemorrhage.preprocessing.hemorrhage_config import SUBTYPES
            subtype = None
            study_id = None
            for s in SUBTYPES:
                if stem.endswith(f"_{s}"):
                    subtype = s
                    study_id = stem[: -(len(s) + 1)]
                    break
            if subtype is None:
                continue
            if process_pair(study_id, subtype, output_dir,
                            cam_top_pct=args.cam_top_pct,
                            blood_threshold=args.blood_threshold):
                processed += 1
        logger.info(f"\nProcessed {processed}/{len(cam_files)} pairs")
    else:
        if not args.study_id or not args.subtype:
            parser.error("Provide --study-id and --subtype, or use --all")
        process_pair(args.study_id, args.subtype, output_dir,
                     cam_top_pct=args.cam_top_pct,
                     blood_threshold=args.blood_threshold)


if __name__ == "__main__":
    main()
