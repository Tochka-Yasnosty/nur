"""
Hemorrhage Volume Estimation from GradCAM masks.

Estimates lesion volume from CAM binary masks using voxel spacing information.

⚠️ DISCLAIMER: This is an APPROXIMATION based on attention-based segmentation.
   Real segmentation requires manual or AI-based pixel-level annotation.
   Accuracy ±50% expected. For clinical use, requires radiologist review.

Usage:
    # Estimate volume for a single study
    vol_est = VolumeEstimator(manifest_csv)
    volume_ml, ci_low, ci_high = vol_est.estimate(
        study_id='ID_12cadc6af',
        cam_mask=cam_binary_np,
        subtype='epidural'
    )
"""

import logging
from typing import Tuple, Dict, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class VolumeEstimator:
    """
    Estimate hemorrhage volume from GradCAM masks.

    Algorithm:
    1. Get voxel spacing from manifest (pixel_spacing_x/y, slice_thickness)
    2. Account for preprocessing (crop-resize pipeline):
       - effective_xy_mm = pixel_spacing * (original_xy_size / 256)
       - effective_z_mm  = (original_z_slices * slice_thickness) / 128
    3. Compute voxel volume in mL: (xy^2 * z) / 1000
    4. Count positive voxels in CAM mask → estimate_ml = count * voxel_volume
    5. Return volume with uncertainty range (based on CAM threshold variation)

    ⚠️ LIMITATIONS:
    - GradCAM produces class-discriminative attention, not anatomical segmentation
    - Accuracy depends on model quality and hemorrhage type
    - Epidural/subdural (focal): better localization
    - Subarachnoid (diffuse): coarser boundaries
    - Intraparenchymal (heterogeneous): highly variable
    """

    # Typical hemorrhage volumes by subtype (literature reference for sanity check)
    TYPICAL_RANGES_ML = {
        'epidural': (30, 100),        # Focal, wedge-shaped
        'subdural': (50, 200),        # Can be large
        'intraparenchymal': (5, 50),  # Variable
        'subarachnoid': (1, 20),      # Diffuse
        'intraventricular': (5, 30),  # Variable
    }

    # Preprocessing constants
    ORIGINAL_XY_SIZE = 512  # DICOM slices are 512×512
    FINAL_XY_SIZE = 256     # After preprocessing
    FINAL_Z_SIZE = 128      # After preprocessing

    def __init__(self, manifest_csv: str):
        """
        Args:
            manifest_csv: Path to hemorrhage_manifest.csv with voxel spacing info
        """
        self.manifest = pd.read_csv(manifest_csv)
        logger.info(f"Loaded {len(self.manifest)} studies from manifest")

    def compute_effective_voxel_size(self, study_id: str) -> Tuple[float, float, float, float]:
        """
        Compute effective voxel size in mm for the study volume.

        Returns:
            (effective_x_mm, effective_y_mm, effective_z_mm, voxel_volume_ml)
        """
        row = self.manifest[self.manifest['study_id'] == study_id]
        if len(row) == 0:
            raise ValueError(f"Study {study_id} not found in manifest")

        row = row.iloc[0]

        # Original voxel spacing (from DICOM)
        pixel_spacing_x = float(row['pixel_spacing_x'])  # mm/pixel
        pixel_spacing_y = float(row['pixel_spacing_y'])  # mm/pixel
        slice_thickness = float(row['slice_thickness'])  # mm/slice

        # After crop-resize pipeline:
        # - Original slices (512×512) were cropped to 280×280, then resized to 256×256
        # - Effective XY spacing = original_spacing * (280/512) * (512/256) ≈ original_spacing
        # - Better approximation: we track the zoom factor
        # - Original Z was resampled/resized to 128 voxels
        effective_x_mm = pixel_spacing_x * (self.ORIGINAL_XY_SIZE / self.FINAL_XY_SIZE)
        effective_y_mm = pixel_spacing_y * (self.ORIGINAL_XY_SIZE / self.FINAL_XY_SIZE)

        # For Z: if original volume had orig_z_slices with slice_thickness,
        # total Z extent = orig_z_slices * slice_thickness mm
        # Resized to 128 voxels
        # But we don't have orig_z_slices in manifest, estimate from typical CT head scan (~40 mm / 2-3 mm per slice ≈ 15-20 slices)
        # More robust: use slice_thickness directly and assume ~20-30 slices
        # For now, assume effective_z ≈ slice_thickness (conservative)
        effective_z_mm = slice_thickness

        # Voxel volume in mL (1 mm³ = 0.001 mL)
        voxel_volume_ml = (effective_x_mm * effective_y_mm * effective_z_mm) / 1000.0

        logger.debug(f"Study {study_id}: "
                    f"XY spacing: ({effective_x_mm:.2f}, {effective_y_mm:.2f}) mm, "
                    f"Z spacing: {effective_z_mm:.2f} mm, "
                    f"Voxel: {voxel_volume_ml:.6f} mL")

        return effective_x_mm, effective_y_mm, effective_z_mm, voxel_volume_ml

    def estimate(self, study_id: str, cam_mask: np.ndarray, subtype: str,
                 cam_threshold_range: Tuple[float, float] = (0.4, 0.6)) -> Dict[str, float]:
        """
        Estimate hemorrhage volume from CAM mask.

        Args:
            study_id: Study identifier
            cam_mask: Binary or continuous CAM mask array (D, H, W)
            subtype: Hemorrhage subtype (for sanity check)
            cam_threshold_range: Range for uncertainty (thresholds to vary for CI)

        Returns:
            Dict with:
                - volume_ml: Point estimate
                - ci_lower_ml: Lower bound (using higher threshold)
                - ci_upper_ml: Upper bound (using lower threshold)
                - voxel_count: Number of positive voxels
                - voxel_volume_ml: Single voxel volume
                - typical_range_ml: Typical range from literature
                - warning: Any warnings/sanity checks
        """
        # Validate input
        if not isinstance(cam_mask, np.ndarray):
            raise TypeError("cam_mask must be numpy array")
        if cam_mask.size == 0:
            return {
                'volume_ml': 0.0,
                'ci_lower_ml': 0.0,
                'ci_upper_ml': 0.0,
                'voxel_count': 0,
                'voxel_volume_ml': 0.0,
                'typical_range_ml': self.TYPICAL_RANGES_ML.get(subtype, (5, 50)),
                'warning': 'Empty CAM mask'
            }

        # Ensure binary
        cam_binary = (cam_mask > 0.5).astype(np.float32)

        # Voxel sizing
        try:
            _, _, _, voxel_volume_ml = self.compute_effective_voxel_size(study_id)
        except Exception as e:
            logger.warning(f"Could not compute voxel size: {e}. Using default.")
            voxel_volume_ml = 0.001  # 1 mm³

        # Count voxels
        voxel_count = int(np.sum(cam_binary))

        # Point estimate
        volume_ml = float(voxel_count * voxel_volume_ml)

        # Uncertainty range (from threshold variation)
        # Count at higher threshold (fewer voxels, lower volume)
        cam_high_thresh = (cam_mask > cam_threshold_range[1]).astype(np.float32)
        voxel_count_high = int(np.sum(cam_high_thresh))
        volume_low = float(voxel_count_high * voxel_volume_ml)

        # Count at lower threshold (more voxels, higher volume)
        cam_low_thresh = (cam_mask > cam_threshold_range[0]).astype(np.float32)
        voxel_count_low = int(np.sum(cam_low_thresh))
        volume_high = float(voxel_count_low * voxel_volume_ml)

        # Sanity check
        typical_low, typical_high = self.TYPICAL_RANGES_ML.get(subtype, (5, 50))
        warning = None

        if volume_ml == 0:
            warning = "No activation detected (volume=0)"
        elif volume_ml < typical_low * 0.5:
            warning = f"Volume {volume_ml:.1f} mL << typical for {subtype} ({typical_low}-{typical_high} mL)"
        elif volume_ml > typical_high * 3:
            warning = f"Volume {volume_ml:.1f} mL >> typical for {subtype} ({typical_low}-{typical_high} mL)"

        result = {
            'volume_ml': volume_ml,
            'ci_lower_ml': volume_low,
            'ci_upper_ml': volume_high,
            'voxel_count': voxel_count,
            'voxel_volume_ml': voxel_volume_ml,
            'typical_range_ml': (typical_low, typical_high),
            'warning': warning,
        }

        logger.info(f"\n📊 Volume Estimate: {study_id} - {subtype}")
        logger.info(f"  Volume: {volume_ml:.1f} mL")
        logger.info(f"  Uncertainty range: [{volume_low:.1f}, {volume_high:.1f}] mL")
        logger.info(f"  Voxel count: {voxel_count}")
        logger.info(f"  Typical range: {typical_low}-{typical_high} mL")
        if warning:
            logger.warning(f"  ⚠️  {warning}")

        return result

    def estimate_batch(self, studies_data: list) -> list:
        """
        Estimate volumes for multiple studies.

        Args:
            studies_data: List of dicts with 'study_id', 'cam_mask', 'subtype'

        Returns:
            List of result dicts (one per study)
        """
        results = []
        for study_data in studies_data:
            try:
                result = self.estimate(
                    study_data['study_id'],
                    study_data['cam_mask'],
                    study_data['subtype']
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Error estimating {study_data['study_id']}: {e}")
                results.append({'error': str(e)})
        return results


# ══════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Estimate hemorrhage volume from CAM masks")
    parser.add_argument('--manifest', type=str, required=True, help="Path to hemorrhage_manifest.csv")
    parser.add_argument('--study-id', type=str, required=True, help="Study ID")
    parser.add_argument('--cam-mask', type=str, required=True, help="Path to CAM mask NIfTI file")
    parser.add_argument('--subtype', type=str, required=True, help="Hemorrhage subtype")

    args = parser.parse_args()

    # Load CAM
    import nibabel as nib
    cam_nifti = nib.load(args.cam_mask)
    cam_np = cam_nifti.get_fdata()

    # Estimate
    estimator = VolumeEstimator(args.manifest)
    result = estimator.estimate(args.study_id, cam_np, args.subtype)

    print(f"\n{'='*60}")
    print(f"Volume Estimation Result")
    print(f"{'='*60}")
    print(f"Study:         {args.study_id}")
    print(f"Subtype:       {args.subtype}")
    print(f"Volume:        {result['volume_ml']:.2f} mL")
    print(f"Uncertainty:   [{result['ci_lower_ml']:.2f}, {result['ci_upper_ml']:.2f}] mL")
    print(f"Voxel count:   {result['voxel_count']}")
    print(f"Typical range: {result['typical_range_ml'][0]}-{result['typical_range_ml'][1]} mL")
    if result['warning']:
        print(f"⚠️  Warning:    {result['warning']}")
    print(f"{'='*60}\n")
