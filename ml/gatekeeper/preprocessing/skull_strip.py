"""Skull stripping for CT brain volumes.

Two methods:
  synthstrip  — GPU DL-based (SynthStrip), for full-head CT (≥120mm Z coverage)
  classical   — HU threshold + morphology, works on any coverage including thin scans
"""
import os
import subprocess
import tempfile

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

SYNTHSTRIP_SCRIPT = "/data/synthstrip_model/mri_synthstrip"
SYNTHSTRIP_MODEL = "/data/synthstrip_model/synthstrip.nocsf.1.pt"

# Python interpreter that has patched surfa + our PyTorch
_PYTHON = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))),
    ".venv", "bin", "python3"
)


def synthstrip(image: sitk.Image, timeout: int = 90) -> np.ndarray:
    """SynthStrip brain mask via subprocess.

    Args:
        image: resampled HU sitk.Image (ideally 1.5mm isotropic)
        timeout: max seconds to wait

    Returns:
        binary brain mask [Z, Y, X] bool, same space as image

    Raises:
        RuntimeError if SynthStrip fails or returns empty mask
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "input.nii.gz")
        mask_path = os.path.join(tmpdir, "mask.nii.gz")

        sitk.WriteImage(image, in_path)

        cmd = [
            _PYTHON, SYNTHSTRIP_SCRIPT,
            "-i", in_path,
            "-m", mask_path,
            "--model", SYNTHSTRIP_MODEL,
            "--no-csf", "-g",
        ]

        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )

        if not os.path.exists(mask_path):
            raise RuntimeError(
                f"SynthStrip produced no output. stderr: {proc.stderr[-300:]}"
            )

        mask = sitk.GetArrayFromImage(sitk.ReadImage(mask_path)).astype(bool)

        if mask.sum() == 0:
            raise RuntimeError("SynthStrip returned empty brain mask")

        return mask


def classical_bet(
    hu_array: np.ndarray,
    spacing_mm: float = 1.5,
    dilation_mm: float = 5.0,
) -> np.ndarray:
    """Classical CT skull stripping via HU threshold + morphology.

    Designed for thin-coverage CT (30-40mm Z), works on any volume.
    Pipeline:
      1. HU threshold → brain/blood/CSF candidates
      2. Per-slice largest connected component (2D)
      3. 3D binary fill holes
      4. Morphological dilation to include meninges

    Args:
        hu_array: [Z, Y, X] HU values
        spacing_mm: isotropic voxel spacing (used for dilation radius)
        dilation_mm: brain boundary dilation in mm

    Returns:
        binary brain mask [Z, Y, X] bool
    """
    # Bone and air masks — these must NEVER be included in the BET result
    bone = hu_array > 300
    air  = hu_array < -300

    # Brain/blood/CSF candidates: soft tissue inside skull
    candidate = ~bone & ~air

    # Per-slice: keep largest CC (removes table, gantry artifacts, scalp)
    mask = np.zeros_like(candidate, dtype=bool)
    for z in range(candidate.shape[0]):
        sl = candidate[z]
        if not sl.any():
            continue
        labeled, n = ndimage.label(sl)
        if n == 0:
            continue
        sizes = ndimage.sum(sl, labeled, range(1, n + 1))
        mask[z] = labeled == (int(np.argmax(sizes)) + 1)

    # 3D fill holes
    mask = ndimage.binary_fill_holes(mask)

    # Dilate to include meninges — but never cross bone boundary
    r = max(1, int(round(dilation_mm / spacing_mm)))
    struct = ndimage.generate_binary_structure(3, 1)
    mask = ndimage.binary_dilation(mask, structure=struct, iterations=r)
    mask = mask & ~bone  # dilation must not reclaim bone voxels

    return mask.astype(bool)


def apply_mask(
    image: sitk.Image,
    mask: np.ndarray,
    fill_hu: float = -1000.0,
) -> sitk.Image:
    """Zero-out non-brain voxels in a sitk HU image.

    Args:
        image: sitk.Image in HU
        mask: binary brain mask [Z, Y, X] bool
        fill_hu: HU value to assign to non-brain voxels (default: -1000 = air)

    Returns:
        new sitk.Image with non-brain voxels set to fill_hu
    """
    arr = sitk.GetArrayFromImage(image).astype(np.float32)
    arr[~mask] = fill_hu
    result = sitk.GetImageFromArray(arr)
    result.CopyInformation(image)
    return result


def apply_mask_np(
    hu_array: np.ndarray,
    mask: np.ndarray,
    fill_hu: float = -1000.0,
) -> np.ndarray:
    """Apply brain mask to a numpy HU array."""
    out = hu_array.copy().astype(np.float32)
    out[~mask] = fill_hu
    return out
