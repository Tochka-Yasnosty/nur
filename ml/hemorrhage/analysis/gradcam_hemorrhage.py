"""
GradCAM visualization for hemorrhage classifier - Per-subtype CAM generation.

Generates class activation maps for each hemorrhage subtype using GradCAM.

Outputs: NIfTI pairs (reference brain window + thresholded CAM mask) for each positive subtype.

Usage:
    python ml/hemorrhage/analysis/gradcam_hemorrhage.py --checkpoint best_model.pth --study-id <study_uid>
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import torch
import nibabel as nib
from monai.visualize import GradCAM, GradCAMpp
from scipy import ndimage
from tqdm import tqdm

from ml.hemorrhage.training import dataset_hemorrhage_v1 as dataset_module
from ml.hemorrhage.training.models import HemorrhageNet
from ml.hemorrhage.preprocessing.hemorrhage_config import SUBTYPES, GRADCAM_TARGET_LAYER, GRADCAM_PROB_THRESHOLD

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════
# CAM PROCESSING
# ══════════════════════════════════════════════════════════════════════

def apply_brain_tissue_mask(cam_np: np.ndarray, img_np: np.ndarray,
                            brain_channel: int = 0,
                            threshold: float = 0.03) -> np.ndarray:
    """
    Mask out air/background regions.

    Brain channel values < threshold are considered air.
    """
    brain = img_np[brain_channel]  # Normalized [0,1]
    air_mask = brain < threshold
    cam_masked = cam_np.copy()
    cam_masked[air_mask] = 0
    return cam_masked


def threshold_cam(cam_np: np.ndarray, percentile: float = 85) -> np.ndarray:
    """
    Threshold CAM at given percentile of non-zero activations.
    """
    nonzero = cam_np[cam_np > 0]
    if len(nonzero) == 0:
        return np.zeros_like(cam_np)

    threshold_val = np.percentile(nonzero, percentile)
    binary_mask = (cam_np >= threshold_val).astype(np.float32)

    # Morphological dilation for connectivity
    binary_mask = ndimage.binary_dilation(binary_mask, iterations=2).astype(np.float32)

    return binary_mask


def save_nifti_pair(reference_img: torch.Tensor, cam_np: np.ndarray, study_id: str,
                    subtype: str, probability: float, output_dir: Path):
    """
    Save NIfTI pair: reference image + CAM heatmap.

    NIfTI convention: axes transposed from (D,H,W) → (H,W,D) so
    axial slices display correctly in 3D Slicer / ITK-SNAP.
    Voxel size set to 1.5mm isotropic (preprocessing target).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Affine: 1.5mm isotropic, standard axial orientation
    affine = np.diag([1.5, 1.5, 1.5, 1.0])

    # Transpose (D,H,W) → (H,W,D) for correct NIfTI display
    def to_nifti_axes(arr):
        return np.transpose(arr, (1, 2, 0))  # (H,W,D)

    # Reference: brain channel
    ref_np = reference_img.squeeze().cpu().numpy().astype(np.float32)
    ref_nifti = nib.Nifti1Image(to_nifti_axes(ref_np), affine=affine)
    ref_path = output_dir / f"{study_id}_{subtype}_brain_ref.nii.gz"
    nib.save(ref_nifti, ref_path)
    logger.info(f"  Saved reference: {ref_path}")

    # CAM: save raw continuous heatmap (0..1) — better for color overlay in viewer
    cam_heatmap = to_nifti_axes(cam_np.astype(np.float32))
    cam_nifti = nib.Nifti1Image(cam_heatmap, affine=affine)
    cam_path = output_dir / f"{study_id}_{subtype}_cam_heatmap.nii.gz"
    nib.save(cam_nifti, cam_path)
    logger.info(f"  Saved CAM:       {cam_path}")

    logger.info(f"    Study: {study_id}, Subtype: {subtype}, Prob: {probability:.3f}")


# ══════════════════════════════════════════════════════════════════════
# INFERENCE
# ══════════════════════════════════════════════════════════════════════

def generate_cams_for_sample(model: torch.nn.Module, img_tensor: torch.Tensor,
                             device: torch.device,
                             cam_algo) -> Dict[str, np.ndarray]:
    """
    Generate per-subtype CAMs for a single sample.

    Args:
        model: HemorrhageNet model
        img_tensor: (4, 128, 256, 256) image tensor
        device: CUDA device
        cam_algo: GradCAM instance

    Returns:
        Dict mapping subtype → CAM numpy array
    """
    batch_img = img_tensor.unsqueeze(0).to(device)  # (1, 4, 128, 256, 256)

    # Get predictions
    with torch.no_grad():
        logits = model(batch_img)  # (1, 5)
        probs = torch.sigmoid(logits)[0].cpu().numpy()  # (5,)

    cams = {}

    for subtype_idx, subtype_name in enumerate(SUBTYPES):
        prob = probs[subtype_idx]

        # Only generate CAM for high-probability predictions
        if prob < GRADCAM_PROB_THRESHOLD:
            continue

        logger.info(f"    Generating CAM for {subtype_name} (prob={prob:.3f})")

        # GradCAM
        with torch.enable_grad():
            batch_img_grad = batch_img.clone().requires_grad_(True)
            cam_np = cam_algo(x=batch_img_grad, class_idx=subtype_idx)

        if cam_np is None:
            logger.warning(f"      CAM generation failed for {subtype_name}")
            continue

        # Normalize
        cam_np = cam_np.squeeze().cpu().numpy()
        if cam_np.max() > 0:
            cam_np = cam_np / cam_np.max()

        # Apply tissue mask (zero out air)
        img_np = img_tensor.cpu().numpy()
        cam_masked = apply_brain_tissue_mask(cam_np, img_np, brain_channel=0)

        # Keep only top 0.5% of ALL voxels (including zeros) — ~42k voxels out of 8M
        cut = np.percentile(cam_masked, 99.5)
        if cut > 0:
            cam_masked = np.where(cam_masked >= cut, cam_masked, 0.0)
            if cam_masked.max() > 0:
                cam_masked = cam_masked / cam_masked.max()

        cams[subtype_name] = cam_masked

    return cams, probs


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Generate GradCAM visualizations for hemorrhage classifier")
    parser.add_argument('--checkpoint', type=str, required=True, help="Path to best_model.pth")
    parser.add_argument('--manifest', type=str, required=True, help="Path to hemorrhage_manifest.csv")
    parser.add_argument('--study-id', type=str, default=None, help="Specific study ID to analyze (if None, first N)")
    parser.add_argument('--num-samples', type=int, default=10, help="Number of samples to analyze")
    parser.add_argument('--output-dir', type=str, default='ml/hemorrhage/gradcam_output',
                        help="Output directory for NIfTI files")
    parser.add_argument('--device', type=str, default='cuda:0', help="Device (cuda:0, cpu, etc)")

    args = parser.parse_args()

    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("🎨 Hemorrhage GradCAM Visualization v1.0")
    logger.info("=" * 70)
    logger.info(f"Checkpoint:   {args.checkpoint}")
    logger.info(f"Manifest:     {args.manifest}")
    logger.info(f"Output:       {output_dir}")
    logger.info(f"Device:       {device}")
    logger.info("=" * 70)

    # Load manifest
    logger.info("\n📊 Loading data...")
    import pandas as pd
    manifest_df = pd.read_csv(args.manifest)
    logger.info(f"Loaded {len(manifest_df)} samples from manifest")

    # Filter to study_id if specified
    if args.study_id:
        manifest_df = manifest_df[manifest_df['study_id'] == args.study_id]
        if len(manifest_df) == 0:
            logger.error(f"Study {args.study_id} not found in manifest!")
            return 1
        logger.info(f"Filtered to {len(manifest_df)} samples for study {args.study_id}")
    else:
        # Take first N positive samples
        positive_mask = manifest_df['any_hemorrhage'] == 1
        manifest_df = manifest_df[positive_mask].head(args.num_samples)
        logger.info(f"Taking {len(manifest_df)} positive samples")

    # Load model
    logger.info("\n🧠 Loading model...")
    model = HemorrhageNet(in_channels=4, use_checkpointing=False).to(device)
    try:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        logger.info(f"✅ Loaded checkpoint: {args.checkpoint}")
    except Exception as e:
        logger.error(f"🔴 Failed to load checkpoint: {e}")
        return 1

    model.eval()

    # GradCAM
    logger.info(f"\n📸 Initializing GradCAM++ (target layer: {GRADCAM_TARGET_LAYER})...")
    cam_algo = GradCAMpp(nn_module=model, target_layers=GRADCAM_TARGET_LAYER)

    # Process samples
    logger.info(f"\n🔄 Processing {len(manifest_df)} samples...")

    from ml.hemorrhage.training.dataset_hemorrhage_v1 import HemorrhageNpyDataset

    dataset = HemorrhageNpyDataset(manifest_df, transform=None, strict_mode=False)

    cams_generated = 0

    for idx in tqdm(range(len(dataset)), desc="Generating CAMs"):
        sample = dataset[idx]
        if sample is None:
            continue

        img_tensor = sample['image']
        study_id = sample['study_id']
        labels = sample['labels']

        logger.info(f"\n[{idx}] Processing {study_id}")
        logger.info(f"  Labels: {dict(zip(SUBTYPES, labels.tolist()))}")

        try:
            cams_dict, probs = generate_cams_for_sample(model, img_tensor, device, cam_algo)

            # Save CAMs
            for subtype_name, cam_np in cams_dict.items():
                prob = probs[SUBTYPES.index(subtype_name)]
                brain_channel = img_tensor[0]  # First channel (Brain window)
                save_nifti_pair(brain_channel, cam_np, study_id, subtype_name, prob, output_dir)
                cams_generated += 1

        except Exception as e:
            logger.error(f"  Error processing {study_id}: {e}")
            continue

    logger.info(f"\n✅ Visualization complete!")
    logger.info(f"  Generated {cams_generated} CAM pairs")
    logger.info(f"  Output: {output_dir}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
