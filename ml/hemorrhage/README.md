# ClearBrain CT Hemorrhage Classifier v1.0

Multi-label classification, segmentation, and volume estimation for intracranial hemorrhage detection in CT scans.

## Features

✅ **Multi-label Classification** — 5 independent binary classifiers for hemorrhage subtypes:
- Epidural
- Intraparenchymal  
- Intraventricular
- Subarachnoid
- Subdural

✅ **GradCAM-based Segmentation** — Per-subtype class activation maps for hemorrhage visualization

✅ **Volume Estimation** — Approximate lesion volume computation from attention masks

## Architecture

- **Backbone**: MONAI EfficientNetBN-B0 3D (4-channel input, 5 outputs)
- **Input**: 4-channel multi-window CT (128×256×256) from preprocessing
- **Loss**: Per-subtype weighted BCE with label smoothing
- **Training**: 100 epochs, SWA, BF16 AMP, gradient checkpointing
- **Hardware**: RTX 5090, batch_size=8, ~6GB VRAM

## Quick Start

### 1. Prepare Data

```bash
# Generate DICOM map (extract voxel spacing info)
python -m ml.gatekeeper.preprocessing.generate_rsna_map --workers 12

# Preprocess RSNA DICOMs to NPY
python -m ml.gatekeeper.preprocessing.preprocess_rsna

# Build multi-label manifest (slice-level → volume-level labels)
python ml/hemorrhage/preprocessing/build_subtype_labels.py
# Output: /data/rsna_npy/hemorrhage_manifest.csv
```

### 2. Train Model

```bash
python ml/hemorrhage/training/train_hemorrhage_v1.py \
  --manifest /data/rsna_npy/hemorrhage_manifest.csv \
  --checkpoint-dir ml/hemorrhage/training/checkpoints \
  --batch-size 8 \
  --epochs 100 \
  --lr 1e-4
```

**Training output:**
- `checkpoints/best_model.pth` — Best model (highest macro-AUC)
- `checkpoints/swa_model_final.pth` — SWA-averaged model
- `checkpoints/logs/` — Training logs
- `checkpoints/tb_logs/` — TensorBoard logs (per-subtype metrics)

### 3. Generate GradCAM Visualizations

```bash
python ml/hemorrhage/analysis/gradcam_hemorrhage.py \
  --checkpoint ml/hemorrhage/training/checkpoints/best_model.pth \
  --manifest /data/rsna_npy/hemorrhage_manifest.csv \
  --num-samples 10 \
  --output-dir ml/hemorrhage/gradcam_output
```

**Output:** NIfTI pairs (brain reference + CAM mask) for each positive subtype

### 4. Estimate Hemorrhage Volume

```bash
python ml/hemorrhage/analysis/volume_estimator.py \
  --manifest /data/rsna_npy/hemorrhage_manifest.csv \
  --study-id ID_12cadc6af \
  --cam-mask ml/hemorrhage/gradcam_output/ID_12cadc6af_epidural_cam_mask.nii.gz \
  --subtype epidural
```

**Output:** Volume estimate with uncertainty range and sanity checks

## Code Structure

```
ml/hemorrhage/
├── preprocessing/
│   ├── build_subtype_labels.py    # Slice → volume-level label pivoting
│   └── hemorrhage_config.py       # Constants and config
├── training/
│   ├── models/
│   │   └── hemorrhage_net.py      # EfficientNetBN-B0 with 5 heads
│   ├── dataset_hemorrhage_v1.py   # DataLoader with multi-label support
│   └── train_hemorrhage_v1.py     # Full training loop (per-subtype loss, SWA, bootstrap CI)
└── analysis/
    ├── gradcam_hemorrhage.py      # Per-subtype CAM generation
    └── volume_estimator.py        # Volume computation from masks
```

## Key Innovations

### Per-Subtype Loss
Instead of a single binary classifier, 5 independent BCE heads with per-subtype `pos_weight` balancing:

```python
loss = mean([BCE_i(logits[:, i], labels[:, i]) for i in range(5)])
```

This allows the model to specialize per subtype while sharing the backbone.

### Macro-AUC Metric
Best model is selected on **macro-average AUC** (mean of 5 subtype AUCs), not per-subtype AUC. This prevents overfitting to common subtypes.

### Bootstrap CI
1000 bootstrap iterations on validation macro-AUC provide uncertainty quantification for model reliability assessment.

### GradCAM without Segmentation Masks
Since RSNA has no pixel-level annotations, GradCAM highlights class-discriminative regions as pseudo-segmentation. Applied per-subtype for interpretability.

## Data Format

### Input: hemorrhage_manifest.csv

```csv
npy_path,study_id,patient_id,epidural,intraparenchymal,intraventricular,subarachnoid,subdural,any_hemorrhage,pixel_spacing_x,pixel_spacing_y,slice_thickness
/data/rsna_npy/ID_12cadc6af.npy,ID_12cadc6af,ID_12cadc6af,0,0,0,0,1,1,0.5,0.5,2.5
...
```

Columns:
- `npy_path`: Path to preprocessed 4-channel CT volume
- `study_id`, `patient_id`: Study identifiers (same for GroupShuffleSplit)
- `epidural`, `intraparenchymal`, `intraventricular`, `subarachnoid`, `subdural`: Binary labels (0/1)
- `any_hemorrhage`: Logical OR of all subtypes
- `pixel_spacing_x/y`, `slice_thickness`: DICOM voxel spacing (mm)

### Output: Checkpoint Format

```python
checkpoint = {
    'epoch': 99,
    'model_state_dict': {...},
    'optimizer_state_dict': {...},
    'scaler_state_dict': {...},
    'scheduler_state_dict': {...},
    'metrics': {
        'macro_auc': 0.92,
        'epidural_auc': 0.88,
        'intraparenchymal_auc': 0.91,
        # ... per-subtype metrics
    },
    'timestamp': '2026-04-03T...'
}
```

## Performance Expectations

**Training dataset**: ~15,000 studies, 752K CT slices from RSNA

**Expected metrics (after 100 epochs SWA):**
- Macro-AUC: ~0.90–0.95
- Epidural AUC: ~0.85–0.90 (rarest, ~0.4%)
- Subdural AUC: ~0.92–0.96 (common, ~6%)
- Sensitivity@95%Specificity: 80–90% per subtype

**Training time**: ~12–18 hours on RTX 5090

## Limitations & Disclaimers

⚠️ **GradCAM-based Segmentation**
- Produces class-discriminative attention, not anatomical segmentation
- Suitable for visualization and localization, not clinical measurement
- Radiologist review mandatory for clinical use

⚠️ **Volume Estimation**
- Approximation based on attention masks (~±50% error expected)
- Without pixel-level annotation ground truth
- Depends on model quality and hemorrhage morphology
- Subdural/Epidural (focal): better accuracy
- Subarachnoid (diffuse): coarser boundaries
- For clinical use, requires radiologist validation

⚠️ **Dataset Limitations**
- RSNA train-only split (no held-out test set)
- No external validation on MosMed/CQ500
- Slice-level imbalance (5 rows per slice × 6 subtypes)
- No cross-institution validation

## Future Work

1. **Segmentation Supervision**: Integrate pixel-level masks (if available) → nnU-Net or refined segmentation head
2. **External Validation**: Evaluate on MosMed, CQ500, or other public datasets
3. **Ensemble**: Combine with DenseNet3D or SwinUNETR for robustness
4. **Clinical Integration**: API service for PACS integration
5. **Model Deployment**: ONNX export + TensorRT optimization for inference

## References

- MONAI: https://monai.io
- RSNA ICH Detection Challenge: https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection
- GradCAM: https://arxiv.org/abs/1512.04150
- EfficientNet: https://arxiv.org/abs/1905.11946

## Contact

For questions or issues, contact the ClearBrain CT team.
