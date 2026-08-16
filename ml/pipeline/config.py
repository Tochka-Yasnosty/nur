"""Pipeline configuration."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

_BASE = Path(__file__).resolve().parent.parent.parent  # project root


@dataclass
class PipelineConfig:
    # ── Checkpoints ──────────────────────────────────────────────────────
    gatekeeper_checkpoint: Path = field(
        default_factory=lambda: _BASE / "ml/gatekeeper/training/v10/checkpoints_v10_1/swa_model_final.pth"
    )
    hemorrhage_checkpoints: List[Path] = field(default_factory=lambda: [
        _BASE / "ml/hemorrhage/training/checkpoints/best_model.pth",    # v1 B0-BCE
        _BASE / "ml/hemorrhage/training/checkpoints_v2/best_model.pth", # v2 B0-Focal
        _BASE / "ml/hemorrhage/training/checkpoints_b2/best_model.pth", # v3 B2-Focal
    ])
    # "b0" or "b2" for each hemorrhage checkpoint
    hemorrhage_model_types: List[str] = field(default_factory=lambda: ["b0", "b0", "b2"])

    # ── Thresholds ────────────────────────────────────────────────────────
    gatekeeper_threshold: float = 0.5
    hemorrhage_threshold: float = 0.3  # per-subtype

    # ── Quality ───────────────────────────────────────────────────────────
    min_z_coverage_mm: float = 80.0
    max_pixel_spacing_mm: float = 2.0
    min_sharpness_score: float = 0.001  # Laplacian variance on Brain channel (sanity floor)
    quality_model_path: Optional[Path] = None  # None = heuristic only

    # ── TTA ───────────────────────────────────────────────────────────────
    use_tta: bool = True  # TTA×8 flips

    # ── Hardware ──────────────────────────────────────────────────────────
    device: str = "cuda:0"

    # ── NPY handling ──────────────────────────────────────────────────────
    keep_npy: bool = False          # delete temp NPY after inference
    npy_temp_dir: Optional[Path] = None  # None = system tempdir


def default_config() -> PipelineConfig:
    return PipelineConfig()
