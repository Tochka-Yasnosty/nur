"""Stage 2: Quality validation (heuristic + optional ML model stub)."""

import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ml.pipeline.config import PipelineConfig
from ml.pipeline.result import StageResult

logger = logging.getLogger(__name__)

# Brain channel index in NPY
_BRAIN_CH = 0


class QualityValidator:
    def __init__(self, config: PipelineConfig):
        self._config = config
        self._ml_model = None  # loaded lazily if quality_model_path is set

    def validate(self, npy_path: Path) -> StageResult:
        t0 = time.monotonic()
        try:
            npy = np.load(str(npy_path)).astype(np.float32) / 255.0  # (4, D, H, W)
        except Exception as exc:
            return StageResult(passed=False, reason=f"cannot load NPY: {exc}",
                               elapsed_s=time.monotonic() - t0)

        passed, flags, score = self._heuristic_checks(npy)

        # Optional ML quality model
        ml_score = self._infer_ml_quality(npy)
        if ml_score < 0.5:
            passed = False
            flags.append(f"ml_quality_score={ml_score:.2f}")
            score = min(score, ml_score)

        elapsed = time.monotonic() - t0
        reason = "; ".join(flags) if flags else ""
        logger.info(f"Quality {'OK' if passed else 'FAIL'} score={score:.2f} flags={flags} ({elapsed:.1f}s)")
        result = StageResult(passed=passed, reason=reason, elapsed_s=elapsed)
        result.score = score      # attach for PipelineResult
        result.flags = flags
        return result

    def _heuristic_checks(self, npy: np.ndarray) -> Tuple[bool, List[str], float]:
        """Returns (passed, flags, quality_score)."""
        flags: List[str] = []
        brain = npy[_BRAIN_CH]  # (D, H, W)
        d, h, w = brain.shape

        # 1. Non-empty check: at least some brain signal
        if brain.max() < 0.05:
            flags.append("empty_volume")
            return False, flags, 0.0

        # 2. Sharpness: Laplacian variance on central 10 axial slices
        sharpness = self._compute_sharpness(brain)
        if sharpness < self._config.min_sharpness_score:
            flags.append(f"low_sharpness={sharpness:.4f}")

        # 3. Metal / saturation artifact: slices where >90% of brain pixels = 1.0
        brain_mask = brain > 0.03
        saturated_slices = 0
        for z in range(d):
            sl = brain[z]
            bm = brain_mask[z]
            if bm.sum() > 100 and (sl[bm] >= 0.99).mean() > 0.9:
                saturated_slices += 1
        sat_frac = saturated_slices / max(d, 1)
        if sat_frac > 0.05:
            flags.append(f"metal_artifact_slices={sat_frac:.2f}")

        # 4. SNR: std/mean in brain region
        brain_vals = brain[brain_mask]
        if len(brain_vals) > 0:
            snr = brain_vals.std() / (brain_vals.mean() + 1e-6)
            if snr < 0.05:
                flags.append(f"low_snr={snr:.3f}")
        else:
            snr = 0.0
            flags.append("no_brain_tissue")

        # 5. Z coverage: volume must cover reasonable depth
        # At 1.5mm/voxel, 128 slices = 192mm. Check at least 40 slices have signal.
        slices_with_signal = (brain.max(axis=(1, 2)) > 0.05).sum()
        if slices_with_signal < 40:
            flags.append(f"insufficient_z_coverage_slices={slices_with_signal}")

        passed = len(flags) == 0
        # Composite score [0,1]
        score = float(np.clip(sharpness * 10, 0, 1)) * (1 - sat_frac) * min(snr * 5, 1.0)
        score = float(np.clip(score, 0.0, 1.0))
        return passed, flags, score

    @staticmethod
    def _compute_sharpness(brain: np.ndarray) -> float:
        """Mean Laplacian variance across 10 central axial slices."""
        from scipy.ndimage import laplace
        d = brain.shape[0]
        center = d // 2
        indices = range(max(0, center - 5), min(d, center + 5))
        variances = []
        for z in indices:
            sl = brain[z].astype(np.float32)
            if sl.max() < 0.02:
                continue
            lap = laplace(sl)
            variances.append(float(lap.var()))
        return float(np.mean(variances)) if variances else 0.0

    def _infer_ml_quality(self, npy: np.ndarray) -> float:
        """ML quality score stub. Returns 1.0 until a model is trained and configured."""
        if self._config.quality_model_path is None:
            return 1.0
        # TODO: load and run ML quality model when available
        return 1.0
