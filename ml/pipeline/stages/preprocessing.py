"""Stage 1: DICOM → NPY preprocessing."""

import logging
import tempfile
import time
from pathlib import Path
from typing import Optional, Tuple

from ml.gatekeeper.preprocessing.dicom_to_npy import DicomToNpyPipeline
from ml.pipeline.config import PipelineConfig
from ml.pipeline.result import StageResult

logger = logging.getLogger(__name__)


class PreprocessingStage:
    def __init__(self, config: PipelineConfig):
        self._config = config
        self._pipeline = DicomToNpyPipeline(use_crop_pipeline=True)

    def run(self, dicom_dir: str) -> Tuple[StageResult, Optional[Path]]:
        t0 = time.monotonic()
        npy_dir = self._config.npy_temp_dir or Path(tempfile.gettempdir())
        npy_dir.mkdir(parents=True, exist_ok=True)

        # Unique temp file per call
        import uuid
        npy_path = npy_dir / f"ct_pipeline_{uuid.uuid4().hex}.npy"

        try:
            result = self._pipeline.process(dicom_dir, str(npy_path))
            elapsed = time.monotonic() - t0

            if not result.get("success", False):
                reason = result.get("error", "preprocessing failed")
                logger.warning(f"Preprocessing failed: {reason}")
                return StageResult(passed=False, reason=reason, elapsed_s=elapsed), None

            if not npy_path.exists():
                return StageResult(passed=False, reason="NPY file not created", elapsed_s=elapsed), None

            logger.info(f"Preprocessing OK → {npy_path} ({elapsed:.1f}s)")
            return StageResult(passed=True, elapsed_s=elapsed), npy_path

        except Exception as exc:
            elapsed = time.monotonic() - t0
            logger.error(f"Preprocessing exception: {exc}")
            return StageResult(passed=False, reason=str(exc), elapsed_s=elapsed), None
