"""CTPipeline — orchestrates all 4 stages."""

import logging
import time
import uuid
import tempfile
from pathlib import Path
from typing import Optional

import torch

from ml.pipeline.config import PipelineConfig, default_config
from ml.pipeline.result import PipelineResult
from ml.pipeline.stages.preprocessing import PreprocessingStage
from ml.pipeline.stages.quality import QualityValidator
from ml.pipeline.stages.gatekeeper import GatekeeperStage
from ml.pipeline.stages.hemorrhage import HemorrhageStage

logger = logging.getLogger(__name__)


class CTPipeline:
    def __init__(self, config: Optional[PipelineConfig] = None):
        self._config = config or default_config()
        self._device = torch.device(self._config.device)
        self._preprocessing = PreprocessingStage(self._config)
        self._quality = QualityValidator(self._config)
        self._gatekeeper = GatekeeperStage(self._config, self._device)
        self._hemorrhage = HemorrhageStage(self._config, self._device)
        self._loaded = False

    def warmup(self) -> None:
        """Load all models into VRAM."""
        self._gatekeeper.load()
        self._hemorrhage.load()
        self._loaded = True
        logger.info("CTPipeline warmup complete")

    def run(self, dicom_dir: str, study_id: str = "") -> PipelineResult:
        if not study_id:
            study_id = uuid.uuid4().hex[:8]

        if not self._loaded:
            self.warmup()

        t_total = time.monotonic()
        result = PipelineResult(study_id=study_id)
        npy_path: Optional[Path] = None

        try:
            # Stage 1: Preprocessing
            stage_result, npy_path = self._preprocessing.run(dicom_dir)
            if not stage_result.passed:
                result.exit_stage = "preprocessing"
                result.total_elapsed_s = time.monotonic() - t_total
                return result

            # Stage 2: Quality
            stage_result = self._quality.validate(npy_path)
            result.quality_score = getattr(stage_result, 'score', 1.0)
            result.quality_flags = getattr(stage_result, 'flags', [])
            if not stage_result.passed:
                result.exit_stage = "quality"
                result.total_elapsed_s = time.monotonic() - t_total
                return result

            # Stage 3: Gatekeeper
            stage_result, gk_prob, is_pathology = self._gatekeeper.infer(npy_path)
            result.gatekeeper_prob = gk_prob
            if not stage_result.passed:
                result.exit_stage = "gatekeeper"
                result.total_elapsed_s = time.monotonic() - t_total
                return result

            result.is_pathology = is_pathology
            if not is_pathology:
                result.exit_stage = "gatekeeper"
                result.total_elapsed_s = time.monotonic() - t_total
                return result

            # Stage 4: Hemorrhage ensemble
            stage_result, subtypes = self._hemorrhage.infer(npy_path)
            if not stage_result.passed:
                result.exit_stage = "hemorrhage"
                result.total_elapsed_s = time.monotonic() - t_total
                return result

            result.hemorrhage_subtypes = subtypes
            result.hemorrhage_any_prob = max(subtypes.values()) if subtypes else 0.0

        finally:
            result.total_elapsed_s = time.monotonic() - t_total
            if npy_path and npy_path.exists() and not self._config.keep_npy:
                npy_path.unlink(missing_ok=True)
            elif npy_path and self._config.keep_npy:
                result.npy_path = npy_path

        return result
