"""Stage 3: Gatekeeper — EfficientNetBN-B0 3D binary classifier."""

import logging
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from monai.networks.nets import EfficientNetBN

from ml.pipeline.config import PipelineConfig
from ml.pipeline.result import StageResult

logger = logging.getLogger(__name__)


class _CheckpointedEfficientNet(nn.Module):
    def __init__(self, in_channels: int = 4, num_classes: int = 1):
        super().__init__()
        self.backbone = EfficientNetBN(
            model_name="efficientnet-b0",
            spatial_dims=3,
            in_channels=in_channels,
            num_classes=num_classes,
            pretrained=False,
        )
        self.backbone._dropout = nn.Dropout(p=0.4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class GatekeeperStage:
    def __init__(self, config: PipelineConfig, device: torch.device):
        self._config = config
        self._device = device
        self._model: _CheckpointedEfficientNet | None = None

    def load(self) -> None:
        ckpt_path = self._config.gatekeeper_checkpoint
        model = _CheckpointedEfficientNet(in_channels=4, num_classes=1)
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
        model.eval()
        model.to(self._device)
        self._model = model
        logger.info(f"Gatekeeper loaded from {ckpt_path}")

    def infer(self, npy_path: Path) -> Tuple[StageResult, float, bool]:
        t0 = time.monotonic()
        if self._model is None:
            return StageResult(passed=False, reason="model not loaded",
                               elapsed_s=0.0), 0.0, False

        try:
            npy = np.load(str(npy_path)).astype(np.float32) / 255.0
            x = torch.from_numpy(npy).unsqueeze(0).to(self._device)  # (1,4,D,H,W)

            with torch.no_grad():
                logit = self._model(x)
                if hasattr(logit, 'as_tensor'):
                    logit = logit.as_tensor()
                prob = float(torch.sigmoid(logit).squeeze())

            is_pathology = prob >= self._config.gatekeeper_threshold
            elapsed = time.monotonic() - t0
            logger.info(f"Gatekeeper prob={prob:.4f} pathology={is_pathology} ({elapsed:.1f}s)")
            return StageResult(passed=True, elapsed_s=elapsed), prob, is_pathology

        except Exception as exc:
            elapsed = time.monotonic() - t0
            logger.error(f"Gatekeeper exception: {exc}")
            return StageResult(passed=False, reason=str(exc), elapsed_s=elapsed), 0.0, False
