"""Stage 4: Hemorrhage ensemble — 3 models × TTA×8."""

import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from ml.pipeline.config import PipelineConfig
from ml.pipeline.result import StageResult

logger = logging.getLogger(__name__)

SUBTYPES = ['epidural', 'intraparenchymal', 'intraventricular', 'subarachnoid', 'subdural']

# TTA: flip axes combinations (axes 2=D, 3=H, 4=W in batch tensor)
TTA_FLIPS: List[List[int]] = [
    [], [2], [3], [4],
    [2, 3], [2, 4], [3, 4], [2, 3, 4],
]


def _load_hemorrhage_model(ckpt_path: Path, model_type: str, device: torch.device) -> nn.Module:
    if model_type == "b2":
        from ml.hemorrhage.training.models.hemorrhage_net_b2 import HemorrhageNetB2
        model = HemorrhageNetB2(in_channels=4, use_checkpointing=False)
    else:
        from ml.hemorrhage.training.models.hemorrhage_net import HemorrhageNet
        model = HemorrhageNet(in_channels=4, use_checkpointing=False)

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    return model


class HemorrhageStage:
    def __init__(self, config: PipelineConfig, device: torch.device):
        self._config = config
        self._device = device
        self._models: List[nn.Module] = []

    def load(self) -> None:
        self._models = []
        for ckpt_path, model_type in zip(
            self._config.hemorrhage_checkpoints,
            self._config.hemorrhage_model_types,
        ):
            model = _load_hemorrhage_model(ckpt_path, model_type, self._device)
            self._models.append(model)
        logger.info(f"Hemorrhage ensemble loaded: {len(self._models)} models")

    def infer(self, npy_path: Path) -> Tuple[StageResult, Dict[str, float]]:
        t0 = time.monotonic()
        if not self._models:
            return StageResult(passed=False, reason="models not loaded",
                               elapsed_s=0.0), {}

        try:
            npy = np.load(str(npy_path)).astype(np.float32) / 255.0
            x = torch.from_numpy(npy).unsqueeze(0).to(self._device)  # (1,4,D,H,W)

            all_probs: List[np.ndarray] = []

            with torch.no_grad():
                for model in self._models:
                    if self._config.use_tta:
                        tta_probs = []
                        for flip_axes in TTA_FLIPS:
                            xi = torch.flip(x, flip_axes) if flip_axes else x
                            logits = model(xi)
                            if hasattr(logits, 'as_tensor'):
                                logits = logits.as_tensor()
                            tta_probs.append(torch.sigmoid(logits).squeeze(0).cpu().numpy())
                        all_probs.append(np.mean(tta_probs, axis=0))
                    else:
                        logits = model(x)
                        if hasattr(logits, 'as_tensor'):
                            logits = logits.as_tensor()
                        all_probs.append(torch.sigmoid(logits).squeeze(0).cpu().numpy())

            ensemble_probs = np.mean(all_probs, axis=0)  # (5,)
            result = {st: float(ensemble_probs[i]) for i, st in enumerate(SUBTYPES)}

            elapsed = time.monotonic() - t0
            logger.info(f"Hemorrhage ensemble probs={result} ({elapsed:.1f}s)")
            return StageResult(passed=True, elapsed_s=elapsed), result

        except Exception as exc:
            elapsed = time.monotonic() - t0
            logger.error(f"Hemorrhage exception: {exc}")
            return StageResult(passed=False, reason=str(exc), elapsed_s=elapsed), {}
