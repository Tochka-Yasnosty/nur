import hashlib
import logging
import threading
from dataclasses import dataclass, field
from typing import Literal

from app.core.config import Settings
from app.core.errors import InferenceError
from app.services.input_sources import ResolvedInput

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class InferencePrediction:
    probability: float
    threshold: float
    predicted_class: Literal["NORMAL", "PATHOLOGY"]
    hemorrhage_subtypes: dict[str, float] | None = field(default=None)


class GatekeeperInferenceEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._init_lock = threading.Lock()
        self._initialized = False
        self._backend: str = "mock"
        self._model_loaded = False

        self._torch = None
        self._model = None
        self._transform = None
        self._device = None
        self._pipeline = None

    def warmup(self) -> None:
        self._ensure_initialized()

    def is_model_loaded(self) -> bool:
        self._ensure_initialized()
        return self._model_loaded

    def backend(self) -> str:
        self._ensure_initialized()
        return self._backend

    def infer(
        self,
        resolved_input: ResolvedInput,
        threshold: float,
    ) -> InferencePrediction:
        self._ensure_initialized()
        if self._backend == "mock":
            return self._infer_mock(resolved_input, threshold=threshold)
        return self._infer_real(resolved_input, threshold=threshold)

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return

            backend = self.settings.inference_backend.lower().strip()
            if backend not in {"auto", "real", "mock"}:
                raise InferenceError(
                    "invalid ML_INFERENCE_BACKEND, expected one of: auto|real|mock",
                )

            if backend == "mock":
                self._backend = "mock"
                self._model_loaded = True
                self._initialized = True
                return

            try:
                self._initialize_real_backend()
                self._backend = "real"
                self._model_loaded = True
            except Exception as exc:
                if backend == "real" or not self.settings.allow_mock_fallback:
                    raise InferenceError(
                        f"failed to initialize real inference backend: {exc}",
                    ) from exc
                logger.warning(
                    "Real backend initialization failed; fallback to mock backend",
                    extra={"error": str(exc)},
                )
                self._backend = "mock"
                self._model_loaded = True

            self._initialized = True

    def _initialize_real_backend(self) -> None:
        try:
            from ml.pipeline import CTPipeline, default_config
        except Exception as exc:
            raise InferenceError(f"cannot import pipeline: {exc}") from exc

        config = default_config()
        pipeline = CTPipeline(config)
        pipeline.warmup()
        self._pipeline = pipeline

    def _infer_mock(self, resolved_input: ResolvedInput, threshold: float) -> InferencePrediction:
        seed = str(resolved_input.selected_series_dir)
        digest = hashlib.sha256(seed.encode("utf-8")).digest()
        raw = int.from_bytes(digest[:8], "big")
        probability = raw / 2**64
        predicted_class: Literal["NORMAL", "PATHOLOGY"] = (
            "PATHOLOGY" if probability >= threshold else "NORMAL"
        )
        return InferencePrediction(
            probability=probability,
            threshold=threshold,
            predicted_class=predicted_class,
        )

    def _infer_real(self, resolved_input: ResolvedInput, threshold: float) -> InferencePrediction:
        if self._pipeline is None:
            raise InferenceError("real backend is not initialized")

        try:
            result = self._pipeline.run(
                dicom_dir=str(resolved_input.selected_series_dir),
                study_id=str(resolved_input.selected_series_dir),
            )
        except Exception as exc:
            raise InferenceError(f"inference failed: {exc}") from exc

        probability = result.gatekeeper_prob
        predicted_class: Literal["NORMAL", "PATHOLOGY"] = (
            "PATHOLOGY" if result.is_pathology else "NORMAL"
        )
        return InferencePrediction(
            probability=probability,
            threshold=threshold,
            predicted_class=predicted_class,
            hemorrhage_subtypes=result.hemorrhage_subtypes,
        )
