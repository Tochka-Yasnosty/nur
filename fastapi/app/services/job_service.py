import asyncio
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings
from app.core.errors import FeatureDisabledError, InferenceError, MlServiceError, ValidationError
from app.domain.schemas import (
    CapabilitiesResponse,
    FeatureName,
    Finding,
    HealthResponse,
    InputMode,
    JobCreateQuery,
    JobCreateRequest,
    JobFailedResponse,
    JobGetResponse,
    JobPendingResponse,
    JobRecord,
    JobStatus,
    JobSuccessResponse,
    Metrics,
    to_iso,
    utc_now,
)
from app.services.inference_engine import GatekeeperInferenceEngine
from app.services.input_sources import InputResolver
from app.services.job_store import InMemoryJobStore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RunConfig:
    async_mode: bool
    input_mode: InputMode
    features: set[FeatureName]
    threshold: float
    top_k: int


class JobService:
    def __init__(
        self,
        settings: Settings,
        store: InMemoryJobStore,
        input_resolver: InputResolver,
        inference_engine: GatekeeperInferenceEngine,
    ) -> None:
        self.settings = settings
        self.store = store
        self.input_resolver = input_resolver
        self.inference_engine = inference_engine
        self._async_tasks: dict[str, asyncio.Task] = {}

    def warmup(self) -> None:
        self.inference_engine.warmup()

    def build_run_config(self, query: JobCreateQuery) -> RunConfig:
        if query.async_mode and not self.settings.enable_async:
            raise FeatureDisabledError("async mode is disabled by ML_ENABLE_ASYNC=false")
        if not query.async_mode and not self.settings.enable_sync:
            raise FeatureDisabledError("sync mode is disabled by ML_ENABLE_SYNC=false")

        requested_features = query.features or {
            FeatureName.TEXT,
            FeatureName.FINDINGS,
            FeatureName.METRICS,
        }

        enabled_features: set[FeatureName] = set()
        if self.settings.enable_text and FeatureName.TEXT in requested_features:
            enabled_features.add(FeatureName.TEXT)
        if self.settings.enable_findings and FeatureName.FINDINGS in requested_features:
            enabled_features.add(FeatureName.FINDINGS)
        if self.settings.enable_metrics and FeatureName.METRICS in requested_features:
            enabled_features.add(FeatureName.METRICS)

        threshold = query.threshold if query.threshold is not None else self.settings.default_threshold
        top_k = query.top_k if query.top_k is not None else self.settings.default_top_k

        return RunConfig(
            async_mode=query.async_mode,
            input_mode=query.input_mode,
            features=enabled_features,
            threshold=threshold,
            top_k=top_k,
        )

    async def create_or_get_job(self, payload: JobCreateRequest) -> tuple[JobRecord, bool]:
        record, created = await self.store.create_if_missing(
            job_id=payload.job_id,
            study_id=payload.study_id,
        )
        if not created and record.study_id != payload.study_id:
            raise ValidationError("jobId already exists with another studyId")
        return record, created

    async def launch_async_if_needed(
        self,
        payload: JobCreateRequest,
        run_config: RunConfig,
        created: bool,
    ) -> None:
        if not run_config.async_mode or not created:
            return
        task = asyncio.create_task(self.run_job(payload, run_config))
        self._async_tasks[payload.job_id] = task

        def _cleanup(done_task: asyncio.Task) -> None:
            self._async_tasks.pop(payload.job_id, None)
            with contextlib.suppress(Exception):
                done_task.result()

        import contextlib

        task.add_done_callback(_cleanup)

    async def run_job(self, payload: JobCreateRequest, run_config: RunConfig) -> JobRecord:
        self._validate_modules(payload.modules)

        existing = await self.store.get(payload.job_id)
        if existing is None:
            raise ValidationError("job not found before execution")
        created_at = existing.created_at

        await self.store.mark_running(payload.job_id)
        logger.info(
            "Job started",
            extra={
                "jobId": payload.job_id,
                "studyId": payload.study_id,
                "mode": "async" if run_config.async_mode else "sync",
                "inputMode": run_config.input_mode.value,
            },
        )

        try:
            if payload.simulate_failure:
                raise InferenceError("simulated failure")

            with tempfile.TemporaryDirectory(prefix=f"ml-job-{payload.job_id}-") as temp_dir:
                temp_dir_path = Path(temp_dir)
                resolved_input = await asyncio.to_thread(
                    self.input_resolver.resolve,
                    payload,
                    run_config.input_mode,
                    temp_dir_path,
                )
                prediction = await asyncio.to_thread(
                    self.inference_engine.infer,
                    resolved_input,
                    run_config.threshold,
                )

            completed_at = utc_now()
            success = JobSuccessResponse(
                jobId=payload.job_id,
                studyId=payload.study_id,
                status="SUCCESS",
                textAnalysis=self._build_text(prediction.predicted_class, payload.options),
                findings=self._build_findings(prediction.probability, prediction.predicted_class),
                metrics=Metrics(
                    probability=prediction.probability,
                    threshold=prediction.threshold,
                    predictedClass=prediction.predicted_class,
                    modelVersion=self.settings.model_version,
                ),
                modules=payload.modules or [],
                createdAt=to_iso(created_at),
                completedAt=to_iso(completed_at),
            )

            # Respect feature flags/query selection after building canonical result.
            if FeatureName.TEXT not in run_config.features:
                success.text_analysis = None
            if FeatureName.FINDINGS not in run_config.features:
                success.findings = None
            if FeatureName.METRICS not in run_config.features:
                success.metrics = None

            return await self.store.mark_success(payload.job_id, success, completed_at)
        except MlServiceError as exc:
            completed_at = utc_now()
            logger.warning(
                "Job failed",
                extra={"jobId": payload.job_id, "studyId": payload.study_id, "error": exc.message},
            )
            return await self.store.mark_failed(payload.job_id, exc.message, completed_at)
        except Exception as exc:
            completed_at = utc_now()
            logger.exception(
                "Unexpected job failure",
                extra={"jobId": payload.job_id, "studyId": payload.study_id},
            )
            return await self.store.mark_failed(payload.job_id, f"inference failed: {exc}", completed_at)

    async def run_sync_if_needed(
        self,
        payload: JobCreateRequest,
        run_config: RunConfig,
        created: bool,
    ) -> JobRecord:
        if not run_config.async_mode and created:
            return await self.run_job(payload, run_config)
        existing = await self.store.get(payload.job_id)
        if existing is None:
            raise ValidationError("job not found after creation")
        return existing

    async def get_job(self, job_id: str) -> JobRecord | None:
        return await self.store.get(job_id)

    def to_post_response(self, record: JobRecord):
        if record.status == JobStatus.SUCCESS and record.result is not None:
            return record.result
        if record.status == JobStatus.FAILED:
            return JobFailedResponse(
                jobId=record.job_id,
                studyId=record.study_id,
                status="FAILED",
                error=record.error or "inference failed",
                createdAt=to_iso(record.created_at),
                completedAt=to_iso(record.completed_at),
            )
        return JobPendingResponse(
            jobId=record.job_id,
            studyId=record.study_id,
            status=record.status.value,
            createdAt=to_iso(record.created_at),
        )

    def to_get_response(self, record: JobRecord) -> JobGetResponse:
        return JobGetResponse(
            jobId=record.job_id,
            studyId=record.study_id,
            status=record.status,
            result=record.result if record.status == JobStatus.SUCCESS else None,
            error=record.error if record.status == JobStatus.FAILED else None,
            createdAt=to_iso(record.created_at),
            completedAt=to_iso(record.completed_at),
        )

    def health(self) -> HealthResponse:
        return HealthResponse(
            status="ok",
            service=self.settings.service_name,
            modelLoaded=self.inference_engine.is_model_loaded(),
        )

    def capabilities(self) -> CapabilitiesResponse:
        return CapabilitiesResponse(
            supports={
                "sync": self.settings.enable_sync,
                "async": self.settings.enable_async,
                "inputS3": self.settings.enable_input_s3,
                "inputZip": self.settings.enable_input_zip,
                "segmentation": self.settings.enable_segmentation,
                "report": self.settings.enable_report,
                "conclusions": False,
            },
            defaults={
                "threshold": self.settings.default_threshold,
                "top_k": self.settings.default_top_k,
                "features": ["text", "findings", "metrics"],
            },
        )

    def _validate_modules(self, modules: list[str] | None) -> None:
        if not modules or not self.settings.require_supported_module:
            return
        unsupported = [module for module in modules if module not in self.settings.supported_modules]
        if unsupported:
            raise ValidationError(f"unsupported modules: {', '.join(unsupported)}")

    @staticmethod
    def _build_findings(
        probability: float,
        predicted_class: str,
    ) -> list[Finding]:
        label = "Pathology" if predicted_class == "PATHOLOGY" else "Normal"
        return [Finding(label=label, confidence=probability, location="N/A")]

    @staticmethod
    def _build_text(predicted_class: str, options) -> str:
        language = (options.language if options else None) or "en"
        if language.lower().startswith("ru"):
            if predicted_class == "PATHOLOGY":
                return "Выявлены признаки патологии. Рекомендуется оценка врачом."
            return "Признаков патологии не выявлено."
        if predicted_class == "PATHOLOGY":
            return "Pathology signs detected. Radiologist review is recommended."
        return "No pathology signs detected."
