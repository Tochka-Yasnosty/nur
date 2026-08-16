from functools import lru_cache

from app.core.config import get_settings
from app.services.inference_engine import GatekeeperInferenceEngine
from app.services.input_sources import InputResolver
from app.services.job_service import JobService
from app.services.job_store import InMemoryJobStore


@lru_cache(maxsize=1)
def get_job_service() -> JobService:
    settings = get_settings()
    store = InMemoryJobStore()
    input_resolver = InputResolver(settings=settings)
    inference_engine = GatekeeperInferenceEngine(settings=settings)
    return JobService(
        settings=settings,
        store=store,
        input_resolver=input_resolver,
        inference_engine=inference_engine,
    )

