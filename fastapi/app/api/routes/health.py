from typing import Annotated

from app.api.dependencies import get_job_service
from app.domain.schemas import HealthResponse
from app.services.job_service import JobService
from fastapi import APIRouter, Depends

router = APIRouter(tags=["health"])
JobServiceDep = Annotated[JobService, Depends(get_job_service)]


@router.get("/health", response_model=HealthResponse)
def health(service: JobServiceDep) -> HealthResponse:
    return service.health()
