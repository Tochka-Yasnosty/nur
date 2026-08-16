from typing import Annotated

from app.api.dependencies import get_job_service
from app.domain.schemas import CapabilitiesResponse
from app.services.job_service import JobService
from fastapi import APIRouter, Depends

router = APIRouter(tags=["capabilities"])
JobServiceDep = Annotated[JobService, Depends(get_job_service)]


@router.get("/ml/capabilities", response_model=CapabilitiesResponse)
def capabilities(service: JobServiceDep) -> CapabilitiesResponse:
    return service.capabilities()
