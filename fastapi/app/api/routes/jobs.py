from typing import Annotated

from fastapi.responses import JSONResponse
from pydantic import ValidationError as PydanticValidationError

from app.api.dependencies import get_job_service
from app.domain.schemas import JobCreateQuery, JobCreateRequest, JobStatus
from app.services.job_service import JobService
from fastapi import APIRouter, Depends, HTTPException, Query, status

router = APIRouter(tags=["jobs"])
JobServiceDep = Annotated[JobService, Depends(get_job_service)]


@router.post("/ml/jobs")
async def create_job(
    payload: JobCreateRequest,
    service: JobServiceDep,
    async_mode: bool = Query(default=False, alias="async"),
    input_mode: str = Query(default="auto", alias="input"),
    features: str | None = Query(default=None, alias="features"),
    threshold: float | None = Query(default=None, alias="threshold"),
    top_k: int | None = Query(default=None, alias="top_k"),
):
    try:
        query = JobCreateQuery(
            **{
                "async": async_mode,
                "input": input_mode,
                "features": features,
                "threshold": threshold,
                "top_k": top_k,
            }
        )
    except PydanticValidationError as exc:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "status": "FAILED",
                "error": "validation_error",
                "details": [item["msg"] for item in exc.errors()],
            },
        )

    run_config = service.build_run_config(query)
    _, created = await service.create_or_get_job(payload)

    if run_config.async_mode:
        await service.launch_async_if_needed(payload, run_config, created)
        record = await service.get_job(payload.job_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"status": "FAILED", "error": "job_creation_failed"},
            )

        response_body = service.to_post_response(record)
        response_status = (
            status.HTTP_202_ACCEPTED
            if record.status in {JobStatus.PENDING, JobStatus.RUNNING}
            else status.HTTP_200_OK
        )
        return JSONResponse(
            status_code=response_status,
            content=response_body.model_dump(by_alias=True, exclude_none=True),
        )

    record = await service.run_sync_if_needed(payload, run_config, created)
    response_body = service.to_post_response(record)
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content=response_body.model_dump(by_alias=True, exclude_none=True),
    )


@router.get("/ml/jobs/{job_id}")
async def get_job(
    job_id: str,
    service: JobServiceDep,
):
    record = await service.get_job(job_id)
    if record is None:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"jobId": job_id, "status": "NOT_FOUND", "error": "job not found"},
        )

    response_body = service.to_get_response(record)
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content=response_body.model_dump(by_alias=True, exclude_none=True),
    )
