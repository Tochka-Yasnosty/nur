import logging
from contextlib import asynccontextmanager

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette import status

from app.api.dependencies import get_job_service
from app.api.router import api_router
from app.core.config import get_settings
from app.core.errors import FeatureDisabledError, InputResolutionError, MlServiceError, ValidationError
from fastapi import FastAPI, Request

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    service = get_job_service()
    service.warmup()
    logger.info("ML service startup complete")
    yield


app = FastAPI(title=settings.service_name, version=settings.service_version, lifespan=lifespan)
app.include_router(api_router)


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(
    _: Request,
    exc: RequestValidationError,
):
    details = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", []))
        details.append(f"{location}: {error.get('msg')}")
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"status": "FAILED", "error": "validation_error", "details": details},
    )


@app.exception_handler(MlServiceError)
async def handle_ml_service_error(_: Request, exc: MlServiceError):
    if isinstance(exc, FeatureDisabledError):
        status_code = status.HTTP_409_CONFLICT
    elif isinstance(exc, (ValidationError, InputResolutionError)):
        status_code = status.HTTP_400_BAD_REQUEST
    else:
        status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    return JSONResponse(
        status_code=status_code,
        content={"status": "FAILED", "error": exc.code, "details": [exc.message]},
    )


@app.exception_handler(Exception)
async def handle_unexpected_error(_: Request, exc: Exception):
    logger.exception("Unhandled exception", exc_info=exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"status": "FAILED", "error": "internal_error", "details": ["internal server error"]},
    )
