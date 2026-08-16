from datetime import UTC, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


def to_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.isoformat().replace("+00:00", "Z")


class JobStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"


class InputMode(str, Enum):
    AUTO = "auto"
    S3 = "s3"
    ZIP = "zip"


class FeatureName(str, Enum):
    TEXT = "text"
    FINDINGS = "findings"
    METRICS = "metrics"


class JobOptions(BaseModel):
    profile: str | None = None
    language: str | None = None


class JobCreateRequest(BaseModel):
    job_id: str = Field(alias="jobId", min_length=1)
    study_id: str = Field(alias="studyId", min_length=1)
    dicom_prefix: str | None = Field(default=None, alias="dicomPrefix")
    zip_url: str | None = Field(default=None, alias="zipUrl")
    series_instance_uids: list[str] | None = Field(
        default=None,
        alias="seriesInstanceUids",
    )
    modules: list[str] | None = None
    simulate_failure: bool = Field(default=False, alias="simulateFailure")
    options: JobOptions | None = None


class Finding(BaseModel):
    label: str
    confidence: float
    location: str | None = None


class Metrics(BaseModel):
    probability: float
    threshold: float
    predicted_class: Literal["NORMAL", "PATHOLOGY"] = Field(alias="predictedClass")
    model_version: str | None = Field(default=None, alias="modelVersion")


class JobSuccessResponse(BaseModel):
    job_id: str = Field(alias="jobId")
    study_id: str = Field(alias="studyId")
    status: Literal["SUCCESS"]
    text_analysis: str | None = Field(default=None, alias="textAnalysis")
    findings: list[Finding] | None = None
    segmentation: None = None
    report: None = None
    metrics: Metrics | None = None
    modules: list[str] | None = None
    created_at: str = Field(alias="createdAt")
    completed_at: str = Field(alias="completedAt")


class JobFailedResponse(BaseModel):
    job_id: str = Field(alias="jobId")
    study_id: str = Field(alias="studyId")
    status: Literal["FAILED"]
    error: str
    created_at: str = Field(alias="createdAt")
    completed_at: str = Field(alias="completedAt")


class JobPendingResponse(BaseModel):
    job_id: str = Field(alias="jobId")
    study_id: str = Field(alias="studyId")
    status: Literal["PENDING", "RUNNING"]
    created_at: str = Field(alias="createdAt")


class JobGetResponse(BaseModel):
    job_id: str = Field(alias="jobId")
    study_id: str = Field(alias="studyId")
    status: JobStatus
    result: JobSuccessResponse | None = None
    error: str | None = None
    created_at: str = Field(alias="createdAt")
    completed_at: str | None = Field(default=None, alias="completedAt")


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    model_loaded: bool = Field(alias="modelLoaded")


class CapabilitiesResponse(BaseModel):
    supports: dict[str, bool]
    defaults: dict[str, object]


class JobRecord(BaseModel):
    job_id: str
    study_id: str
    status: JobStatus
    created_at: datetime
    completed_at: datetime | None = None
    result: JobSuccessResponse | None = None
    error: str | None = None


class JobCreateQuery(BaseModel):
    async_mode: bool = Field(default=False, alias="async")
    input_mode: InputMode = Field(default=InputMode.AUTO, alias="input")
    features: set[FeatureName] | None = None
    threshold: float | None = None
    top_k: int | None = Field(default=None, alias="top_k")

    @field_validator("features", mode="before")
    @classmethod
    def parse_features(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            items = [item.strip() for item in value.split(",") if item.strip()]
            return set(items)
        return value

    @field_validator("threshold")
    @classmethod
    def validate_threshold(cls, value: float | None) -> float | None:
        if value is None:
            return value
        if not 0.0 <= value <= 1.0:
            raise ValueError("threshold must be in range [0,1]")
        return value

    @field_validator("top_k")
    @classmethod
    def validate_top_k(cls, value: int | None) -> int | None:
        if value is None:
            return value
        if value < 1:
            raise ValueError("top_k must be >= 1")
        return value

