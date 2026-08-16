from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    service_name: str = Field(default="ml-gatekeeper", alias="ML_SERVICE_NAME")
    service_version: str = Field(default="v1", alias="ML_SERVICE_VERSION")

    model_path: Path = Field(default=Path("best_model.pth"), alias="ML_MODEL_PATH")
    model_version: str = Field(default="best_model.pth", alias="ML_MODEL_VERSION")
    inference_backend: str = Field(default="auto", alias="ML_INFERENCE_BACKEND")
    allow_mock_fallback: bool = Field(default=True, alias="ML_ALLOW_MOCK_FALLBACK")

    enable_sync: bool = Field(default=True, alias="ML_ENABLE_SYNC")
    enable_async: bool = Field(default=True, alias="ML_ENABLE_ASYNC")
    enable_input_s3: bool = Field(default=True, alias="ML_ENABLE_INPUT_S3")
    enable_input_zip: bool = Field(default=True, alias="ML_ENABLE_INPUT_ZIP")
    enable_text: bool = Field(default=True, alias="ML_ENABLE_TEXT")
    enable_findings: bool = Field(default=True, alias="ML_ENABLE_FINDINGS")
    enable_metrics: bool = Field(default=True, alias="ML_ENABLE_METRICS")
    enable_segmentation: bool = Field(default=False, alias="ML_ENABLE_SEGMENTATION")
    enable_report: bool = Field(default=False, alias="ML_ENABLE_REPORT")

    require_supported_module: bool = Field(
        default=True,
        alias="ML_REQUIRE_SUPPORTED_MODULE",
    )
    supported_modules_csv: str = Field(
        default="NEURO_STROKE_ALERT",
        alias="ML_SUPPORTED_MODULES",
    )

    default_threshold: float = Field(default=0.5, alias="ML_DEFAULT_THRESHOLD")
    default_top_k: int = Field(default=3, alias="ML_DEFAULT_TOP_K")

    s3_region_name: str | None = Field(default=None, alias="ML_S3_REGION_NAME")
    s3_max_retries: int = Field(default=3, alias="ML_S3_MAX_RETRIES")
    zip_download_timeout_sec: int = Field(default=60, alias="ML_ZIP_DOWNLOAD_TIMEOUT_SEC")

    @property
    def supported_modules(self) -> set[str]:
        return {
            item.strip()
            for item in self.supported_modules_csv.split(",")
            if item.strip()
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

