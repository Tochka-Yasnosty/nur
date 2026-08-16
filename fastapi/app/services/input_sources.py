import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from app.core.config import Settings
from app.core.errors import FeatureDisabledError, InputResolutionError
from app.domain.schemas import InputMode, JobCreateRequest

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ResolvedInput:
    source: InputMode
    root_dir: Path
    selected_series_dir: Path
    series_dirs: list[Path]


class InputResolver:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def resolve(
        self,
        payload: JobCreateRequest,
        input_mode: InputMode,
        temp_dir: Path,
    ) -> ResolvedInput:
        source = self._resolve_source_mode(payload, input_mode)

        if source == InputMode.S3:
            root_dir = self._load_from_dicom_prefix(payload, temp_dir)
        elif source == InputMode.ZIP:
            root_dir = self._load_from_zip_url(payload, temp_dir)
        else:
            raise InputResolutionError(f"unsupported input mode: {source.value}")

        series_dirs = self._discover_series_dirs(root_dir)
        if not series_dirs:
            raise InputResolutionError("no DICOM series found in resolved input")

        selected = self._select_series(series_dirs, payload.series_instance_uids)
        logger.info(
            "Input resolved",
            extra={
                "source": source.value,
                "root_dir": str(root_dir),
                "series_count": len(series_dirs),
                "selected_series_dir": str(selected),
            },
        )
        return ResolvedInput(
            source=source,
            root_dir=root_dir,
            selected_series_dir=selected,
            series_dirs=series_dirs,
        )

    def _resolve_source_mode(
        self,
        payload: JobCreateRequest,
        input_mode: InputMode,
    ) -> InputMode:
        if input_mode == InputMode.AUTO:
            if payload.dicom_prefix and self.settings.enable_input_s3:
                return InputMode.S3
            if payload.zip_url and self.settings.enable_input_zip:
                return InputMode.ZIP
            raise InputResolutionError(
                "cannot resolve input=auto: no enabled source available",
            )

        if input_mode == InputMode.S3 and not self.settings.enable_input_s3:
            raise FeatureDisabledError("input source s3 disabled by ML_ENABLE_INPUT_S3=false")
        if input_mode == InputMode.ZIP and not self.settings.enable_input_zip:
            raise FeatureDisabledError("input source zip disabled by ML_ENABLE_INPUT_ZIP=false")
        return input_mode

    def _load_from_dicom_prefix(self, payload: JobCreateRequest, temp_dir: Path) -> Path:
        dicom_prefix = payload.dicom_prefix
        if not dicom_prefix:
            raise InputResolutionError("dicomPrefix is required for input=s3")

        if dicom_prefix.startswith("file://"):
            local_path = Path(urlparse(dicom_prefix).path)
            if not local_path.exists():
                raise InputResolutionError(f"local dicomPrefix not found: {local_path}")
            return local_path

        local_path = Path(dicom_prefix)
        if local_path.is_absolute() and local_path.exists():
            return local_path

        if not dicom_prefix.startswith("s3://"):
            raise InputResolutionError("dicomPrefix must be s3://..., file://..., or local path")

        bucket, key_prefix = self._parse_s3_uri(dicom_prefix)
        return self._download_s3_prefix(bucket=bucket, key_prefix=key_prefix, temp_dir=temp_dir)

    def _load_from_zip_url(self, payload: JobCreateRequest, temp_dir: Path) -> Path:
        zip_url = payload.zip_url
        if not zip_url:
            raise InputResolutionError("zipUrl is required for input=zip")

        extracted_dir = temp_dir / "zip_extracted"
        extracted_dir.mkdir(parents=True, exist_ok=True)

        if zip_url.startswith("file://"):
            archive_path = Path(urlparse(zip_url).path)
        else:
            maybe_local = Path(zip_url)
            if maybe_local.exists():
                archive_path = maybe_local
            else:
                archive_path = temp_dir / "downloaded.zip"
                self._download_http_file(zip_url, archive_path)

        if not archive_path.exists():
            raise InputResolutionError(f"zip archive not found: {archive_path}")

        try:
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(extracted_dir)
        except zipfile.BadZipFile as exc:
            raise InputResolutionError("zipUrl is not a valid ZIP archive") from exc

        return extracted_dir

    def _download_http_file(self, url: str, target_path: Path) -> None:
        try:
            import requests  # lazy import
        except Exception as exc:  # pragma: no cover
            raise InputResolutionError("requests package is required for zipUrl download") from exc

        timeout = self.settings.zip_download_timeout_sec
        with requests.get(url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            with target_path.open("wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)

    def _parse_s3_uri(self, s3_uri: str) -> tuple[str, str]:
        parsed = urlparse(s3_uri)
        bucket = parsed.netloc
        key_prefix = parsed.path.lstrip("/")
        if not bucket or not key_prefix:
            raise InputResolutionError(f"invalid S3 URI: {s3_uri}")
        return bucket, key_prefix

    def _download_s3_prefix(self, bucket: str, key_prefix: str, temp_dir: Path) -> Path:
        try:
            import boto3  # lazy import
            from botocore.config import Config
        except Exception as exc:  # pragma: no cover
            raise InputResolutionError("boto3 package is required for dicomPrefix S3 mode") from exc

        config = Config(retries={"max_attempts": self.settings.s3_max_retries, "mode": "standard"})
        client = boto3.client("s3", region_name=self.settings.s3_region_name, config=config)

        target_root = temp_dir / "s3_study"
        target_root.mkdir(parents=True, exist_ok=True)
        paginator = client.get_paginator("list_objects_v2")

        downloaded = 0
        for page in paginator.paginate(Bucket=bucket, Prefix=key_prefix):
            contents = page.get("Contents") or []
            for item in contents:
                key = item["Key"]
                if key.endswith("/"):
                    continue
                if not key.lower().endswith(".dcm"):
                    continue

                rel = key[len(key_prefix):].lstrip("/")
                local_path = target_root / rel
                local_path.parent.mkdir(parents=True, exist_ok=True)
                client.download_file(bucket, key, str(local_path))
                downloaded += 1

        if downloaded == 0:
            raise InputResolutionError(f"no .dcm files found under s3://{bucket}/{key_prefix}")
        return target_root

    def _discover_series_dirs(self, root_dir: Path) -> list[Path]:
        # Prefer backend canonical layout: .../series/<uid>/instances/*.dcm
        canonical = []
        series_root = root_dir / "series"
        if series_root.exists():
            for candidate in series_root.glob("*/instances"):
                if self._contains_dicom(candidate):
                    canonical.append(candidate)
            if canonical:
                return sorted(canonical)

        # Generic fallback: every directory containing DICOM files
        discovered: set[Path] = set()
        for dicom_file in root_dir.rglob("*"):
            if dicom_file.is_file() and dicom_file.suffix.lower() == ".dcm":
                discovered.add(dicom_file.parent)
        return sorted(discovered)

    def _select_series(self, series_dirs: list[Path], requested_uids: list[str] | None) -> Path:
        if requested_uids:
            for uid in requested_uids:
                for series_dir in series_dirs:
                    if uid in str(series_dir):
                        return series_dir
            logger.warning(
                "Requested seriesInstanceUids were not found in input, fallback to first series",
                extra={"requested_uids": requested_uids},
            )
        return series_dirs[0]

    @staticmethod
    def _contains_dicom(folder: Path) -> bool:
        for file_path in folder.glob("**/*"):
            if file_path.is_file() and file_path.suffix.lower() == ".dcm":
                return True
        return False

