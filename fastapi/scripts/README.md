# Endpoint test scripts

## Script

- `/Users/pulemet4iknv/Prog/clear-point-ml-ct/scripts/run_api.sh`
- `/Users/pulemet4iknv/Prog/clear-point-ml-ct/scripts/test_ml_endpoints.sh`

Checks:
- `GET /health`
- `GET /ml/capabilities`
- `POST /ml/jobs?async=false`
- `POST /ml/jobs?async=true` + polling `GET /ml/jobs/{jobId}`
- negative path with `simulateFailure=true`

Run API:

```bash
chmod +x /Users/pulemet4iknv/Prog/clear-point-ml-ct/scripts/run_api.sh
/Users/pulemet4iknv/Prog/clear-point-ml-ct/scripts/run_api.sh
```

Then run endpoint smoke tests:

```bash
/Users/pulemet4iknv/Prog/clear-point-ml-ct/scripts/test_ml_endpoints.sh
```

## Requirements

- `curl`
- `python3`
- `uvicorn`

## Quick run

```bash
chmod +x /Users/pulemet4iknv/Prog/clear-point-ml-ct/scripts/test_ml_endpoints.sh
/Users/pulemet4iknv/Prog/clear-point-ml-ct/scripts/test_ml_endpoints.sh
```

## Useful env vars

```bash
export ML_BASE_URL="http://localhost:5055"
export ML_JOB_ID="ml-smoke-001"
export ML_STUDY_ID="study-smoke-001"
export ML_DICOM_PREFIX="s3://bucket/studies/study-smoke-001"
export ML_ZIP_URL="https://signed-url-to-archive.zip"
export ML_ASYNC_POLL_INTERVAL_SEC="2"
export ML_ASYNC_POLL_TIMEOUT_SEC="120"
```

## Example with env

```bash
ML_BASE_URL="http://localhost:5055" \
ML_DICOM_PREFIX="s3://my-bucket/studies/abc123" \
/Users/pulemet4iknv/Prog/clear-point-ml-ct/scripts/test_ml_endpoints.sh
```
