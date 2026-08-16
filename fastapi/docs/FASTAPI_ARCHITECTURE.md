# FastAPI architecture (`clear-point-ml-ct`)

Date: 2026-02-10

## 1. Layers

- `app/main.py`
  - app bootstrap
  - startup warmup
  - global exception handling
- `app/api/*`
  - HTTP routes and request/response mapping
- `app/services/*`
  - orchestration, job state, input resolving, model inference
- `app/domain/schemas.py`
  - DTO and status models
- `app/core/*`
  - config and service-level errors

## 2. Endpoint wiring

- `POST /ml/jobs` -> `app/api/routes/jobs.py`
  - supports sync and async mode
  - supports query params (`async`, `input`, `features`, `threshold`, `top_k`)
  - idempotent by `jobId` (in-memory store)
- `GET /ml/jobs/{jobId}` -> `app/api/routes/jobs.py`
- `GET /health` -> `app/api/routes/health.py`
- `GET /ml/capabilities` -> `app/api/routes/capabilities.py`

## 3. Services

- `InMemoryJobStore`
  - states: `PENDING|RUNNING|SUCCESS|FAILED`
  - idempotency and lifecycle tracking
- `InputResolver`
  - source resolution `auto|s3|zip`
  - S3 prefix load (boto3), ZIP load (requests + zipfile)
  - canonical/fallback series discovery
- `GatekeeperInferenceEngine`
  - real backend based on:
    - `train_gatekeeper_v5.py` (model architecture)
    - `dataset_gatekeeper_v5.py` (preprocess transforms)
  - fallback mock backend (configurable) for dev/smoke
- `JobService`
  - query + feature-flag resolution
  - module support validation
  - sync/async orchestration
  - response projection for POST/GET contracts

## 4. Configuration

Environment flags are defined in `app/core/config.py`:

- mode flags (`ML_ENABLE_SYNC`, `ML_ENABLE_ASYNC`, ...)
- input flags (`ML_ENABLE_INPUT_S3`, `ML_ENABLE_INPUT_ZIP`)
- feature flags (`ML_ENABLE_TEXT`, `ML_ENABLE_FINDINGS`, `ML_ENABLE_METRICS`)
- model settings (`ML_MODEL_PATH`, `ML_MODEL_VERSION`)
- backend mode (`ML_INFERENCE_BACKEND=auto|real|mock`)
- fallback behavior (`ML_ALLOW_MOCK_FALLBACK`)

## 5. Runtime commands

Run API:

```bash
chmod +x /Users/pulemet4iknv/Prog/clear-point-ml-ct/scripts/run_api.sh
/Users/pulemet4iknv/Prog/clear-point-ml-ct/scripts/run_api.sh
```

Run endpoint smoke tests:

```bash
/Users/pulemet4iknv/Prog/clear-point-ml-ct/scripts/test_ml_endpoints.sh
```
