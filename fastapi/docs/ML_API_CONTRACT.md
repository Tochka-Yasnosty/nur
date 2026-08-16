# ML API Contract v1 (Source of Truth)

Date: 2026-02-10
Service: `clear-point-ml-ct`
Scope: inference API for CT gatekeeper model

This document is the authoritative backend-interop contract for ML v1.

## 1. Endpoints

- `POST /ml/jobs`
- `GET /ml/jobs/{jobId}` (async mode)
- `GET /health`
- `GET /ml/capabilities`

`POST /ml/conclusions` is out of scope for production ML v1.

## 2. Job creation: `POST /ml/jobs`

### 2.1 Query parameters

- `async` (`true|false`, default: `false`)
- `input` (`auto|s3|zip`, default: `auto`)
- `features` (comma-separated: `text,findings,metrics`; default: all enabled)
- `threshold` (float in range `[0,1]`, optional)
- `top_k` (integer `>=1`, optional)

Priority on conflicts: feature flags (server safety) -> request params.

### 2.2 Request body

```json
{
  "jobId": "ml-uuid",
  "studyId": "study-uuid",
  "dicomPrefix": "s3://bucket/studies/study-uuid",
  "zipUrl": "https://...optional...",
  "seriesInstanceUids": ["1.2.3..."],
  "modules": ["NEURO_STROKE_ALERT"],
  "simulateFailure": false,
  "options": {
    "profile": "fast",
    "language": "ru"
  }
}
```

Notes:
- `dicomPrefix` is the preferred source.
- `zipUrl` is fallback/compat and optional.
- `seriesInstanceUids`, `modules`, `options` are optional.
- `simulateFailure=true` is test-only and should return deterministic failure.

### 2.3 Sync success response (`async=false`)

```json
{
  "jobId": "ml-uuid",
  "studyId": "study-uuid",
  "status": "SUCCESS",
  "textAnalysis": "...",
  "findings": [
    {
      "label": "Pathology",
      "confidence": 0.83,
      "location": "N/A"
    }
  ],
  "segmentation": null,
  "report": null,
  "metrics": {
    "probability": 0.83,
    "threshold": 0.5,
    "predictedClass": "PATHOLOGY"
  },
  "modules": ["NEURO_STROKE_ALERT"],
  "createdAt": "2026-02-10T16:00:00Z",
  "completedAt": "2026-02-10T16:00:03Z"
}
```

### 2.4 Sync failed response (`async=false`)

```json
{
  "jobId": "ml-uuid",
  "studyId": "study-uuid",
  "status": "FAILED",
  "error": "input data source unavailable",
  "createdAt": "2026-02-10T16:00:00Z",
  "completedAt": "2026-02-10T16:00:01Z"
}
```

### 2.5 Async accepted response (`async=true`)

HTTP status: `202 Accepted`

```json
{
  "jobId": "ml-uuid",
  "studyId": "study-uuid",
  "status": "PENDING",
  "createdAt": "2026-02-10T16:00:00Z"
}
```

## 3. Job status: `GET /ml/jobs/{jobId}`

### 3.1 In progress

```json
{
  "jobId": "ml-uuid",
  "studyId": "study-uuid",
  "status": "PENDING",
  "createdAt": "2026-02-10T16:00:00Z"
}
```

or

```json
{
  "jobId": "ml-uuid",
  "studyId": "study-uuid",
  "status": "RUNNING",
  "createdAt": "2026-02-10T16:00:00Z"
}
```

### 3.2 Completed

```json
{
  "jobId": "ml-uuid",
  "studyId": "study-uuid",
  "status": "SUCCESS",
  "result": {
    "jobId": "ml-uuid",
    "studyId": "study-uuid",
    "status": "SUCCESS",
    "textAnalysis": "...",
    "findings": [
      {
        "label": "Pathology",
        "confidence": 0.83,
        "location": "N/A"
      }
    ],
    "segmentation": null,
    "report": null,
    "metrics": {
      "probability": 0.83,
      "threshold": 0.5,
      "predictedClass": "PATHOLOGY"
    },
    "modules": ["NEURO_STROKE_ALERT"],
    "createdAt": "2026-02-10T16:00:00Z",
    "completedAt": "2026-02-10T16:00:03Z"
  },
  "createdAt": "2026-02-10T16:00:00Z",
  "completedAt": "2026-02-10T16:00:03Z"
}
```

### 3.3 Failed

```json
{
  "jobId": "ml-uuid",
  "studyId": "study-uuid",
  "status": "FAILED",
  "error": "input data source unavailable",
  "createdAt": "2026-02-10T16:00:00Z",
  "completedAt": "2026-02-10T16:00:01Z"
}
```

### 3.4 Not found

HTTP status: `404 Not Found`

```json
{
  "jobId": "ml-uuid",
  "status": "NOT_FOUND",
  "error": "job not found"
}
```

## 4. Health and capabilities

### 4.1 `GET /health`

```json
{
  "status": "ok",
  "service": "ml-gatekeeper",
  "modelLoaded": true
}
```

### 4.2 `GET /ml/capabilities`

```json
{
  "supports": {
    "sync": true,
    "async": true,
    "inputS3": true,
    "inputZip": true,
    "segmentation": false,
    "report": false,
    "conclusions": false
  },
  "defaults": {
    "threshold": 0.5,
    "top_k": 3,
    "features": ["text", "findings", "metrics"]
  }
}
```

## 5. Feature flags (env)

- `ML_ENABLE_SYNC=true`
- `ML_ENABLE_ASYNC=true`
- `ML_ENABLE_INPUT_S3=true`
- `ML_ENABLE_INPUT_ZIP=true`
- `ML_ENABLE_TEXT=true`
- `ML_ENABLE_FINDINGS=true`
- `ML_ENABLE_METRICS=true`
- `ML_ENABLE_SEGMENTATION=false`
- `ML_ENABLE_REPORT=false`
- `ML_REQUIRE_SUPPORTED_MODULE=true`
- `ML_DEFAULT_THRESHOLD=0.5`
- `ML_DEFAULT_TOP_K=3`
- `ML_MODEL_PATH=/.../best_model.pth`

## 6. Error model

### 6.1 Validation error

HTTP status: `400 Bad Request`

```json
{
  "status": "FAILED",
  "error": "validation_error",
  "details": [
    "jobId is required",
    "threshold must be in [0,1]"
  ]
}
```

### 6.2 Feature disabled

HTTP status: `409 Conflict`

```json
{
  "status": "FAILED",
  "error": "feature_disabled",
  "details": [
    "async mode is disabled by ML_ENABLE_ASYNC=false"
  ]
}
```

### 6.3 Internal processing failure

HTTP status: `200` (sync endpoint contract), body status is `FAILED`.

```json
{
  "jobId": "ml-uuid",
  "studyId": "study-uuid",
  "status": "FAILED",
  "error": "inference failed",
  "createdAt": "2026-02-10T16:00:00Z",
  "completedAt": "2026-02-10T16:00:01Z"
}
```

No stack trace is returned in API response.

## 7. Idempotency and states

- Idempotency key: `jobId`.
- Repeated `POST /ml/jobs` with same `jobId` must not create duplicate work.
- States: `PENDING -> RUNNING -> SUCCESS|FAILED`.

## 8. v1 non-goals

- No DICOM SEG generation.
- No DICOM SR generation.
- No production `POST /ml/conclusions`.

## 9. Contract evolution rule

If interop changes:
1. update `/Users/pulemet4iknv/Prog/clear-point-ml-ct/AGENTS.md`,
2. update this contract file,
3. update endpoint test scripts and backend integration.
