# Backend TODO for ML v1 alignment

Date: 2026-02-10
Source contract: `/Users/pulemet4iknv/Prog/clear-point-ml-ct/docs/ML_API_CONTRACT.md`

This is the backend adaptation checklist for migration to the production ML service.

## 1. DTO and connector updates

- [ ] Update `MlJobPayload` in backend:
  - [ ] make `zipUrl` optional
  - [ ] add `seriesInstanceUids?: string[]`
  - [ ] add `options?: { profile?: string; language?: string }`
- [ ] Add optional request params in connector `createJob(...)`:
  - [ ] `async`
  - [ ] `input`
  - [ ] `features`
  - [ ] `threshold`
  - [ ] `top_k`
- [ ] Expand response types:
  - [ ] add `metrics` in success response
  - [ ] add async statuses (`PENDING`, `RUNNING`)

## 2. AI pipeline behavior

- [ ] Keep sync flow as default at first rollout (`async=false`).
- [ ] For phase 2, add async polling path using `GET /ml/jobs/{jobId}`.
- [ ] Preserve compatibility for `segmentation`/`report` nullable fields.
- [ ] Ensure failures with ML status `FAILED` map correctly to backend failure handling.

## 3. Configuration and rollout

- [ ] Verify `ML_SERVICE_BASE_URL` points to new ML deployment.
- [ ] Add config switches in backend to control:
  - [ ] sync vs async call mode
  - [ ] query params defaults (`input`, `features`, `threshold`, `top_k`)
- [ ] Rollout plan:
  - [ ] staging sync smoke
  - [ ] staging async smoke
  - [ ] production canary

## 4. `/ml/conclusions` strategy

Production ML v1 does not implement `/ml/conclusions`.

- [ ] Keep conclusions on mock service, OR
- [ ] split base URLs:
  - [ ] `ML_INFERENCE_BASE_URL` for `/ml/jobs`, `/health`, `/ml/capabilities`
  - [ ] `ML_CONCLUSIONS_BASE_URL` for `/ml/conclusions`

Without split, switching base URL to production ML will break conclusions generation.

## 5. Data persistence decisions

- [ ] Decide whether to persist `metrics` in backend DB.
  - [ ] If yes: add Prisma field (e.g., `metrics Json?`) and migration.
  - [ ] If no: keep metrics as transient connector-level data.

## 6. Validation and testing

- [ ] Update backend unit tests for new DTO and statuses.
- [ ] Add integration tests backend -> ML using:
  - [ ] success sync
  - [ ] failed sync
  - [ ] async lifecycle (`PENDING -> RUNNING -> SUCCESS|FAILED`)
- [ ] Add regression test for nullable `zipUrl` when `dicomPrefix` exists.

## 7. Observability and error handling

- [ ] Log correlation fields: `jobId`, `studyId`, mode, input source.
- [ ] Do not log full presigned URLs and sensitive payload fragments.
- [ ] Ensure user-facing errors do not expose stack traces from ML.
