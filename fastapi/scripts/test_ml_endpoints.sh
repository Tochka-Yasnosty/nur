#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${ML_BASE_URL:-http://localhost:5055}"
JOB_ID="${ML_JOB_ID:-ml-smoke-$(date +%s)}"
STUDY_ID="${ML_STUDY_ID:-study-smoke-001}"
DICOM_PREFIX="${ML_DICOM_PREFIX:-s3://bucket/studies/study-smoke-001}"
ZIP_URL="${ML_ZIP_URL:-}"
ASYNC_POLL_INTERVAL_SEC="${ML_ASYNC_POLL_INTERVAL_SEC:-2}"
ASYNC_POLL_TIMEOUT_SEC="${ML_ASYNC_POLL_TIMEOUT_SEC:-120}"

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "ERROR: command not found: $1"
    exit 1
  fi
}

need_cmd curl
need_cmd python3

print_section() {
  echo
  echo "============================================================"
  echo "$1"
  echo "============================================================"
}

build_payload() {
  local out_file="$1"
  python3 - "$out_file" "$JOB_ID" "$STUDY_ID" "$DICOM_PREFIX" "$ZIP_URL" <<'PY'
import json
import sys

out_file, job_id, study_id, dicom_prefix, zip_url = sys.argv[1:6]
payload = {
    "jobId": job_id,
    "studyId": study_id,
    "dicomPrefix": dicom_prefix,
    "seriesInstanceUids": ["1.2.840.113619.2.55.3.604688433.100.1"],
    "modules": ["NEURO_STROKE_ALERT"],
    "simulateFailure": False,
    "options": {"profile": "fast", "language": "ru"},
}
if zip_url:
    payload["zipUrl"] = zip_url

with open(out_file, "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)
PY
}

http_get() {
  local url="$1"
  local body_file="$2"
  local code_file="$3"
  curl -sS -o "$body_file" -w "%{http_code}" "$url" >"$code_file"
}

http_post_json() {
  local url="$1"
  local payload_file="$2"
  local body_file="$3"
  local code_file="$4"
  curl -sS -X POST "$url" \
    -H "Content-Type: application/json" \
    -d @"$payload_file" \
    -o "$body_file" \
    -w "%{http_code}" >"$code_file"
}

assert_json_status_in() {
  local body_file="$1"
  shift
  python3 - "$body_file" "$@" <<'PY'
import json
import sys

body_file = sys.argv[1]
expected = set(sys.argv[2:])
with open(body_file, "r", encoding="utf-8") as f:
    data = json.load(f)
status = data.get("status")
if status not in expected:
    print(f"ERROR: unexpected status={status}, expected one of {sorted(expected)}")
    print(json.dumps(data, indent=2, ensure_ascii=False))
    sys.exit(1)
print(f"OK: status={status}")
PY
}

show_json() {
  local body_file="$1"
  python3 - "$body_file" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    print(json.dumps(json.load(f), indent=2, ensure_ascii=False))
PY
}

poll_async_job() {
  local job_id="$1"
  local started_ts
  started_ts="$(date +%s)"
  local deadline=$((started_ts + ASYNC_POLL_TIMEOUT_SEC))

  while true; do
    local now
    now="$(date +%s)"
    if (( now > deadline )); then
      echo "ERROR: async polling timed out after ${ASYNC_POLL_TIMEOUT_SEC}s"
      return 1
    fi

    local body_file="$TMP_DIR/async_poll_body.json"
    local code_file="$TMP_DIR/async_poll_code.txt"
    http_get "$BASE_URL/ml/jobs/$job_id" "$body_file" "$code_file"
    local code
    code="$(cat "$code_file")"
    echo "GET /ml/jobs/$job_id -> HTTP $code"
    show_json "$body_file"

    python3 - "$body_file" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
status = data.get("status")
if status in ("SUCCESS", "FAILED"):
    print("TERMINAL")
    sys.exit(0)
print("NON_TERMINAL")
sys.exit(2)
PY
    rc=$?
    if [[ "$rc" -eq 0 ]]; then
      return 0
    fi

    sleep "$ASYNC_POLL_INTERVAL_SEC"
  done
}

print_section "Prepare payload"
PAYLOAD_FILE="$TMP_DIR/job_payload.json"
build_payload "$PAYLOAD_FILE"
cat "$PAYLOAD_FILE"

print_section "1) Health check"
HEALTH_BODY="$TMP_DIR/health.json"
HEALTH_CODE="$TMP_DIR/health_code.txt"
http_get "$BASE_URL/health" "$HEALTH_BODY" "$HEALTH_CODE"
echo "HTTP $(cat "$HEALTH_CODE")"
show_json "$HEALTH_BODY"

print_section "2) Capabilities"
CAP_BODY="$TMP_DIR/capabilities.json"
CAP_CODE="$TMP_DIR/capabilities_code.txt"
http_get "$BASE_URL/ml/capabilities" "$CAP_BODY" "$CAP_CODE"
echo "HTTP $(cat "$CAP_CODE")"
show_json "$CAP_BODY"

print_section "3) Sync job: POST /ml/jobs?async=false"
SYNC_BODY="$TMP_DIR/sync_job.json"
SYNC_CODE="$TMP_DIR/sync_code.txt"
http_post_json "$BASE_URL/ml/jobs?async=false" "$PAYLOAD_FILE" "$SYNC_BODY" "$SYNC_CODE"
echo "HTTP $(cat "$SYNC_CODE")"
show_json "$SYNC_BODY"
assert_json_status_in "$SYNC_BODY" "SUCCESS" "FAILED"

print_section "4) Async job: POST /ml/jobs?async=true and poll"
ASYNC_JOB_ID="${JOB_ID}-async"
python3 - "$PAYLOAD_FILE" "$ASYNC_JOB_ID" <<'PY'
import json
import sys
payload_path, async_job_id = sys.argv[1:3]
with open(payload_path, "r", encoding="utf-8") as f:
    payload = json.load(f)
payload["jobId"] = async_job_id
with open(payload_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, ensure_ascii=False)
PY

ASYNC_BODY="$TMP_DIR/async_submit.json"
ASYNC_CODE="$TMP_DIR/async_submit_code.txt"
http_post_json "$BASE_URL/ml/jobs?async=true" "$PAYLOAD_FILE" "$ASYNC_BODY" "$ASYNC_CODE"
echo "HTTP $(cat "$ASYNC_CODE")"
show_json "$ASYNC_BODY"
assert_json_status_in "$ASYNC_BODY" "PENDING" "RUNNING" "SUCCESS" "FAILED"
poll_async_job "$ASYNC_JOB_ID"

print_section "5) Negative case: simulated failure"
FAIL_JOB_ID="${JOB_ID}-fail"
python3 - "$PAYLOAD_FILE" "$FAIL_JOB_ID" <<'PY'
import json
import sys
payload_path, fail_job_id = sys.argv[1:3]
with open(payload_path, "r", encoding="utf-8") as f:
    payload = json.load(f)
payload["jobId"] = fail_job_id
payload["simulateFailure"] = True
with open(payload_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, ensure_ascii=False)
PY

FAIL_BODY="$TMP_DIR/fail_submit.json"
FAIL_CODE="$TMP_DIR/fail_submit_code.txt"
http_post_json "$BASE_URL/ml/jobs?async=false" "$PAYLOAD_FILE" "$FAIL_BODY" "$FAIL_CODE"
echo "HTTP $(cat "$FAIL_CODE")"
show_json "$FAIL_BODY"
assert_json_status_in "$FAIL_BODY" "FAILED"

print_section "Done"
echo "Smoke tests completed against $BASE_URL"
