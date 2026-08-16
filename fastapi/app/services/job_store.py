import asyncio

from app.domain.schemas import JobRecord, JobStatus, utc_now


class InMemoryJobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._lock = asyncio.Lock()

    async def get(self, job_id: str) -> JobRecord | None:
        async with self._lock:
            return self._jobs.get(job_id)

    async def create_if_missing(self, job_id: str, study_id: str) -> tuple[JobRecord, bool]:
        async with self._lock:
            existing = self._jobs.get(job_id)
            if existing:
                return existing, False

            record = JobRecord(
                job_id=job_id,
                study_id=study_id,
                status=JobStatus.PENDING,
                created_at=utc_now(),
            )
            self._jobs[job_id] = record
            return record, True

    async def mark_running(self, job_id: str) -> JobRecord:
        async with self._lock:
            record = self._jobs[job_id]
            record.status = JobStatus.RUNNING
            self._jobs[job_id] = record
            return record

    async def mark_success(self, job_id: str, result, completed_at) -> JobRecord:
        async with self._lock:
            record = self._jobs[job_id]
            record.status = JobStatus.SUCCESS
            record.result = result
            record.error = None
            record.completed_at = completed_at
            self._jobs[job_id] = record
            return record

    async def mark_failed(self, job_id: str, error_message: str, completed_at) -> JobRecord:
        async with self._lock:
            record = self._jobs[job_id]
            record.status = JobStatus.FAILED
            record.error = error_message
            record.completed_at = completed_at
            self._jobs[job_id] = record
            return record
