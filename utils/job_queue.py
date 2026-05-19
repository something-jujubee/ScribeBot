import asyncio
import time
from dataclasses import dataclass, field
from typing import Optional, Any, List

# ─── Job specification ───────────────────────────────────────────────
@dataclass
class JobSpec:
    job_id: str = ""
    source_type: str = ""          # "url_media", "upload", "scan", "webpage"
    chat_id: int = 0
    # ── URL fields ─────────────────────────────────────────────────────
    url: Optional[str] = None
    mode: Optional[str] = None     # "full" | "audio" | "raw"
    is_retry: bool = False
    # ── File fields ────────────────────────────────────────────────────
    local_path: Optional[str] = None
    file_name: Optional[str] = None
    is_video: bool = False
    do_summary: bool = True
    # ── Telegram objects for async status updates ──────────────────────
    status_msg: Optional[Any] = None


# ─── Simple FIFO job queue ───────────────────────────────────────────
class JobQueue:
    """Async-safe job queue backed by asyncio.Queue with a mirror list for inspection."""

    def __init__(self):
        self._q = asyncio.Queue()
        self._items: List[JobSpec] = []  # mirror — active + queued
        self._active: Optional[JobSpec] = None
        self._cancelled_ids: set = set()
        self._counter = 0

    # ── Public API ──────────────────────────────────────────────────────
    def enqueue(self, job: JobSpec) -> int:
        """Add a job. Returns approximate queue depth (position)."""
        self._counter += 1
        job.job_id = f"{int(time.time())}_{self._counter}"
        self._items.append(job)
        self._q.put_nowait(job)
        # position = total items in _items (rough depth, active + queued)
        return len(self._items)

    async def dequeue(self) -> JobSpec:
        """Wait for and return the next non-cancelled job."""
        while True:
            job = await self._q.get()
            if job.job_id in self._cancelled_ids:
                self._cancelled_ids.discard(job.job_id)
                try:
                    self._items.remove(job)
                except ValueError:
                    pass
                self._q.task_done()
                continue
            self._active = job
            return job

    def mark_done(self):
        """Call after a job finishes (success or failure)."""
        if self._active:
            try:
                self._items.remove(self._active)
            except ValueError:
                pass
            self._active = None
            self._q.task_done()

    def cancel_job(self, job_id: str) -> str:
        """
        Cancel a job by ID.
        Returns: "active" | "queued" | "not_found" | "already_cancelled"
        """
        if self._active and self._active.job_id == job_id:
            return "active"
        if job_id in self._cancelled_ids:
            return "already_cancelled"
        for j in self._items:
            if j.job_id == job_id:
                self._cancelled_ids.add(job_id)
                return "queued"
        return "not_found"

    def get_active(self) -> Optional[JobSpec]:
        return self._active

    def get_queued(self) -> List[JobSpec]:
        """Return queued jobs (not active, not cancelled)."""
        return [
            j for j in self._items
            if j is not self._active and j.job_id not in self._cancelled_ids
        ]

    def get_all_jobs_summary(self) -> dict:
        """Helper for /status — returns active + queued summary."""
        active_name = None
        active_id = None
        if self._active:
            active_name = self._active.file_name or self._active.url or "unknown"
            active_id = self._active.job_id

        queued = []
        for idx, j in enumerate(self.get_queued(), 1):
            name = j.file_name or j.url or "unknown"
            queued.append({"pos": idx, "id": j.job_id, "name": name})

        return {
            "active_name": active_name,
            "active_id": active_id,
            "queued": queued,
            "total_queued": len(queued),
        }


# Singleton instance ──────────────────────────────────────────────────
_JOB_QUEUE = JobQueue()


def get_job_queue() -> JobQueue:
    return _JOB_QUEUE
