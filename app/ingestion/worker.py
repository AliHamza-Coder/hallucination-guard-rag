from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy import select

from app.core.logging import get_logger
from app.db.models import Document, Job
from app.ingestion.indexer import Indexer

MAX_ATTEMPTS = 3


class Worker:
    def __init__(
        self,
        session_factory,
        indexer: Indexer,
        poll_s: float = 1.0,
        on_success: Callable[[str], None] | None = None,
    ):
        self.session_factory = session_factory
        self.indexer = indexer
        self.poll_s = poll_s
        self.on_success = on_success
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None
        self.log = get_logger("worker")

    async def start(self) -> None:
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(), name="ingest-worker")

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                ran = await self.run_once()
            except Exception as exc:  # noqa: BLE001
                self.log.error("worker_loop_error", error=str(exc))
                ran = False
            if not ran:
                await asyncio.sleep(self.poll_s)

    async def run_once(self) -> bool:
        claimed = await asyncio.to_thread(self._claim)
        if claimed is None:
            return False
        job_id, document_id = claimed
        try:
            result = await asyncio.to_thread(self.indexer.index_document, document_id)
            await asyncio.to_thread(self._succeed, job_id)
            if self.on_success:
                self.on_success(result.tenant_id)
            self.log.info(
                "ingest_succeeded",
                job_id=job_id,
                document_id=document_id,
                chunks=result.chunks,
                embedded=result.embedded,
            )
        except Exception as exc:  # noqa: BLE001
            await asyncio.to_thread(self._fail, job_id, document_id, str(exc))
            self.log.warning(
                "ingest_failed", job_id=job_id, document_id=document_id, error=str(exc)
            )
        return True

    def _claim(self) -> tuple[str, str] | None:
        with self.session_factory() as session:
            job = session.scalars(
                select(Job)
                .where(Job.status == "queued")
                .order_by(Job.created_at)
                .limit(1)
            ).first()
            if job is None:
                return None
            job.status = "running"
            job.attempts += 1
            job.started_at = datetime.now(UTC)
            session.commit()
            return job.id, job.document_id

    def _succeed(self, job_id: str) -> None:
        with self.session_factory() as session:
            job = session.get(Job, job_id)
            if job:
                job.status = "succeeded"
                job.error = None
                job.finished_at = datetime.now(UTC)
                session.commit()

    def _fail(self, job_id: str, document_id: str, error: str) -> None:
        with self.session_factory() as session:
            job = session.get(Job, job_id)
            if job is None:
                return
            job.error = error[:2000]
            if job.attempts >= MAX_ATTEMPTS:
                job.status = "failed"
                job.finished_at = datetime.now(UTC)
                doc = session.get(Document, document_id)
                if doc:
                    doc.status = "failed"
                    doc.error = error[:2000]
            else:
                job.status = "queued"
            session.commit()
