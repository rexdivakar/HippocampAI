"""Background tasks for automatic memory maintenance."""

import asyncio
import logging
import os
import socket
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from hippocampai.services.memory_service import MemoryManagementService

logger = logging.getLogger(__name__)


class BackgroundTaskManager:
    """
    Manager for background maintenance tasks.

    Handles:
    - Automatic deduplication
    - Automatic consolidation
    - Memory expiration
    - Cache cleanup
    - Prospective memory time-based evaluation
    """

    def __init__(
        self,
        service: MemoryManagementService,
        dedup_interval_hours: int = 24,
        consolidation_interval_hours: int = 168,  # 7 days
        expiration_interval_hours: int = 1,
        auto_dedup_enabled: bool = True,
        auto_consolidation_enabled: bool = False,  # Off by default
        dedup_threshold: float = 0.88,
        consolidation_threshold: float = 0.85,
        prospective_manager: Optional[Any] = None,
        prospective_eval_interval_seconds: int = 60,
        trigger_manager: Optional[Any] = None,
        job_queue: Optional[Any] = None,
        job_poll_seconds: float = 1.0,
        worker_id: Optional[str] = None,
        lease_seconds: float = 300.0,
        heartbeat_interval_seconds: Optional[float] = None,
        max_concurrent_jobs: int = 1,
        lease_recovery_interval_seconds: float = 30.0,
        reconciliation_interval_seconds: int = 300,
        retention_policy_interval_seconds: int = 3600,
        job_retention_days: int = 30,
        job_prune_interval_seconds: int = 86400,
        mutation_retention_days: int = 30,
        tombstone_retention_days: int = 0,
        mutation_prune_interval_seconds: int = 86400,
    ):
        """
        Initialize background task manager.

        Args:
            service: Memory management service
            dedup_interval_hours: Hours between dedup runs
            consolidation_interval_hours: Hours between consolidation runs
            expiration_interval_hours: Hours between expiration runs
            auto_dedup_enabled: Whether to run automatic deduplication
            auto_consolidation_enabled: Whether to run automatic consolidation
            dedup_threshold: Similarity threshold for deduplication
            consolidation_threshold: Similarity threshold for consolidation
        """
        self.service = service
        self.dedup_interval_hours = dedup_interval_hours
        self.consolidation_interval_hours = consolidation_interval_hours
        self.expiration_interval_hours = expiration_interval_hours
        self.auto_dedup_enabled = auto_dedup_enabled
        self.auto_consolidation_enabled = auto_consolidation_enabled
        self.dedup_threshold = dedup_threshold
        self.consolidation_threshold = consolidation_threshold
        self.prospective_manager = prospective_manager
        self.prospective_eval_interval_seconds = prospective_eval_interval_seconds
        self.trigger_manager = trigger_manager
        self.job_queue = job_queue
        self.job_poll_seconds = max(0.05, float(job_poll_seconds))
        self.worker_id = worker_id or (
            f"worker-{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        )
        self.lease_seconds = max(1.0, float(lease_seconds))
        if heartbeat_interval_seconds is None:
            heartbeat_interval_seconds = min(max(0.05, self.lease_seconds / 3.0), 30.0)
        self.heartbeat_interval_seconds = max(0.05, float(heartbeat_interval_seconds))
        self.max_concurrent_jobs = max(1, int(max_concurrent_jobs))
        self.lease_recovery_interval_seconds = max(1.0, float(lease_recovery_interval_seconds))
        self._last_lease_recovery_monotonic = time.monotonic()
        self._last_lease_recovery_at: Optional[str] = None
        self.reconciliation_interval_seconds = max(1, int(reconciliation_interval_seconds))
        self.retention_policy_interval_seconds = max(1, int(retention_policy_interval_seconds))
        self.job_retention_days = max(1, int(job_retention_days))
        self.job_prune_interval_seconds = max(1, int(job_prune_interval_seconds))
        self.mutation_retention_days = max(0, int(mutation_retention_days))
        self.tombstone_retention_days = max(0, int(tombstone_retention_days))
        self.mutation_prune_interval_seconds = max(1, int(mutation_prune_interval_seconds))

        self._tasks: list[asyncio.Task] = []
        self._worker_task: Optional[asyncio.Task] = None
        self._active_jobs: set[str] = set()
        self._running = False

    async def start(self) -> None:
        """Start all background tasks (durable SQLite queue or legacy in-process loops)."""
        if self._running:
            logger.warning("Background tasks already running")
            return

        self._running = True
        logger.info("Starting background tasks...")

        if self.job_queue is not None:
            await self.job_queue.connect()
            recovered = await self.recover_expired_leases()
            if recovered:
                logger.info("Recovered %d interrupted background job(s)", recovered)
            await self._register_recurring_jobs()
            self._worker_task = asyncio.create_task(self._durable_worker_loop())
            self._tasks.append(self._worker_task)
            logger.info("Started durable SQLite background job worker")
            return

        # Start expiration task (always enabled)
        self._tasks.append(asyncio.create_task(self._expiration_loop()))

        # Start deduplication task if enabled
        if self.auto_dedup_enabled:
            self._tasks.append(asyncio.create_task(self._deduplication_loop()))

        # Start consolidation task if enabled
        if self.auto_consolidation_enabled:
            self._tasks.append(asyncio.create_task(self._consolidation_loop()))

        # Start prospective memory evaluation loop if manager provided
        if self.prospective_manager is not None:
            self._tasks.append(asyncio.create_task(self._prospective_evaluation_loop()))

        logger.info(f"Started {len(self._tasks)} background tasks")

    async def recover_expired_leases(self) -> int:
        """Requeue only leases that expired, for crash recovery across workers."""
        if self.job_queue is None:
            return 0
        if hasattr(self.job_queue, "recover_expired_leases"):
            recovered = int(await self.job_queue.recover_expired_leases() or 0)
        else:
            recovered = int(await self.job_queue.recover_stale_running() or 0)
        self._last_lease_recovery_monotonic = time.monotonic()
        self._last_lease_recovery_at = datetime.now(timezone.utc).isoformat()
        return recovered

    async def _maybe_recover_expired_leases(self) -> None:
        """Periodically recover crashed workers' expired leases during normal polling."""
        elapsed = time.monotonic() - self._last_lease_recovery_monotonic
        if elapsed < self.lease_recovery_interval_seconds:
            return
        try:
            recovered = await self.recover_expired_leases()
            if recovered:
                logger.info(
                    "Recovered %d expired background job lease(s) (worker=%s)",
                    recovered,
                    self.worker_id,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._last_lease_recovery_monotonic = time.monotonic()
            logger.warning("Periodic expired lease recovery failed: %s", exc)

    async def _register_recurring_jobs(self) -> None:
        """Register/refresh durable recurring schedules in the SQLite queue."""
        if self.job_queue is None:
            return
        registration = [
            (
                "maintenance:expiration",
                "expire_memories",
                max(1, int(self.expiration_interval_hours * 3600)),
                True,
            ),
            (
                "maintenance:deduplication",
                "deduplication",
                max(1, int(self.dedup_interval_hours * 3600)),
                self.auto_dedup_enabled,
            ),
            (
                "maintenance:consolidation",
                "consolidation",
                max(1, int(self.consolidation_interval_hours * 3600)),
                self.auto_consolidation_enabled,
            ),
            (
                "maintenance:prospective",
                "prospective_evaluation",
                max(1, int(self.prospective_eval_interval_seconds)),
                self.prospective_manager is not None,
            ),
            (
                "maintenance:reconciliation",
                "reconcile_mutations",
                self.reconciliation_interval_seconds,
                self._reconciliation_enabled(),
            ),
            (
                "maintenance:retention",
                "retention_policies",
                self.retention_policy_interval_seconds,
                callable(getattr(self.service, "apply_retention_policies", None)),
            ),
            (
                "maintenance:prune_jobs",
                "prune_jobs",
                self.job_prune_interval_seconds,
                callable(getattr(self.job_queue, "prune_terminal_jobs", None)),
            ),
            (
                "maintenance:prune_consistency",
                "prune_consistency",
                self.mutation_prune_interval_seconds,
                callable(getattr(self.service, "prune_consistency_history", None))
                or self._reconciliation_enabled(),
            ),
        ]
        for job_key, job_type, interval, enabled in registration:
            if enabled:
                await self.job_queue.upsert_recurring(
                    job_key=job_key,
                    job_type=job_type,
                    interval_seconds=interval,
                    payload={},
                )
            else:
                await self.job_queue.deactivate_recurring(job_key)

    def _reconciliation_enabled(self) -> bool:
        """Whether the configured service has durable mutation coordination enabled."""
        checker = getattr(self.service, "consistency_status", None)
        if callable(checker):
            try:
                return bool(checker().get("enabled"))
            except Exception:  # noqa: BLE001
                logger.warning("Could not inspect mutation consistency status", exc_info=True)
                return False
        return callable(getattr(self.service, "reconcile_pending_mutations", None))

    async def stop(self) -> None:
        """Stop all background tasks."""
        if not self._running:
            return

        self._running = False
        logger.info("Stopping background tasks...")

        # Cancel all tasks
        for task in self._tasks:
            task.cancel()

        # Wait for cancellation
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        logger.info("Background tasks stopped")

    async def _execute_durable_job(self, job_type: str, payload: dict[str, Any]) -> Any:
        if job_type == "expire_memories":
            expired = await self.service.expire_memories()
            return {"expired": expired}
        if job_type == "deduplication":
            logger.info(
                "Durable deduplication job: automatic per-user deduplication is not "
                "configured; use /v1/background/dedup/trigger for a specific user."
            )
            return {"status": "skipped", "reason": "per-user_execution_required"}
        if job_type == "consolidation":
            logger.info(
                "Durable consolidation job: automatic per-user consolidation is not "
                "configured; use /v1/background/consolidate/trigger for a specific user."
            )
            return {"status": "skipped", "reason": "per-user_execution_required"}
        if job_type == "prospective_evaluation":
            return await self._run_prospective_evaluation()
        if job_type == "reconcile_mutations":
            reconcile_fn = getattr(self.service, "reconcile_pending_mutations", None)
            if not callable(reconcile_fn):
                raise ValueError("Mutation reconciliation is not available on this service")
            limit = max(1, min(int(payload.get("limit", 100)), 1000))
            result = await reconcile_fn(limit=limit)
            if payload.get("purge_orphans"):
                orphan_fn = getattr(self.service, "reconcile_orphan_memories", None)
                if callable(orphan_fn):
                    result["orphans"] = orphan_fn(
                        user_id=payload.get("user_id"),
                        limit=max(1, min(int(payload.get("orphan_limit", 10000)), 100000)),
                    )
            return result
        if job_type == "retention_policies":
            apply_fn = getattr(self.service, "apply_retention_policies", None)
            if not callable(apply_fn):
                raise ValueError("Retention policy execution is not available on this service")
            return await apply_fn(
                user_id=payload.get("user_id"),
                dry_run=bool(payload.get("dry_run", False)),
            )
        if job_type == "prune_jobs":
            prune_fn = getattr(self.job_queue, "prune_terminal_jobs", None)
            if not callable(prune_fn):
                raise ValueError("Durable job pruning is not available on this queue")
            days = max(1, int(payload.get("retention_days", self.job_retention_days)))
            pruned = await prune_fn(older_than_seconds=days * 86400)
            return {"pruned": pruned, "retention_days": days}
        if job_type == "prune_consistency":
            prune_fn = getattr(self.service, "prune_consistency_history", None)
            if not callable(prune_fn):
                raise ValueError("Consistency history pruning is not available")
            op_days = max(
                0, int(payload.get("operations_older_than_days", self.mutation_retention_days))
            )
            tomb_days = max(
                0, int(payload.get("tombstones_older_than_days", self.tombstone_retention_days))
            )
            return prune_fn(
                operations_older_than_days=op_days,
                tombstones_older_than_days=tomb_days,
            )
        raise ValueError(f"Unknown durable job type: {job_type}")

    def _lease_kwargs(self, job: Any) -> dict[str, Any]:
        """Return lease fencing kwargs when the queue supports lease-aware operations."""
        token = getattr(job, "fencing_token", None)
        if token is None or not hasattr(self.job_queue, "heartbeat"):
            return {}
        return {"worker_id": self.worker_id, "fencing_token": int(token)}

    async def _run_job_with_heartbeat(self, job: Any) -> tuple[Any, bool]:
        """Execute a job while refreshing its lease; returns (result, lease_lost)."""
        lease_kwargs = self._lease_kwargs(job)
        job_queue = self.job_queue
        if job_queue is None:
            raise RuntimeError("Durable job queue is not configured")
        exec_task = asyncio.create_task(self._execute_durable_job(job.job_type, job.payload))
        if not lease_kwargs:
            try:
                return await exec_task, False
            except asyncio.CancelledError:
                exec_task.cancel()
                await asyncio.gather(exec_task, return_exceptions=True)
                raise

        try:
            while True:
                done, _ = await asyncio.wait({exec_task}, timeout=self.heartbeat_interval_seconds)
                if done:
                    return exec_task.result(), False
                heartbeat = await job_queue.heartbeat(
                    job.id,
                    worker_id=lease_kwargs["worker_id"],
                    fencing_token=lease_kwargs["fencing_token"],
                    lease_seconds=self.lease_seconds,
                )
                if heartbeat is None:
                    logger.warning(
                        "Lost lease for durable job %s (token=%s); cancelling execution",
                        job.id,
                        lease_kwargs["fencing_token"],
                    )
                    exec_task.cancel()
                    await asyncio.gather(exec_task, return_exceptions=True)
                    return None, True
        except asyncio.CancelledError:
            exec_task.cancel()
            await asyncio.gather(exec_task, return_exceptions=True)
            raise

    async def _durable_one(self, job: Any) -> dict[str, Any]:
        lease_kwargs = self._lease_kwargs(job)
        job_queue = self.job_queue
        if job_queue is None:
            raise RuntimeError("Durable job queue is not configured")
        self._active_jobs.add(job.id)
        try:
            try:
                result, lease_lost = await self._run_job_with_heartbeat(job)
            except asyncio.CancelledError:
                if lease_kwargs and hasattr(job_queue, "release_lease"):
                    try:
                        await asyncio.shield(job_queue.release_lease(job.id, **lease_kwargs))
                    except Exception as release_exc:  # noqa: BLE001
                        logger.warning(
                            "Could not release lease for durable job %s: %s",
                            job.id,
                            release_exc,
                        )
                raise
            except Exception as exc:  # noqa: BLE001
                logger.error("Durable job %s (%s) failed: %s", job.id, job.job_type, exc)
                await job_queue.fail(job.id, str(exc), **lease_kwargs)
                updated = await job_queue.get_job(job.id)
                return updated.to_dict() if updated else {"id": job.id, "status": "failed"}
            if lease_lost:
                current = await job_queue.get_job(job.id)
                if current is not None:
                    return current.to_dict()
                return {"id": job.id, "status": "lease_lost"}
            updated = await job_queue.complete(job.id, result, **lease_kwargs)
            if updated is None:
                logger.warning(
                    "Stale fencing token for durable job %s; completion discarded", job.id
                )
                current = await job_queue.get_job(job.id)
                if current is not None:
                    return current.to_dict()
                return {"id": job.id, "status": "lease_lost"}
            return updated.to_dict()
        finally:
            self._active_jobs.discard(job.id)

    async def run_due_jobs(
        self, limit: int = 100, now: Optional[Any] = None
    ) -> list[dict[str, Any]]:
        """Execute due durable jobs synchronously (useful for tests/maintenance)."""
        if self.job_queue is None:
            return []
        processed: list[dict[str, Any]] = []
        for _ in range(max(0, limit)):
            job = await self.job_queue.claim_next(
                now=now,
                worker_id=self.worker_id,
                lease_seconds=self.lease_seconds,
            )
            if job is None:
                break
            processed.append(await self._durable_one(job))
        return processed

    async def _durable_worker_loop(self) -> None:
        logger.info(
            "Durable background job loop started (worker=%s, poll=%.2fs, concurrency=%d)",
            self.worker_id,
            self.job_poll_seconds,
            self.max_concurrent_jobs,
        )
        active: set[asyncio.Task] = set()
        try:
            while self._running:
                try:
                    if self.job_queue is None:
                        return
                    for finished in [task for task in active if task.done()]:
                        active.discard(finished)
                        if not finished.cancelled():
                            exc = finished.exception()
                            if exc is not None:  # pragma: no cover - defensive logging
                                logger.error("Durable job task failed: %s", exc)
                    await self._maybe_recover_expired_leases()
                    if len(active) >= self.max_concurrent_jobs:
                        await asyncio.wait(
                            active,
                            timeout=self.job_poll_seconds,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        continue
                    job = await self.job_queue.claim_next(
                        worker_id=self.worker_id,
                        lease_seconds=self.lease_seconds,
                    )
                    if job is None:
                        if active:
                            await asyncio.wait(
                                active,
                                timeout=self.job_poll_seconds,
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                        else:
                            await asyncio.sleep(self.job_poll_seconds)
                        continue
                    active.add(asyncio.create_task(self._durable_one(job)))
                except asyncio.CancelledError:
                    logger.info("Durable background job loop cancelled")
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.error("Durable background job loop error: %s", exc, exc_info=True)
                    await asyncio.sleep(min(5.0, self.job_poll_seconds))
        finally:
            for task in active:
                task.cancel()
            if active:
                await asyncio.gather(*active, return_exceptions=True)

    async def _expiration_loop(self) -> None:
        """Periodic task to expire old memories."""
        logger.info(f"Expiration task started (interval: {self.expiration_interval_hours}h)")

        while self._running:
            try:
                # Wait for interval
                await asyncio.sleep(self.expiration_interval_hours * 3600)

                logger.info("Running memory expiration...")
                expired_count = await self.service.expire_memories()
                logger.info(f"Expired {expired_count} memories")

            except asyncio.CancelledError:
                logger.info("Expiration task cancelled")
                break
            except Exception as e:
                logger.error(f"Error in expiration task: {e}", exc_info=True)
                # Continue running despite errors
                await asyncio.sleep(60)  # Wait a minute before retrying

    async def _deduplication_loop(self) -> None:
        """Periodic task to deduplicate memories."""
        logger.info(f"Deduplication task started (interval: {self.dedup_interval_hours}h)")

        while self._running:
            try:
                # Wait for interval
                await asyncio.sleep(self.dedup_interval_hours * 3600)

                logger.info("Running automatic deduplication...")

                # Get all unique users (this is expensive, consider caching)
                # For now, we'll just log that dedup is available per-user
                logger.info(
                    "Automatic deduplication requires per-user execution. "
                    "Use the /v1/memories/deduplicate endpoint for specific users."
                )

                # If you have a user list, you could iterate:
                # for user_id in get_active_users():
                #     result = await self.service.deduplicate_user_memories(
                #         user_id=user_id, dry_run=False
                #     )
                #     logger.info(f"Deduplicated user {user_id}: {result}")

            except asyncio.CancelledError:
                logger.info("Deduplication task cancelled")
                break
            except Exception as e:
                logger.error(f"Error in deduplication task: {e}", exc_info=True)
                await asyncio.sleep(60)

    async def _consolidation_loop(self) -> None:
        """Periodic task to consolidate similar memories."""
        logger.info(f"Consolidation task started (interval: {self.consolidation_interval_hours}h)")

        while self._running:
            try:
                # Wait for interval
                await asyncio.sleep(self.consolidation_interval_hours * 3600)

                logger.info("Running automatic consolidation...")

                # Similar to deduplication, requires per-user execution
                logger.info(
                    "Automatic consolidation requires per-user execution. "
                    "Use the /v1/memories/consolidate endpoint for specific users."
                )

            except asyncio.CancelledError:
                logger.info("Consolidation task cancelled")
                break
            except Exception as e:
                logger.error(f"Error in consolidation task: {e}", exc_info=True)
                await asyncio.sleep(60)

    async def trigger_deduplication(self, user_id: str, dry_run: bool = False) -> dict[str, Any]:
        """
        Manually trigger deduplication for a user.

        Args:
            user_id: User to deduplicate
            dry_run: Whether to only analyze without making changes
        """
        logger.info(f"Triggering deduplication for user {user_id} (dry_run={dry_run})")
        result: dict[str, Any] = await self.service.deduplicate_user_memories(
            user_id=user_id, dry_run=dry_run
        )
        return result

    async def trigger_consolidation(
        self, user_id: str, dry_run: bool = False, threshold: Optional[float] = None
    ) -> dict[str, Any]:
        """
        Manually trigger consolidation for a user.

        Args:
            user_id: User to consolidate
            dry_run: Whether to only analyze without making changes
            threshold: Optional custom similarity threshold
        """
        threshold = threshold or self.consolidation_threshold
        logger.info(
            f"Triggering consolidation for user {user_id} (dry_run={dry_run}, threshold={threshold})"
        )
        result: dict[str, Any] = await self.service.consolidate_memories(
            user_id=user_id, dry_run=dry_run, similarity_threshold=threshold
        )
        return result

    async def _run_prospective_evaluation(self) -> dict[str, Any]:
        if self.prospective_manager is None:
            return {"status": "disabled", "triggered": 0, "expired": 0}
        triggered = self.prospective_manager.evaluate_time_triggers()
        if triggered:
            logger.info("Prospective evaluation: %d time-based intent(s) fired", len(triggered))
            if self.trigger_manager is not None:
                from hippocampai.triggers.trigger_manager import TriggerEvent

                for intent in triggered:
                    try:
                        self.trigger_manager.evaluate_triggers(
                            event=TriggerEvent.ON_PROSPECTIVE_TRIGGER,
                            memory_data={
                                "id": intent.id,
                                "text": intent.intent_text,
                                "type": "prospective",
                                "intent_id": intent.id,
                                "action_description": intent.action_description,
                                "priority": intent.priority,
                            },
                            user_id=intent.user_id,
                        )
                    except Exception as te:  # noqa: BLE001
                        logger.warning("Trigger evaluation failed for intent %s: %s", intent.id, te)
        expired = self.prospective_manager.expire_stale_intents()
        if expired:
            logger.info("Prospective evaluation: expired %d stale intent(s)", expired)
        return {"triggered": len(triggered), "expired": expired}

    async def _prospective_evaluation_loop(self) -> None:
        """Periodic task to evaluate time-based prospective intents."""
        interval = self.prospective_eval_interval_seconds
        logger.info(f"Prospective evaluation task started (interval: {interval}s)")

        while self._running:
            try:
                await asyncio.sleep(interval)

                if self.prospective_manager is None:
                    continue

                triggered = self.prospective_manager.evaluate_time_triggers()
                if triggered:
                    logger.info(
                        f"Prospective evaluation: {len(triggered)} time-based intent(s) fired"
                    )

                    # Fire through trigger system if available
                    if self.trigger_manager is not None:
                        from hippocampai.triggers.trigger_manager import TriggerEvent

                        for intent in triggered:
                            try:
                                self.trigger_manager.evaluate_triggers(
                                    event=TriggerEvent.ON_PROSPECTIVE_TRIGGER,
                                    memory_data={
                                        "id": intent.id,
                                        "text": intent.intent_text,
                                        "type": "prospective",
                                        "intent_id": intent.id,
                                        "action_description": intent.action_description,
                                        "priority": intent.priority,
                                    },
                                    user_id=intent.user_id,
                                )
                            except Exception as te:
                                logger.warning(
                                    f"Trigger evaluation failed for intent {intent.id}: {te}"
                                )

                # Also expire stale intents periodically
                expired = self.prospective_manager.expire_stale_intents()
                if expired:
                    logger.info(f"Prospective evaluation: expired {expired} stale intent(s)")

            except asyncio.CancelledError:
                logger.info("Prospective evaluation task cancelled")
                break
            except Exception as e:
                logger.error(f"Error in prospective evaluation task: {e}", exc_info=True)
                await asyncio.sleep(10)

    def get_status(self) -> dict:
        """Get status of background tasks."""
        return {
            "running": self._running,
            "active_tasks": len([t for t in self._tasks if not t.done()]),
            "total_tasks": len(self._tasks),
            "durable_jobs": self.job_queue is not None,
            "config": {
                "dedup_interval_hours": self.dedup_interval_hours,
                "consolidation_interval_hours": self.consolidation_interval_hours,
                "expiration_interval_hours": self.expiration_interval_hours,
                "auto_dedup_enabled": self.auto_dedup_enabled,
                "auto_consolidation_enabled": self.auto_consolidation_enabled,
                "dedup_threshold": self.dedup_threshold,
                "consolidation_threshold": self.consolidation_threshold,
                "prospective_eval_interval_seconds": self.prospective_eval_interval_seconds,
                "prospective_enabled": self.prospective_manager is not None,
                "durable_jobs": self.job_queue is not None,
                "job_poll_seconds": self.job_poll_seconds,
                "worker_id": self.worker_id,
                "lease_seconds": self.lease_seconds,
                "heartbeat_interval_seconds": self.heartbeat_interval_seconds,
                "max_concurrent_jobs": self.max_concurrent_jobs,
                "lease_recovery_interval_seconds": self.lease_recovery_interval_seconds,
                "last_lease_recovery_at": self._last_lease_recovery_at,
                "reconciliation_interval_seconds": self.reconciliation_interval_seconds,
                "retention_policy_interval_seconds": self.retention_policy_interval_seconds,
                "job_retention_days": self.job_retention_days,
                "job_prune_interval_seconds": self.job_prune_interval_seconds,
                "active_jobs": len(self._active_jobs),
            },
        }

    async def get_status_async(self) -> dict:
        """Status including durable job queue statistics when configured."""
        status = self.get_status()
        if self.job_queue is not None:
            try:
                status["jobs"] = await self.job_queue.stats()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not read durable job stats: %s", exc)
                status["jobs"] = {"error": type(exc).__name__}
        return status
