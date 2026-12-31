"""Dependency-injected Web runtime coordinating SQLite store, worker queue, GPU, and updater."""

from __future__ import annotations

import logging
import re
import shutil
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from core.errors import AppError, JobCancelledError, OutputConflictError, classify_job_error
from core.events import AppEvent, EventBus
from core.gpu import (
    DEFAULT_MIN_PHYSICAL_VRAM_MB,
    GpuPoolCoordinator,
    GpuTarget,
    SlotFileLockGuard,
    WorkspaceGpuLock,
    build_gpu_inventory,
    resolve_gpu_backend_preference,
    resolve_gpu_worker_limit,
)
from core.hub import (
    PINNED_LLAMACPP_VERSION,
    check_gguf_ready,
    check_llama_runtime_ready,
    find_local_gguf_safe,
    resolve_gguf_files,
    select_runtime_spec,
    start_llama_runtime_prefetch,
)
from core.media import SUBTITLE_EXTENSIONS
from core.model_updater import AsrModelUpdateManager
from core.mux import (
    VALID_MUX_MODES,
    PreparedMuxTracks,
    acquire_mux_slot,
    check_mux_disk_space,
    compute_mux_output_mkv_path,
    prepare_mux_tracks_from_generation,
    run_mkv_mux,
    validate_mux_inputs,
)
from core.paths import WorkspaceInstanceLock, WorkspacePaths, default_paths, format_byte_size
from core.settings import ConfigSnapshot, SettingsManager
from core.storage import (
    build_storage_protection,
    clean_storage,
    scan_storage,
    validate_cleanup_selection,
)
from core.store import (
    ACTIVE_STATUSES,
    VALID_ON_EXISTS,
    JobStore,
    NewJobRequest,
    compute_output_srt_path,
    compute_unique_output_srt_path,
    plan_batch_outputs,
)
from core.updater import UpdateManager
from pipeline.dispatcher import (
    DispatchSlot,
    JobDispatcher,
    finalize_unhandled_claimed_job,
    safe_release_foreground,
)
from pipeline.prefetch import AudioScheduler, PrefetchCandidate
from pipeline.publisher import (
    build_job_subtitles_payload,
    extract_source_cues_from_archive,
    reexport_from_generation,
)
from pipeline.runner import PipelineRunner
from llm.local_models import (
    DEFAULT_LOCAL_MODEL_FILE,
    DEFAULT_LOCAL_MODEL_REPO,
    collect_local_models,
    preset_for,
)

logger = logging.getLogger(__name__)


class WebRuntime:
    """Single cohesive runtime owned by `app.state.runtime` (no module-global state)."""

    def __init__(
        self,
        paths: WorkspacePaths | None = None,
        settings: SettingsManager | None = None,
        instance_lock: WorkspaceInstanceLock | None = None,
        on_restart_for_update: Callable[[], None] | None = None,
        *,
        start_worker: bool = True,
    ) -> None:
        self.paths = paths or default_paths()
        self.paths.ensure_runtime_dirs()
        self.settings = settings or SettingsManager(self.paths)
        self.instance_lock = instance_lock
        self.event_bus = EventBus()
        self.settings.set_external_change_listener(self._on_settings_external_change)
        init_snap = self.settings.current()
        self.gpu_inventory = build_gpu_inventory(init_snap)
        worker_targets = self.gpu_inventory.worker_targets(8)
        if len(worker_targets) >= 2:
            slot_specs: list[tuple[GpuTarget | None, int, str]] = [
                (target, target.probe_index, f"GPU #{slot_i + 1} ({target.name})")
                for slot_i, target in enumerate(worker_targets)
            ]
        elif len(worker_targets) == 1:
            t0 = worker_targets[0]
            slot_specs = [(t0, t0.probe_index, "")]
        else:
            slot_specs = [(None, 0, "")]

        self.gpu = GpuPoolCoordinator(
            slot_count=len(slot_specs),
            on_change=lambda snap: self.event_bus.publish(
                AppEvent(kind="gpu", extra={"gpu": snap})
            ),
        )
        peer_probe = instance_lock if instance_lock is not None else WorkspaceInstanceLock(self.paths)
        self._peer_probe = peer_probe
        self.store = JobStore(
            self.paths.web_db_path,
            recover_interrupted=peer_probe.active_peer_count() == 0,
        )
        self.prefetch = AudioScheduler(
            self.paths,
            event_bus=self.event_bus,
            candidate_provider=self._prefetch_candidates,
        )
        self._ws_gpu_lock = WorkspaceGpuLock(self.paths)
        self._slot_locks: list[SlotFileLockGuard] = [
            SlotFileLockGuard(self._ws_gpu_lock, target, fallback_slot=slot_idx)
            for slot_idx, (target, _probe_idx, _gpu_label) in enumerate(slot_specs)
        ]
        self._runners: list[PipelineRunner] = [
            PipelineRunner(
                self.paths,
                self.settings,
                self.store,
                gpu=self.gpu.slot(slot_idx),
                event_bus=self.event_bus,
                prefetch_manager=self.prefetch,
                gpu_index=probe_idx,
                gpu_target=target,
                gpu_label=gpu_label,
                slot_lock=self._slot_locks[slot_idx],
                has_peers_fn=self._has_workspace_peers,
            )
            for slot_idx, (target, probe_idx, gpu_label) in enumerate(slot_specs)
        ]
        self.runner = self._runners[0]
        self._dispatch_slots: list[DispatchSlot] = [
            DispatchSlot(
                slot_index=slot_idx,
                runner=self._runners[slot_idx],
                target=slot_specs[slot_idx][0],
                lock_guard=self._slot_locks[slot_idx],
            )
            for slot_idx in range(len(self._runners))
        ]

        self._mutation_lock = threading.RLock()
        self._queue_cv = threading.Condition(self._mutation_lock)
        self._cancel_events: dict[str, threading.Event] = {}
        self._pausing_job_ids: set[str] = set()
        self._active_job_ids: set[str] = set()
        self._resume_after_pause = False
        self._storage_cleaning = False
        self._archive_reads_inflight = 0
        self._storage_seq = 0
        self._storage_last_result: dict[str, Any] | None = None
        self._storage_thread: threading.Thread | None = None
        self._mux_lock = threading.Lock()
        self._mux_active = False
        self._mux_thread: threading.Thread | None = None
        self._mux_cancel_event: threading.Event | None = None
        self._mux_seq = 0
        self._mux_state: dict[str, Any] = {
            "seq": 0,
            "state": "idle",
            "mux_id": "",
            "job_id": "",
            "video_name": "",
            "mode": "",
            "progress": 0.0,
            "output_path": "",
            "output_name": "",
            "track_labels": [],
            "message": "",
            "error": "",
        }
        self.preserved_job_ids: set[str] | None = None
        self._closed = False
        self._shutdown_done = False
        self._local_model_download_lock = threading.Lock()
        self._local_model_download_thread: threading.Thread | None = None
        self._local_model_download_cancel: threading.Event | None = None
        self._local_model_download_state: dict[str, Any] = {
            "active": False,
            "repo": "",
            "filename": "",
            "percent": 0.0,
            "message": "",
            "error": "",
        }

        self.updater = UpdateManager(
            self.paths,
            self.settings,
            self.event_bus,
            can_apply=self._can_start_update,
            on_ready_to_restart=on_restart_for_update,
        )
        self.model_updater = AsrModelUpdateManager(
            self.paths,
            self.settings,
            self.gpu,
            self.event_bus,
            can_apply=self._can_start_update,
            evict_asr_worker=self._evict_all_asr_workers,
        )

        self._dispatcher: JobDispatcher = JobDispatcher(
            self._dispatch_slots,
            get_worker_limit=lambda: resolve_gpu_worker_limit(
                len(self._dispatch_slots), self.settings.current()
            ),
            can_dispatch=self._can_dispatch_next,
            has_pending=self._has_pending_queued_jobs,
            claim_next=self._claim_next_for_slot,
            execute_item=self._execute_claimed_on_slot,
            on_item_done=self._on_dispatched_job_done,
            on_claim_error=self._on_dispatch_claim_error,
            on_slot_isolated=self._on_slot_isolated,
            has_peers=self._has_workspace_peers,
            stop_when_idle=False,
            idle_poll_s=1.0,
            lock_retry_s=0.2,
            thread_name="job-dispatcher",
        )
        if start_worker:
            self._dispatcher.start()

    def start_dispatcher(self) -> threading.Thread:
        return self._dispatcher.start()

    @property
    def _worker_thread(self) -> threading.Thread | None:
        return self._dispatcher.thread

    def _has_workspace_peers(self) -> bool:
        try:
            return self._peer_probe.active_peer_count() > 0
        except Exception:
            return False

    def _notify_dispatcher(self) -> None:
        if self._dispatcher is not None:
            self._dispatcher.notify()

    @property
    def _active_job_id(self) -> str | None:
        return next(iter(self._active_job_ids), None)

    def _evict_all_asr_workers(self) -> bool:
        ok = True
        for runner in self._runners:
            if not runner.asr_worker.shutdown():
                ok = False
        return ok

    def _prefetch_candidates(self) -> list[PrefetchCandidate]:
        # Invoked on AudioScheduler's single-writer thread: never acquire `_mutation_lock`
        # here to preserve strict lock ordering (`_mutation_lock` -> `AudioScheduler`).
        if (
            self._closed
            or self._storage_cleaning
            or (bool(self._pausing_job_ids) and not self._resume_after_pause)
            or self._worker_thread is None
        ):
            return []
        try:
            queued = self.store.list_queued_jobs(limit=16)
        except Exception:
            return []
        if not queued:
            return []
        base_snap = self.settings.current()
        cands: list[PrefetchCandidate] = []
        for j in queued:
            vpath = Path(str(j["video_path"]))
            job_snap = base_snap.with_overrides(
                TRANSLATION_BACKEND=j["backend"],
                TARGET_LANG=j["target_lang"],
                TRANSLATION_MAX_WORKERS=j["max_workers"],
            )
            cands.append(
                PrefetchCandidate(
                    key=str(j["job_id"]),
                    video_path=vpath,
                    snapshot=job_snap,
                    job_kind=str(j.get("job_kind") or "video"),
                    has_generation=bool(str(j.get("generation_dir") or "").strip()),
                    display_name=vpath.name,
                )
            )
        return cands

    def _on_settings_external_change(self, _snapshot: ConfigSnapshot) -> None:
        file_error = self.settings.file_error
        if file_error:
            self.event_bus.publish(
                AppEvent(
                    kind="log",
                    message=f"检测到 config/config.json 被外部修改，但重新加载失败：{file_error}",
                    level="warn",
                )
            )
            return
        self.event_bus.publish(
            AppEvent(
                kind="log",
                message="检测到 config/config.json 被外部修改，已热重载配置。",
                level="info",
            )
        )

    def save_settings_guarded(self, updates: dict[str, Any]) -> Any:
        """Persist settings while serializing against active storage cleanup / workspace maintenance."""
        with self._mutation_lock:
            if self._storage_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再修改设置。")
        gate_holder = self.instance_lock if self.instance_lock is not None else WorkspaceInstanceLock(self.paths)
        try:
            with gate_holder.gate_lock(timeout_s=1.0):
                with self._mutation_lock:
                    if self._storage_cleaning:
                        raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再修改设置。")
                saved = self.settings.save(updates)
                with self._queue_cv:
                    self._queue_cv.notify_all()
                if self._dispatcher is not None:
                    self._dispatcher.reset_isolated_slots()
                return saved
        except RuntimeError as exc:
            raise AppError("STORAGE_CLEANUP_IN_PROGRESS", str(exc)) from exc

    def start_background_tasks(self) -> None:
        snap = self.settings.current()
        for iss in snap.issues:
            self.event_bus.publish(
                AppEvent(
                    kind="log",
                    message=f"[WARN] 配置项 {iss.key}={iss.raw_value!r}：{iss.message}",
                    level="warn",
                )
            )
        if self.settings.file_error:
            self.event_bus.publish(
                AppEvent(
                    kind="log",
                    message=f"[ERROR] 读取 config/config.json 失败：{self.settings.file_error}",
                    level="stage-error",
                )
            )
        if snap.translation_backend == "llamacpp":
            start_llama_runtime_prefetch(self.paths, snap, self.event_bus)
        self.model_updater.start_background_refresh(check_remote=True)
        self.updater.start_background_check_if_enabled()

    def shutdown(self) -> None:
        with self._local_model_download_lock:
            cancel = self._local_model_download_cancel
            thread = self._local_model_download_thread
        if cancel is not None:
            cancel.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._queue_cv:
            if self._shutdown_done:
                return
            self._shutdown_done = True
            self._closed = True
            for ev in self._cancel_events.values():
                ev.set()
            self._queue_cv.notify_all()
        with self._mux_lock:
            mux_ev = self._mux_cancel_event
            mux_t = self._mux_thread
        if mux_ev is not None:
            mux_ev.set()
        self.prefetch.shutdown()
        if self._dispatcher is not None:
            self._dispatcher.stop(wait=True, timeout_s=4.0)
        if mux_t is not None and mux_t.is_alive():
            mux_t.join(timeout=4.0)
        storage_t = self._storage_thread
        if storage_t is not None and storage_t.is_alive():
            storage_t.join(timeout=4.0)
        for runner in self._runners:
            runner.shutdown()
        try:
            self.preserved_job_ids = self.store.failed_job_ids()
        except Exception:
            logger.warning("Failed to snapshot preserved job IDs before store close", exc_info=True)
        self.store.close()

    def is_pausing(self) -> bool:
        with self._mutation_lock:
            return bool(self._pausing_job_ids) and not self._resume_after_pause

    def _publish_queue_resync(self, rev: int, *, stage: str) -> None:
        self.event_bus.publish(
            AppEvent(
                kind="job",
                stage=stage,
                revision=rev,
                epoch=self.store.epoch,
            )
        )

    def _can_start_update(self) -> tuple[bool, str]:
        if self._storage_cleaning:
            return (False, "正在清理存储空间，请等待完成后再更新。")
        if self.is_mux_running():
            return (False, "正在封装 MKV 软字幕，请等待完成或取消后再更新。")
        if self.store.has_active_jobs():
            return (False, "队列中仍有未结束的任务，请完成或取消后再更新。")
        if self.prefetch.has_active_workers():
            return (False, "后台音频预提取正在进行，请稍候或暂停队列后再更新。")
        if self.instance_lock is not None and self.instance_lock.active_peer_count() > 0:
            return (False, "同目录下还有其他正在运行的 jav-sub 窗口，请先关闭后再升级。")
        return (True, "")

    def start_software_update(self) -> dict[str, Any]:
        with self._queue_cv:
            if self._storage_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再更新。")
            return self.updater.start_upgrade()

    def start_model_update(self) -> dict[str, Any]:
        with self._queue_cv:
            if self._storage_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再更新。")
            return self.model_updater.start_update()

    def _can_dispatch_next(self) -> bool:
        with self._queue_cv:
            return not self._closed and not self._pausing_job_ids and not self._storage_cleaning

    def _has_pending_queued_jobs(self) -> bool:
        try:
            return bool(self.store.list_queued_jobs(limit=1))
        except Exception:
            return True

    def _on_dispatch_claim_error(self, _slot: DispatchSlot, _exc: BaseException) -> None:
        logger.warning("Failed to claim next queued job; retrying shortly", exc_info=True)

    def _on_slot_isolated(self, slot: DispatchSlot, reason: str) -> None:
        self.event_bus.publish(
            AppEvent(
                kind="log",
                message=f"[WARN] {slot.label} 初始化或运行发生硬件异常，已暂时隔离该显卡，队列将由其余健康显卡继续处理：{reason}",
                level="warn",
            )
        )

    def _claim_next_for_slot(self, _slot: DispatchSlot) -> tuple[dict[str, Any], threading.Event] | None:
        with self._queue_cv:
            if self._closed or self._pausing_job_ids or self._storage_cleaning:
                return None
            has_paused = self.store.has_paused_jobs()
            claimed = self.store.claim_next_queued_job()
            if claimed is None:
                return None
            job_id = str(claimed["job_id"])
            cancel_ev = threading.Event()
            self._cancel_events[job_id] = cancel_ev
            self._active_job_ids.add(job_id)
            try:
                needs_audio = (
                    str(claimed.get("job_kind") or "video") == "video"
                    and not str(claimed.get("generation_dir") or "").strip()
                )
                self.prefetch.claim_foreground(job_id, needs_audio=needs_audio)
            except BaseException as exc:
                self._cancel_events.pop(job_id, None)
                self._active_job_ids.discard(job_id)
                safe_release_foreground(self.prefetch, job_id)
                finalize_unhandled_claimed_job(self.store, self.event_bus, claimed, exc)
                raise
        try:
            if not has_paused and self.prefetch.is_paused():
                self.prefetch.resume()
        except BaseException as exc:
            with self._queue_cv:
                self._cancel_events.pop(job_id, None)
                self._active_job_ids.discard(job_id)
            safe_release_foreground(self.prefetch, job_id)
            finalize_unhandled_claimed_job(self.store, self.event_bus, claimed, exc)
            raise
        return (claimed, cancel_ev)

    def _execute_claimed_on_slot(
        self,
        slot: DispatchSlot,
        item: tuple[dict[str, Any], threading.Event],
    ) -> Any:
        claimed, cancel_ev = item
        job_id = str(claimed["job_id"])

        def _is_pause_req(jid: str = job_id) -> bool:
            with self._mutation_lock:
                return jid in self._pausing_job_ids

        return slot.runner.execute_job(
            job_id,
            cancel_event=cancel_ev,
            claimed_job=claimed,
            is_pause_requested=_is_pause_req,
        )

    def _on_dispatched_job_done(
        self,
        slot: DispatchSlot,
        item: tuple[dict[str, Any], threading.Event],
        res: Any,
        error: BaseException | None,
    ) -> None:
        claimed, _cancel_ev = item
        job_id = str(claimed["job_id"])
        if error is not None:
            logger.error("Unhandled error dispatching job %s on %s", job_id, slot.label, exc_info=error)
            finalize_unhandled_claimed_job(self.store, self.event_bus, claimed, error)
        safe_release_foreground(self.prefetch, job_id)
        resumed_count = 0
        resumed_rev = 0
        should_resume = False
        was_paused = res is not None and getattr(res, "status", "") == "paused"
        with self._queue_cv:
            self._cancel_events.pop(job_id, None)
            self._pausing_job_ids.discard(job_id)
            self._active_job_ids.discard(job_id)
            if self._resume_after_pause and not self._pausing_job_ids:
                self._resume_after_pause = False
                should_resume = True
                try:
                    resumed_count, resumed_rev = self.store.resume_all()
                except Exception:
                    logger.warning("Failed to execute deferred resume_all", exc_info=True)
                self._queue_cv.notify_all()
        if was_paused and not should_resume:
            try:
                slot.runner.asr_worker.shutdown()
            except Exception:
                logger.debug("ASR worker shutdown during pause ignored", exc_info=True)
        if resumed_count > 0:
            self._publish_queue_resync(resumed_rev, stage="resumed_all")
            self.prefetch.resume()
        self._notify_dispatcher()

    def submit_jobs(self, requests: list[NewJobRequest]) -> tuple[list[str], int]:
        with self._queue_cv:
            if self._storage_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再提交任务。")
            if self.updater.is_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备版本升级，暂时无法提交新任务。")
            if self.model_updater.is_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再提交任务。")
            force_paused: bool | None = True if (self._pausing_job_ids and not self._resume_after_pause) else None
            all_ids, new_ids, rev = self.store.submit_batch(requests, paused=force_paused)
            active_now = bool(self._active_job_ids)
            if new_ids:
                self._queue_cv.notify_all()
        if new_ids:
            self._notify_dispatcher()
        if new_ids and active_now and self._worker_thread is not None:
            self.prefetch.update_queue()
        if len(new_ids) > 20:
            self._publish_queue_resync(rev, stage="submitted_batch")
        else:
            for jid in new_ids:
                job, _, epoch, _ = self.store.get_job(jid)
                if job is not None:
                    self.event_bus.publish(
                        AppEvent(
                            kind="job",
                            job_id=jid,
                            run_id=str(job["run_id"]),
                            stage=str(job["stage"]),
                            label=str(job["stage_label"]),
                            revision=rev,
                            epoch=epoch,
                            extra={"job": job},
                        )
                    )
        return (all_ids, rev)

    def preflight_jobs(
        self,
        input_paths: list[Path],
        *,
        mode: str,
        output_dir: str = "",
    ) -> dict[str, Any]:
        """Inspect disk, batch, and active-queue output collisions using the shared output planner."""
        snap = self.settings.current()
        plans = plan_batch_outputs(
            input_paths,
            mode=mode,
            output_dir=output_dir,
            target_lang=snap.target_lang,
            on_exists="skip",
            active_output_norms=self.store.active_output_srt_norms(),
            active_input_srt_norms=self.store.active_input_srt_norms(),
        )
        existing: list[dict[str, str]] = []
        srt_count = 0
        for item in plans:
            if item.job_kind == "srt":
                srt_count += 1
            if item.conflict:
                existing.append(
                    {
                        "input_path": str(item.input_path),
                        "input_name": item.input_path.name,
                        "output_path": str(item.base_srt),
                        "output_name": item.base_srt.name,
                        "reason": item.conflict_reason,
                    }
                )
        total = len(plans)
        return {
            "total": total,
            "existing_count": len(existing),
            "new_count": total - len(existing),
            "existing": existing,
            "srt_count": srt_count,
            "has_srt": srt_count > 0,
        }

    def submit_user_paths(
        self,
        input_paths: list[Path],
        *,
        mode: str,
        output_dir: str = "",
        max_workers: int = 4,
        on_exists: str = "overwrite",
    ) -> dict[str, Any]:
        """Submit video and/or `.srt` inputs applying `on_exists` (`overwrite` | `skip` | `rename`)."""
        strategy = str(on_exists or "overwrite").strip().lower()
        if strategy not in VALID_ON_EXISTS:
            raise ValueError(f"无效的已有字幕处理策略：{on_exists}")

        snap = self.settings.current()
        resolved_inputs = [Path(raw_p).expanduser().resolve() for raw_p in input_paths]
        for p in resolved_inputs:
            if p.suffix.lower() in SUBTITLE_EXTENSIONS and mode == "ja_only":
                raise AppError("INVALID_MODE", "导入日文 SRT 仅支持翻译导出（译文或双语模式），无法选择仅日文。")

        plans = plan_batch_outputs(
            resolved_inputs,
            mode=mode,
            output_dir=output_dir,
            target_lang=snap.target_lang,
            on_exists=strategy,
            active_output_norms=self.store.active_output_srt_norms(),
            active_input_srt_norms=self.store.active_input_srt_norms(),
        )
        reqs: list[NewJobRequest] = []
        skipped_paths: list[str] = []

        for item in plans:
            if item.skipped or item.resolved_srt is None:
                skipped_paths.append(str(item.input_path))
                continue
            explicit_out = (
                str(item.resolved_srt)
                if (item.protected_input_redirected or str(item.resolved_srt).lower() != str(item.base_srt).lower())
                else ""
            )
            reqs.append(
                NewJobRequest(
                    video_path=item.input_path,
                    output_dir=output_dir,
                    mode=mode,
                    target_lang=snap.target_lang,
                    backend=snap.translation_backend,
                    max_workers=max_workers,
                    job_kind=item.job_kind,
                    explicit_output_srt=explicit_out,
                    on_exists=strategy,
                )
            )

        if not reqs:
            return {
                "ids": [],
                "skipped_count": len(skipped_paths),
                "epoch": self.store.epoch,
                "revision": self.store.current_revision(),
            }

        ids, rev = self.submit_jobs(reqs)
        return {
            "ids": ids,
            "skipped_count": len(skipped_paths),
            "epoch": self.store.epoch,
            "revision": rev,
        }

    @contextmanager
    def _archive_read_guard(self, busy_message: str) -> Iterator[None]:
        """Prevent concurrent storage cleanup while reading or exporting a job archive."""
        with self._queue_cv:
            if self._storage_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", busy_message)
            self._archive_reads_inflight += 1
        try:
            yield
        finally:
            with self._queue_cv:
                self._archive_reads_inflight = max(0, self._archive_reads_inflight - 1)
                self._queue_cv.notify_all()

    def get_job_subtitles(self, job_id: str) -> tuple[dict[str, Any] | None, bool, int, int]:
        """Return verified structured bilingual subtitles for a completed job."""
        with self._archive_read_guard("正在清理存储空间，请等待完成后再读取归档字幕。"):
            job, is_tomb, epoch, rev = self.store.get_job(job_id)
            if job is None:
                return (None, is_tomb, epoch, rev)
            if job["status"] != "done":
                raise AppError("JOB_NOT_DONE", "仅已完成的任务支持读取结构化字幕。")
            gen_str = str(job.get("generation_dir") or "").strip()
            if not gen_str:
                raise AppError("CORRUPT_GENERATION", "该任务未关联内部归档，无法读取结构化字幕。")

            gen_dir = Path(gen_str)
            payload = build_job_subtitles_payload(job, gen_dir)
            return (payload, False, epoch, rev)

    def reexport_job(
        self,
        job_id: str,
        *,
        mode: str,
        output_dir: str = "",
    ) -> dict[str, Any]:
        """Re-format and export a finished job's verified `.bilingual.json` archive without GPU."""
        with self._archive_read_guard("正在清理存储空间，请等待完成后再导出字幕。"):
            job, _, _, _ = self.store.get_job(job_id)
            if job is None:
                raise KeyError(job_id)
            if job["status"] not in ("done", "export_failed"):
                raise AppError("JOB_NOT_DONE", "仅已完成或导出失败的任务支持从归档重新导出字幕。")
            gen_str = str(job.get("generation_dir") or "").strip()
            if not gen_str:
                raise AppError("CORRUPT_GENERATION", "该任务未关联内部归档，无法重新导出。")

            out_dir_clean = str(output_dir or "").strip()
            if out_dir_clean:
                out_dir_p = Path(out_dir_clean).expanduser()
                if out_dir_p.is_file():
                    raise ValueError(f"输出目录不能是已有文件：{out_dir_clean}")

            orig_video = Path(job["video_path"]).expanduser().resolve()
            orig_out = Path(job["output_path"]).expanduser().resolve()
            orig_mode = str(job["mode"])
            orig_lang = str(job.get("target_lang") or "简体中文")
            orig_kind = str(job.get("job_kind") or "video")
            is_srt_src = orig_kind == "srt" or orig_video.suffix.lower() in SUBTITLE_EXTENSIONS

            protected_inputs = self.store.active_input_srt_norms()
            if is_srt_src:
                protected_inputs.add(str(orig_video).lower())

            orig_on_exists = str(job.get("on_exists") or "overwrite")
            is_export_failed = job["status"] == "export_failed"
            if out_dir_clean:
                target_srt = compute_output_srt_path(
                    orig_video,
                    out_dir_clean,
                    mode=mode,
                    target_lang=orig_lang,
                    job_kind="srt" if is_srt_src else "video",
                )
                export_policy = "skip" if (is_export_failed and orig_on_exists == "skip") else "rename"
            elif mode == orig_mode or (
                not is_srt_src and mode in ("zh", "bilingual") and orig_mode in ("zh", "bilingual")
            ):
                target_srt = orig_out
                export_policy = orig_on_exists if is_export_failed else "overwrite"
            else:
                target_srt = compute_output_srt_path(
                    orig_video,
                    str(orig_out.parent),
                    mode=mode,
                    target_lang=orig_lang,
                    job_kind="srt" if is_srt_src else "video",
                )
                same_dest = str(target_srt).lower() == str(orig_out).lower()
                if is_export_failed:
                    export_policy = orig_on_exists if same_dest else ("skip" if orig_on_exists == "skip" else "rename")
                else:
                    export_policy = "overwrite" if same_dest else "rename"

            active_outs = self.store.active_output_srt_norms()
            if str(target_srt.resolve()).lower() in active_outs:
                raise OutputConflictError(str(target_srt), existing_job_id=None)

            exported_path, cue_count = reexport_from_generation(
                Path(gen_str),
                mode=mode,
                target_srt_path=target_srt,
                target_lang=orig_lang,
                on_exists=export_policy,
                protected_norms=protected_inputs,
                reserved_output_norms=active_outs,
                strip_punctuation=self.settings.current().strip_punctuation,
                forbidden_dir=self.paths.outputs_dir,
            )
            recovered = False
            if job["status"] == "export_failed":
                updated = self.store.mark_export_recovered(
                    job_id,
                    str(job["run_id"]),
                    mode=mode,
                    output_dir=out_dir_clean or str(job.get("output_dir") or ""),
                    output_srt_path=str(exported_path),
                    subtitle_cue_count=cue_count,
                )
                if updated is not None:
                    recovered = True
                    self.event_bus.publish(
                        AppEvent(
                            kind="job",
                            job_id=job_id,
                            run_id=str(updated["run_id"]),
                            stage="done",
                            label="已完成",
                            percent=100.0,
                            revision=int(updated["revision"]),
                            epoch=self.store.epoch,
                            extra={"job": updated},
                        )
                    )
            return {
                "ok": True,
                "job_id": job_id,
                "mode": mode,
                "output_path": str(exported_path),
                "output_name": exported_path.name,
                "cue_count": cue_count,
                "recovered": recovered,
            }

    def is_mux_running(self) -> bool:
        with self._mux_lock:
            return bool(self._mux_active)

    def mux_status(self) -> dict[str, Any]:
        with self._mux_lock:
            return dict(self._mux_state)

    def _update_mux_state(self, seq: int, **fields: Any) -> dict[str, Any]:
        with self._mux_lock:
            if self._mux_seq != seq:
                return dict(self._mux_state)
            self._mux_state.update(fields)
            snap = dict(self._mux_state)
        self.event_bus.publish(AppEvent(kind="mux", stage=str(snap.get("state") or ""), extra={"mux": snap}))
        return snap

    def start_mux_job(
        self,
        job_id: str,
        *,
        mode: str = "",
        output_dir: str = "",
    ) -> dict[str, Any]:
        """Atomically reserve the single-slot mux gate, prepare SRT tracks, then run async MKV mux."""
        with self._mux_lock:
            if self._mux_active:
                raise AppError("MUX_BUSY", "当前已有 MKV 软字幕封装任务正在进行，请等待完成或取消后再试。")
            self._mux_active = True

        prepared: PreparedMuxTracks | None = None
        published_seq: int | None = None
        handed_off = False
        try:
            if self.updater.is_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备版本升级，暂时无法封装 MKV。")
            if self.model_updater.is_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再封装 MKV。")
            # Fast-fail if another process (e.g. CLI `jobs mux`) currently holds the cross-process mux slot.
            with acquire_mux_slot(self.paths, timeout_s=0.05):
                pass

            with self._archive_read_guard("正在清理存储空间，请等待完成后再封装 MKV。"):
                job, _, _, _ = self.store.get_job(job_id)
                if job is None:
                    raise KeyError(job_id)
                if job["status"] != "done":
                    raise AppError("JOB_NOT_DONE", "仅已完成的任务支持封装 MKV 软字幕。")
                gen_str = str(job.get("generation_dir") or "").strip()
                if not gen_str:
                    raise AppError("CORRUPT_GENERATION", "该任务未关联内部归档，无法封装 MKV。")

                orig_mode = str(job.get("mode") or "zh")
                eff_mode = str(mode or "").strip() or orig_mode
                if eff_mode not in VALID_MUX_MODES:
                    raise AppError("INVALID_MODE", f"不支持的封装模式：{eff_mode}")

                out_dir_clean = str(output_dir or "").strip()
                if out_dir_clean:
                    out_dir_p = Path(out_dir_clean).expanduser()
                    if out_dir_p.is_file():
                        raise ValueError(f"输出目录不能是已有文件：{out_dir_clean}")

                orig_video = Path(job["video_path"]).expanduser().resolve()
                orig_lang = str(job.get("target_lang") or "简体中文")
                orig_kind = str(job.get("job_kind") or "video")
                target_mkv = compute_mux_output_mkv_path(orig_video, out_dir_clean)
                src_video, dest_mkv, src_size = validate_mux_inputs(
                    orig_video,
                    target_mkv,
                    forbidden_dir=self.paths.outputs_dir,
                    job_kind=orig_kind,
                )
                check_mux_disk_space(dest_mkv.parent, src_size)

                prepared = prepare_mux_tracks_from_generation(
                    self.paths,
                    Path(gen_str),
                    mode=eff_mode,
                    target_lang=orig_lang,
                    strip_punctuation=self.settings.current().strip_punctuation,
                )

            cancel_ev = threading.Event()
            with self._mux_lock:
                self._mux_seq += 1
                seq = self._mux_seq
                published_seq = seq
                self._mux_cancel_event = cancel_ev
                self._mux_state = {
                    "seq": seq,
                    "state": "running",
                    "mux_id": prepared.mux_id,
                    "job_id": job_id,
                    "video_name": src_video.name,
                    "mode": eff_mode,
                    "progress": 0.0,
                    "output_path": "",
                    "output_name": dest_mkv.name,
                    "track_labels": [t.title for t in prepared.tracks],
                    "message": f"正在无损封装 MKV（{' + '.join(t.title for t in prepared.tracks)}）...",
                    "error": "",
                }
                worker = threading.Thread(
                    target=self._run_mux_worker,
                    args=(seq, src_video, prepared, dest_mkv, cancel_ev),
                    name=f"mkv-mux-{prepared.mux_id}",
                    daemon=True,
                )
                self._mux_thread = worker
                snap = dict(self._mux_state)

            self.event_bus.publish(AppEvent(kind="mux", stage="running", extra={"mux": snap}))
            self.event_bus.publish(
                AppEvent(
                    kind="log",
                    message=f"[{src_video.name}] 开始无损封装 MKV（{' + '.join(t.title for t in prepared.tracks)}）...",
                    level="info",
                )
            )
            worker.start()
            handed_off = True
            return snap
        except BaseException as exc:
            if not handed_off:
                if prepared is not None:
                    shutil.rmtree(prepared.stage_dir, ignore_errors=True)
                err_snap: dict[str, Any] | None = None
                with self._mux_lock:
                    self._mux_active = False
                    self._mux_cancel_event = None
                    if published_seq is not None and self._mux_seq == published_seq:
                        err_msg = str(exc) or type(exc).__name__
                        self._mux_state.update(
                            state="error",
                            message=f"启动 MKV 封装失败：{err_msg}",
                            error=err_msg,
                        )
                        err_snap = dict(self._mux_state)
                if err_snap is not None:
                    self.event_bus.publish(AppEvent(kind="mux", stage="error", extra={"mux": err_snap}))
            raise

    def _run_mux_worker(
        self,
        seq: int,
        src_video: Path,
        prepared: PreparedMuxTracks,
        dest_mkv: Path,
        cancel_ev: threading.Event,
    ) -> None:
        try:
            with acquire_mux_slot(self.paths, timeout_s=0.2):
                def _on_progress(pct: float) -> None:
                    self._update_mux_state(
                        seq,
                        progress=round(float(pct), 3),
                        message=f"正在无损封装 MKV（{int(round(pct * 100))}%）...",
                    )

                res = run_mkv_mux(
                    src_video,
                    prepared,
                    dest_mkv,
                    paths=self.paths,
                    on_exists="rename",
                    forbidden_dir=self.paths.outputs_dir,
                    cancel_event=cancel_ev,
                    on_progress=_on_progress,
                )
            self._update_mux_state(
                seq,
                state="done",
                progress=1.0,
                output_path=str(res.output_path),
                output_name=res.output_name,
                track_labels=list(res.track_labels),
                message=f"封装完成 -> {res.output_name}",
                error="",
            )
            extra_skip = (
                f"（已跳过不兼容旧字幕轨：{', '.join(res.skipped_subtitles)}）"
                if res.skipped_subtitles
                else ""
            )
            self.event_bus.publish(
                AppEvent(
                    kind="log",
                    message=(
                        f"[{src_video.name}] MKV 软字幕封装完成 -> {res.output_path}"
                        f"（{' + '.join(res.track_labels)}，耗时 {res.duration_s:.1f}s）{extra_skip}"
                    ),
                    level="info",
                )
            )
        except JobCancelledError:
            self._update_mux_state(
                seq,
                state="cancelled",
                message="已取消 MKV 封装",
                error="",
            )
            self.event_bus.publish(
                AppEvent(kind="log", message=f"[{src_video.name}] 已取消 MKV 封装。", level="warn")
            )
        except AppError as exc:
            self._update_mux_state(
                seq,
                state="error",
                message=exc.user_message,
                error=exc.user_message,
            )
            self.event_bus.publish(
                AppEvent(kind="log", message=f"[{src_video.name}] MKV 封装失败：{exc.user_message}", level="stage-error")
            )
        except Exception as exc:
            msg = str(exc) or type(exc).__name__
            self._update_mux_state(
                seq,
                state="error",
                message=f"MKV 封装异常：{msg}",
                error=msg,
            )
            self.event_bus.publish(
                AppEvent(kind="log", message=f"[{src_video.name}] MKV 封装异常：{msg}", level="stage-error")
            )
        finally:
            shutil.rmtree(prepared.stage_dir, ignore_errors=True)
            with self._mux_lock:
                if self._mux_seq == seq:
                    self._mux_active = False
                    self._mux_cancel_event = None

    def cancel_mux_job(self, *, job_id: str = "", mux_id: str = "") -> dict[str, Any]:
        with self._mux_lock:
            if self._mux_state.get("state") == "running":
                active_jid = str(self._mux_state.get("job_id") or "")
                active_mid = str(self._mux_state.get("mux_id") or "")
                if (job_id and active_jid and job_id != active_jid) or (
                    mux_id and active_mid and mux_id != active_mid
                ):
                    raise AppError("MUX_JOB_MISMATCH", "当前正在封装另一个任务，已拒绝取消请求。")
                ev = self._mux_cancel_event
                if ev is not None:
                    ev.set()
                    self._mux_state["message"] = "正在取消 MKV 封装..."
            snap = dict(self._mux_state)
        self.event_bus.publish(AppEvent(kind="mux", stage=str(snap.get("state") or ""), extra={"mux": snap}))
        return snap

    def retranslate_job(
        self,
        job_id: str,
        *,
        mode: str = "",
    ) -> dict[str, Any]:
        """Enqueue a translation-only job from a finished job's verified archive using current settings."""
        with self._archive_read_guard("正在清理存储空间，请等待完成后再重新翻译。"):
            job, _, _, _ = self.store.get_job(job_id)
            if job is None:
                raise KeyError(job_id)
            if job["status"] != "done":
                raise AppError("JOB_NOT_DONE", "仅已完成的任务支持从归档重新翻译。")
            gen_str = str(job.get("generation_dir") or "").strip()
            if not gen_str:
                raise AppError("CORRUPT_GENERATION", "该任务内部归档已被清理或校验失败，无法重新翻译。")
            extract_source_cues_from_archive(Path(gen_str))

        orig_mode = str(job["mode"])
        eff_mode = str(mode or "").strip()
        if not eff_mode:
            eff_mode = "bilingual" if orig_mode == "bilingual" else "zh"
        if eff_mode not in ("zh", "bilingual"):
            raise AppError("INVALID_MODE", "重新翻译仅支持译文或双语模式。")

        snap = self.settings.current()
        orig_video = Path(job["video_path"]).expanduser().resolve()
        orig_out = Path(job["output_path"]).expanduser().resolve()
        orig_out_dir = str(job.get("output_dir") or "").strip()
        orig_lang = str(job.get("target_lang") or snap.target_lang)
        orig_kind = str(job.get("job_kind") or "video")
        is_srt_src = orig_kind == "srt" or orig_video.suffix.lower() in SUBTITLE_EXTENSIONS

        default_for_orig = compute_output_srt_path(
            orig_video,
            orig_out_dir,
            mode=orig_mode,
            target_lang=orig_lang,
            job_kind="srt" if is_srt_src else "video",
        )
        was_custom_out = str(orig_out).lower() != str(default_for_orig).lower()

        if eff_mode == orig_mode or (not is_srt_src and orig_mode in ("zh", "bilingual")):
            target_srt = (
                orig_out
                if was_custom_out
                else compute_output_srt_path(
                    orig_video,
                    orig_out_dir,
                    mode=eff_mode,
                    target_lang=snap.target_lang,
                    job_kind="srt" if is_srt_src else "video",
                )
            )
        else:
            target_srt = compute_output_srt_path(
                orig_video,
                orig_out_dir,
                mode=eff_mode,
                target_lang=snap.target_lang,
                job_kind="srt" if is_srt_src else "video",
            )

        protected_inputs = self.store.active_input_srt_norms()
        if is_srt_src:
            protected_inputs.add(str(orig_video).lower())
        same_as_orig_out = str(target_srt).lower() == str(orig_out).lower() and str(target_srt).lower() not in protected_inputs
        on_exists_policy = "overwrite" if same_as_orig_out else "rename"

        explicit_out = ""
        if str(target_srt).lower() in protected_inputs or (on_exists_policy == "rename" and target_srt.is_file()):
            reserved = self.store.active_output_srt_norms() | protected_inputs
            target_srt = compute_unique_output_srt_path(target_srt, reserved)
            explicit_out = str(target_srt)
        elif was_custom_out and same_as_orig_out:
            explicit_out = str(orig_out)

        req = NewJobRequest(
            video_path=orig_video,
            output_dir=orig_out_dir,
            mode=eff_mode,
            target_lang=snap.target_lang,
            backend=snap.translation_backend,
            max_workers=int(snap.get("TRANSLATION_MAX_WORKERS", 4)),
            job_kind="retranslate",
            source_generation_dir=gen_str,
            explicit_output_srt=explicit_out,
            on_exists=on_exists_policy,
        )
        ids, rev = self.submit_jobs([req])
        new_id = ids[0]
        new_job, _, epoch, _ = self.store.get_job(new_id)
        return {
            "id": new_id,
            "job": new_job,
            "epoch": epoch,
            "revision": rev,
        }

    def retry_job(self, job_id: str) -> dict[str, Any]:
        snap = self.settings.current()
        with self._queue_cv:
            if self._storage_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再重试任务。")
            if self.updater.is_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备版本升级，暂时无法重试任务。")
            if self.model_updater.is_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再重试任务。")
            force_paused: bool | None = True if (self._pausing_job_ids and not self._resume_after_pause) else None
            updated = self.store.prepare_retry(
                job_id,
                backend=snap.translation_backend,
                target_lang=snap.target_lang,
                max_workers=int(snap.get("TRANSLATION_MAX_WORKERS", 4)),
                paused=force_paused,
                allow_done=False,
            )
            if updated is None:
                raise KeyError(job_id)
            active_now = bool(self._active_job_ids)
            self._queue_cv.notify_all()
        self._notify_dispatcher()
        if active_now and self._worker_thread is not None:
            self.prefetch.update_queue()
        self.event_bus.publish(
            AppEvent(
                kind="job",
                job_id=job_id,
                run_id=str(updated["run_id"]),
                stage=str(updated["stage"]),
                label=str(updated["stage_label"]),
                revision=int(updated["revision"]),
                epoch=self.store.epoch,
                extra={"job": updated},
            )
        )
        return updated

    def pause_all_jobs(self) -> dict[str, Any]:
        with self._queue_cv:
            self._resume_after_pause = False
            running_ids, queued_cnt, rev = self.store.pause_all()
            for rid in running_ids:
                if rid in self._active_job_ids:
                    self._pausing_job_ids.add(rid)
                    ev = self._cancel_events.get(rid)
                    if ev is not None:
                        ev.set()
            pausing_now = bool(self._pausing_job_ids)
            remote_running = any(rid not in self._active_job_ids for rid in running_ids)
        self.prefetch.pause()
        if queued_cnt > 0 or pausing_now:
            self._publish_queue_resync(rev, stage="paused_all")
        msg = ""
        if remote_running:
            prefix = "已暂停其余排队任务；" if queued_cnt > 0 else ""
            msg = f"{prefix}当前运行中的任务位于另一个窗口，请在对应窗口暂停或关闭多余窗口。"
        return {
            "paused_queued": queued_cnt,
            "pausing": pausing_now,
            "remote_running": remote_running,
            "message": msg,
            "epoch": self.store.epoch,
            "revision": rev,
        }

    def resume_all_jobs(self) -> dict[str, Any]:
        with self._queue_cv:
            if self._storage_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再恢复任务。")
            if self.updater.is_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备版本升级，暂时无法恢复任务。")
            if self.model_updater.is_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再恢复任务。")
            resumed, rev = self.store.resume_all()
            if self._pausing_job_ids:
                self._resume_after_pause = True
            self._queue_cv.notify_all()
            pausing_now = bool(self._pausing_job_ids) and not self._resume_after_pause
        self._notify_dispatcher()
        if not pausing_now:
            self.prefetch.resume()
        if resumed > 0:
            self._publish_queue_resync(rev, stage="resumed_all")
        return {
            "resumed": resumed,
            "pausing": pausing_now,
            "epoch": self.store.epoch,
            "revision": rev,
        }

    def move_job_next(self, job_id: str) -> dict[str, Any]:
        with self._queue_cv:
            updated = self.store.move_job_next(job_id)
            if updated is None:
                raise KeyError(job_id)
            active_now = bool(self._active_job_ids)
        self.prefetch.mark_moved_next(job_id)
        if active_now and self._worker_thread is not None:
            self.prefetch.update_queue()
        rev = int(updated["revision"])
        self._publish_queue_resync(rev, stage="reordered")
        return updated

    def cancel_or_delete_job(self, job_id: str) -> dict[str, Any]:
        with self._queue_cv:
            job, is_tomb, epoch, rev = self.store.get_job(job_id)
            if job is None:
                return {"action": "gone" if is_tomb else "missing", "epoch": epoch, "revision": rev}
            status = str(job["status"])
            if status in ACTIVE_STATUSES:
                # Single-job cancel always overrides any pending pause intent.
                self._pausing_job_ids.discard(job_id)
                ev = self._cancel_events.get(job_id)
                if ev is not None:
                    ev.set()
                action, updated = self.store.request_cancel(job_id)
                is_active_branch = True
            else:
                action, updated = ("delete", None)
                deleted, new_rev = self.store.delete_job(job_id)
                is_active_branch = False
            active_now = bool(self._active_job_ids)
            should_resume_prefetch = (
                is_active_branch
                and not self._closed
                and not self._storage_cleaning
                and not self._pausing_job_ids
                and not self.store.has_paused_jobs()
            )

        self.prefetch.cancel(job_id)
        if should_resume_prefetch and self.prefetch.is_paused():
            self.prefetch.resume()
        if is_active_branch:
            if active_now and self._worker_thread is not None:
                self.prefetch.update_queue()
            if updated is not None:
                self.event_bus.publish(
                    AppEvent(
                        kind="job",
                        job_id=job_id,
                        run_id=str(updated["run_id"]),
                        stage=str(updated["stage"]),
                        label=str(updated["stage_label"]),
                        percent=float(updated["progress"]),
                        revision=int(updated["revision"]),
                        epoch=self.store.epoch,
                        extra={"job": updated},
                    )
                )
            return {
                "action": action,
                "job": updated,
                "epoch": self.store.epoch,
                "revision": int(updated["revision"]) if updated else rev,
            }

        if deleted:
            shutil.rmtree(self.paths.jobs_tmp_dir / job_id, ignore_errors=True)
            self.event_bus.publish(
                AppEvent(
                    kind="job",
                    job_id=job_id,
                    stage="deleted",
                    revision=new_rev,
                    epoch=self.store.epoch,
                    extra={"deleted": True},
                )
            )
        return {"action": "deleted", "epoch": self.store.epoch, "revision": new_rev}

    def storage_status(self) -> dict[str, Any]:
        with self._mutation_lock:
            return {
                "seq": int(self._storage_seq),
                "cleaning": bool(self._storage_cleaning),
                "last_result": dict(self._storage_last_result) if self._storage_last_result is not None else None,
            }

    def _can_start_storage_cleanup_locked(self) -> tuple[bool, str]:
        if self._storage_cleaning:
            return (False, "正在清理存储空间，请等待当前清理完成。")
        if self._archive_reads_inflight > 0:
            return (False, "正在读取或导出任务归档，请稍后再清理。")
        if self._active_job_ids or self._pausing_job_ids or self.store.has_inflight_jobs():
            return (False, "队列中仍有运行中或排队中的任务，请等待完成或先点击「全部暂停」后再清理。")
        if self.prefetch.has_active_workers():
            return (False, "后台音频预提取正在退出，请稍后再清理。")
        if self.updater.is_updating():
            return (False, "正在执行软件版本更新，请等待完成后再清理。")
        if self.model_updater.is_updating():
            return (False, "正在更新语音识别模型，请等待完成后再清理。")
        if self.is_mux_running():
            return (False, "正在封装 MKV 软字幕，请等待完成或取消后再清理。")
        peer_lock = self.instance_lock if self.instance_lock is not None else WorkspaceInstanceLock(self.paths)
        if peer_lock.active_peer_count() > 0:
            return (False, "同目录下还有其他正在运行的 jav-sub 窗口，请先关闭后再清理。")
        return (True, "")

    def _build_storage_protection(self, snap: Any) -> Any:
        return build_storage_protection(
            self.paths,
            snap,
            config_error=self.settings.file_error,
            protected_tmp_ids=self.store.protected_tmp_job_ids(),
            failed_tmp_ids=self.store.failed_tmp_job_ids(),
            protected_output_dirs=self.store.protected_output_dir_names(self.paths.outputs_dir),
        )

    def storage_summary(self) -> dict[str, Any]:
        snap = self.settings.reload()
        prot = self._build_storage_protection(snap)
        summary = scan_storage(self.paths, snap, prot)
        with self._queue_cv:
            can_clean, blocked_reason = self._can_start_storage_cleanup_locked()
            cleaning = bool(self._storage_cleaning)
            seq = int(self._storage_seq)
            last_result = dict(self._storage_last_result) if self._storage_last_result is not None else None
        summary.update(
            {
                "seq": seq,
                "can_clean": can_clean,
                "blocked_reason": blocked_reason,
                "has_paused_jobs": self.store.has_paused_jobs(),
                "cleaning": cleaning,
                "last_result": last_result,
            }
        )
        return summary

    def start_storage_cleanup(
        self,
        categories: list[str],
        model_item_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        clean_cats, clean_models = validate_cleanup_selection(categories, model_item_ids)
        with self._queue_cv:
            ok, reason = self._can_start_storage_cleanup_locked()
            if not ok:
                raise AppError("STORAGE_CLEANUP_BLOCKED", reason)
            self._storage_cleaning = True
            self._storage_seq += 1
            cleanup_seq = self._storage_seq
            worker = threading.Thread(
                target=self._run_storage_cleanup,
                args=(clean_cats, clean_models, cleanup_seq),
                name="storage-cleaner",
                daemon=True,
            )
            self._storage_thread = worker
            status = self.storage_status()
        self.event_bus.publish(AppEvent(kind="storage", stage="started", extra={"storage": status}))
        try:
            worker.start()
        except BaseException:
            with self._queue_cv:
                self._storage_cleaning = False
                self._queue_cv.notify_all()
            raise
        return status

    def _run_storage_cleanup(self, categories: list[str], model_item_ids: list[str], cleanup_seq: int) -> None:
        result: dict[str, Any]
        maint_lock = self.instance_lock if self.instance_lock is not None else WorkspaceInstanceLock(self.paths)
        was_prefetch_paused = self.prefetch.is_paused()
        try:
            self.prefetch.pause()
            with maint_lock.exclusive_maintenance(timeout_s=1.0):
                if "asr_cache" in categories or model_item_ids:
                    try:
                        self._evict_all_asr_workers()
                    except Exception:
                        logger.debug("Evicting idle ASR workers before storage cleanup failed", exc_info=True)
                snap = self.settings.reload()
                prot = self._build_storage_protection(snap)
                result = clean_storage(
                    self.paths,
                    snap,
                    prot,
                    categories=categories,
                    model_item_ids=model_item_ids,
                )
        except Exception as exc:
            logger.warning("Storage cleanup failed: %s", exc)
            result = {
                "categories": list(categories),
                "model_item_ids": list(model_item_ids),
                "freed_bytes": 0,
                "freed_size_label": "0 B",
                "deleted_files": 0,
                "skipped_files": 0,
                "finished_at": time.time(),
                "error": str(exc),
            }
        finally:
            result["seq"] = cleanup_seq
            should_resume_prefetch = False
            with self._queue_cv:
                self._storage_cleaning = False
                self._storage_last_result = result
                status = self.storage_status()
                should_resume_prefetch = (
                    not self._closed
                    and not was_prefetch_paused
                    and not self._pausing_job_ids
                    and not self.store.has_paused_jobs()
                )
                self._queue_cv.notify_all()
            self._notify_dispatcher()
            if should_resume_prefetch:
                self.prefetch.resume()
            self.event_bus.publish(AppEvent(kind="storage", stage="finished", extra={"storage": status}))
            if model_item_ids and not result.get("error"):
                try:
                    self.model_updater.refresh_local_status(allow_compute_hash=False, emit=True)
                except Exception:
                    logger.debug("Refresh model status after storage cleanup skipped", exc_info=True)

    def clear_finished(self) -> tuple[list[str], int]:
        removed, rev = self.store.clear_finished_jobs()
        for jid in removed:
            shutil.rmtree(self.paths.jobs_tmp_dir / jid, ignore_errors=True)
        if removed:
            self.event_bus.publish(
                AppEvent(
                    kind="job",
                    stage="cleared_finished",
                    revision=rev,
                    epoch=self.store.epoch,
                    extra={"deleted_ids": removed},
                )
            )
        return (removed, rev)

    def local_models(self) -> dict[str, Any]:
        snap = self.settings.current()
        _spec, gpus = select_runtime_spec(snap, self.paths, probe_hardware=True)
        gpu = gpus[0] if gpus else None
        payload = collect_local_models(self.paths, snap, gpu=gpu)
        payload["download"] = self.local_model_download_state()
        return payload

    def local_model_download_state(self) -> dict[str, Any]:
        with self._local_model_download_lock:
            return dict(self._local_model_download_state)

    def start_local_model_download(self) -> dict[str, Any]:
        snap = self.settings.current()
        repo = str(snap.get("LOCAL_TRANSLATION_MODEL_REPO", DEFAULT_LOCAL_MODEL_REPO))
        filename = str(snap.get("LOCAL_TRANSLATION_MODEL_FILE", DEFAULT_LOCAL_MODEL_FILE))
        explicit = snap.raw("LOCAL_TRANSLATION_GGUF_PATH").strip()
        previous: threading.Thread | None = None
        with self._local_model_download_lock:
            thread = self._local_model_download_thread
            if thread is not None and thread.is_alive():
                state = self._local_model_download_state
                if state.get("repo") == repo and state.get("filename") == filename:
                    return {"started": False, "download": dict(state)}
                # Switching to a different target: cancel the in-flight download and start the new one.
                cancel_prev = self._local_model_download_cancel
                if cancel_prev is not None:
                    cancel_prev.set()
                previous = thread
        if previous is not None:
            previous.join(timeout=5.0)
        with self._local_model_download_lock:
            if self._local_model_download_thread is not None and self._local_model_download_thread.is_alive():
                return {"started": False, "download": dict(self._local_model_download_state)}
            ready, _ = check_gguf_ready(self.paths, repo, (filename,), (explicit,))
            if ready:
                self._local_model_download_state = {
                    **self._local_model_download_state,
                    "active": False,
                    "repo": repo,
                    "filename": filename,
                    "percent": 100.0,
                    "message": "本地翻译模型已就绪",
                    "error": "",
                }
                return {"started": False, "download": dict(self._local_model_download_state)}
            cancel = threading.Event()
            self._local_model_download_cancel = cancel
            self._local_model_download_state = {
                "active": True,
                "repo": repo,
                "filename": filename,
                "percent": 0.0,
                "message": "正在准备本地翻译模型下载...",
                "error": "",
            }
            thread = threading.Thread(
                target=self._run_local_model_download,
                args=(snap, repo, filename, explicit, cancel),
                name="local-model-download",
                daemon=True,
            )
            self._local_model_download_thread = thread
            thread.start()
            return {"started": True, "download": dict(self._local_model_download_state)}

    def cancel_local_model_download(self) -> dict[str, Any]:
        with self._local_model_download_lock:
            cancel = self._local_model_download_cancel
        if cancel is not None:
            cancel.set()
        return self.local_model_download_state()

    def _set_local_model_download_progress(self, message: str) -> None:
        with self._local_model_download_lock:
            self._local_model_download_state["message"] = message
            match = re.search(r"(\d+(?:\.\d+)?)\s*%", message)
            if match:
                try:
                    self._local_model_download_state["percent"] = max(
                        0.0, min(100.0, float(match.group(1)))
                    )
                except ValueError:
                    pass

    def _finish_local_model_download(
        self, *, message: str, error: str, completed: bool = False
    ) -> None:
        with self._local_model_download_lock:
            state = dict(self._local_model_download_state)
            state["active"] = False
            state["message"] = message
            state["error"] = error
            if completed:
                state["percent"] = 100.0
            self._local_model_download_state = state
            self._local_model_download_thread = None
            self._local_model_download_cancel = None

    def _run_local_model_download(
        self,
        snapshot: ConfigSnapshot,
        repo: str,
        filename: str,
        explicit: str,
        cancel: threading.Event,
    ) -> None:
        def _on_status(msg: str) -> None:
            self._set_local_model_download_progress(msg)
            self.event_bus.publish(AppEvent(kind="log", message=msg, level="info"))

        try:
            resolve_gguf_files(
                self.paths,
                snapshot,
                repo,
                (filename,),
                (explicit,),
                file_labels=("本地翻译模型",),
                cancel_event=cancel,
                on_status=_on_status,
            )
        except JobCancelledError:
            self._finish_local_model_download(message="本地翻译模型下载已取消", error="")
            self.event_bus.publish(
                AppEvent(kind="log", message="已取消本地翻译模型下载。", level="warn")
            )
            return
        except Exception as exc:
            _code, user_msg = classify_job_error(exc)
            self._finish_local_model_download(message="", error=user_msg)
            self.event_bus.publish(
                AppEvent(
                    kind="log",
                    message=f"本地翻译模型下载失败：{user_msg}（可重试，或在下一个任务时自动重试）",
                    level="warn",
                )
            )
            return
        self._finish_local_model_download(
            message="本地翻译模型下载完成", error="", completed=True
        )
        self.event_bus.publish(
            AppEvent(kind="log", message="本地翻译模型下载完成。", level="info")
        )

    def _local_llm_readiness_labels(self, snap: ConfigSnapshot) -> tuple[str, str]:
        explicit = snap.raw("LOCAL_TRANSLATION_GGUF_PATH").strip()
        repo = str(snap.get("LOCAL_TRANSLATION_MODEL_REPO", DEFAULT_LOCAL_MODEL_REPO))
        filename = str(snap.get("LOCAL_TRANSLATION_MODEL_FILE", DEFAULT_LOCAL_MODEL_FILE))
        found, _ok = find_local_gguf_safe(self.paths, repo, filename, explicit)
        display = Path(explicit).stem if explicit else Path(filename).stem
        size_bytes = 0
        if found is not None and found.is_file():
            size_bytes = found.stat().st_size
        if size_bytes <= 0 and not explicit:
            preset = preset_for(repo, filename)
            if preset is not None:
                size_bytes = preset.size_bytes
        hint = f"~{format_byte_size(size_bytes)}" if size_bytes > 0 else "大小未知"
        return (f"本地翻译模型 ({display})", hint)

    def model_readiness(self, *, include_cuda_probe: bool = True) -> dict[str, Any]:
        snap = self.settings.current()
        use_local_llm = snap.translation_backend == "llamacpp"

        pref = resolve_gpu_backend_preference(snap)
        spec, probed_gpus = select_runtime_spec(snap, self.paths, probe_hardware=include_cuda_probe)
        rt_ready, _ = check_llama_runtime_ready(self.paths, snap, backend=spec.backend)
        model_update_state = self.model_updater.status(refresh=True)
        asr_ready = bool(model_update_state.get("ready"))
        llm_ready, _ = check_gguf_ready(
            self.paths,
            str(snap.get("LOCAL_TRANSLATION_MODEL_REPO")),
            (str(snap.get("LOCAL_TRANSLATION_MODEL_FILE")),),
            (snap.raw("LOCAL_TRANSLATION_GGUF_PATH"),),
        )

        rt_label = f"{spec.display_name} 推理运行库 (llama.cpp {PINNED_LLAMACPP_VERSION})"
        items: list[dict[str, Any]] = [
            {
                "id": "llama_cpp_runtime",
                "label": rt_label,
                "size_hint": spec.size_hint,
                "ready": rt_ready,
            },
            {
                "id": "moss_asr",
                "label": "语音识别模型 (MOSS-Transcribe-Diarize BF16)",
                "size_hint": "~1.83 GB",
                "ready": asr_ready,
            },
        ]
        if use_local_llm:
            llm_label, llm_size_hint = self._local_llm_readiness_labels(snap)
            items.append(
                {
                    "id": "hymt3_llm",
                    "label": llm_label,
                    "size_hint": llm_size_hint,
                    "ready": llm_ready,
                }
            )

        cuda_info: dict[str, Any] = {
            "checked": False,
            "ok": True,
            "backend": spec.backend,
            "warning": "",
        }
        if include_cuda_probe:
            inventory = build_gpu_inventory(snap, gpus=probed_gpus)
            if not inventory.detected:
                if pref == "cuda":
                    warn_msg = "未检测到 NVIDIA CUDA 显卡（程序不支持 CPU 回退），请检查驱动。"
                elif pref == "vulkan":
                    warn_msg = "未检测到可用的 Vulkan 独立显卡（程序不支持 CPU 回退），请检查驱动。"
                else:
                    warn_msg = "未检测到 NVIDIA (CUDA) 或 AMD / Intel (Vulkan) 独立显卡（程序不支持 CPU 回退），请检查显卡与驱动。"
                cuda_info = {
                    "checked": True,
                    "ok": False,
                    "backend": spec.backend,
                    "warning": warn_msg,
                }
            elif inventory.primary is None:
                g0 = inventory.detected[0]
                cuda_info = {
                    "checked": True,
                    "ok": False,
                    "backend": g0.backend,
                    "device": g0.name,
                    "total_mb": g0.total_mb,
                    "warning": inventory.ineligible_reason,
                }
            else:
                primary = inventory.primary
                if use_local_llm and primary.total_mb < DEFAULT_MIN_PHYSICAL_VRAM_MB:
                    cuda_info = {
                        "checked": True,
                        "ok": True,
                        "backend": primary.backend,
                        "device": primary.name,
                        "total_mb": primary.total_mb,
                        "gpu_count": len(inventory.detected),
                        "eligible_count": len(inventory.eligible),
                        "parallel_gpu_workers": resolve_gpu_worker_limit(len(inventory.eligible), snap),
                        "warning": f"当前显卡 {primary.name} ({primary.total_mb} MB) 小于 8 GB，本地 7B 翻译可能显存不足，建议改用 API 翻译或仅日文模式。",
                    }
                else:
                    cuda_info = {
                        "checked": True,
                        "ok": True,
                        "backend": primary.backend,
                        "device": primary.name,
                        "total_mb": primary.total_mb,
                        "gpu_count": len(inventory.detected),
                        "eligible_count": len(inventory.eligible),
                        "parallel_gpu_workers": resolve_gpu_worker_limit(len(inventory.eligible), snap),
                        "warning": "",
                    }

        missing = [it for it in items if not it["ready"]]
        return {
            "pipeline_ready": len(missing) == 0 and cuda_info["ok"] and not cuda_info["warning"],
            "auto_download": bool(snap.get("LLAMACPP_AUTO_DOWNLOAD", True)),
            "items": items,
            "missing_count": len(missing),
            "cuda": cuda_info,
            "asr_model_update": model_update_state,
        }
