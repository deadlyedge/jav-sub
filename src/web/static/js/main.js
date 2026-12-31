// Application entrypoint: file queue, job submission, SSE sync, and update/storage/re-export modals.

import { appendLogLine, byId, initInputPasteContextMenu, initLogControls, initThemeToggle, showToast } from './dom.js';
import { connectEventStream, requestJson } from './api.js';
import {
  applyJobEvent,
  applyJobsSnapshot,
  buildDegradedReportText,
  createJobsState,
  formatDegradedRangeLine,
  hasUnfinishedJobs,
  renderGpuBanner,
  renderJobsView,
} from './jobs.js';
import {
  initSettingsController,
  refreshModelRequirements,
  saveFormPreferences,
  syncModelUpdatePanel,
  syncSegmentedModeUi,
} from './settings.js';

const MAX_PENDING_VIDEO_PATHS = 2000;
const PREVIEW_LIST_LIMIT = 200;

const jobsState = createJobsState();
let pendingVideoPaths = [];
let pendingListExpanded = false;
let submittingJobs = false;
let latestUpdateStatus = null;
let latestModelUpdateStatus = null;
let appVersionText = '--';
let jobViewHandlers = {};

const AUDIO_EXTENSIONS = ['.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg', '.wma'];

function isSrtPath(p) {
  return String(p || '').trim().toLowerCase().endsWith('.srt');
}

function isAudioPath(p) {
  const low = String(p || '').trim().toLowerCase();
  return AUDIO_EXTENSIONS.some((ext) => low.endsWith(ext));
}

function renderPendingQueue() {
  const box = byId('pending-files-box');
  const countEl = byId('pending-files-count');
  const listEl = byId('pending-files-list');
  const btnSubmit = byId('btn-submit');

  btnSubmit.disabled = submittingJobs || pendingVideoPaths.length === 0;
  btnSubmit.textContent = submittingJobs
    ? '正在提交...'
    : (pendingVideoPaths.length > 0 ? `开始任务 (${pendingVideoPaths.length})` : '开始任务');

  if (pendingVideoPaths.length === 0) {
    pendingListExpanded = false;
    box.hidden = true;
    listEl.textContent = '';
    return;
  }
  if (pendingVideoPaths.length <= PREVIEW_LIST_LIMIT) {
    pendingListExpanded = false;
  }
  box.hidden = false;
  const hasNonVideo = pendingVideoPaths.some((p) => isSrtPath(p) || isAudioPath(p));
  countEl.textContent = hasNonVideo
    ? `待提交 ${pendingVideoPaths.length} 项`
    : `待提交 ${pendingVideoPaths.length} 个视频`;
  listEl.textContent = '';

  const visibleCount = pendingListExpanded
    ? pendingVideoPaths.length
    : Math.min(pendingVideoPaths.length, PREVIEW_LIST_LIMIT);
  const frag = document.createDocumentFragment();
  for (let idx = 0; idx < visibleCount; idx += 1) {
    const p = pendingVideoPaths[idx];
    const li = document.createElement('li');
    li.className = 'pending-item';
    li.title = p;

    const parts = p.split(/[\\/]/).filter(Boolean);
    const name = parts.pop() || p;
    const parent = parts.pop() || '';

    const textWrap = document.createElement('span');
    textWrap.className = 'pending-name-wrap';
    const nameEl = document.createElement('span');
    nameEl.className = 'pending-name';
    nameEl.textContent = name;
    textWrap.appendChild(nameEl);
    if (isSrtPath(p)) {
      const srtTag = document.createElement('span');
      srtTag.className = 'pending-ext-tag';
      srtTag.textContent = 'SRT';
      textWrap.appendChild(srtTag);
    } else if (isAudioPath(p)) {
      const audioTag = document.createElement('span');
      audioTag.className = 'pending-ext-tag';
      audioTag.textContent = '音频';
      textWrap.appendChild(audioTag);
    }
    if (parent) {
      const parentEl = document.createElement('span');
      parentEl.className = 'pending-parent';
      parentEl.textContent = parent;
      textWrap.appendChild(parentEl);
    }

    const rmBtn = document.createElement('button');
    rmBtn.type = 'button';
    rmBtn.className = 'pending-remove-btn';
    rmBtn.title = `移除 ${name}`;
    rmBtn.setAttribute('aria-label', `移除 ${name}`);
    rmBtn.textContent = '×';
    rmBtn.disabled = submittingJobs;
    rmBtn.addEventListener('click', () => {
      if (submittingJobs) return;
      pendingVideoPaths.splice(idx, 1);
      renderPendingQueue();
    });

    li.append(textWrap, rmBtn);
    frag.appendChild(li);
  }
  if (pendingVideoPaths.length > visibleCount) {
    const moreLi = document.createElement('li');
    moreLi.className = 'list-expand-row';
    const moreBtn = document.createElement('button');
    moreBtn.type = 'button';
    moreBtn.className = 'list-expand-btn';
    moreBtn.textContent = `展开其余 ${pendingVideoPaths.length - visibleCount} 项（提交时包含全部 ${pendingVideoPaths.length} 项）`;
    moreBtn.addEventListener('click', () => {
      pendingListExpanded = true;
      renderPendingQueue();
    });
    moreLi.appendChild(moreBtn);
    frag.appendChild(moreLi);
  }
  listEl.appendChild(frag);
}

function addVideoPaths(paths, { truncated = false, limit = MAX_PENDING_VIDEO_PATHS } = {}) {
  if (submittingJobs) {
    showToast('正在提交任务，请稍候再添加文件', 'info');
    return;
  }
  if (!Array.isArray(paths) || !paths.length) return;
  const effLimit = Math.max(1, Number(limit || MAX_PENDING_VIDEO_PATHS));
  const existing = new Set(pendingVideoPaths.map((p) => p.toLowerCase()));
  let added = 0;
  let addedNonVideo = 0;
  let hitCap = Boolean(truncated);
  for (const raw of paths) {
    const cleaned = String(raw || '').trim();
    if (!cleaned) continue;
    const key = cleaned.toLowerCase();
    if (existing.has(key)) continue;
    if (pendingVideoPaths.length >= effLimit) {
      hitCap = true;
      break;
    }
    existing.add(key);
    pendingVideoPaths.push(cleaned);
    added += 1;
    if (isSrtPath(cleaned) || isAudioPath(cleaned)) addedNonVideo += 1;
  }
  renderPendingQueue();
  if (hitCap) {
    showToast(
      `桌面端单次最多添加 ${effLimit} 个文件（已保留前 ${pendingVideoPaths.length} 个）；更大媒体库建议使用命令行 --recursive --on-exists skip`,
      'warn',
      6500
    );
  } else if (added > 0) {
    showToast(addedNonVideo > 0 ? `已添加 ${added} 个文件` : `已添加 ${added} 个视频文件`, 'ok');
  }
}

async function fetchFullJobsSnapshot() {
  try {
    const { data, epoch, revision } = await requestJson('/api/jobs');
    const changed = applyJobsSnapshot(
      jobsState,
      data.jobs || [],
      epoch || data.epoch || 0,
      revision || data.revision || 0,
      Boolean(data.pausing)
    );
    if (changed) {
      renderJobsView(jobsState, fetchFullJobsSnapshot, jobViewHandlers);
    }
  } catch {
    // Will retry on next SSE or background poll
  }
}

function bindModalDismiss(modal, closeFn, closeButtons = []) {
  for (const btn of closeButtons) {
    if (btn) btn.addEventListener('click', closeFn);
  }
  modal.addEventListener('click', (ev) => {
    if (ev.target === modal) closeFn();
  });
  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape' && !modal.hidden) closeFn();
  });
}

function initConflictModal() {
  const modal = byId('conflict-modal');
  const btnClose = byId('btn-conflict-close');
  const btnCancel = byId('btn-conflict-cancel');
  const btnConfirm = byId('btn-conflict-confirm');
  const summaryEl = byId('conflict-summary');
  const detailsEl = byId('conflict-files-details');
  const detailsSummaryEl = byId('conflict-files-summary');
  const filesListEl = byId('conflict-files-list');
  const optSkip = byId('conflict-opt-skip');
  const optRename = byId('conflict-opt-rename');
  const optOverwrite = byId('conflict-opt-overwrite');

  let resolver = null;
  let activePreflight = null;

  function selectedStrategy() {
    if (optRename.checked) return 'rename';
    if (optOverwrite.checked) return 'overwrite';
    return 'skip';
  }

  function syncConfirmButton() {
    if (!activePreflight) return;
    const strat = selectedStrategy();
    const count = strat === 'skip' ? Number(activePreflight.new_count || 0) : Number(activePreflight.total || 0);
    if (count <= 0) {
      btnConfirm.disabled = true;
      btnConfirm.textContent = '无可处理任务';
    } else {
      btnConfirm.disabled = false;
      btnConfirm.textContent = `开始处理 ${count} 个`;
    }
  }

  function finish(choice) {
    modal.hidden = true;
    const cb = resolver;
    resolver = null;
    activePreflight = null;
    if (cb) cb(choice);
  }

  [optSkip, optRename, optOverwrite].forEach((el) => {
    el.addEventListener('change', syncConfirmButton);
  });
  bindModalDismiss(modal, () => finish(null), [btnClose, btnCancel]);
  btnConfirm.addEventListener('click', () => {
    if (btnConfirm.disabled) return;
    finish(selectedStrategy());
  });

  return {
    ask(preflight) {
      if (resolver) finish(null);
      activePreflight = preflight;
      const total = Number(preflight.total || 0);
      const existingCount = Number(preflight.existing_count || 0);
      const newCount = Number(preflight.new_count || 0);
      const hasBatchDup = (preflight.existing || []).some((it) => it.reason === 'batch' || it.reason === 'active');
      summaryEl.textContent = hasBatchDup
        ? `已选择 ${total} 个文件，其中 ${existingCount} 个存在目标字幕冲突（已有文件或同输出名撞车），${newCount} 个无冲突。`
        : `已选择 ${total} 个文件，其中 ${existingCount} 个目标位置已存在同名字幕，${newCount} 个待处理。`;
      detailsEl.open = false;
      detailsSummaryEl.textContent = `查看存在冲突的 ${existingCount} 个文件`;
      const existingItems = preflight.existing || [];
      const renderConflictItems = (expanded) => {
        filesListEl.textContent = '';
        const visibleCount = expanded ? existingItems.length : Math.min(existingItems.length, PREVIEW_LIST_LIMIT);
        const frag = document.createDocumentFragment();
        for (let i = 0; i < visibleCount; i += 1) {
          const item = existingItems[i];
          const li = document.createElement('li');
          li.textContent = `${item.input_name} -> ${item.output_name}`;
          li.title = item.output_path || '';
          frag.appendChild(li);
        }
        if (existingItems.length > visibleCount) {
          const moreLi = document.createElement('li');
          moreLi.className = 'list-expand-row';
          const moreBtn = document.createElement('button');
          moreBtn.type = 'button';
          moreBtn.className = 'list-expand-btn';
          moreBtn.textContent = `展开其余 ${existingItems.length - visibleCount} 个冲突文件`;
          moreBtn.addEventListener('click', () => renderConflictItems(true));
          moreLi.appendChild(moreBtn);
          frag.appendChild(moreLi);
        }
        filesListEl.appendChild(frag);
      };
      renderConflictItems(false);
      optSkip.checked = true;
      optRename.checked = false;
      optOverwrite.checked = false;
      syncConfirmButton();
      modal.hidden = false;
      return new Promise((resolve) => {
        resolver = resolve;
      });
    },
  };
}

function initReexportModal(onRecovered = null) {
  const modal = byId('reexport-modal');
  const btnClose = byId('btn-reexport-close');
  const btnCancel = byId('btn-reexport-cancel');
  const btnConfirm = byId('btn-reexport-confirm');
  const btnBrowse = byId('btn-reexport-browse');
  const titleEl = byId('reexport-job-title');
  const segEl = byId('reexport-mode-segmented');
  const modeInput = byId('reexport-mode');
  const noTrHintEl = byId('reexport-no-tr-hint');
  const outDirInput = byId('reexport-output-dir');

  let activeJob = null;
  let busy = false;

  function setMode(mode) {
    modeInput.value = mode;
    for (const btn of segEl.querySelectorAll('.seg-btn')) {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    }
  }

  function close() {
    if (busy) return;
    modal.hidden = true;
    activeJob = null;
  }

  segEl.addEventListener('click', (ev) => {
    const btn = ev.target.closest('.seg-btn');
    if (!btn || btn.disabled || !btn.dataset.mode) return;
    setMode(btn.dataset.mode);
  });

  btnBrowse.addEventListener('click', async () => {
    if (busy) return;
    btnBrowse.disabled = true;
    try {
      const { data } = await requestJson('/api/pick-output-dir', { method: 'POST' });
      if (data && data.path) {
        outDirInput.value = data.path;
      }
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnBrowse.disabled = false;
    }
  });

  bindModalDismiss(modal, close, [btnClose, btnCancel]);

  btnConfirm.addEventListener('click', async () => {
    if (!activeJob || busy) return;
    const outDir = outDirInput.value.trim();
    if (!outDir) {
      showToast('请先选择或填写保存文件夹', 'warn');
      return;
    }
    busy = true;
    btnConfirm.disabled = true;
    btnConfirm.textContent = '导出中...';
    try {
      const { data } = await requestJson(`/api/jobs/${encodeURIComponent(activeJob.id)}/reexport`, {
        method: 'POST',
        body: { mode: modeInput.value, output_dir: outDir },
      });
      showToast(`已另存字幕 -> ${data.output_name || data.output_path}`, 'ok');
      busy = false;
      close();
      if (data && data.recovered && typeof onRecovered === 'function') {
        onRecovered();
      }
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      busy = false;
      btnConfirm.disabled = false;
      btnConfirm.textContent = '导出字幕';
    }
  });

  return {
    open(job) {
      activeJob = job;
      titleEl.textContent = job.video_name || job.id;
      const hasTr =
        job.status === 'export_failed'
          ? job.mode !== 'ja_only'
          : Boolean(job.archive_has_translation);
      const langLabel = job.target_lang || '简体中文';
      const btnZh = segEl.querySelector('[data-mode="zh"]');
      const btnBi = segEl.querySelector('[data-mode="bilingual"]');
      if (btnZh) {
        btnZh.textContent = langLabel;
        btnZh.disabled = !hasTr;
      }
      if (btnBi) {
        btnBi.disabled = !hasTr;
      }
      noTrHintEl.hidden = hasTr;
      setMode(hasTr ? (job.mode === 'bilingual' ? 'bilingual' : 'zh') : 'ja_only');
      outDirInput.value = job.output_dir || '';
      modal.hidden = false;
    },
  };
}

function initMuxModal() {
  const modal = byId('mux-modal');
  const btnClose = byId('btn-mux-close');
  const btnCancel = byId('btn-mux-cancel');
  const btnConfirm = byId('btn-mux-confirm');
  const btnBrowse = byId('btn-mux-browse');
  const titleEl = byId('mux-job-title');
  const segEl = byId('mux-mode-segmented');
  const modeInput = byId('mux-mode');
  const modeHintEl = byId('mux-mode-hint');
  const noTrHintEl = byId('mux-no-tr-hint');
  const outDirInput = byId('mux-output-dir');
  const progressBox = byId('mux-progress-box');
  const progressLabel = byId('mux-progress-label');
  const progressFill = byId('mux-progress-fill');

  let activeJob = null;
  let starting = false;
  let running = false;
  let lastState = null;
  let lastSeq = 0;
  let lastFinishedSeq = 0;

  function isActiveJobRunning(st = lastState) {
    return Boolean(
      running
      && activeJob
      && st
      && String(st.job_id || '') === String(activeJob.id || '')
    );
  }

  function isOtherJobRunning(st = lastState) {
    return Boolean(
      running
      && activeJob
      && st
      && st.job_id
      && String(st.job_id) !== String(activeJob.id || '')
    );
  }

  function setMode(mode) {
    modeInput.value = mode;
    for (const btn of segEl.querySelectorAll('.seg-btn')) {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    }
    if (modeHintEl) {
      modeHintEl.hidden = mode !== 'dual';
    }
  }

  function syncUiState(st = lastState) {
    const thisRunning = isActiveJobRunning(st);
    const otherRunning = isOtherJobRunning(st);
    const isBusy = starting || thisRunning || otherRunning;
    btnConfirm.disabled = isBusy;
    btnConfirm.textContent = (starting || thisRunning) ? '封装中...' : '开始封装';
    btnBrowse.disabled = isBusy;
    outDirInput.disabled = isBusy;
    btnCancel.textContent = thisRunning ? '取消封装' : (otherRunning ? '关闭' : '取消');
    if (thisRunning) {
      progressBox.hidden = false;
      const pct = Math.max(0, Math.min(100, Math.round(((st && st.progress) || 0) * 100)));
      progressLabel.textContent = (st && st.message) || `正在无损封装 MKV（${pct}%）...`;
      progressFill.style.width = `${pct}%`;
    } else if (otherRunning) {
      progressBox.hidden = false;
      const otherName = (st && (st.video_name || st.job_id)) || '另一任务';
      progressLabel.textContent = `当前正在封装其他任务（${otherName}），请等待完成或从该任务取消。`;
      progressFill.style.width = '0%';
    } else {
      progressBox.hidden = true;
      progressFill.style.width = '0%';
    }
  }

  function closeModal() {
    if (starting) return;
    modal.hidden = true;
    activeJob = null;
  }

  segEl.addEventListener('click', (ev) => {
    if (starting || running) return;
    const btn = ev.target.closest('.seg-btn');
    if (!btn || btn.disabled || !btn.dataset.mode) return;
    setMode(btn.dataset.mode);
  });

  btnBrowse.addEventListener('click', async () => {
    if (starting || running) return;
    btnBrowse.disabled = true;
    try {
      const { data } = await requestJson('/api/pick-output-dir', { method: 'POST' });
      if (data && data.path) {
        outDirInput.value = data.path;
      }
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnBrowse.disabled = starting || running;
    }
  });

  bindModalDismiss(modal, closeModal, [btnClose]);
  btnCancel.addEventListener('click', async () => {
    if (isActiveJobRunning(lastState)) {
      btnCancel.disabled = true;
      try {
        await requestJson('/api/mux/cancel', {
          method: 'POST',
          body: {
            job_id: activeJob ? activeJob.id : '',
            mux_id: lastState ? (lastState.mux_id || '') : '',
          },
        });
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        btnCancel.disabled = false;
      }
      return;
    }
    closeModal();
  });

  btnConfirm.addEventListener('click', async () => {
    if (!activeJob || starting || running) return;
    starting = true;
    syncUiState();
    try {
      const { data } = await requestJson(`/api/jobs/${encodeURIComponent(activeJob.id)}/mux`, {
        method: 'POST',
        body: { mode: modeInput.value, output_dir: outDirInput.value.trim() },
      });
      starting = false;
      syncUiState();
      handleMuxState(data, { fromInit: false });
    } catch (err) {
      starting = false;
      syncUiState();
      showToast(err.message, 'error');
    }
  });

  function handleMuxState(st, { fromInit = false } = {}) {
    if (!st || typeof st !== 'object') return;
    const state = String(st.state || 'idle');
    const seq = Number(st.seq || 0);
    // Drop stale snapshots (e.g. a POST response returning `running` after SSE already delivered `done`).
    if (seq > 0 && seq < lastSeq) return;
    if (seq > 0 && seq === lastSeq && state === 'running' && lastFinishedSeq >= seq) return;
    if (seq > lastSeq) lastSeq = seq;

    lastState = st;
    running = state === 'running';
    syncUiState(st);
    if (fromInit) {
      if (seq > 0 && state !== 'running') {
        lastFinishedSeq = Math.max(lastFinishedSeq, seq);
      }
      return;
    }
    if (state === 'running' || seq <= 0 || seq <= lastFinishedSeq) return;
    lastFinishedSeq = seq;
    if (state === 'done') {
      showToast(`已封装 MKV -> ${st.output_name || st.output_path}`, 'ok');
      if (!activeJob || String(activeJob.id) === String(st.job_id || '')) {
        modal.hidden = true;
        activeJob = null;
      }
    } else if (state === 'cancelled') {
      showToast('已取消 MKV 封装', 'warn');
    } else if (state === 'error') {
      showToast(st.error || st.message || 'MKV 封装失败', 'error');
    }
  }

  return {
    open(job) {
      activeJob = job;
      titleEl.textContent = job.video_name || job.id;
      const hasTr = Boolean(job.archive_has_translation);
      const langLabel = job.target_lang || '简体中文';
      const btnZh = segEl.querySelector('[data-mode="zh"]');
      const btnBi = segEl.querySelector('[data-mode="bilingual"]');
      const btnDual = segEl.querySelector('[data-mode="dual"]');
      if (btnZh) {
        btnZh.textContent = langLabel;
        btnZh.disabled = !hasTr;
      }
      if (btnBi) btnBi.disabled = !hasTr;
      if (btnDual) btnDual.disabled = !hasTr;
      noTrHintEl.hidden = hasTr;
      const defaultMode = hasTr
        ? (job.mode === 'bilingual' ? 'bilingual' : (job.mode === 'ja_only' ? 'ja_only' : 'zh'))
        : 'ja_only';
      setMode(defaultMode);
      outDirInput.value = '';
      syncUiState(lastState);
      modal.hidden = false;
    },
    handleMuxState,
  };
}

function initFilePickerAndSubmit(settingsCtrl, conflictModal) {
  const dropZone = byId('drop-zone');
  const btnFolder = byId('btn-add-folder');
  const btnBrowseOutDir = byId('btn-browse-output-dir');
  const btnClearPending = byId('btn-clear-pending');
  const btnSubmit = byId('btn-submit');
  const modeSel = byId('r-mode');
  const outDirInput = byId('f-output-dir');
  let picking = false;

  const setPicking = (busy) => {
    picking = busy;
    const locked = busy || submittingJobs;
    dropZone.classList.toggle('picking', locked);
    dropZone.setAttribute('aria-busy', locked ? 'true' : 'false');
    btnFolder.disabled = locked;
    if (btnClearPending) btnClearPending.disabled = submittingJobs;
    if (btnBrowseOutDir) btnBrowseOutDir.disabled = locked;
  };

  window.__javSubHandleNativeDrop = async (rawPaths) => {
    dropZone.classList.remove('dragover');
    if (submittingJobs) {
      showToast('正在提交任务，请稍候再拖入文件', 'info');
      return;
    }
    if (!Array.isArray(rawPaths) || !rawPaths.length) return;
    try {
      const { data } = await requestJson('/api/resolve-dropped', {
        method: 'POST',
        body: { paths: rawPaths },
      });
      if (!(data.paths || []).length) {
        showToast('拖入的内容中没有支持的视频、音频或 SRT 文件', 'info');
      } else {
        addVideoPaths(data.paths, {
          truncated: Boolean(data.truncated),
          limit: Number(data.limit || MAX_PENDING_VIDEO_PATHS),
        });
      }
    } catch (err) {
      showToast(err.message, 'error');
    }
  };

  dropZone.addEventListener('click', async () => {
    if (picking || submittingJobs) return;
    setPicking(true);
    try {
      const { data } = await requestJson('/api/pick-files', { method: 'POST' });
      addVideoPaths(data.paths || [], {
        truncated: Boolean(data.truncated),
        limit: Number(data.limit || MAX_PENDING_VIDEO_PATHS),
      });
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      setPicking(false);
    }
  });

  dropZone.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter' || ev.key === ' ') {
      ev.preventDefault();
      dropZone.click();
    }
  });

  dropZone.addEventListener('dragover', (ev) => {
    ev.preventDefault();
    dropZone.classList.add('dragover');
  });
  dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
  });
  dropZone.addEventListener('drop', (ev) => {
    ev.preventDefault();
    dropZone.classList.remove('dragover');
    if (submittingJobs) {
      showToast('正在提交任务，请稍候再拖入文件', 'info');
      return;
    }
    if (window.pywebview) {
      // Desktop WebView2 handles file/folder paths via pywebview DOM drop hook.
      return;
    }
    const files = Array.from(ev.dataTransfer?.files || []);
    const paths = files.map((f) => f.path || '').filter(Boolean);
    if (!paths.length) {
      showToast('浏览器环境无法直接读取拖入文件的本机路径，请点击选择文件', 'warn');
      return;
    }
    addVideoPaths(paths);
  });

  if (btnBrowseOutDir) {
    btnBrowseOutDir.addEventListener('click', async () => {
      if (picking || submittingJobs) return;
      setPicking(true);
      try {
        const { data } = await requestJson('/api/pick-output-dir', { method: 'POST' });
        if (data && data.path) {
          outDirInput.value = data.path;
          saveFormPreferences();
        }
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        setPicking(false);
      }
    });
  }

  btnFolder.addEventListener('click', async () => {
    if (picking || submittingJobs) return;
    setPicking(true);
    try {
      const { data } = await requestJson('/api/pick-folder', { method: 'POST' });
      if (!(data.paths || []).length) {
        showToast('未在所选文件夹中找到支持的视频或音频文件', 'info');
      } else {
        addVideoPaths(data.paths, {
          truncated: Boolean(data.truncated),
          limit: Number(data.limit || MAX_PENDING_VIDEO_PATHS),
        });
      }
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      setPicking(false);
    }
  });

  btnClearPending.addEventListener('click', () => {
    if (submittingJobs) return;
    pendingVideoPaths = [];
    renderPendingQueue();
  });

  const segEl = byId('mode-segmented');
  if (segEl) {
    segEl.addEventListener('click', (ev) => {
      const btn = ev.target.closest('.seg-btn');
      if (!btn || !btn.dataset.mode) return;
      modeSel.value = btn.dataset.mode;
      syncSegmentedModeUi(modeSel.value);
      modeSel.dispatchEvent(new Event('change', { bubbles: true }));
    });
  }
  modeSel.addEventListener('change', () => {
    syncSegmentedModeUi(modeSel.value);
    saveFormPreferences();
  });
  outDirInput.addEventListener('change', saveFormPreferences);

  btnSubmit.addEventListener('click', async () => {
    if (submittingJobs || !pendingVideoPaths.length) return;
    const batchPaths = pendingVideoPaths.slice();
    const mode = modeSel.value;
    if (mode === 'ja_only' && batchPaths.some(isSrtPath)) {
      showToast('导入日文 SRT 仅支持翻译导出，请先切换为译文或双语模式', 'warn', 4500);
      return;
    }
    submittingJobs = true;
    setPicking(picking);
    renderPendingQueue();
    saveFormPreferences();
    const outDir = outDirInput.value.trim();
    try {
      await settingsCtrl.flushIfDirty();
      let onExists = 'rename';
      const { data: preflight } = await requestJson('/api/jobs/preflight', {
        method: 'POST',
        body: {
          video_paths: batchPaths,
          mode,
          output_dir: outDir,
        },
      });
      if (preflight && Number(preflight.existing_count || 0) > 0) {
        const chosen = await conflictModal.ask(preflight);
        if (!chosen) {
          return;
        }
        onExists = chosen;
      }
      const { data: created } = await requestJson('/api/jobs', {
        method: 'POST',
        body: {
          video_paths: batchPaths,
          mode,
          output_dir: outDir,
          max_workers: settingsCtrl.getMaxWorkers(),
          on_exists: onExists,
        },
      });
      pendingVideoPaths = [];
      const skippedCount = Number(created?.skipped_count || 0);
      const createdCount = Array.isArray(created?.ids) ? created.ids.length : 0;
      if (skippedCount > 0) {
        showToast(`已提交 ${createdCount} 个任务，跳过 ${skippedCount} 个已有字幕的文件`, 'ok');
      }
      await fetchFullJobsSnapshot();
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      submittingJobs = false;
      setPicking(picking);
      renderPendingQueue();
    }
  });

  const btnTogglePause = byId('btn-toggle-pause-all');
  if (btnTogglePause) {
    btnTogglePause.addEventListener('click', async () => {
      const isResume = btnTogglePause.dataset.action === 'resume';
      btnTogglePause.disabled = true;
      try {
        const { data } = await requestJson(isResume ? '/api/jobs/resume-all' : '/api/jobs/pause-all', { method: 'POST' });
        if (data && data.message) {
          showToast(data.message, 'warn', 5000);
        }
        await fetchFullJobsSnapshot();
      } catch (err) {
        btnTogglePause.disabled = false;
        showToast(err.message, 'error');
      }
    });
  }

  const btnClearDone = byId('btn-clear-done');
  btnClearDone.addEventListener('click', async () => {
    try {
      await requestJson('/api/jobs', { method: 'DELETE' });
      await fetchFullJobsSnapshot();
    } catch (err) {
      showToast(err.message, 'error');
    }
  });
}

function renderVersionTrigger() {
  const trigger = byId('btn-update-trigger');
  if (!trigger) return;
  const curVer = (latestUpdateStatus && latestUpdateStatus.current_version) || appVersionText || '--';
  if (latestUpdateStatus && latestUpdateStatus.update_available && latestUpdateStatus.latest_version) {
    trigger.textContent = `v${curVer} · ↑ v${latestUpdateStatus.latest_version}`;
    trigger.classList.add('has-update');
    return;
  }
  if (latestModelUpdateStatus && latestModelUpdateStatus.show_sidebar_notice) {
    trigger.textContent = `v${curVer} · 模型可更新`;
    trigger.classList.add('has-update');
    return;
  }
  trigger.textContent = `v${curVer}`;
  trigger.classList.remove('has-update');
}

function renderErrorDetails(detailsId, textId, detailText) {
  const detailsEl = byId(detailsId);
  const textEl = byId(textId);
  if (!detailsEl || !textEl) return;
  const cleaned = String(detailText || '').trim();
  if (!cleaned) {
    detailsEl.hidden = true;
    detailsEl.open = false;
    textEl.textContent = '';
    return;
  }
  if (textEl.textContent !== cleaned) {
    detailsEl.open = false;
    textEl.textContent = cleaned;
  }
  detailsEl.hidden = false;
}

function renderUpdateStatus(status) {
  if (!status) return;
  latestUpdateStatus = status;
  const verInfo = byId('update-version-info');
  const statusText = byId('update-status-text');
  const progWrap = byId('update-progress-wrap');
  const progBar = byId('update-progress-bar');
  const notes = byId('update-notes');
  const autoCheck = byId('update-auto-check');
  const btnCheck = byId('btn-update-check');
  const btnOpen = byId('btn-update-open');
  const btnCancel = byId('btn-update-cancel');
  const btnStart = byId('btn-update-start');

  const curVer = status.current_version || appVersionText || '--';
  if (status.update_available && status.latest_version) {
    verInfo.textContent = `当前版本：v${curVer}  →  最新版本：v${status.latest_version}`;
  } else {
    verInfo.textContent = `当前版本：v${curVer}`;
  }
  renderVersionTrigger();

  statusText.textContent = status.message || '';
  renderErrorDetails('update-error-details', 'update-error-detail-text', status.error_detail);
  autoCheck.checked = Boolean(status.auto_check_enabled);

  const isDownloading = status.state === 'downloading';
  progWrap.hidden = !isDownloading;
  if (isDownloading) {
    progBar.style.width = `${Math.max(0, Math.min(100, Number(status.progress || 0)))}%`;
  }

  notes.hidden = !status.release_notes;
  notes.textContent = status.release_notes || '';

  btnOpen.hidden = !status.html_url;
  btnCancel.hidden = !isDownloading;
  btnStart.hidden = !status.update_available || isDownloading || Boolean(status.is_git_checkout);
  btnCheck.disabled = isDownloading || status.state === 'checking';
}

function renderModelUpdateStatus(status) {
  if (!status) return;
  const prevBusy = Boolean(
    latestModelUpdateStatus &&
      (latestModelUpdateStatus.state === 'downloading' || latestModelUpdateStatus.state === 'verifying')
  );
  latestModelUpdateStatus = status;

  const activeInfo = byId('model-update-active-info');
  const statusText = byId('model-update-status-text');
  const progWrap = byId('model-update-progress-wrap');
  const progBar = byId('model-update-progress-bar');
  const btnCheck = byId('btn-model-check');
  const btnStart = byId('btn-model-start');
  const btnCancel = byId('btn-model-cancel');

  const isBusy = status.state === 'downloading' || status.state === 'verifying';
  if (activeInfo) {
    activeInfo.textContent = status.active_summary || '当前：本地权重';
  }
  if (statusText) {
    statusText.textContent = status.message || '尚未检查更新';
  }
  renderErrorDetails('model-update-error-details', 'model-update-error-detail-text', status.error_detail);
  if (progWrap && progBar) {
    progWrap.hidden = !isBusy;
    if (isBusy) {
      progBar.style.width = `${Math.max(0, Math.min(100, Number(status.progress || 0)))}%`;
    }
  }
  if (btnCheck) {
    btnCheck.disabled = isBusy || status.state === 'checking' || Boolean(status.is_custom);
  }
  if (btnCancel) {
    btnCancel.hidden = status.state !== 'downloading';
  }
  if (btnStart) {
    btnStart.hidden = isBusy || !status.can_update || Boolean(status.is_custom);
  }

  syncModelUpdatePanel(status);
  renderVersionTrigger();

  if (prevBusy && status.state === 'up_to_date') {
    showToast(status.message || '语音识别模型已更新，下次任务自动生效', 'ok');
    refreshModelRequirements(false);
  } else if (prevBusy && status.state === 'error' && status.message) {
    showToast(status.message, 'error');
  }
}

function initUpdateModal() {
  const modal = byId('update-modal');
  const trigger = byId('btn-update-trigger');
  const btnClose = byId('btn-update-close');
  const btnCheck = byId('btn-update-check');
  const btnOpen = byId('btn-update-open');
  const btnCancel = byId('btn-update-cancel');
  const btnStart = byId('btn-update-start');
  const autoCheck = byId('update-auto-check');

  const btnModelCheck = byId('btn-model-check');
  const btnModelStart = byId('btn-model-start');
  const btnModelCancel = byId('btn-model-cancel');
  const btnSidebarModelUpdate = byId('btn-sidebar-model-update');
  const btnSidebarModelCancel = byId('btn-sidebar-model-cancel');
  const btnSidebarModelDismiss = byId('btn-sidebar-model-dismiss');

  async function triggerModelUpdateStart() {
    btnModelStart.disabled = true;
    btnSidebarModelUpdate.disabled = true;
    try {
      const { data } = await requestJson('/api/model-update/start', { method: 'POST' });
      renderModelUpdateStatus(data);
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnModelStart.disabled = false;
      btnSidebarModelUpdate.disabled = false;
    }
  }

  async function triggerModelUpdateCancel() {
    btnModelCancel.disabled = true;
    btnSidebarModelCancel.disabled = true;
    try {
      const { data } = await requestJson('/api/model-update/cancel', { method: 'POST' });
      renderModelUpdateStatus(data);
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnModelCancel.disabled = false;
      btnSidebarModelCancel.disabled = false;
    }
  }

  trigger.addEventListener('click', async () => {
    modal.hidden = false;
    const blockedHint = byId('update-blocked-hint');
    if (blockedHint) blockedHint.hidden = !hasUnfinishedJobs(jobsState);
    try {
      const [{ data: appData }, { data: modelData }] = await Promise.all([
        requestJson('/api/update/status', { noCoalesce: true }),
        requestJson('/api/model-update/status', { noCoalesce: true }),
      ]);
      renderUpdateStatus(appData);
      renderModelUpdateStatus(modelData);
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  bindModalDismiss(modal, () => { modal.hidden = true; }, [btnClose]);

  btnCheck.addEventListener('click', async () => {
    btnCheck.disabled = true;
    try {
      const { data } = await requestJson('/api/update/check', { method: 'POST' });
      renderUpdateStatus(data);
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnCheck.disabled = false;
    }
  });

  btnOpen.addEventListener('click', () => {
    if (latestUpdateStatus?.html_url) {
      window.open(latestUpdateStatus.html_url, '_blank', 'noopener');
    }
  });

  btnStart.addEventListener('click', async () => {
    btnStart.disabled = true;
    try {
      const { data } = await requestJson('/api/update/start', { method: 'POST' });
      renderUpdateStatus(data);
      appendLogLine('已开始下载新版本安装包...', 'info');
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnStart.disabled = false;
    }
  });

  btnCancel.addEventListener('click', async () => {
    btnCancel.disabled = true;
    try {
      const { data } = await requestJson('/api/update/cancel', { method: 'POST' });
      renderUpdateStatus(data);
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnCancel.disabled = false;
    }
  });

  autoCheck.addEventListener('change', async () => {
    autoCheck.disabled = true;
    try {
      const { data } = await requestJson('/api/update/auto-check', {
        method: 'POST',
        body: { enabled: autoCheck.checked },
      });
      renderUpdateStatus(data);
    } catch (err) {
      autoCheck.checked = !autoCheck.checked;
      showToast(err.message, 'error');
    } finally {
      autoCheck.disabled = false;
    }
  });

  btnModelCheck.addEventListener('click', async () => {
    btnModelCheck.disabled = true;
    try {
      const { data } = await requestJson('/api/model-update/check', { method: 'POST' });
      renderModelUpdateStatus(data);
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnModelCheck.disabled = false;
    }
  });

  btnModelStart.addEventListener('click', triggerModelUpdateStart);
  btnModelCancel.addEventListener('click', triggerModelUpdateCancel);
  btnSidebarModelUpdate.addEventListener('click', triggerModelUpdateStart);
  btnSidebarModelCancel.addEventListener('click', triggerModelUpdateCancel);
  btnSidebarModelDismiss.addEventListener('click', async () => {
    btnSidebarModelDismiss.disabled = true;
    try {
      const { data } = await requestJson('/api/model-update/dismiss', { method: 'POST' });
      renderModelUpdateStatus(data);
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnSidebarModelDismiss.disabled = false;
    }
  });
}

function formatStorageBytes(numBytes) {
  const size = Math.max(0, Number(numBytes) || 0);
  if (size >= 1024 ** 3) return `${(size / 1024 ** 3).toFixed(2)} GB`;
  if (size >= 1024 ** 2) return `${(size / 1024 ** 2).toFixed(1)} MB`;
  if (size >= 1024) return `${(size / 1024).toFixed(0)} KB`;
  return `${size} B`;
}

function createStorageController() {
  const btnTrigger = byId('btn-storage-trigger');
  const modal = byId('storage-modal');
  const btnClose = byId('btn-storage-close');
  const cleaningBadge = byId('storage-cleaning-badge');
  const totalSizeEl = byId('storage-total-size');
  const loadingEl = byId('storage-loading');
  const contentEl = byId('storage-content');
  const recListEl = byId('storage-recommended-list');
  const advDetailsEl = byId('storage-advanced-details');
  const advMetaEl = byId('storage-advanced-meta');
  const advListEl = byId('storage-advanced-list');
  const modelsWrapEl = byId('storage-obsolete-models-wrap');
  const modelsSizeEl = byId('storage-obsolete-models-size');
  const modelDisabledHintEl = byId('storage-model-disabled-hint');
  const modelsListEl = byId('storage-obsolete-models-list');
  const pausedHintEl = byId('storage-paused-hint');
  const protectedMetaEl = byId('storage-protected-meta');
  const btnOpenModels = byId('btn-storage-open-models');
  const blockedHintEl = byId('storage-blocked-hint');
  const lastResultEl = byId('storage-last-result');
  const btnRefresh = byId('btn-storage-refresh');
  const btnClean = byId('btn-storage-clean');
  const btnConfirmCancel = byId('btn-storage-confirm-cancel');
  const btnConfirmRun = byId('btn-storage-confirm-run');

  let summary = null;
  let loading = false;
  let cleaning = false;
  let confirming = false;
  let awaitingResult = false;
  let lastSeq = 0;
  let lastFinishedSeq = 0;
  let lastAnnouncedSeq = 0;
  let lastAnnouncedFinishedAt = 0;
  let scanReqId = 0;

  function resetConfirm() {
    confirming = false;
    btnClean.hidden = false;
    btnConfirmCancel.hidden = true;
    btnConfirmRun.hidden = true;
  }

  function clearRenderedLists() {
    recListEl.replaceChildren();
    advListEl.replaceChildren();
    modelsListEl.replaceChildren();
  }

  function getSelectedItems() {
    const categories = [];
    const modelItemIds = [];
    let selectedBytes = 0;
    let asrCacheChecked = false;
    if (loading || !summary) {
      return { categories, modelItemIds, selectedBytes, asrCacheChecked };
    }
    modal.querySelectorAll('input[data-storage-cat]').forEach((box) => {
      if (box.checked && !box.disabled) {
        const cid = box.dataset.storageCat;
        categories.push(cid);
        selectedBytes += Number(box.dataset.storageBytes || 0);
        if (cid === 'asr_cache') asrCacheChecked = true;
      }
    });
    modal.querySelectorAll('input[data-storage-model]').forEach((box) => {
      if (box.checked && !box.disabled) {
        modelItemIds.push(box.dataset.storageModel);
        selectedBytes += Number(box.dataset.storageBytes || 0);
      }
    });
    return { categories, modelItemIds, selectedBytes, asrCacheChecked };
  }

  function syncActionState() {
    cleaningBadge.hidden = !cleaning;
    btnClose.disabled = cleaning;
    btnRefresh.disabled = cleaning || loading;
    btnOpenModels.disabled = cleaning;

    modal.querySelectorAll('input[type="checkbox"]').forEach((box) => {
      const empty = box.dataset.storageEmpty === '1';
      box.disabled = cleaning || loading || empty;
      const row = box.closest('.storage-row');
      if (row) row.classList.toggle('is-disabled', box.disabled);
    });

    const { categories, modelItemIds, selectedBytes, asrCacheChecked } = getSelectedItems();
    const hasSelection = categories.length > 0 || modelItemIds.length > 0;
    const canClean = !loading && Boolean(summary?.can_clean) && !cleaning;

    pausedHintEl.hidden = !(!loading && Boolean(summary?.has_paused_jobs) && asrCacheChecked);

    if (cleaning) {
      resetConfirm();
      btnClean.disabled = true;
      btnClean.textContent = '正在清理...';
      btnConfirmRun.disabled = true;
      return;
    }

    if (loading || !summary) {
      resetConfirm();
      btnClean.textContent = '清理所选';
      btnClean.disabled = true;
      btnConfirmRun.disabled = true;
      return;
    }

    btnClean.textContent = hasSelection
      ? `清理所选（约 ${formatStorageBytes(selectedBytes)}）`
      : '清理所选';
    btnClean.disabled = !canClean || !hasSelection;
    if (!hasSelection || !canClean) {
      resetConfirm();
    }
    btnConfirmRun.disabled = !canClean || !hasSelection;
    btnConfirmCancel.disabled = cleaning;
  }

  function buildCheckboxRow({ attrName, id, title, desc, bytes, sizeLabel, files, checked }) {
    const label = document.createElement('label');
    const isEmpty = bytes <= 0 && files <= 0;
    label.className = `storage-row${isEmpty ? ' is-disabled' : ''}`;

    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.dataset[attrName] = id;
    checkbox.dataset.storageBytes = String(bytes);
    checkbox.dataset.storageEmpty = isEmpty ? '1' : '0';
    checkbox.checked = Boolean(checked && !isEmpty);
    checkbox.disabled = isEmpty || cleaning || loading;
    checkbox.addEventListener('change', () => {
      resetConfirm();
      syncActionState();
    });

    const main = document.createElement('div');
    main.className = 'storage-row-main';

    const head = document.createElement('div');
    head.className = 'storage-row-head';

    const titleEl = document.createElement('span');
    titleEl.className = 'storage-row-title';
    titleEl.textContent = title;

    const sizeEl = document.createElement('span');
    sizeEl.className = 'storage-row-size';
    sizeEl.textContent = files > 0 ? `${sizeLabel} · ${files} 个文件` : sizeLabel;

    head.appendChild(titleEl);
    head.appendChild(sizeEl);
    main.appendChild(head);

    if (desc) {
      const descEl = document.createElement('div');
      descEl.className = 'storage-row-desc';
      descEl.textContent = desc;
      main.appendChild(descEl);
    }

    label.appendChild(checkbox);
    label.appendChild(main);
    return label;
  }

  function renderLastResultBanner(res) {
    if (!res || !res.finished_at) {
      lastResultEl.hidden = true;
      lastResultEl.textContent = '';
      return;
    }
    if (res.error) {
      lastResultEl.hidden = false;
      lastResultEl.textContent = `上次清理失败：${res.error}`;
      return;
    }
    const skipText = res.skipped_files > 0 ? `，跳过 ${res.skipped_files} 个占用或受保护项` : '';
    lastResultEl.hidden = false;
    lastResultEl.textContent = `上次清理：共删除 ${res.deleted_files} 个文件，释放约 ${res.freed_size_label}${skipText}。`;
  }

  function renderSummary(data) {
    const seq = Number(data.seq || 0);
    const dataCleaning = Boolean(data.cleaning);
    const resSeq = Number(data.last_result?.seq || 0);
    if (seq > lastSeq) lastSeq = seq;
    if (!dataCleaning && resSeq > 0) {
      lastFinishedSeq = Math.max(lastFinishedSeq, resSeq);
    }
    summary = data;
    loading = false;
    if (!(dataCleaning && seq > 0 && seq <= lastFinishedSeq)) {
      cleaning = dataCleaning;
    }
    totalSizeEl.textContent = data.total_tracked_size_label || '--';

    clearRenderedLists();

    let advBytes = 0;
    for (const cat of data.categories || []) {
      const row = buildCheckboxRow({
        attrName: 'storageCat',
        id: cat.id,
        title: cat.label,
        desc: cat.description,
        bytes: Number(cat.bytes || 0),
        sizeLabel: cat.size_label || '0 B',
        files: Number(cat.files || 0),
        checked: Boolean(cat.default_checked),
      });
      if (cat.group === 'recommended') {
        recListEl.appendChild(row);
      } else {
        advBytes += Number(cat.bytes || 0);
        advListEl.appendChild(row);
      }
    }

    const obsoleteModels = data.obsolete_models || [];
    const modelDisabledReason = String(data.model_cleanup_disabled_reason || '');
    advBytes += Number(data.obsolete_models_bytes || 0);
    advMetaEl.textContent = formatStorageBytes(advBytes);

    if (obsoleteModels.length > 0 || modelDisabledReason) {
      modelsWrapEl.hidden = false;
      modelsSizeEl.textContent = data.obsolete_models_size_label || '0 B';
      modelDisabledHintEl.hidden = !modelDisabledReason;
      modelDisabledHintEl.textContent = modelDisabledReason;
      for (const item of obsoleteModels) {
        modelsListEl.appendChild(
          buildCheckboxRow({
            attrName: 'storageModel',
            id: item.id,
            title: item.label,
            desc: '',
            bytes: Number(item.bytes || 0),
            sizeLabel: item.size_label || '0 B',
            files: Number(item.files || 0),
            checked: false,
          })
        );
      }
    } else {
      modelsWrapEl.hidden = true;
    }

    const prot = data.protected_models || {};
    protectedMetaEl.textContent = `${prot.size_label || '0 B'} · ${Number(prot.files || 0)} 个文件（受保护，自动清理不会删除）`;

    const blocked = String(data.blocked_reason || '');
    blockedHintEl.hidden = !blocked;
    blockedHintEl.textContent = blocked;

    renderLastResultBanner(data.last_result);
    loading = false;
    loadingEl.hidden = true;
    contentEl.hidden = false;
    resetConfirm();
    syncActionState();
  }

  async function refreshSummary({ showLoading = false } = {}) {
    const reqId = ++scanReqId;
    loading = true;
    summary = null;
    resetConfirm();
    clearRenderedLists();
    if (showLoading) {
      totalSizeEl.textContent = '--';
      loadingEl.textContent = '正在统计存储占用...';
      loadingEl.hidden = false;
      contentEl.hidden = true;
    }
    syncActionState();
    try {
      const { data } = await requestJson('/api/storage/summary');
      if (reqId !== scanReqId) return;
      renderSummary(data);
    } catch (err) {
      if (reqId !== scanReqId) return;
      loading = false;
      summary = null;
      loadingEl.textContent = `统计失败：${err.message}`;
      loadingEl.hidden = false;
      contentEl.hidden = true;
      syncActionState();
      showToast(`统计存储空间失败：${err.message}`, 'error');
    }
  }

  function handleStorageState(st, { fromInit = false } = {}) {
    if (!st) return;
    const seq = Number(st.seq || 0);
    const isCleaning = Boolean(st.cleaning);
    const res = st.last_result || null;
    const resSeq = Number(res?.seq || 0);
    const finAt = Number(res?.finished_at || 0);

    // Drop out-of-order status frames and never let a late cleaning=true override a finished same-seq frame.
    if (seq > 0 && seq < lastSeq) return;
    if (isCleaning && seq > 0 && seq <= lastFinishedSeq) return;
    if (seq > lastSeq) lastSeq = seq;

    cleaning = isCleaning;

    if (fromInit && !awaitingResult) {
      if (resSeq > 0) lastAnnouncedSeq = Math.max(lastAnnouncedSeq, resSeq);
      if (finAt > 0) lastAnnouncedFinishedAt = Math.max(lastAnnouncedFinishedAt, finAt);
    }

    if (!isCleaning && res) {
      if (resSeq > 0) lastFinishedSeq = Math.max(lastFinishedSeq, resSeq);
      const isNewResult =
        (resSeq > 0 && resSeq > lastAnnouncedSeq) ||
        (resSeq === 0 && finAt > lastAnnouncedFinishedAt);
      if (isNewResult) {
        if (resSeq > 0) lastAnnouncedSeq = Math.max(lastAnnouncedSeq, resSeq);
        if (finAt > 0) lastAnnouncedFinishedAt = Math.max(lastAnnouncedFinishedAt, finAt);
        awaitingResult = false;
        if (res.error) {
          showToast(`存储清理失败：${res.error}`, 'error');
        } else {
          const skipNote = res.skipped_files > 0 ? `（跳过 ${res.skipped_files} 个占用项）` : '';
          const msg = `已清理 ${res.deleted_files} 个文件，释放约 ${res.freed_size_label}${skipNote}`;
          showToast(msg, 'ok');
          appendLogLine(msg, 'info');
          fetchFullJobsSnapshot();
        }
        if (!modal.hidden) {
          refreshSummary({ showLoading: false });
          return;
        }
      }
    }

    if (!modal.hidden) {
      if (res) renderLastResultBanner(res);
      syncActionState();
    }
  }

  btnTrigger.addEventListener('click', () => {
    modal.hidden = false;
    advDetailsEl.open = false;
    resetConfirm();
    refreshSummary({ showLoading: true });
  });

  function tryCloseModal() {
    if (cleaning) return;
    resetConfirm();
    modal.hidden = true;
  }

  bindModalDismiss(modal, tryCloseModal, [btnClose]);

  btnRefresh.addEventListener('click', () => {
    if (cleaning || loading) return;
    resetConfirm();
    refreshSummary({ showLoading: true });
  });

  btnOpenModels.addEventListener('click', async () => {
    try {
      await requestJson('/api/storage/open-models', { method: 'POST' });
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  btnClean.addEventListener('click', () => {
    if (btnClean.disabled || cleaning || loading || !summary) return;
    confirming = true;
    btnClean.hidden = true;
    btnConfirmCancel.hidden = false;
    btnConfirmRun.hidden = false;
    btnConfirmRun.disabled = false;
  });

  btnConfirmCancel.addEventListener('click', () => {
    if (cleaning) return;
    resetConfirm();
    syncActionState();
  });

  btnConfirmRun.addEventListener('click', async () => {
    if (!confirming || cleaning || loading || !summary) return;
    const { categories, modelItemIds } = getSelectedItems();
    if (categories.length === 0 && modelItemIds.length === 0) return;
    try {
      awaitingResult = true;
      cleaning = true;
      resetConfirm();
      syncActionState();
      const { data } = await requestJson('/api/storage/clean', {
        method: 'POST',
        body: { categories, model_item_ids: modelItemIds },
      });
      handleStorageState(data);
    } catch (err) {
      awaitingResult = false;
      cleaning = false;
      syncActionState();
      showToast(err.message, 'error');
    }
  });

  return { handleStorageState };
}

function initDegradedModal() {
  const modal = byId('degraded-modal');
  const btnClose = byId('btn-degraded-close');
  const btnCloseFooter = byId('btn-degraded-close-footer');
  const btnCopy = byId('btn-degraded-copy');
  const titleEl = byId('degraded-job-title');
  const listEl = byId('degraded-range-list');
  let copyText = '';

  function close() {
    modal.hidden = true;
  }

  bindModalDismiss(modal, close, [btnClose, btnCloseFooter]);

  btnCopy.addEventListener('click', async () => {
    if (!copyText) return;
    try {
      await navigator.clipboard.writeText(copyText);
      showToast('已复制降级区间清单', 'ok');
    } catch {
      showToast('复制失败，请手动选中文本复制', 'warn');
    }
  });

  return {
    async open(job) {
      let ranges = [];
      try {
        const { data } = await requestJson(`/api/jobs/${encodeURIComponent(job.id)}/subtitles`);
        ranges = Array.isArray(data.asr_degraded_ranges) ? data.asr_degraded_ranges : [];
      } catch (err) {
        showToast(err.message, 'error');
        return;
      }
      titleEl.textContent = `《${job.video_name || job.id}》`;
      listEl.textContent = '';
      for (const range of ranges) {
        const li = document.createElement('li');
        li.textContent = formatDegradedRangeLine(range);
        listEl.appendChild(li);
      }
      copyText = buildDegradedReportText(job, ranges);
      modal.hidden = false;
    },
  };
}

async function bootstrapApp() {
  initThemeToggle();
  initLogControls();
  initInputPasteContextMenu();
  initUpdateModal();
  const storageCtrl = createStorageController();
  const conflictModal = initConflictModal();
  const reexportModal = initReexportModal(() => {
    fetchFullJobsSnapshot().catch(() => {});
  });
  const muxModal = initMuxModal();
  const degradedModal = initDegradedModal();

  const settingsCtrl = initSettingsController();
  jobViewHandlers = {
    onOpenSaveAs(job) {
      reexportModal.open(job);
    },
    onOpenMux(job) {
      muxModal.open(job);
    },
    onShowDegraded(job) {
      degradedModal.open(job);
    },
    async onRetranslate(job, mode) {
      try {
        await settingsCtrl.flushIfDirty();
        await requestJson(`/api/jobs/${encodeURIComponent(job.id)}/retranslate`, {
          method: 'POST',
          body: { mode: mode || '' },
        });
        showToast('已加入重新翻译队列（跳过语音识别）', 'ok');
        await fetchFullJobsSnapshot();
      } catch (err) {
        showToast(err.message, 'error');
      }
    },
  };
  initFilePickerAndSubmit(settingsCtrl, conflictModal);

  try {
    const { data: cfg } = await requestJson('/api/config');
    appVersionText = cfg.version || '--';
    renderVersionTrigger();
    for (const item of cfg.recent_logs || []) {
      if (item.message) appendLogLine(item.message, item.level || 'info');
    }
  } catch (err) {
    appendLogLine(`读取初始配置失败: ${err.message}`, 'stage-error');
  }

  await settingsCtrl.loadInitial();
  await fetchFullJobsSnapshot();

  const connDot = byId('conn-dot');
  connectEventStream({
    onConnectionChange(connected) {
      connDot.className = `conn-indicator ${connected ? 'connected' : 'disconnected'}`;
      connDot.title = connected ? '实时事件流已连接' : '实时事件流重连中...';
    },
    onEvent(ev) {
      if (ev.kind === 'init') {
        applyJobsSnapshot(jobsState, ev.jobs || [], ev.epoch || 0, ev.revision || 0, Boolean(ev.pausing));
        renderJobsView(jobsState, fetchFullJobsSnapshot, jobViewHandlers);
        renderGpuBanner(ev.gpu, fetchFullJobsSnapshot);
        if (ev.update) renderUpdateStatus(ev.update);
        if (ev.model_update) renderModelUpdateStatus(ev.model_update);
        if (ev.storage) storageCtrl.handleStorageState(ev.storage, { fromInit: true });
        if (ev.mux) muxModal.handleMuxState(ev.mux, { fromInit: true });
        return;
      }
      if (ev.kind === 'storage' && ev.storage) {
        storageCtrl.handleStorageState(ev.storage);
        return;
      }
      if (ev.kind === 'mux' && ev.mux) {
        muxModal.handleMuxState(ev.mux);
        return;
      }
      if (ev.kind === 'log' && ev.message) {
        appendLogLine(ev.message, ev.level || 'info');
        return;
      }
      if (ev.kind === 'gpu') {
        renderGpuBanner(ev.gpu, fetchFullJobsSnapshot);
        return;
      }
      if (ev.kind === 'update' && ev.update) {
        renderUpdateStatus(ev.update);
        return;
      }
      if (ev.kind === 'model_update' && ev.model_update) {
        renderModelUpdateStatus(ev.model_update);
        return;
      }
      if (ev.kind === 'job') {
        const outcome = applyJobEvent(jobsState, ev);
        if (outcome === 'updated') {
          renderJobsView(jobsState, fetchFullJobsSnapshot, jobViewHandlers);
        } else if (outcome === 'resync') {
          fetchFullJobsSnapshot();
        }
      }
    },
  });

  // Low-frequency fallback sync (15s) keeps multiple tabs aligned even when idle.
  window.setInterval(fetchFullJobsSnapshot, 15000);
}

bootstrapApp();
