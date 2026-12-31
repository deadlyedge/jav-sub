"""First-class headless Agent-Native CLI (`run`, `doctor`, `config`, `jobs`, `models`, `storage`)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from core.errors import (
    AppError,
    JobCancelledError,
    OutputConflictError,
    classify_job_error,
    redact_sensitive_text,
    redact_url_credentials,
)
from core.events import EventBus
from core.gpu import (
    DEFAULT_MIN_PHYSICAL_VRAM_MB,
    GpuPoolCoordinator,
    GpuTarget,
    SlotFileLockGuard,
    WorkspaceGpuLock,
    build_gpu_inventory,
    resolve_gpu_worker_limit,
)
from core.hub import (
    build_sync_http_client,
    check_gguf_ready,
    check_llama_runtime_ready,
    describe_runtime_missing_reason,
    ensure_llama_runtime,
    format_network_error,
    resolve_gguf_files,
    runtime_spec_for_backend,
    select_runtime_spec,
    verify_llama_runtime_devices,
)
from core.media import AUDIO_EXTENSIONS, MEDIA_EXTENSIONS, SUBTITLE_EXTENSIONS, VIDEO_EXTENSIONS, find_media_tool
from core.mux import (
    VALID_MUX_MODES,
    acquire_mux_slot,
    check_mux_disk_space,
    compute_mux_output_mkv_path,
    prepare_mux_tracks_from_generation,
    run_mkv_mux,
    validate_mux_inputs,
)
from core.model_updater import (
    acquire_model_update_lock,
    apply_asr_model_update,
    check_asr_model_update,
    ensure_asr_model_pair,
    inspect_local_asr_pair,
    is_custom_asr_model,
)
from core.paths import WorkspaceInstanceLock, WorkspacePaths, default_paths, read_app_version
from core.settings import (
    SPEC_BY_KEY,
    VALID_ASR_DEGRADED_TOLERANCES,
    VALID_GPU_BACKENDS,
    VALID_PROXY_PROTOCOLS,
    VALID_SUBTITLE_MODES,
    VALID_TRANSLATION_BACKENDS,
    ConfigSnapshot,
    SettingsManager,
    build_proxy_url,
    mask_secret,
    normalize_base_url,
    settings_schema_list,
    validate_proxy_host,
    validate_proxy_port,
)
from core.storage import (
    STORAGE_CATEGORIES,
    build_storage_protection,
    clean_storage,
    scan_storage,
    validate_cleanup_selection,
)
from core.store import (
    ACTIVE_STATUSES,
    JobStore,
    NewJobRequest,
    compute_output_srt_path,
    compute_unique_output_srt_path,
    plan_batch_outputs,
)
from llm.transport import fetch_available_models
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

_STREAMING_FIRST_TOKENS = frozenset({"run"})


class _CliUsageError(Exception):
    """Structured CLI argument / validation error mapped to exit code 2."""

    def __init__(self, code: str, message: str, *, exit_code: int = 2) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.exit_code = exit_code


class _JsonFriendlyArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises `_CliUsageError` instead of exiting directly on parse failure."""

    def error(self, message: str) -> Any:  # type: ignore[override]
        raise _CliUsageError("INVALID_ARGS", message, exit_code=2)


def _argv_wants_json(argv: list[str]) -> bool:
    return "--json" in argv


def _argv_uses_stream(argv: list[str]) -> bool:
    if "--dry-run" in argv:
        return False
    positionals = [tok for tok in argv if not tok.startswith("-")]
    if not positionals:
        return False
    if positionals[0] in _STREAMING_FIRST_TOKENS:
        return True
    if len(positionals) >= 2 and positionals[0] == "jobs" and positionals[1] in ("retranslate", "retry"):
        return True
    if len(positionals) >= 2 and positionals[0] == "models" and positionals[1] in ("prepare", "update"):
        return True
    return False


def _emit_json(payload: dict[str, Any], *, stream: bool = False) -> None:
    if stream:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    sys.stdout.flush()


def _emit_error(
    message: str,
    *,
    code: str = "INVALID_ARGS",
    json_output: bool = False,
    stream: bool = False,
    exit_code: int = 2,
) -> int:
    if json_output:
        payload: dict[str, Any] = {"ok": False, "code": code, "message": message}
        if stream:
            payload = {"kind": "error", **payload}
        _emit_json(payload, stream=stream)
    else:
        print(message, file=sys.stderr)
    return exit_code


def _resolve_local_file_hint(raw_value: str, ws: WorkspacePaths) -> Path | None:
    cleaned = str(raw_value or "").strip()
    if not cleaned:
        return None
    direct = Path(cleaned).expanduser()
    if direct.is_file():
        return direct.resolve()
    if not direct.is_absolute():
        rel = (ws.root / direct).resolve()
        if rel.is_file():
            return rel
    return None


def _parse_set_pairs(pairs: list[str]) -> dict[str, str]:
    updates: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise _CliUsageError("INVALID_ARGS", f"无效的 KEY=VALUE 参数：{pair}")
        k, v = pair.split("=", 1)
        key = k.strip()
        if key not in SPEC_BY_KEY:
            raise _CliUsageError("UNKNOWN_SETTING", f"未知配置项：{key!r}")
        val = v.strip()
        if key == "GPU_BACKEND":
            raw_val = val
            val = val.lower()
            if val not in VALID_GPU_BACKENDS:
                raise _CliUsageError(
                    "INVALID_ARGS",
                    f"无效的 GPU_BACKEND {raw_val!r}，允许取值：{', '.join(VALID_GPU_BACKENDS)}",
                )
        elif key == "ASR_DEGRADED_TOLERANCE":
            raw_val = val
            val = val.lower()
            if val not in VALID_ASR_DEGRADED_TOLERANCES:
                raise _CliUsageError(
                    "INVALID_ARGS",
                    f"无效的 ASR_DEGRADED_TOLERANCE {raw_val!r}，允许取值：{', '.join(VALID_ASR_DEGRADED_TOLERANCES)}",
                )
        updates[key] = val
    return updates


def _mask_overrides_for_output(overrides: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in overrides.items():
        spec = SPEC_BY_KEY.get(k)
        out[k] = mask_secret(v) if (spec is not None and spec.secret) else v
    return out


def _validate_explicit_output_srt(
    raw_output: str,
    *,
    protected_inputs: set[str],
    forbidden_dir: Path | None = None,
    json_output: bool,
    stream: bool,
) -> tuple[Path | None, int]:
    out_path = Path(raw_output).expanduser().resolve()
    if out_path.is_dir():
        rc = _emit_error(
            f"--output 必须是目标 .srt 文件路径，不能是目录：{out_path}",
            code="INVALID_ARGS",
            json_output=json_output,
            stream=stream,
        )
        return (None, rc)
    if out_path.suffix.lower() != ".srt":
        rc = _emit_error(
            f"--output 目标文件必须以 .srt 结尾：{out_path}",
            code="INVALID_ARGS",
            json_output=json_output,
            stream=stream,
        )
        return (None, rc)
    if forbidden_dir is not None and out_path.is_relative_to(forbidden_dir.resolve()):
        rc = _emit_error(
            f"目标输出路径不能指向程序内部归档目录：{out_path}",
            code="INVALID_OUTPUT_PATH",
            json_output=json_output,
            stream=stream,
        )
        return (None, rc)
    if str(out_path).lower() in protected_inputs:
        rc = _emit_error(
            f"目标输出路径不能覆盖源文件或受保护的输入字幕：{out_path}",
            code="OUTPUT_CONFLICT",
            json_output=json_output,
            stream=stream,
        )
        return (None, rc)
    return (out_path, 0)


def _validate_output_dir_safe(
    raw_output_dir: str,
    *,
    forbidden_dir: Path,
    json_output: bool,
    stream: bool,
) -> int:
    cleaned = str(raw_output_dir or "").strip()
    if not cleaned:
        return 0
    out_dir = Path(cleaned).expanduser().resolve()
    if out_dir.is_relative_to(forbidden_dir.resolve()):
        return _emit_error(
            f"--output-dir 不能指向程序内部归档目录：{out_dir}",
            code="INVALID_OUTPUT_PATH",
            json_output=json_output,
            stream=stream,
        )
    return 0


def _resolve_effective_backend_and_overrides(
    args: argparse.Namespace,
    ws: WorkspacePaths,
    snap: ConfigSnapshot,
) -> tuple[str, dict[str, str], ConfigSnapshot]:
    raw_sets = _parse_set_pairs(getattr(args, "set_pairs", None) or [])
    backend = (
        str(getattr(args, "backend", "") or "").strip()
        or str(raw_sets.get("TRANSLATION_BACKEND", "") or "").strip()
        or snap.translation_backend
    )
    if backend not in VALID_TRANSLATION_BACKENDS:
        raise _CliUsageError(
            "INVALID_ARGS",
            f"无效的翻译后端 {backend!r}，允许取值：{', '.join(VALID_TRANSLATION_BACKENDS)}",
        )
    overrides = _build_snapshot_overrides(args, ws, effective_backend=backend)
    if str(getattr(args, "backend", "") or "").strip():
        overrides["TRANSLATION_BACKEND"] = backend
    eff_snap = snap.with_overrides(**{**overrides, "TRANSLATION_BACKEND": backend})
    return (backend, overrides, eff_snap)


def _build_snapshot_overrides(
    args: argparse.Namespace,
    ws: WorkspacePaths,
    *,
    effective_backend: str,
) -> dict[str, str]:
    overrides: dict[str, str] = {}
    raw_sets = getattr(args, "set_pairs", None) or []
    if raw_sets:
        overrides.update(_parse_set_pairs(raw_sets))

    source_lang = str(getattr(args, "source_lang", "") or "").strip()
    if source_lang:
        overrides["ASR_SOURCE_LANG"] = source_lang

    asr_repo = str(getattr(args, "asr_repo", "") or "").strip()
    if asr_repo:
        overrides["ASR_MODEL_REPO"] = asr_repo

    asr_model = str(getattr(args, "asr_model", "") or "").strip()
    if asr_model:
        local = _resolve_local_file_hint(asr_model, ws)
        if local is not None:
            overrides["ASR_GGUF_PATH"] = str(local)
        else:
            overrides["ASR_MODEL_FILE"] = asr_model
            overrides["ASR_GGUF_PATH"] = ""

    asr_mmproj = str(getattr(args, "asr_mmproj", "") or "").strip()
    if asr_mmproj:
        local = _resolve_local_file_hint(asr_mmproj, ws)
        if local is not None:
            overrides["ASR_MMPROJ_PATH"] = str(local)
        else:
            overrides["ASR_MMPROJ_FILE"] = asr_mmproj
            overrides["ASR_MMPROJ_PATH"] = ""

    asr_prompt = str(getattr(args, "asr_prompt", "") or "").strip()
    if asr_prompt:
        overrides["ASR_PROMPT"] = asr_prompt

    hotwords = str(getattr(args, "hotwords", "") or "").strip()
    if hotwords:
        overrides["ASR_HOTWORDS"] = hotwords

    model = str(getattr(args, "model", "") or "").strip()
    if model:
        if effective_backend == "openai":
            overrides["LLM_MODEL_NAME"] = model
        else:
            local = _resolve_local_file_hint(model, ws)
            if local is not None:
                overrides["LOCAL_TRANSLATION_GGUF_PATH"] = str(local)
            else:
                overrides["LOCAL_TRANSLATION_MODEL_FILE"] = model
                overrides["LOCAL_TRANSLATION_GGUF_PATH"] = ""

    style = getattr(args, "style", None)
    if style is not None:
        overrides["TRANSLATION_STYLE"] = str(style).strip()

    glossary_parts: list[str] = []
    glossary_file = str(getattr(args, "glossary_file", "") or "").strip()
    if glossary_file:
        gpath = Path(glossary_file).expanduser().resolve()
        if not gpath.is_file():
            raise _CliUsageError("GLOSSARY_NOT_FOUND", f"找不到词汇表文件：{gpath}")
        try:
            glossary_parts.append(gpath.read_text(encoding="utf-8-sig").strip())
        except (OSError, UnicodeError) as exc:
            raise _CliUsageError(
                "GLOSSARY_READ_ERROR",
                f"无法读取词汇表文件 {gpath}（请确认为 UTF-8 编码）：{exc}",
            ) from exc
    glossary_inline = getattr(args, "glossary", None)
    if glossary_inline is not None:
        glossary_parts.append(str(glossary_inline).strip())
    if glossary_parts:
        overrides["TRANSLATION_CUSTOM_GLOSSARY"] = "\n".join(p for p in glossary_parts if p)

    filter_voc = getattr(args, "filter_vocalisations", None)
    if filter_voc is not None:
        overrides["SUBTITLE_FILTER_VOCALISATIONS"] = "1" if filter_voc else "0"

    strip_punct = getattr(args, "strip_punctuation", None)
    if strip_punct is not None:
        overrides["SUBTITLE_STRIP_PUNCTUATION"] = "1" if strip_punct else "0"

    return overrides


def _expand_run_inputs(raw_inputs: list[str], *, recursive: bool) -> list[Path]:
    resolved_list: list[Path] = []
    seen_norms: set[str] = set()

    def _add(p: Path) -> None:
        norm = str(p).lower()
        if norm not in seen_norms:
            seen_norms.add(norm)
            resolved_list.append(p)

    for raw in raw_inputs:
        p = Path(raw).expanduser().resolve()
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            raw_files = [
                child.resolve()
                for child in it
                if child.is_file() and child.suffix.lower() in MEDIA_EXTENSIONS
            ]
            video_keys = {
                (str(f.parent).lower(), f.stem.lower())
                for f in raw_files
                if f.suffix.lower() in VIDEO_EXTENSIONS
            }
            found = sorted(
                (
                    f
                    for f in raw_files
                    if not (
                        f.suffix.lower() in AUDIO_EXTENSIONS
                        and (str(f.parent).lower(), f.stem.lower()) in video_keys
                    )
                ),
                key=lambda item: (len(item.parts), str(item).lower()),
            )
            if not found:
                raise _CliUsageError("NO_INPUT_VIDEOS", f"目录中未找到支持的视频或音频文件：{p}")
            for item in found:
                _add(item)
        elif p.is_file():
            _add(p)
        else:
            raise _CliUsageError("INPUT_NOT_FOUND", f"找不到输入文件或目录：{p}")

    return resolved_list


def _split_csv_arg(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for raw in values or []:
        for part in str(raw or "").split(","):
            cleaned = part.strip()
            if cleaned:
                out.append(cleaned)
    return out


def _add_common_override_args(parser: argparse.ArgumentParser, *, include_asr: bool) -> None:
    parser.add_argument("--backend", choices=VALID_TRANSLATION_BACKENDS, default="", help="覆盖翻译后端")
    parser.add_argument(
        "--source-lang",
        "--asr-lang",
        dest="source_lang",
        default="",
        help="覆盖源音视频语音语言（如 ja / en / ru / ko / auto，默认按日语优化）",
    )
    parser.add_argument("--target-lang", default="", help="覆盖目标语言")
    parser.add_argument("--max-workers", type=int, default=0, help="API 并发请求数")
    parser.add_argument("--model", default="", help="单次覆盖翻译模型名或本地 GGUF 路径（不改写 config.json）")
    parser.add_argument("--style", default=None, help="单次覆盖翻译风格指令")
    parser.add_argument("--glossary", default=None, help="单次覆盖自定义词汇表文本")
    parser.add_argument("--glossary-file", default="", help="从 UTF-8 文件读取本次任务的词汇表")
    parser.add_argument(
        "--strip-punctuation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="单次开启或关闭去除字幕标点（空格替代）",
    )
    if include_asr:
        parser.add_argument("--asr-repo", default="", help="单次覆盖 ASR Hugging Face 模型仓库")
        parser.add_argument("--asr-model", default="", help="单次覆盖 ASR 主模型文件名或本地 GGUF 路径")
        parser.add_argument("--asr-mmproj", default="", help="单次覆盖 ASR 音频投影文件名或本地 GGUF 路径")
        parser.add_argument("--asr-prompt", default="", help="单次覆盖 ASR 提示词（优先级高于 --source-lang）")
        parser.add_argument("--hotwords", default="", help="单次覆盖 ASR 热词提示")
        parser.add_argument(
            "--filter-vocalisations",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="单次开启或关闭过滤纯喘息与语气词",
        )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        dest="set_pairs",
        metavar="KEY=VALUE",
        help="单次覆盖任意配置项（可重复使用，不改写 config.json）",
    )


def _build_parser() -> _JsonFriendlyArgumentParser:
    parser = _JsonFriendlyArgumentParser(
        prog="jav-sub",
        description="jav-sub 字幕识别、翻译与自动化命令行",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # --- run ---
    p_run = sub.add_parser("run", help="无头处理一个或多个视频/音频、目录或日文 SRT 并导出字幕")
    p_run.add_argument("videos", nargs="+", help="输入视频/音频文件、目录或日文 .srt 文件路径")
    p_run.add_argument("--recursive", "-r", action="store_true", help="输入为目录时递归扫描子目录中的视频与音频")
    p_run.add_argument("--mode", choices=VALID_SUBTITLE_MODES, default="zh", help="字幕输出模式")
    p_run.add_argument("--output", default="", help="单文件模式下的精确目标 .srt 路径（不可与 --output-dir 同用）")
    p_run.add_argument("--output-dir", default="", help="输出目录（默认保存到源文件所在目录）")
    p_run.add_argument(
        "--on-exists",
        choices=("overwrite", "skip", "rename"),
        default="overwrite",
        help="目标字幕已存在时的处理策略：overwrite（默认覆盖）/ skip（跳过）/ rename（另存新名）",
    )
    _add_common_override_args(p_run, include_asr=True)
    p_run.add_argument("--dry-run", action="store_true", help="仅预演输入展开、目标路径、冲突与生效参数，不执行推理")
    p_run.add_argument("--json", action="store_true", dest="json_output", help="输出结构化 JSONL 事件（--dry-run 输出单个 JSON）")

    # --- doctor ---
    p_doc = sub.add_parser("doctor", help="检查本机运行环境、GPU、FFmpeg 与模型就绪状态")
    p_doc.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 诊断结果")

    # --- config ---
    p_cfg = sub.add_parser("config", help="查看、校验、修改、重置、测试代理或查询持久化配置 Schema")
    p_cfg.add_argument(
        "action",
        choices=("show", "validate", "set", "reset", "schema", "test-proxy"),
        nargs="?",
        default="show",
    )
    p_cfg.add_argument("pairs", nargs="*", help="KEY=VALUE（用于 set）或 KEY 列表（用于 reset）")
    p_cfg.add_argument("--protocol", default="", help="代理协议（仅 test-proxy，默认读取配置：http / https / socks5）")
    p_cfg.add_argument("--host", default="", help="代理主机地址（仅 test-proxy，默认读取配置）")
    p_cfg.add_argument("--port", default="", help="代理端口（仅 test-proxy，默认读取配置）")
    p_cfg.add_argument("--save", action="store_true", help="代理连通测试成功后写入 config/config.json（仅 test-proxy）")
    p_cfg.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    # --- jobs ---
    p_jobs = sub.add_parser("jobs", help="查询任务历史、读取结构化字幕、重导出、封装、重译、重试或删除")
    jobs_sub = p_jobs.add_subparsers(dest="jobs_action", required=True)

    p_jl = jobs_sub.add_parser("list", help="列出历史与当前队列任务")
    p_jl.add_argument("--status", action="append", default=[], help="按状态筛选（可逗号分隔，如 done,failed）")
    p_jl.add_argument("--limit", type=int, default=50, help="最多返回条数（默认 50，0 表示不限制）")
    p_jl.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_js = jobs_sub.add_parser("show", help="查看单个任务详情")
    p_js.add_argument("job_id", help="任务 ID")
    p_js.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_jsub = jobs_sub.add_parser("subtitles", help="读取已完成任务经校验的结构化双语字幕（schema_version=1）")
    p_jsub.add_argument("job_id", help="任务 ID")
    p_jsub.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_jrex = jobs_sub.add_parser("reexport", help="基于内部归档重新格式化并导出 SRT（无需 GPU）")
    p_jrex.add_argument("job_id", help="源任务 ID")
    p_jrex.add_argument("--mode", choices=VALID_SUBTITLE_MODES, default="", help="导出模式（默认沿用源任务模式）")
    p_jrex.add_argument("--output", default="", help="精确目标 .srt 路径（不可与 --output-dir 同用）")
    p_jrex.add_argument("--output-dir", default="", help="输出目录（默认沿用源任务输出目录）")
    p_jrex.add_argument(
        "--on-exists",
        choices=("overwrite", "skip", "rename"),
        default=None,
        help="目标已存在策略（未指定时：沿用原输出路径覆盖，新路径自动编号另存）",
    )
    p_jrex.add_argument(
        "--strip-punctuation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="单次开启或关闭去除字幕标点（空格替代）",
    )
    p_jrex.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_jmux = jobs_sub.add_parser("mux", help="无损封装 MKV 软字幕（音视频零重编码，无需 GPU）")
    p_jmux.add_argument("job_id", help="源视频任务 ID")
    p_jmux.add_argument(
        "--mode",
        choices=VALID_MUX_MODES,
        default="",
        help="内嵌字幕轨模式：zh / bilingual / ja_only（原文） / dual（译文+原文双轨），默认沿用源任务模式",
    )
    p_jmux.add_argument("--output", default="", help="精确目标 .mkv 路径（不可与 --output-dir 同用，绝不覆盖源视频）")
    p_jmux.add_argument("--output-dir", default="", help="输出目录（默认保存到源视频所在目录）")
    p_jmux.add_argument(
        "--on-exists",
        choices=("rename", "overwrite", "skip"),
        default="rename",
        help="目标 .mkv 已存在时的策略（默认 rename 自动编号另存）",
    )
    p_jmux.add_argument(
        "--strip-punctuation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="单次开启或关闭去除字幕标点（空格替代）",
    )
    p_jmux.add_argument("--dry-run", action="store_true", help="仅校验归档、源视频、空间与目标路径，不执行封装")
    p_jmux.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_jrt = jobs_sub.add_parser("retranslate", help="基于历史归档跳过识别，按当前或单次覆盖参数重新翻译")
    p_jrt.add_argument("job_id", help="源任务 ID")
    p_jrt.add_argument("--mode", choices=("zh", "bilingual"), default="", help="输出模式（zh 或 bilingual）")
    p_jrt.add_argument("--output", default="", help="精确目标 .srt 路径（不可与 --output-dir 同用）")
    p_jrt.add_argument("--output-dir", default="", help="输出目录（默认沿用源任务输出目录）")
    p_jrt.add_argument(
        "--on-exists",
        choices=("overwrite", "skip", "rename"),
        default=None,
        help="目标已存在策略（未指定时：沿用原输出路径覆盖，新路径自动编号另存）",
    )
    _add_common_override_args(p_jrt, include_asr=False)
    p_jrt.add_argument("--dry-run", action="store_true", help="仅预演重译目标路径与生效参数，不执行推理")
    p_jrt.add_argument("--json", action="store_true", dest="json_output", help="输出结构化 JSONL 事件")

    p_jretry = jobs_sub.add_parser("retry", help="重试失败、导出失败或已取消的任务（导出失败直接复用已有归档）")
    p_jretry.add_argument("job_id", help="要重试的任务 ID")
    _add_common_override_args(p_jretry, include_asr=True)
    p_jretry.add_argument("--dry-run", action="store_true", help="仅预演重试目标路径与生效参数，不执行任务")
    p_jretry.add_argument("--json", action="store_true", dest="json_output", help="输出结构化 JSONL 事件（--dry-run 输出单个 JSON）")

    p_jdel = jobs_sub.add_parser("delete", help="删除已结束任务记录（不删除已导出字幕或内部归档）")
    p_jdel.add_argument("job_id", nargs="?", default="", help="要删除的单个任务 ID（与 --finished 二选一）")
    p_jdel.add_argument("--finished", action="store_true", help="批量清除全部已结束任务记录")
    p_jdel.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    # --- models ---
    p_models = sub.add_parser("models", help="查看、预下载、检查/更新本地模型，或拉取远程 API 可用模型列表")
    models_sub = p_models.add_subparsers(dest="models_action", required=True)

    p_ms = models_sub.add_parser("status", help="查看 GPU 运行库、ASR 与本地翻译模型就绪状态")
    p_ms.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_mp = models_sub.add_parser("prepare", help="显式预下载并校验运行库与模型权重")
    p_mp.add_argument("--backend", choices=VALID_TRANSLATION_BACKENDS, default="", help="目标翻译后端（默认读取配置）")
    p_mp.add_argument("--ja-only", action="store_true", help="仅准备运行库与语音识别模型，不下载本地翻译模型")
    p_mp.add_argument(
        "--runtime-only",
        action="store_true",
        help="仅准备并自检本地推理运行库（不下载或加载语音识别与翻译模型）",
    )
    p_mp.add_argument(
        "--set",
        action="append",
        default=[],
        dest="set_pairs",
        metavar="KEY=VALUE",
        help="单次覆盖模型仓库/文件名等配置项（可重复使用，不改写 config.json）",
    )
    p_mp.add_argument("--json", action="store_true", dest="json_output", help="输出 JSONL 进度与汇总")

    p_mapi = models_sub.add_parser("list-api", help="拉取当前配置的 OpenAI 兼容 API 端点可用模型列表")
    p_mapi.add_argument("--base-url", default="", help="单次覆盖 OpenAI 兼容 API Base URL")
    p_mapi.add_argument(
        "--set",
        action="append",
        default=[],
        dest="set_pairs",
        metavar="KEY=VALUE",
        help="单次覆盖 API / 代理相关配置项（可重复使用，不改写 config.json）",
    )
    p_mapi.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_mc = models_sub.add_parser("check", help="检查 HuggingFace 最新默认语音识别模型权重与本地差异")
    p_mc.add_argument(
        "--set",
        action="append",
        default=[],
        dest="set_pairs",
        metavar="KEY=VALUE",
        help="单次覆盖镜像/代理配置项（可重复使用，不改写 config.json）",
    )
    p_mc.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_mu = models_sub.add_parser("update", help="下载、校验并切换默认语音识别模型至最新版本（或内置推荐版）")
    p_mu.add_argument("--bundled", action="store_true", help="切换到当前程序内置推荐版本，不联网查询 HF 最新提交")
    p_mu.add_argument(
        "--set",
        action="append",
        default=[],
        dest="set_pairs",
        metavar="KEY=VALUE",
        help="单次覆盖镜像/代理配置项（可重复使用，不改写 config.json）",
    )
    p_mu.add_argument("--dry-run", action="store_true", help="仅检查更新状态与预计下载大小，不执行下载")
    p_mu.add_argument("--json", action="store_true", dest="json_output", help="输出 JSONL 进度与汇总（--dry-run 输出单个 JSON）")

    # --- storage ---
    p_storage = sub.add_parser("storage", help="扫描工作区存储占用或按白名单安全清理")
    storage_sub = p_storage.add_subparsers(dest="storage_action", required=True)

    p_ss = storage_sub.add_parser("summary", help="扫描各分类与旧版模型可释放空间")
    p_ss.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_sc = storage_sub.add_parser("clean", help="按白名单安全清理指定分类或旧版模型（需 --yes）")
    p_sc.add_argument("--categories", action="append", default=[], help="待清理分类 ID（逗号分隔或重复传入）")
    p_sc.add_argument("--recommended", action="store_true", help="选中全部推荐安全清理分类")
    p_sc.add_argument("--model-items", action="append", default=[], help="待清理旧版模型条目 ID（逗号分隔或重复传入）")
    p_sc.add_argument("--yes", action="store_true", help="确认执行不可逆清理（必传）")
    p_sc.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    return parser


def build_doctor_report(paths: WorkspacePaths, settings: SettingsManager) -> dict[str, Any]:
    snap = settings.current()
    ffmpeg_ok = False
    ffmpeg_path = ""
    ffprobe_ok = False
    try:
        ffmpeg_path = str(find_media_tool("ffmpeg", paths))
        ffmpeg_ok = True
    except Exception:
        pass
    try:
        find_media_tool("ffprobe", paths)
        ffprobe_ok = True
    except Exception:
        pass

    spec, gpus = select_runtime_spec(snap, paths)
    runtime_ok, runtime_reason = check_llama_runtime_ready(paths, snap, backend=spec.backend)
    asr_ready = inspect_local_asr_pair(paths, snap, allow_compute_hash=False) is not None
    llm_ready, _ = check_gguf_ready(
        paths,
        str(snap.get("LOCAL_TRANSLATION_MODEL_REPO")),
        (str(snap.get("LOCAL_TRANSLATION_MODEL_FILE")),),
        (snap.raw("LOCAL_TRANSLATION_GGUF_PATH"),),
    )

    min_asr = int(snap.get("GPU_MIN_PHYSICAL_VRAM_MB", DEFAULT_MIN_PHYSICAL_VRAM_MB))
    min_vram = max(min_asr, 8000 if snap.translation_backend == "llamacpp" else min_asr)
    inventory = build_gpu_inventory(snap, min_physical_vram_mb=min_asr, gpus=gpus)
    gpu_warning = ""
    if not inventory.detected:
        gpu_ok = False
    elif inventory.primary is None:
        gpu_ok = False
        gpu_warning = inventory.ineligible_reason
    else:
        gpu_ok = True
    active_backend = inventory.backend or spec.backend
    eligible_gpu_count = len(inventory.eligible)
    parallel_gpu_workers = resolve_gpu_worker_limit(eligible_gpu_count, snap) if eligible_gpu_count > 0 else 0

    return {
        "ok": bool(ffmpeg_ok and ffprobe_ok and gpu_ok and not settings.file_error),
        "version": read_app_version(paths.root),
        "ffmpeg": {"ok": ffmpeg_ok and ffprobe_ok, "path": ffmpeg_path},
        "cuda": {
            "ok": gpu_ok,
            "backend": active_backend,
            "recommended_vram_mb": min_vram,
            "eligible_count": eligible_gpu_count,
            "parallel_gpu_workers": parallel_gpu_workers,
            "warning": gpu_warning,
            "devices": [
                {
                    "index": g.index,
                    "name": g.name,
                    "total_mb": g.total_mb,
                    "free_mb": g.free_mb,
                    "driver_version": g.driver_version,
                    "backend": g.backend,
                    "vendor": g.vendor,
                }
                for g in gpus
            ],
        },
        "models": {
            "llama_cpp_runtime_ready": runtime_ok,
            "llama_cpp_runtime_missing_reason": runtime_reason or "",
            "asr_gguf_ready": asr_ready,
            "local_llm_gguf_ready": llm_ready,
        },
        "config": {
            "file": str(paths.config_file),
            "file_error": settings.file_error,
            "issues": [
                {"key": iss.key, "raw": iss.raw_value, "message": iss.message}
                for iss in snap.issues
            ],
        },
    }


def _build_models_status(ws: WorkspacePaths, snap: ConfigSnapshot) -> dict[str, Any]:
    spec, gpus = select_runtime_spec(snap, ws)
    active_backend = gpus[0].backend if gpus else spec.backend
    rt_spec = runtime_spec_for_backend(active_backend)
    runtime_ok, runtime_reason = check_llama_runtime_ready(ws, snap, backend=active_backend)
    asr_pair = inspect_local_asr_pair(ws, snap, allow_compute_hash=False)
    llm_ready, llm_paths = check_gguf_ready(
        ws,
        str(snap.get("LOCAL_TRANSLATION_MODEL_REPO")),
        (str(snap.get("LOCAL_TRANSLATION_MODEL_FILE")),),
        (snap.raw("LOCAL_TRANSLATION_GGUF_PATH"),),
    )
    return {
        "ok": True,
        "gpu": {
            "backend": active_backend,
            "devices": [
                {
                    "index": g.index,
                    "name": g.name,
                    "total_mb": g.total_mb,
                    "free_mb": g.free_mb,
                    "backend": g.backend,
                    "vendor": g.vendor,
                }
                for g in gpus
            ],
        },
        "runtime": {
            "ready": runtime_ok,
            "backend": active_backend,
            "display_name": rt_spec.display_name,
            "dir": str(ws.runtime_llama_dir),
            "missing_reason": runtime_reason or "",
        },
        "asr": {
            "ready": asr_pair is not None,
            "repo": str(snap.get("ASR_MODEL_REPO")),
            "model_file": str(snap.get("ASR_MODEL_FILE")),
            "mmproj_file": str(snap.get("ASR_MMPROJ_FILE")),
            "is_custom": is_custom_asr_model(snap),
            "revision": asr_pair.revision if asr_pair is not None else "",
            "model_path": str(asr_pair.model_path) if asr_pair is not None else "",
            "mmproj_path": str(asr_pair.mmproj_path) if asr_pair is not None else "",
        },
        "local_llm": {
            "ready": llm_ready,
            "repo": str(snap.get("LOCAL_TRANSLATION_MODEL_REPO")),
            "model_file": str(snap.get("LOCAL_TRANSLATION_MODEL_FILE")),
            "paths": [str(p) for p in llm_paths],
        },
    }


def _handle_doctor(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    report = build_doctor_report(ws, settings)
    if args.json_output:
        _emit_json(report)
    else:
        print(f"jav-sub v{report['version']} 环境自检")
        print(f"  FFmpeg / FFprobe : {'正常' if report['ffmpeg']['ok'] else '缺失'}")
        devs = report["cuda"]["devices"]
        active_backend = str(report["cuda"].get("backend") or "cuda")
        if devs:
            d0 = devs[0]
            if d0.get("backend") == "vulkan":
                vendor = str(d0.get("vendor") or "").lower()
                if vendor == "amd":
                    gpu_label = "AMD GPU (Vulkan) "
                elif vendor == "intel":
                    gpu_label = "Intel GPU (Vulkan)"
                elif vendor == "nvidia":
                    gpu_label = "NVIDIA (Vulkan)  "
                else:
                    gpu_label = "GPU (Vulkan)     "
            else:
                gpu_label = "NVIDIA GPU       "
            print(f"  {gpu_label}: {d0['name']} ({d0['total_mb']} MiB, 空闲 {d0['free_mb']} MiB)")
            for extra_i, d_extra in enumerate(devs[1:], start=2):
                print(
                    f"  GPU #{extra_i:<12}: {d_extra['name']} "
                    f"({d_extra['total_mb']} MiB, 空闲 {d_extra['free_mb']} MiB)"
                )
            par_gpus = int(report["cuda"].get("parallel_gpu_workers") or 0)
            if par_gpus >= 2:
                print(f"  多卡并行调度     : {par_gpus} 卡并行（统一 FIFO 队列，单卡独立任务）")
            if report["cuda"].get("warning"):
                print(f"  [WARN] GPU       : {report['cuda']['warning']}")
        else:
            print("  可用独立显卡     : 未检测到可用的 NVIDIA (CUDA) 或 AMD / Intel (Vulkan) 独立显卡")
        m = report["models"]
        rt_name = runtime_spec_for_backend(active_backend).display_name
        rt_label = f"{rt_name} 推理运行库".ljust(12)
        if m["llama_cpp_runtime_ready"]:
            rt_status = "已就绪"
        elif bool(settings.current().get("LLAMACPP_AUTO_DOWNLOAD", True)):
            rt_status = "首次使用时自动下载"
        else:
            rt_status = "未就绪（已关闭自动下载）"
        print(f"  {rt_label}: {rt_status}")
        print(f"  MOSS 识别模型    : {'已就绪' if m['asr_gguf_ready'] else '首次转录时自动下载'}")
        print(f"  Hy-MT3 翻译模型  : {'已就绪' if m['local_llm_gguf_ready'] else '首次本地翻译时自动下载'}")
        if report["config"]["file_error"]:
            print(f"  配置文件错误     : {report['config']['file_error']}")
        for iss in report["config"]["issues"]:
            print(f"  [WARN] {iss['key']}={iss['raw']!r}: {iss['message']}")
    return 0 if report["ok"] else 3


def _cleanup_job_tmp_dir(ws: WorkspacePaths, job_id: str) -> None:
    cleaned = str(job_id or "").strip()
    if not cleaned:
        return
    base = ws.jobs_tmp_dir.resolve()
    target = (base / cleaned).resolve()
    if target != base and target.is_relative_to(base):
        shutil.rmtree(target, ignore_errors=True)


def _handle_config_test_proxy(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    if args.pairs:
        return _emit_error(
            "config test-proxy 请使用 --protocol / --host / --port 指定代理参数，不要传位置参数。",
            code="INVALID_ARGS",
            json_output=args.json_output,
        )
    snap = settings.current()
    proto = (args.protocol or str(snap.get("PROXY_PROTOCOL") or "http")).strip().lower()
    if proto not in VALID_PROXY_PROTOCOLS:
        return _emit_error(
            f"不支持的代理协议：{proto}（允许取值：{', '.join(VALID_PROXY_PROTOCOLS)}）",
            code="INVALID_PROXY",
            json_output=args.json_output,
        )
    raw_host = args.host if args.host else snap.raw("PROXY_HOST")
    raw_port = args.port if args.port else snap.raw("PROXY_PORT")
    try:
        host = validate_proxy_host(raw_host)
        port = validate_proxy_port(raw_port)
    except ValueError as exc:
        return _emit_error(str(exc), code="INVALID_PROXY", json_output=args.json_output)
    if not host or not port:
        return _emit_error(
            "请先配置代理，或通过 --host / --port 指定代理地址与端口。",
            code="PROXY_NOT_CONFIGURED",
            json_output=args.json_output,
        )

    probe_snap = snap.with_overrides(
        PROXY_PROTOCOL=proto,
        PROXY_HOST=host,
        PROXY_PORT=port,
    )
    probe_url = probe_snap.hf_endpoint + "/api/whoami-v2"
    proxy_url = build_proxy_url(proto, host, port)

    t0 = time.perf_counter()
    ok = False
    latency_ms: int | None = None
    try:
        with build_sync_http_client(probe_snap, timeout_s=12.0, proxy_override=proxy_url) as client:
            resp = client.get(probe_url)
            if resp.status_code in (200, 401):
                latency_ms = int((time.perf_counter() - t0) * 1000)
                ok = True
                detail = f"连接成功 ({latency_ms} ms)"
            else:
                detail = f"远端返回 HTTP {resp.status_code}"
    except Exception as exc:
        detail = redact_sensitive_text(str(exc))[:180]

    saved = False
    if ok and args.save:
        try:
            with WorkspaceInstanceLock(ws).gate_lock(timeout_s=1.0):
                settings.save({"PROXY_PROTOCOL": proto, "PROXY_HOST": host, "PROXY_PORT": port})
            saved = True
        except RuntimeError as exc:
            return _emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output)
        except ValueError as exc:
            return _emit_error(str(exc), code="INVALID_CONFIG", json_output=args.json_output)

    safe_target = redact_sensitive_text(redact_url_credentials(probe_url))
    payload: dict[str, Any] = {
        "ok": ok,
        "proxy": proxy_url,
        "target": safe_target,
        "latency_ms": latency_ms,
        "saved": saved,
        "message": detail,
    }
    if not ok:
        payload["code"] = "PROXY_TEST_FAILED"

    if args.json_output:
        _emit_json(payload)
    else:
        if ok:
            suffix = "（已保存至 config/config.json）" if saved else ""
            print(f"代理测试通过：{proxy_url} -> {detail}{suffix}")
        else:
            print(f"代理测试失败：{proxy_url} -> {detail}", file=sys.stderr)
    return 0 if ok else 4


def _handle_config(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    has_proxy_flags = bool(args.protocol or args.host or args.port or args.save)
    if args.action != "test-proxy" and has_proxy_flags:
        return _emit_error(
            "--protocol / --host / --port / --save 仅支持用于 config test-proxy。",
            code="INVALID_ARGS",
            json_output=args.json_output,
        )
    if args.action == "test-proxy":
        return _handle_config_test_proxy(ws, settings, args)

    if args.action == "schema":
        schema_items = settings_schema_list()
        if args.json_output:
            _emit_json({"ok": True, "settings": schema_items})
        else:
            for item in schema_items:
                extra: list[str] = [item["kind"]]
                if "choices" in item:
                    extra.append("/".join(item["choices"]))
                if item.get("ui_writable"):
                    extra.append("ui")
                if item.get("secret"):
                    extra.append("secret")
                print(f"{item['key']} ({', '.join(extra)}) default={item['default']!r}")
        return 0

    reset_keys: list[str] = []
    if args.action == "set":
        if not args.pairs:
            return _emit_error("用法: jav-sub config set KEY=VALUE ...", json_output=args.json_output)
        updates = _parse_set_pairs(args.pairs)
        try:
            with WorkspaceInstanceLock(ws).gate_lock(timeout_s=1.0):
                snap = settings.save(updates)
        except RuntimeError as exc:
            return _emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output)
        except ValueError as exc:
            return _emit_error(str(exc), code="INVALID_CONFIG", json_output=args.json_output)
    elif args.action == "reset":
        if not args.pairs:
            return _emit_error("用法: jav-sub config reset KEY ...", json_output=args.json_output)
        reset_keys = [k.strip() for k in args.pairs if k.strip()]
        try:
            with WorkspaceInstanceLock(ws).gate_lock(timeout_s=1.0):
                snap = settings.reset(reset_keys)
        except RuntimeError as exc:
            return _emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output)
        except ValueError as exc:
            return _emit_error(str(exc), code="INVALID_CONFIG", json_output=args.json_output)
    else:
        snap = settings.current()

    view = {
        spec.key: (mask_secret(snap.raw(spec.key)) if spec.secret else snap.get(spec.key))
        for spec in SPEC_BY_KEY.values()
    }
    payload: dict[str, Any] = {
        "ok": not bool(settings.file_error) and not bool(snap.issues),
        "file_error": settings.file_error,
        "issues": [
            {"key": iss.key, "raw": iss.raw_value, "message": iss.message}
            for iss in snap.issues
        ],
        "settings": view,
    }
    if reset_keys:
        payload["reset_keys"] = reset_keys

    if args.json_output:
        _emit_json(payload)
    else:
        if args.action == "validate":
            if payload["ok"]:
                print("配置校验通过。")
            else:
                if settings.file_error:
                    print(f"[ERROR] {settings.file_error}")
                for iss in payload["issues"]:
                    print(f"[WARN] {iss['key']}={iss['raw']!r}: {iss['message']}")
        elif args.action == "reset":
            print(f"已重置配置项：{', '.join(reset_keys)}")
        else:
            for k, v in view.items():
                print(f"{k}={v}")
    if args.action == "validate":
        return 0 if payload["ok"] else 2
    return 0 if not settings.file_error else 2


def _load_job_or_error(
    store: JobStore,
    job_id: str,
    *,
    json_output: bool,
    stream: bool = False,
) -> tuple[dict[str, Any] | None, int]:
    job, deleted, _epoch, _rev = store.get_job(job_id)
    if job is not None:
        return (job, 0)
    if deleted:
        rc = _emit_error(
            f"任务记录已被删除：{job_id}",
            code="JOB_DELETED",
            json_output=json_output,
            stream=stream,
        )
        return (None, rc)
    rc = _emit_error(
        f"找不到任务 ID：{job_id}",
        code="JOB_NOT_FOUND",
        json_output=json_output,
        stream=stream,
    )
    return (None, rc)


def _resolve_archived_target_srt(
    ws: WorkspacePaths,
    job: dict[str, Any],
    *,
    mode: str,
    target_lang: str,
    job_kind_for_path: str,
    explicit_output: str,
    output_dir_arg: str,
    protected_inputs: set[str],
    json_output: bool,
    stream: bool,
) -> tuple[Path | None, str, bool, int]:
    """Shared target-SRT resolution for archive-based `reexport` and `retranslate` commands."""
    vp = Path(str(job["video_path"])).expanduser().resolve()
    orig_mode = str(job.get("mode") or "zh")
    orig_out_str = str(job.get("output_path") or "").strip()
    is_srt_src = str(job.get("job_kind") or "") == "srt" or vp.suffix.lower() in SUBTITLE_EXTENSIONS
    if output_dir_arg:
        out_dir = output_dir_arg
    elif str(job.get("output_dir") or "").strip():
        out_dir = str(job.get("output_dir") or "").strip()
    elif orig_out_str:
        out_dir = str(Path(orig_out_str).expanduser().resolve().parent)
    else:
        out_dir = ""

    same_slot = mode == orig_mode or (
        not is_srt_src and mode in ("zh", "bilingual") and orig_mode in ("zh", "bilingual")
    )
    if explicit_output:
        target_opt, out_rc = _validate_explicit_output_srt(
            explicit_output,
            protected_inputs=protected_inputs,
            forbidden_dir=ws.outputs_dir,
            json_output=json_output,
            stream=stream,
        )
        if out_rc != 0 or target_opt is None:
            return (None, out_dir, False, out_rc)
        target_srt = target_opt
    elif not output_dir_arg and same_slot and orig_out_str:
        target_srt = Path(orig_out_str).expanduser().resolve()
    else:
        target_srt = compute_output_srt_path(
            vp,
            out_dir,
            mode=mode,
            target_lang=target_lang,
            job_kind=job_kind_for_path,
        )

    if not explicit_output and target_srt.is_relative_to(ws.outputs_dir.resolve()):
        rc = _emit_error(
            f"目标输出路径不能指向程序内部归档目录：{target_srt}",
            code="INVALID_OUTPUT_PATH",
            json_output=json_output,
            stream=stream,
        )
        return (None, out_dir, False, rc)
    if not explicit_output and str(target_srt).lower() in protected_inputs:
        rc = _emit_error(
            f"目标输出路径不能覆盖源文件或受保护的源 SRT 文件：{target_srt}",
            code="OUTPUT_CONFLICT",
            json_output=json_output,
            stream=stream,
        )
        return (None, out_dir, False, rc)

    same_target_as_orig = bool(
        orig_out_str
        and str(target_srt).lower() == str(Path(orig_out_str).expanduser().resolve()).lower()
    )
    return (target_srt, out_dir, same_target_as_orig, 0)


def _handle_jobs(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    action = args.jobs_action
    if action == "retranslate":
        return _handle_jobs_retranslate(ws, settings, args)
    if action == "retry":
        return _handle_jobs_retry(ws, settings, args)

    store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
    try:
        if action == "delete":
            target_id = str(args.job_id or "").strip()
            clear_all = bool(args.finished)
            if bool(target_id) == clear_all:
                return _emit_error(
                    "请指定单个 job_id，或使用 --finished 批量清除已结束任务（二者不可同时使用）。",
                    code="INVALID_ARGS",
                    json_output=args.json_output,
                )
            try:
                with WorkspaceInstanceLock(ws).gate_lock(timeout_s=1.0):
                    if clear_all:
                        removed, rev = store.clear_finished_jobs()
                        for jid in removed:
                            _cleanup_job_tmp_dir(ws, jid)
                        payload = {
                            "ok": True,
                            "removed": removed,
                            "count": len(removed),
                            "revision": rev,
                        }
                        if args.json_output:
                            _emit_json(payload)
                        else:
                            print(f"已清除 {len(removed)} 条已结束任务记录。")
                        return 0

                    job, err_rc = _load_job_or_error(store, target_id, json_output=args.json_output)
                    if job is None:
                        return err_rc
                    try:
                        deleted, rev = store.delete_job(target_id)
                    except ValueError as exc:
                        return _emit_error(str(exc), code="JOB_ACTIVE", json_output=args.json_output)
                    if deleted:
                        _cleanup_job_tmp_dir(ws, target_id)
                    payload = {
                        "ok": True,
                        "job_id": target_id,
                        "deleted": bool(deleted),
                        "revision": rev,
                    }
                    if args.json_output:
                        _emit_json(payload)
                    else:
                        print(f"已删除任务记录：{target_id}")
                    return 0
            except RuntimeError as exc:
                return _emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output)

        if action == "list":
            jobs, epoch, rev = store.list_jobs()
            wanted_statuses = {s.lower() for s in _split_csv_arg(args.status)}
            if wanted_statuses:
                jobs = [j for j in jobs if str(j.get("status") or "").lower() in wanted_statuses]
            total_matched = len(jobs)
            limit = int(args.limit)
            if limit > 0:
                jobs = jobs[:limit]
            payload = {
                "ok": True,
                "epoch": epoch,
                "revision": rev,
                "total": total_matched,
                "jobs": jobs,
            }
            if args.json_output:
                _emit_json(payload)
            else:
                if not jobs:
                    print("暂无匹配的任务记录。")
                for j in jobs:
                    print(
                        f"{j['job_id']}  {j['status']:<13}  {j['mode']:<9}  "
                        f"{j['video_name']} -> {j['output_path']}"
                    )
            return 0

        job, err_rc = _load_job_or_error(store, args.job_id, json_output=args.json_output)
        if job is None:
            return err_rc

        if action == "show":
            if args.json_output:
                _emit_json({"ok": True, "job": job})
            else:
                print(f"job_id     : {job['job_id']}")
                print(f"status     : {job['status']} ({job['stage_label']})")
                print(f"job_kind   : {job['job_kind']}")
                print(f"mode       : {job['mode']} / {job['target_lang']} ({job['backend']})")
                print(f"input      : {job['video_path']}")
                print(f"output     : {job['output_path']}")
                print(f"archive    : {'可用' if job['archive_available'] else '不可用'}")
                if job["error"]:
                    print(f"error      : [{job['error_code']}] {job['error']}")
            return 0

        if action == "subtitles":
            if job.get("status") != "done":
                return _emit_error(
                    f"任务尚未完成（当前状态：{job.get('status')}），无法读取结构化字幕。",
                    code="JOB_NOT_DONE",
                    json_output=args.json_output,
                )
            gen_dir_str = str(job.get("generation_dir") or "").strip()
            if not gen_dir_str:
                return _emit_error(
                    "该任务缺少内部字幕归档目录。",
                    code="CORRUPT_GENERATION",
                    json_output=args.json_output,
                )
            try:
                sub_payload = build_job_subtitles_payload(job, Path(gen_dir_str))
            except AppError as exc:
                return _emit_error(exc.user_message, code=exc.code, json_output=args.json_output)

            if args.json_output:
                _emit_json(sub_payload)
            else:
                print(
                    f"任务 {sub_payload['job_id']}（版本 {sub_payload['generation_id']}，"
                    f"共 {sub_payload['cue_count']} 条，已导出 {sub_payload['exported_cue_count']} 条）"
                )
                for cue in sub_payload["cues"]:
                    tr = f" | {cue['translation']}" if cue["translation"] else ""
                    print(f"  [{cue['start']:.2f}s -> {cue['end']:.2f}s] {cue['ja']}{tr}")
            return 0

        if action == "mux":
            if args.output and args.output_dir:
                return _emit_error(
                    "--output 与 --output-dir 不能同时使用。",
                    code="INVALID_ARGS",
                    json_output=args.json_output,
                )
            dir_rc = _validate_output_dir_safe(
                args.output_dir,
                forbidden_dir=ws.outputs_dir,
                json_output=args.json_output,
                stream=False,
            )
            if dir_rc != 0:
                return dir_rc
            if job.get("status") != "done":
                return _emit_error(
                    f"任务尚未完成（当前状态：{job.get('status')}），无法封装 MKV。",
                    code="JOB_NOT_DONE",
                    json_output=args.json_output,
                )
            gen_dir_str = str(job.get("generation_dir") or "").strip()
            if not gen_dir_str:
                return _emit_error(
                    "该任务缺少内部字幕归档目录，无法封装 MKV。",
                    code="CORRUPT_GENERATION",
                    json_output=args.json_output,
                )

            mode = args.mode or str(job.get("mode") or "zh")
            orig_kind = str(job.get("job_kind") or "video")
            orig_lang = str(job.get("target_lang") or "简体中文")
            snap = settings.current()
            strip_punct = (
                bool(args.strip_punctuation)
                if args.strip_punctuation is not None
                else snap.strip_punctuation
            )

            _mux_validation_codes = frozenset(
                {
                    "INVALID_MODE",
                    "INVALID_OUTPUT_PATH",
                    "OUTPUT_CONFLICT",
                    "CORRUPT_GENERATION",
                    "EMPTY_ARCHIVE",
                    "NO_TRANSLATION_IN_ARCHIVE",
                    "MUX_UNSUPPORTED_SOURCE",
                    "SOURCE_VIDEO_MISSING",
                    "INSUFFICIENT_DISK_SPACE",
                    "TARGET_EXISTS",
                    "MUX_BUSY",
                }
            )
            prepared = None
            try:
                vp = Path(str(job["video_path"])).expanduser().resolve()
                target_mkv = (
                    Path(args.output).expanduser().resolve()
                    if args.output
                    else compute_mux_output_mkv_path(vp, args.output_dir)
                )
                src_video, dest_mkv, src_size = validate_mux_inputs(
                    vp,
                    target_mkv,
                    forbidden_dir=ws.outputs_dir,
                    job_kind=orig_kind,
                )
                if args.on_exists == "skip" and dest_mkv.exists():
                    raise AppError("TARGET_EXISTS", f"目标 MKV 已存在，已跳过写入：{dest_mkv.name}")
                check_mux_disk_space(dest_mkv.parent, src_size)

                if args.dry_run:
                    with WorkspaceInstanceLock(ws).gate_lock(timeout_s=1.0):
                        prepared = prepare_mux_tracks_from_generation(
                            ws,
                            Path(gen_dir_str),
                            mode=mode,
                            target_lang=orig_lang,
                            strip_punctuation=strip_punct,
                        )
                    plan_payload = {
                        "ok": True,
                        "dry_run": True,
                        "job_id": str(job["job_id"]),
                        "source_video": str(src_video),
                        "mode": mode,
                        "output_path": str(dest_mkv),
                        "on_exists": args.on_exists,
                        "strip_punctuation": strip_punct,
                        "tracks": [
                            {"language": t.language, "title": t.title, "default": t.default}
                            for t in prepared.tracks
                        ],
                    }
                    if args.json_output:
                        _emit_json(plan_payload)
                    else:
                        t_desc = " + ".join(t.title for t in prepared.tracks)
                        print(f"[预演] {src_video.name} -> {dest_mkv}（轨道：{t_desc}）")
                    return 0

                cancel_ev = threading.Event()
                prev_handler = signal.getsignal(signal.SIGINT)

                def _on_sigint(_sig: int, _frame: Any) -> None:
                    cancel_ev.set()

                signal.signal(signal.SIGINT, _on_sigint)
                try:
                    with acquire_mux_slot(ws, timeout_s=0.2):
                        with WorkspaceInstanceLock(ws).gate_lock(timeout_s=1.0):
                            prepared = prepare_mux_tracks_from_generation(
                                ws,
                                Path(gen_dir_str),
                                mode=mode,
                                target_lang=orig_lang,
                                strip_punctuation=strip_punct,
                            )
                        res = run_mkv_mux(
                            src_video,
                            prepared,
                            dest_mkv,
                            paths=ws,
                            on_exists=args.on_exists,
                            forbidden_dir=ws.outputs_dir,
                            cancel_event=cancel_ev,
                        )
                finally:
                    signal.signal(signal.SIGINT, prev_handler)
            except JobCancelledError:
                return _emit_error("已取消 MKV 封装。", code="CANCELLED", json_output=args.json_output, exit_code=130)
            except AppError as exc:
                rc = 2 if exc.code in _mux_validation_codes else 4
                return _emit_error(exc.user_message, code=exc.code, json_output=args.json_output, exit_code=rc)
            except OSError as exc:
                return _emit_error(
                    f"文件系统读写失败：{exc}",
                    code="EXPORT_FAILED",
                    json_output=args.json_output,
                    exit_code=4,
                )
            except RuntimeError as exc:
                return _emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output)
            finally:
                if prepared is not None:
                    shutil.rmtree(prepared.stage_dir, ignore_errors=True)

            out_payload = {
                "ok": True,
                "job_id": str(job["job_id"]),
                "mode": res.mode,
                "output_path": str(res.output_path),
                "output_name": res.output_name,
                "track_count": res.track_count,
                "track_labels": list(res.track_labels),
                "size_bytes": res.size_bytes,
                "duration_s": res.duration_s,
                "skipped_subtitles": list(res.skipped_subtitles),
                "strip_punctuation": strip_punct,
            }
            if args.json_output:
                _emit_json(out_payload)
            else:
                print(
                    f"已无损封装 MKV（{' + '.join(res.track_labels)}，耗时 {res.duration_s:.1f}s）-> {res.output_path}"
                )
            return 0

        # action == "reexport"
        if args.output and args.output_dir:
            return _emit_error(
                "--output 与 --output-dir 不能同时使用。",
                code="INVALID_ARGS",
                json_output=args.json_output,
            )
        dir_rc = _validate_output_dir_safe(
            args.output_dir,
            forbidden_dir=ws.outputs_dir,
            json_output=args.json_output,
            stream=False,
        )
        if dir_rc != 0:
            return dir_rc
        if job.get("status") not in ("done", "export_failed"):
            return _emit_error(
                f"任务尚未完成（当前状态：{job.get('status')}），无法重新导出。",
                code="JOB_NOT_DONE",
                json_output=args.json_output,
            )
        gen_dir_str = str(job.get("generation_dir") or "").strip()
        if not gen_dir_str:
            return _emit_error(
                "该任务缺少内部字幕归档目录，无法重新导出。",
                code="CORRUPT_GENERATION",
                json_output=args.json_output,
            )
        mode = args.mode or str(job.get("mode") or "zh")
        vp = Path(str(job["video_path"])).expanduser().resolve()
        is_srt_src = str(job.get("job_kind") or "") == "srt" or vp.suffix.lower() in SUBTITLE_EXTENSIONS
        protected = store.active_input_srt_norms()
        if is_srt_src:
            protected.add(str(vp).lower())
        protected_for_explicit = set(protected) | {str(vp).lower()}

        target_srt_opt, _out_dir, same_target_as_orig, out_rc = _resolve_archived_target_srt(
            ws,
            job,
            mode=mode,
            target_lang=str(job.get("target_lang") or "简体中文"),
            job_kind_for_path=str(job.get("job_kind") or "video"),
            explicit_output=args.output,
            output_dir_arg=args.output_dir,
            protected_inputs=protected_for_explicit,
            json_output=args.json_output,
            stream=False,
        )
        if out_rc != 0 or target_srt_opt is None:
            return out_rc
        target_srt = target_srt_opt
        if args.on_exists:
            eff_on_exists = args.on_exists
        elif job.get("status") == "export_failed":
            orig_policy = str(job.get("on_exists") or "overwrite")
            if same_target_as_orig:
                eff_on_exists = orig_policy
            else:
                eff_on_exists = "skip" if orig_policy == "skip" else "rename"
        else:
            eff_on_exists = "overwrite" if same_target_as_orig else "rename"

        reserved_outs = store.active_output_srt_norms()
        if str(target_srt).lower() in reserved_outs and eff_on_exists == "overwrite":
            return _emit_error(
                f"目标路径与进行中任务冲突：{target_srt}。请改用 --on-exists rename 或指定其他路径。",
                code="OUTPUT_CONFLICT",
                json_output=args.json_output,
            )

        snap = settings.current()
        strip_punct = (
            bool(args.strip_punctuation)
            if args.strip_punctuation is not None
            else snap.strip_punctuation
        )
        recovered = False
        try:
            with WorkspaceInstanceLock(ws).gate_lock(timeout_s=1.0):
                actual_dest, cue_count = reexport_from_generation(
                    Path(gen_dir_str),
                    mode=mode,
                    target_srt_path=target_srt,
                    target_lang=str(job.get("target_lang") or ""),
                    on_exists=eff_on_exists,
                    protected_norms=protected,
                    reserved_output_norms=reserved_outs,
                    strip_punctuation=strip_punct,
                    forbidden_dir=ws.outputs_dir,
                )
                if job.get("status") == "export_failed":
                    eff_out_dir = args.output_dir or ("" if args.output else str(job.get("output_dir") or ""))
                    updated = store.mark_export_recovered(
                        str(job["job_id"]),
                        str(job["run_id"]),
                        mode=mode,
                        output_dir=eff_out_dir,
                        output_srt_path=str(actual_dest),
                        subtitle_cue_count=cue_count,
                    )
                    recovered = updated is not None
        except AppError as exc:
            rc = (
                2
                if exc.code
                in (
                    "INVALID_MODE",
                    "INVALID_OUTPUT_PATH",
                    "CORRUPT_GENERATION",
                    "EMPTY_ARCHIVE",
                    "NO_TRANSLATION_IN_ARCHIVE",
                    "TARGET_EXISTS",
                )
                else 4
            )
            return _emit_error(exc.user_message, code=exc.code, json_output=args.json_output, exit_code=rc)
        except RuntimeError as exc:
            return _emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output)

        out_payload = {
            "ok": True,
            "job_id": str(job["job_id"]),
            "mode": mode,
            "output_path": str(actual_dest),
            "cue_count": cue_count,
            "strip_punctuation": strip_punct,
            "recovered": recovered,
        }
        if args.json_output:
            _emit_json(out_payload)
        else:
            print(f"已重新导出 {cue_count} 条字幕 -> {actual_dest}")
        return 0
    finally:
        store.close()


def _plan_retranslate_request(
    ws: WorkspacePaths,
    store: JobStore,
    args: argparse.Namespace,
    *,
    backend: str,
    target_lang: str,
    workers: int,
    stream: bool,
) -> tuple[dict[str, Any] | None, NewJobRequest | None, int]:
    src_job, err_rc = _load_job_or_error(
        store,
        args.job_id,
        json_output=args.json_output,
        stream=stream,
    )
    if src_job is None:
        return (None, None, err_rc)
    if src_job.get("status") != "done":
        rc = _emit_error(
            f"源任务尚未完成（当前状态：{src_job.get('status')}），无法重新翻译。",
            code="JOB_NOT_DONE",
            json_output=args.json_output,
            stream=stream,
        )
        return (None, None, rc)
    gen_dir_str = str(src_job.get("generation_dir") or "").strip()
    gen_dir = Path(gen_dir_str) if gen_dir_str else None
    if gen_dir is None:
        rc = _emit_error(
            "源任务内部归档已被清理或校验失败，无法重新翻译。",
            code="CORRUPT_GENERATION",
            json_output=args.json_output,
            stream=stream,
        )
        return (None, None, rc)
    try:
        extract_source_cues_from_archive(gen_dir)
    except AppError as exc:
        rc = _emit_error(
            exc.user_message,
            code=exc.code,
            json_output=args.json_output,
            stream=stream,
        )
        return (None, None, rc)

    src_mode = str(src_job.get("mode") or "zh")
    mode = args.mode or (src_mode if src_mode in ("zh", "bilingual") else "zh")
    src_video = Path(str(src_job["video_path"])).expanduser().resolve()
    active_outs = store.active_output_srt_norms()
    is_srt_src = str(src_job.get("job_kind") or "") == "srt" or src_video.suffix.lower() in SUBTITLE_EXTENSIONS
    protected_srts = store.active_input_srt_norms()
    if is_srt_src:
        protected_srts.add(str(src_video).lower())
    protected_inputs = set(protected_srts) | {str(src_video).lower()}

    base_srt_opt, out_dir, same_target_as_orig, out_rc = _resolve_archived_target_srt(
        ws,
        src_job,
        mode=mode,
        target_lang=target_lang,
        job_kind_for_path="retranslate",
        explicit_output=args.output,
        output_dir_arg=args.output_dir,
        protected_inputs=protected_inputs,
        json_output=args.json_output,
        stream=stream,
    )
    if out_rc != 0 or base_srt_opt is None:
        return (None, None, out_rc)
    base_srt = base_srt_opt
    eff_on_exists = args.on_exists or ("overwrite" if same_target_as_orig else "rename")

    norm = str(base_srt).lower()
    in_active = norm in active_outs
    on_disk = base_srt.is_file()
    conflict_reason = "active" if in_active else ("disk" if on_disk else "")
    resolved_srt: Path | None = base_srt
    skipped = False
    if conflict_reason:
        if eff_on_exists == "skip":
            resolved_srt = None
            skipped = True
        elif eff_on_exists == "rename":
            resolved_srt = compute_unique_output_srt_path(base_srt, active_outs | protected_srts)
        elif in_active:
            rc = _emit_error(
                f"输出路径与队列中未结束任务冲突：{base_srt}。请使用 --on-exists rename 或指定其他路径。",
                code="OUTPUT_CONFLICT",
                json_output=args.json_output,
                stream=stream,
            )
            return (None, None, rc)

    info = {
        "source_job_id": str(src_job["job_id"]),
        "source_generation_dir": str(gen_dir),
        "mode": mode,
        "base_srt": str(base_srt),
        "output_path": str(resolved_srt) if resolved_srt is not None else str(base_srt),
        "on_exists": eff_on_exists,
        "conflict": bool(conflict_reason),
        "conflict_reason": conflict_reason,
        "skipped": skipped,
    }
    if skipped or resolved_srt is None:
        return (info, None, 0)

    req = NewJobRequest(
        video_path=src_video,
        output_dir="" if args.output else out_dir,
        mode=mode,
        target_lang=target_lang,
        backend=backend,
        max_workers=workers,
        job_kind="retranslate",
        source_generation_dir=str(gen_dir),
        explicit_output_srt=str(resolved_srt),
        on_exists=eff_on_exists,
    )
    return (info, req, 0)


def _handle_jobs_retranslate(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    stream = not bool(args.dry_run)
    if args.output and args.output_dir:
        return _emit_error(
            "--output 与 --output-dir 不能同时使用。",
            code="INVALID_ARGS",
            json_output=args.json_output,
            stream=stream,
        )
    dir_rc = _validate_output_dir_safe(
        args.output_dir,
        forbidden_dir=ws.outputs_dir,
        json_output=args.json_output,
        stream=stream,
    )
    if dir_rc != 0:
        return dir_rc

    snap = settings.current()
    backend, overrides, eff_snap = _resolve_effective_backend_and_overrides(args, ws, snap)
    target_lang = args.target_lang or eff_snap.target_lang
    workers = args.max_workers if args.max_workers > 0 else int(eff_snap.get("TRANSLATION_MAX_WORKERS", 4))

    if args.dry_run:
        ro_store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
        try:
            info, _req, err_rc = _plan_retranslate_request(
                ws,
                ro_store,
                args,
                backend=backend,
                target_lang=target_lang,
                workers=workers,
                stream=False,
            )
            if err_rc != 0 or info is None:
                return err_rc
        finally:
            ro_store.close()
        plan_payload = {
            "ok": True,
            "dry_run": True,
            **info,
            "backend": backend,
            "target_lang": target_lang,
            "max_workers": workers,
            "overrides": _mask_overrides_for_output(overrides),
        }
        if args.json_output:
            _emit_json(plan_payload)
        else:
            status_note = "跳过（已存在）" if info["skipped"] else f"输出 -> {info['output_path']}"
            print(f"[DRY-RUN] 重译任务 {info['source_job_id']} ({info['mode']}, {backend}, {target_lang}): {status_note}")
        return 0

    def _planner(store: JobStore) -> tuple[list[NewJobRequest], list[dict[str, Any]], int]:
        info, req, err_rc = _plan_retranslate_request(
            ws,
            store,
            args,
            backend=backend,
            target_lang=target_lang,
            workers=workers,
            stream=True,
        )
        if err_rc != 0 or info is None:
            return ([], [], err_rc)
        if req is None:
            skip_res = {
                "job_id": "",
                "run_id": "",
                "status": "skipped",
                "srt_path": info["base_srt"],
                "cue_count": 0,
                "duration_s": 0.0,
                "error_code": "",
                "error_message": "",
            }
            if not args.json_output:
                print(f"目标字幕已存在 {Path(info['base_srt']).name}，按 --on-exists skip 跳过", flush=True)
            return ([], [skip_res], 0)
        return ([req], [], 0)

    return _run_cli_session(
        ws,
        settings,
        _planner,
        snapshot_overrides=overrides,
        json_output=args.json_output,
    )


def _handle_jobs_retry(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    stream = not bool(args.dry_run)
    snap = settings.current()
    backend, overrides, eff_snap = _resolve_effective_backend_and_overrides(args, ws, snap)
    target_lang = args.target_lang or eff_snap.target_lang
    workers = args.max_workers if args.max_workers > 0 else int(eff_snap.get("TRANSLATION_MAX_WORKERS", 4))

    def _validate_retryable(store: JobStore) -> tuple[dict[str, Any] | None, int]:
        src_job, err_rc = _load_job_or_error(
            store,
            args.job_id,
            json_output=args.json_output,
            stream=stream,
        )
        if src_job is None:
            return (None, err_rc)
        status = str(src_job.get("status") or "")
        if status in ACTIVE_STATUSES:
            rc = _emit_error(
                f"任务尚未结束（当前状态：{status}），无法重试。",
                code="JOB_ACTIVE",
                json_output=args.json_output,
                stream=stream,
            )
            return (None, rc)
        if status == "done":
            rc = _emit_error(
                "任务已完成，如需重新导出或重译请使用 jobs reexport 或 jobs retranslate。",
                code="JOB_ALREADY_DONE",
                json_output=args.json_output,
                stream=stream,
            )
            return (None, rc)
        return (src_job, 0)

    if args.dry_run:
        ro_store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
        try:
            src_job, err_rc = _validate_retryable(ro_store)
            if err_rc != 0 or src_job is None:
                return err_rc
            _, plan = ro_store.plan_retry(
                args.job_id,
                backend=backend,
                target_lang=target_lang,
                max_workers=workers,
            )
            if plan is None:
                return _emit_error(
                    f"找不到任务 ID：{args.job_id}",
                    code="JOB_NOT_FOUND",
                    json_output=args.json_output,
                    stream=False,
                )
            is_export_retry = bool(plan["is_export_retry"])
            eff_backend = str(plan["backend"])
            eff_lang = str(plan["target_lang"])
            eff_workers = int(plan["max_workers"])
            orig_mode = str(src_job.get("mode") or "zh")
            expected_srt = str(plan["output_path"])
            has_conflict = bool(plan["conflict"])
        finally:
            ro_store.close()

        plan_payload = {
            "ok": not has_conflict,
            "dry_run": True,
            "job_id": str(src_job["job_id"]),
            "previous_status": str(src_job["status"]),
            "is_export_retry": is_export_retry,
            "mode": orig_mode,
            "backend": eff_backend,
            "target_lang": eff_lang,
            "max_workers": eff_workers,
            "output_path": expected_srt,
            "conflict": has_conflict,
            "overrides": _mask_overrides_for_output(overrides),
        }
        if args.json_output:
            _emit_json(plan_payload)
        else:
            kind_note = "复用已有归档重新导出" if is_export_retry else f"{eff_backend} / {eff_lang}"
            conflict_note = " [CONFLICT]" if has_conflict else ""
            print(f"[DRY-RUN] 重试任务 {src_job['job_id']} ({kind_note}): -> {expected_srt}{conflict_note}")
        return 0 if not has_conflict else 2

    def _claim_retry(store: JobStore) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
        src_job, err_rc = _validate_retryable(store)
        if err_rc != 0 or src_job is None:
            return ([], [], err_rc)
        try:
            claimed = store.prepare_retry(
                args.job_id,
                backend=backend,
                target_lang=target_lang,
                max_workers=workers,
                paused=False,
                start_immediately=True,
                expected_run_id=str(src_job["run_id"]),
                allow_done=False,
            )
        except OutputConflictError as exc:
            rc = _emit_error(
                f"输出路径与队列中未结束任务冲突：{exc.output_path}。",
                code="OUTPUT_CONFLICT",
                json_output=args.json_output,
                stream=True,
            )
            return ([], [], rc)
        except ValueError as exc:
            msg = str(exc)
            code = (
                "JOB_ALREADY_DONE"
                if "已完成" in msg
                else ("JOB_STATE_CHANGED" if "发生变化" in msg else "JOB_ACTIVE")
            )
            return ([], [], _emit_error(msg, code=code, json_output=args.json_output, stream=True))
        if claimed is None:
            rc = _emit_error(
                f"找不到任务 ID：{args.job_id}",
                code="JOB_NOT_FOUND",
                json_output=args.json_output,
                stream=True,
            )
            return ([], [], rc)
        return ([claimed], [], 0)

    return _run_cli_session(
        ws,
        settings,
        None,
        direct_claimer=_claim_retry,
        snapshot_overrides=overrides,
        json_output=args.json_output,
    )


def _handle_models(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    snap = settings.current()
    if args.models_action == "status":
        status = _build_models_status(ws, snap)
        if args.json_output:
            _emit_json(status)
        else:
            rt = status["runtime"]
            asr = status["asr"]
            llm = status["local_llm"]
            rt_missing = describe_runtime_missing_reason(rt["missing_reason"])
            rt_status = "已就绪" if rt["ready"] else f"未就绪（{rt_missing}）"
            print(f"GPU 后端        : {status['gpu']['backend']}")
            print(f"推理运行库 ({rt['display_name']}) : {rt_status}")
            print(f"ASR 模型        : {'已就绪' if asr['ready'] else '未下载'} ({asr['repo']} / {asr['model_file']})")
            print(f"本地翻译模型    : {'已就绪' if llm['ready'] else '未下载'} ({llm['repo']} / {llm['model_file']})")
        return 0

    if args.models_action == "list-api":
        overrides = _parse_set_pairs(args.set_pairs) if args.set_pairs else {}
        eff_snap = snap.with_overrides(**overrides)
        raw_base = args.base_url.strip() or eff_snap.raw("OPENAI_COMPATIBILITY_BASE_URL")
        try:
            normalized_base = normalize_base_url(raw_base)
            target_parts = urlsplit(normalized_base)
            target_origin = (
                target_parts.scheme.lower(),
                (target_parts.hostname or "").lower(),
                target_parts.port or (443 if target_parts.scheme.lower() == "https" else 80),
            )
            url_overridden = bool(args.base_url.strip() or ("OPENAI_COMPATIBILITY_BASE_URL" in overrides))
            orig_base_raw = snap.raw("OPENAI_COMPATIBILITY_BASE_URL").strip()
            orig_origin: tuple[str, str, int] | None = None
            if orig_base_raw:
                try:
                    orig_parts = urlsplit(normalize_base_url(orig_base_raw))
                    orig_origin = (
                        orig_parts.scheme.lower(),
                        (orig_parts.hostname or "").lower(),
                        orig_parts.port or (443 if orig_parts.scheme.lower() == "https" else 80),
                    )
                except ValueError:
                    orig_origin = None
            explicit_key = str(overrides.get("API_KEY") or "").strip()
            if url_overridden and not explicit_key and (orig_origin is None or target_origin != orig_origin):
                raise AppError(
                    "API_KEY_MISSING",
                    "目标 API 地址与当前已保存配置来源不同或无法确认同源，请通过 --set API_KEY=... 显式提供目标端点的 API Key。",
                )
            env_key = "" if eff_snap.raw("API_KEY").strip() else os.getenv("OPENAI_API_KEY", "").strip()
            models = fetch_available_models(
                eff_snap,
                api_key_override=env_key,
                base_url_override=args.base_url,
            )
        except ValueError as exc:
            return _emit_error(str(exc), code="INVALID_BASE_URL", json_output=args.json_output)
        except AppError as exc:
            rc = 2 if exc.code == "API_KEY_MISSING" else 4
            return _emit_error(exc.user_message, code=exc.code, json_output=args.json_output, exit_code=rc)

        safe_base = redact_sensitive_text(redact_url_credentials(normalized_base))
        payload = {
            "ok": True,
            "base_url": safe_base,
            "count": len(models),
            "models": models,
        }
        if args.json_output:
            _emit_json(payload)
        else:
            if not models:
                print(f"API 端点 {safe_base} 未返回可用模型。")
            else:
                print(f"共获取 {len(models)} 个可用模型（{safe_base}）：")
                for m in models:
                    print(f"  {m}")
        return 0

    if args.models_action == "check":
        overrides = _parse_set_pairs(args.set_pairs) if args.set_pairs else {}
        eff_snap = snap.with_overrides(**overrides)
        try:
            state, _target = check_asr_model_update(ws, eff_snap)
        except Exception as exc:
            msg, detail = format_network_error(exc, action="检查模型更新")
            if args.json_output:
                _emit_json({"ok": False, "code": "MODEL_CHECK_FAILED", "message": msg, "detail": detail})
            else:
                print(f"{msg}（{detail}）" if detail else msg, file=sys.stderr)
            return 4

        payload = {"ok": True, **state}
        if args.json_output:
            _emit_json(payload)
        else:
            print(state.get("active_summary") or "语音识别模型状态")
            print(state.get("message") or "")
            if state.get("update_available"):
                print(f"可更新至：{state.get('target_revision', '')[:7]}（预计下载 {state.get('download_size_label', '')}）")
        return 0

    if args.models_action == "update":
        stream = not bool(args.dry_run)
        overrides = _parse_set_pairs(args.set_pairs) if args.set_pairs else {}
        eff_snap = snap.with_overrides(**overrides)
        try:
            state, target = check_asr_model_update(ws, eff_snap, use_bundled=bool(args.bundled))
        except Exception as exc:
            msg, detail = format_network_error(exc, action="检查模型更新")
            full_msg = f"{msg}（{detail}）" if detail else msg
            return _emit_error(
                full_msg,
                code="MODEL_CHECK_FAILED",
                json_output=args.json_output,
                stream=stream,
                exit_code=4,
            )

        if state.get("is_custom") or target is None:
            return _emit_error(
                "当前使用自定义语音模型路径或仓库，不支持在线覆盖更新。",
                code="MODEL_CUSTOM_CONFIG",
                json_output=args.json_output,
                stream=stream,
            )

        if args.dry_run:
            plan = {
                "ok": True,
                "dry_run": True,
                "target_source": target.source,
                "update_available": bool(state.get("update_available")),
                "active_revision": str(state.get("active_revision") or ""),
                "target_revision": target.revision,
                "changed_files": list(state.get("changed_files") or []),
                "download_bytes": int(state.get("download_bytes") or 0),
                "download_size_label": str(state.get("download_size_label") or ""),
                "message": str(state.get("message") or ""),
            }
            if args.json_output:
                _emit_json(plan)
            else:
                print(f"[DRY-RUN] {plan['message']}")
            return 0

        if not state.get("update_available"):
            summary = {
                "kind": "summary",
                "ok": True,
                "updated": False,
                "already_up_to_date": True,
                "repo": target.repo,
                "revision": str(state.get("active_revision") or target.revision),
                "message": str(state.get("message") or "当前已是最新版本"),
            }
            if args.json_output:
                _emit_json(summary, stream=True)
            else:
                print(summary["message"])
            return 0

        def _check_no_inflight_jobs() -> None:
            st = JobStore(ws.web_db_path, recover_interrupted=False)
            try:
                if st.has_inflight_jobs():
                    raise AppError("JOBS_INFLIGHT", "当前队列存在运行中或排队中的任务，无法更新语音识别模型。")
            finally:
                st.close()

        def _emit_progress(pct: float, msg: str) -> None:
            if args.json_output:
                _emit_json({"kind": "progress", "percent": round(float(pct), 1), "message": msg}, stream=True)
            elif msg:
                print(f"[{pct:5.1f}%] {msg}", flush=True)

        instance_lock = WorkspaceInstanceLock(ws)
        cancel_ev = threading.Event()
        prev_sigint = signal.getsignal(signal.SIGINT)
        try:
            try:
                instance_lock.acquire()
            except RuntimeError as exc:
                return _emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output, stream=True)
            with acquire_model_update_lock(ws, timeout_s=0.2):
                _check_no_inflight_jobs()
                signal.signal(signal.SIGINT, lambda *_a: cancel_ev.set())
                result = apply_asr_model_update(
                    ws,
                    eff_snap,
                    target,
                    cancel_event=cancel_ev,
                    on_progress=_emit_progress,
                    before_activate=_check_no_inflight_jobs,
                )
            summary = {"kind": "summary", "ok": True, **result}
            if args.json_output:
                _emit_json(summary, stream=True)
            else:
                print(result["message"])
            return 0
        except JobCancelledError:
            return _emit_error(
                "已取消模型更新，继续使用本地已有权重。",
                code="CANCELLED",
                json_output=args.json_output,
                stream=True,
                exit_code=130,
            )
        except AppError as exc:
            rc = (
                2
                if exc.code
                in ("MODEL_CUSTOM_CONFIG", "JOBS_INFLIGHT", "MODEL_UPDATE_BLOCKED", "MODEL_UPDATE_IN_PROGRESS")
                else 4
            )
            return _emit_error(
                exc.user_message,
                code=exc.code,
                json_output=args.json_output,
                stream=True,
                exit_code=rc,
            )
        except BaseException as exc:
            code, user_msg = classify_job_error(exc)
            return _emit_error(user_msg, code=code, json_output=args.json_output, stream=True, exit_code=4)
        finally:
            signal.signal(signal.SIGINT, prev_sigint)
            instance_lock.release(sweep_tmp=False)

    # action == "prepare"
    if args.runtime_only and args.ja_only:
        raise _CliUsageError("INVALID_ARGS", "--runtime-only 与 --ja-only 不能同时使用。")
    if args.runtime_only and args.backend:
        raise _CliUsageError(
            "INVALID_ARGS",
            "--runtime-only 仅准备并自检本地推理运行库，不能与 --backend（翻译后端）同时使用；如需指定 GPU 后端，请使用 --set GPU_BACKEND=cuda|vulkan。",
        )
    overrides = _parse_set_pairs(args.set_pairs) if args.set_pairs else {}
    eff_backend = args.backend or overrides.get("TRANSLATION_BACKEND") or snap.translation_backend
    if not args.runtime_only and eff_backend not in VALID_TRANSLATION_BACKENDS:
        raise _CliUsageError(
            "INVALID_ARGS",
            f"无效的翻译后端 {eff_backend!r}，允许取值：{', '.join(VALID_TRANSLATION_BACKENDS)}",
        )
    eff_snap = snap.with_overrides(
        **({**overrides, "TRANSLATION_BACKEND": eff_backend} if not args.runtime_only else overrides)
    )

    def _emit_status(msg: str) -> None:
        if not msg:
            return
        if args.json_output:
            _emit_json({"kind": "log", "message": msg}, stream=True)
        else:
            print(msg, flush=True)

    instance_lock = WorkspaceInstanceLock(ws)
    try:
        instance_lock.acquire()
    except RuntimeError as exc:
        return _emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output, stream=True)
    cancel_ev = threading.Event()
    prev_sigint = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGINT, lambda *_a: cancel_ev.set())

        def _check_cancel() -> None:
            if cancel_ev.is_set():
                raise JobCancelledError("任务已取消")

        if args.runtime_only:
            selected_rt = select_runtime_spec(eff_snap, ws)
            rt_spec, _ = selected_rt
            probed_devices: list[dict[str, Any]] = []
            runtime_dir = ensure_llama_runtime(
                ws,
                eff_snap,
                require_ggml_dlls=True,
                cancel_event=cancel_ev,
                on_status=_emit_status,
                probe_devices_out=probed_devices,
                selected_runtime=selected_rt,
            )
            _check_cancel()
            if not probed_devices:
                _emit_status(f"正在自检本地 {rt_spec.display_name} 推理运行库...")
                probed_devices = verify_llama_runtime_devices(
                    runtime_dir,
                    eff_snap,
                    backend=rt_spec.backend,
                )
                _check_cancel()
            devices_payload = [
                {
                    "name": str(d.get("name") or ""),
                    "description": str(d.get("description") or ""),
                    "backend": str(d.get("backend") or rt_spec.backend),
                    "total_mb": int(d.get("total_mb") or 0),
                    "free_mb": int(d.get("free_mb") or 0),
                }
                for d in probed_devices
            ]
            summary = {
                "kind": "summary",
                "ok": True,
                "runtime_only": True,
                "gpu_backend": rt_spec.backend,
                "display_name": rt_spec.display_name,
                "runtime_dir": str(runtime_dir),
                "devices": devices_payload,
                "asr": {"prepared": False},
                "local_llm": {"prepared": False, "paths": []},
            }
            if args.json_output:
                _emit_json(summary, stream=True)
            else:
                print(f"本地 {rt_spec.display_name} 推理运行库自检通过（{runtime_dir}）：")
                for dev in devices_payload:
                    label = dev["description"] or dev["name"]
                    print(f"  - {dev['name']}: {label} ({dev['total_mb']} MiB, 空闲 {dev['free_mb']} MiB)")
            return 0

        runtime_dir = ensure_llama_runtime(
            ws,
            eff_snap,
            require_ggml_dlls=True,
            cancel_event=cancel_ev,
            on_status=_emit_status,
        )
        _check_cancel()
        asr_pair = ensure_asr_model_pair(
            ws,
            eff_snap,
            cancel_event=cancel_ev,
            on_status=_emit_status,
        )
        _check_cancel()
        llm_paths: list[Path] = []
        if eff_backend == "llamacpp" and not args.ja_only:
            llm_paths = resolve_gguf_files(
                ws,
                eff_snap,
                str(eff_snap.get("LOCAL_TRANSLATION_MODEL_REPO")),
                (str(eff_snap.get("LOCAL_TRANSLATION_MODEL_FILE")),),
                (eff_snap.raw("LOCAL_TRANSLATION_GGUF_PATH"),),
                file_labels=("本地翻译模型",),
                cancel_event=cancel_ev,
                on_status=_emit_status,
            )
            _check_cancel()
        summary = {
            "kind": "summary",
            "ok": True,
            "backend": eff_backend,
            "runtime_dir": str(runtime_dir),
            "asr": {
                "repo": asr_pair.repo,
                "model_path": str(asr_pair.model_path),
                "mmproj_path": str(asr_pair.mmproj_path),
                "revision": asr_pair.revision,
            },
            "local_llm": {
                "prepared": bool(llm_paths),
                "paths": [str(p) for p in llm_paths],
            },
        }
        if args.json_output:
            _emit_json(summary, stream=True)
        elif llm_paths:
            print("运行库、语音识别与本地翻译模型已全部准备就绪。")
        else:
            print("运行库与语音识别模型已准备就绪。")
        return 0
    except JobCancelledError:
        cancel_msg = "操作已取消" if args.runtime_only else "下载已取消"
        return _emit_error(cancel_msg, code="CANCELLED", json_output=args.json_output, stream=True, exit_code=130)
    except BaseException as exc:
        if cancel_ev.is_set():
            cancel_msg = "操作已取消" if args.runtime_only else "下载已取消"
            return _emit_error(cancel_msg, code="CANCELLED", json_output=args.json_output, stream=True, exit_code=130)
        code, user_msg = classify_job_error(exc)
        return _emit_error(user_msg, code=code, json_output=args.json_output, stream=True, exit_code=4)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        instance_lock.release(sweep_tmp=False)


def _handle_storage(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    snap = settings.current()
    if args.storage_action == "summary":
        store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
        try:
            protection = build_storage_protection(
                ws,
                snap,
                config_error=settings.file_error,
                protected_tmp_ids=store.protected_tmp_job_ids(),
                failed_tmp_ids=store.failed_tmp_job_ids(),
                protected_output_dirs=store.protected_output_dir_names(ws.outputs_dir),
            )
            summary = scan_storage(ws, snap, protection)
        finally:
            store.close()
        payload = {"ok": True, **summary}
        if args.json_output:
            _emit_json(payload)
        else:
            print(f"可安全推荐清理 : {summary['recommended_size_label']}（{summary['recommended_files']} 个文件）")
            print(f"总计可释放空间 : {summary['total_reclaimable_size_label']}（{summary['total_reclaimable_files']} 个文件）")
            print(f"受保护现役模型 : {summary['protected_models']['size_label']}")
            for cat in summary["categories"]:
                mark = "[推荐]" if cat["default_checked"] else "[进阶]"
                print(f"  {mark} {cat['id']:<20} {cat['size_label']:>10}  ({cat['files']} 文件)  {cat['label']}")
            for item in summary["obsolete_models"]:
                print(f"  [模型] {item['id']:<20} {item['size_label']:>10}  {item['label']}")
        return 0

    # action == "clean"
    if not args.yes:
        return _emit_error(
            "storage clean 会删除磁盘文件，请确认目标分类后追加 --yes 参数执行。",
            code="CONFIRMATION_REQUIRED",
            json_output=args.json_output,
        )

    categories = _split_csv_arg(args.categories)
    if args.recommended:
        for spec in STORAGE_CATEGORIES:
            if spec.default_checked and spec.id not in categories:
                categories.append(spec.id)
    model_items = _split_csv_arg(args.model_items)

    try:
        clean_cats, clean_models = validate_cleanup_selection(categories, model_items)
    except ValueError as exc:
        return _emit_error(str(exc), code="INVALID_SELECTION", json_output=args.json_output)

    instance_lock = WorkspaceInstanceLock(ws)
    store: JobStore | None = None
    try:
        try:
            instance_lock.acquire()
            with instance_lock.exclusive_maintenance(timeout_s=0.5):
                store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
                if store.has_inflight_jobs():
                    return _emit_error(
                        "当前队列存在运行中或排队中的任务，无法执行存储清理。",
                        code="JOBS_INFLIGHT",
                        json_output=args.json_output,
                    )
                fresh_snap = settings.reload()
                protection = build_storage_protection(
                    ws,
                    fresh_snap,
                    config_error=settings.file_error,
                    protected_tmp_ids=store.protected_tmp_job_ids(),
                    failed_tmp_ids=store.failed_tmp_job_ids(),
                    protected_output_dirs=store.protected_output_dir_names(ws.outputs_dir),
                )
                result = clean_storage(
                    ws,
                    fresh_snap,
                    protection,
                    categories=clean_cats,
                    model_item_ids=clean_models,
                )
        except RuntimeError as exc:
            return _emit_error(str(exc), code="WORKSPACE_BUSY", json_output=args.json_output)
        payload = {"ok": True, **result}
        if args.json_output:
            _emit_json(payload)
        else:
            print(
                f"清理完成：释放 {result['freed_size_label']}，"
                f"删除 {result['deleted_files']} 个文件（跳过 {result['skipped_files']} 个）。"
            )
        return 0
    finally:
        if store is not None:
            store.close()
        instance_lock.release(sweep_tmp=False)


def _run_cli_session(
    ws: WorkspacePaths,
    settings: SettingsManager,
    planner: Any,
    *,
    snapshot_overrides: dict[str, str],
    json_output: bool,
    direct_claimer: Any = None,
) -> int:
    bus = EventBus()
    emit_lock = threading.Lock()
    if json_output:
        def _emit_ev(ev: Any) -> None:
            with emit_lock:
                print(json.dumps(ev.to_dict(), ensure_ascii=False), flush=True)

        bus.subscribe_sync(_emit_ev)
    else:
        def _emit_log(ev: Any) -> None:
            if ev.kind == "log" and ev.message:
                with emit_lock:
                    print(ev.message, flush=True)

        bus.subscribe_sync(_emit_log)

    instance_lock = WorkspaceInstanceLock(ws)
    try:
        instance_lock.acquire()
    except RuntimeError as exc:
        return _emit_error(str(exc), code="WORKSPACE_BUSY", json_output=json_output, stream=True)
    store: JobStore | None = None
    runners: list[PipelineRunner] = []
    prefetch: AudioScheduler | None = None
    prev_sigint = signal.getsignal(signal.SIGINT)

    exit_code = 0
    try:
        store = JobStore(
            ws.web_db_path,
            recover_interrupted=instance_lock.active_peer_count() == 0,
        )
        if direct_claimer is not None:
            claimed_jobs, pre_skipped, plan_rc = direct_claimer(store)
            reqs: list[NewJobRequest] = []
        else:
            reqs, pre_skipped, plan_rc = planner(store)
            claimed_jobs = []
        if plan_rc != 0:
            return plan_rc

        indexed_reqs = [(f"cli-{idx}", req) for idx, req in enumerate(reqs)]
        next_req_idx = [0]
        fifo_lock = threading.Lock()
        eff_session_snap = settings.current().with_overrides(**(snapshot_overrides or {}))

        gpu_inventory = build_gpu_inventory(eff_session_snap)
        eligible_targets = gpu_inventory.worker_targets(8)
        total_work = len(claimed_jobs) + len(indexed_reqs)
        max_allowed_workers = resolve_gpu_worker_limit(len(eligible_targets), eff_session_snap)
        worker_count = (
            min(total_work, max_allowed_workers)
            if total_work >= 2 and len(eligible_targets) >= 2
            else 1
        )
        slot_targets: list[GpuTarget | None] = (
            list(eligible_targets[:max_allowed_workers])
            if eligible_targets
            else [None]
        )

        use_bg_prefetch = len(indexed_reqs) >= 2 and eff_session_snap.audio_prefetch_concurrency != 0
        if use_bg_prefetch or worker_count >= 2:
            _CLI_PREFETCH_WINDOW = 16

            def _cli_candidates() -> list[PrefetchCandidate]:
                base_snap = settings.current()
                snap_cache: dict[tuple[str, str, int], ConfigSnapshot] = {}
                cands: list[PrefetchCandidate] = []
                with fifo_lock:
                    start = next_req_idx[0]
                for pf_key, r in indexed_reqs[start : start + _CLI_PREFETCH_WINDOW]:
                    cache_key = (str(r.backend), str(r.target_lang), int(r.max_workers))
                    job_snap = snap_cache.get(cache_key)
                    if job_snap is None:
                        merged: dict[str, Any] = dict(snapshot_overrides or {})
                        merged.update(
                            TRANSLATION_BACKEND=r.backend,
                            TARGET_LANG=r.target_lang,
                            TRANSLATION_MAX_WORKERS=r.max_workers,
                        )
                        job_snap = base_snap.with_overrides(**merged)
                        snap_cache[cache_key] = job_snap
                    cands.append(
                        PrefetchCandidate(
                            key=pf_key,
                            video_path=Path(r.video_path),
                            snapshot=job_snap,
                            job_kind=str(r.job_kind or "video"),
                            has_generation=False,
                            display_name=Path(r.video_path).name,
                        )
                    )
                return cands

            prefetch = AudioScheduler(
                ws,
                event_bus=bus,
                candidate_provider=_cli_candidates if use_bg_prefetch else None,
            )

        gpu_pool = GpuPoolCoordinator(slot_count=len(slot_targets))
        ws_gpu_lock = WorkspaceGpuLock(ws)

        def _has_peers() -> bool:
            return instance_lock.active_peer_count() > 0

        dispatch_slots: list[DispatchSlot] = []
        for slot_idx, target in enumerate(slot_targets):
            probe_idx = target.probe_index if target is not None else 0
            gpu_lbl = (
                f"GPU #{slot_idx + 1} ({target.name})"
                if (target is not None and worker_count > 1)
                else ""
            )
            slot_lock = SlotFileLockGuard(ws_gpu_lock, target, fallback_slot=slot_idx)
            runner = PipelineRunner(
                ws,
                settings,
                store,
                gpu=gpu_pool.slot(slot_idx),
                event_bus=bus,
                prefetch_manager=prefetch,
                gpu_index=probe_idx,
                gpu_target=target,
                gpu_label=gpu_lbl,
                slot_lock=slot_lock,
                has_peers_fn=_has_peers,
            )
            runners.append(runner)
            dispatch_slots.append(
                DispatchSlot(
                    slot_index=slot_idx,
                    runner=runner,
                    target=target,
                    lock_guard=slot_lock,
                )
            )
        cancel_ev = threading.Event()
        stop_dispatch_ev = threading.Event()

        def _on_sigint(*_a: Any) -> None:
            cancel_ev.set()
            stop_dispatch_ev.set()
            if prefetch is not None:
                prefetch.signal_cancel()

        signal.signal(signal.SIGINT, _on_sigint)
        results = list(pre_skipped)
        results_lock = threading.Lock()
        conflict_err: list[str] = []
        unhandled_err: list[str] = []

        work_items: list[tuple[str, Any, str | None, int]] = [
            ("claimed", c, None, -1) for c in claimed_jobs
        ] + [
            ("req", req, pf_key, idx) for idx, (pf_key, req) in enumerate(indexed_reqs)
        ]
        cursor = [0]

        def _cli_has_pending() -> bool:
            with fifo_lock:
                return cursor[0] < len(work_items)

        def _cli_claim_next(_slot: DispatchSlot) -> tuple[str, dict[str, Any], str | None] | None:
            with fifo_lock:
                if cancel_ev.is_set() or stop_dispatch_ev.is_set() or cursor[0] >= len(work_items):
                    return None
                kind, item_obj, pf_key, req_idx = work_items[cursor[0]]
                cursor[0] += 1
                if kind == "req":
                    next_req_idx[0] = max(next_req_idx[0], req_idx + 1)
            if kind == "claimed":
                return ("claimed", item_obj, None)
            req = item_obj
            try:
                claimed = store.submit_and_start(req)
            except OutputConflictError as exc:
                msg = (
                    f"[{req.video_path.name}] 与队列中未结束任务输出路径冲突：{exc.output_path}。"
                    "请先等待/取消对应任务，或改用 --on-exists rename / skip。"
                )
                with fifo_lock:
                    conflict_err.append(msg)
                cancel_ev.set()
                stop_dispatch_ev.set()
                raise
            try:
                if prefetch is not None and pf_key is not None:
                    prefetch.claim_foreground(
                        pf_key,
                        needs_audio=(str(req.job_kind or "video") == "video"),
                    )
            except BaseException as exc:
                safe_release_foreground(prefetch, pf_key)
                finalize_unhandled_claimed_job(store, bus, claimed, exc)
                raise
            return ("req", claimed, pf_key)

        def _cli_on_claim_error(_slot: DispatchSlot, exc: BaseException) -> None:
            nonlocal exit_code
            if isinstance(exc, OutputConflictError):
                return
            msg = f"提交或领取任务失败：{redact_sensitive_text(str(exc)) or type(exc).__name__}"
            with results_lock:
                unhandled_err.append(msg)
                if exit_code == 0:
                    exit_code = 1
            cancel_ev.set()
            stop_dispatch_ev.set()

        def _cli_execute_item(
            slot: DispatchSlot,
            work: tuple[str, dict[str, Any], str | None],
        ) -> Any:
            _kind, claimed, pf_key = work
            exec_kw: dict[str, Any] = {
                "cancel_event": cancel_ev,
                "claimed_job": claimed,
            }
            if snapshot_overrides:
                exec_kw["snapshot_overrides"] = snapshot_overrides
            if prefetch is not None and pf_key is not None:
                exec_kw["prefetch_key"] = pf_key
            return slot.runner.execute_job(str(claimed["job_id"]), **exec_kw)

        def _cli_on_item_done(
            _slot: DispatchSlot,
            work: tuple[str, dict[str, Any], str | None],
            res: Any,
            exc: BaseException | None,
        ) -> None:
            nonlocal exit_code
            kind, claimed, pf_key = work
            if kind == "req":
                safe_release_foreground(prefetch, pf_key)
            if exc is not None:
                finalize_unhandled_claimed_job(store, bus, claimed, exc)
                label = Path(str(claimed.get("video_path") or "")).name or str(claimed.get("job_id") or "")
                msg = f"[{label}] 执行发生未预期异常：{redact_sensitive_text(str(exc)) or type(exc).__name__}"
                with results_lock:
                    unhandled_err.append(msg)
                    if exit_code == 0:
                        exit_code = 1
                cancel_ev.set()
                stop_dispatch_ev.set()
                return
            if res is not None:
                with results_lock:
                    results.append(res.__dict__)
                    if res.status == "cancelled":
                        exit_code = 130
                        stop_dispatch_ev.set()
                    elif res.status != "done" and exit_code == 0:
                        exit_code = 4

        def _cli_on_slot_isolated(slot: DispatchSlot, reason: str) -> None:
            msg = f"[WARN] {slot.label} 发生硬件异常，已自动隔离该设备，其余显卡将继续处理：{reason}"
            if not json_output:
                with emit_lock:
                    print(msg, flush=True)

        dispatcher = JobDispatcher(
            dispatch_slots,
            get_worker_limit=lambda: worker_count,
            has_pending=_cli_has_pending,
            claim_next=_cli_claim_next,
            execute_item=_cli_execute_item,
            on_item_done=_cli_on_item_done,
            on_claim_error=_cli_on_claim_error,
            on_slot_isolated=_cli_on_slot_isolated,
            has_peers=_has_peers,
            should_stop=lambda: cancel_ev.is_set() or stop_dispatch_ev.is_set(),
            stop_when_idle=True,
            idle_poll_s=0.2,
            lock_retry_s=0.2,
            thread_name="cli-dispatcher",
        )
        dispatcher.run_blocking()

        if conflict_err:
            return _emit_error(conflict_err[0], code="OUTPUT_CONFLICT", json_output=json_output, stream=True)
        if unhandled_err:
            return _emit_error(unhandled_err[0], code="CLI_EXECUTION_ERROR", json_output=json_output, stream=True, exit_code=max(1, exit_code))
        if cancel_ev.is_set() and exit_code == 0:
            exit_code = 130

        if json_output:
            _emit_json({"kind": "summary", "ok": exit_code == 0, "results": results}, stream=True)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        failed_ids: set[str] = set()
        can_sweep = False
        if prefetch is not None:
            prefetch.shutdown()
        for slot_runner in runners:
            slot_runner.shutdown()
        if store is not None:
            try:
                failed_ids = store.failed_job_ids()
                can_sweep = True
            except Exception:
                pass
            store.close()
        instance_lock.release(preserve_job_ids=failed_ids, sweep_tmp=can_sweep)

    return exit_code


def _plan_run_requests(
    ws: WorkspacePaths,
    store: JobStore,
    raw_paths: list[Path],
    args: argparse.Namespace,
    *,
    backend: str,
    target_lang: str,
    workers: int,
    stream: bool,
) -> tuple[list[NewJobRequest], list[dict[str, Any]], list[dict[str, Any]], bool, int]:
    active_outs = store.active_output_srt_norms()
    active_in_srts = store.active_input_srt_norms()

    reqs: list[NewJobRequest] = []
    pre_skipped: list[dict[str, Any]] = []
    dry_items: list[dict[str, Any]] = []
    has_blocking_conflict = False

    if args.output:
        inp = raw_paths[0]
        is_srt = inp.suffix.lower() in SUBTITLE_EXTENSIONS
        protected_srts = set(active_in_srts)
        if is_srt:
            protected_srts.add(str(inp).lower())
        protected_inputs = set(protected_srts) | {str(inp).lower()}
        out_path_opt, out_rc = _validate_explicit_output_srt(
            args.output,
            protected_inputs=protected_inputs,
            forbidden_dir=ws.outputs_dir,
            json_output=args.json_output,
            stream=stream,
        )
        if out_rc != 0 or out_path_opt is None:
            return ([], [], [], True, out_rc)
        out_path = out_path_opt
        norm = str(out_path).lower()
        in_active = norm in active_outs
        on_disk = out_path.is_file()
        reason = "active" if in_active else ("disk" if on_disk else "")
        resolved: Path | None = out_path
        skipped = False
        if reason:
            if args.on_exists == "skip":
                resolved = None
                skipped = True
            elif args.on_exists == "rename":
                resolved = compute_unique_output_srt_path(out_path, active_outs | protected_srts)
            elif in_active:
                has_blocking_conflict = True
                if not args.dry_run:
                    rc = _emit_error(
                        f"[{inp.name}] 与队列中未结束任务的输出路径冲突：{out_path}。"
                        "请使用 --on-exists rename（自动编号另存）或 --on-exists skip。",
                        code="OUTPUT_CONFLICT",
                        json_output=args.json_output,
                        stream=stream,
                    )
                    return ([], [], [], True, rc)
        dry_items.append(
            {
                "input_path": str(inp),
                "job_kind": "srt" if is_srt else "video",
                "base_srt": str(out_path),
                "output_path": str(resolved) if resolved is not None else str(out_path),
                "conflict": bool(reason),
                "conflict_reason": reason,
                "skipped": skipped,
            }
        )
        if skipped or resolved is None:
            pre_skipped.append(
                {
                    "job_id": "",
                    "run_id": "",
                    "status": "skipped",
                    "srt_path": str(out_path),
                    "cue_count": 0,
                    "duration_s": 0.0,
                    "error_code": "",
                    "error_message": "",
                }
            )
            if not args.json_output and not args.dry_run:
                print(f"[{inp.name}] 已存在字幕 {out_path.name}，按 --on-exists skip 跳过", flush=True)
        else:
            reqs.append(
                NewJobRequest(
                    video_path=inp,
                    output_dir="",
                    mode=args.mode,
                    target_lang=target_lang,
                    backend=backend,
                    max_workers=workers,
                    job_kind="srt" if is_srt else "video",
                    explicit_output_srt=str(resolved),
                    on_exists=args.on_exists,
                )
            )
    else:
        planned = plan_batch_outputs(
            raw_paths,
            mode=args.mode,
            output_dir=args.output_dir,
            target_lang=target_lang,
            on_exists=args.on_exists,
            active_output_norms=active_outs,
            active_input_srt_norms=active_in_srts,
        )
        for item in planned:
            is_blocking = item.conflict_reason in ("batch", "active") and not item.skipped and args.on_exists == "overwrite"
            dry_items.append(
                {
                    "input_path": str(item.input_path),
                    "job_kind": item.job_kind,
                    "base_srt": str(item.base_srt),
                    "output_path": str(item.resolved_srt) if item.resolved_srt is not None else str(item.base_srt),
                    "conflict": item.conflict,
                    "conflict_reason": item.conflict_reason,
                    "skipped": item.skipped,
                }
            )
            if is_blocking:
                has_blocking_conflict = True
                if not args.dry_run:
                    reason_desc = (
                        "与本批次其他任务输出路径冲突"
                        if item.conflict_reason == "batch"
                        else "与队列中未结束任务的输出路径冲突"
                    )
                    msg = (
                        f"[{item.input_path.name}] {reason_desc}：{item.base_srt}。"
                        "请使用 --on-exists rename（自动编号另存）或 --on-exists skip。"
                    )
                    rc = _emit_error(msg, code="OUTPUT_CONFLICT", json_output=args.json_output, stream=stream)
                    return ([], [], [], True, rc)
                continue
            if item.skipped or item.resolved_srt is None:
                pre_skipped.append(
                    {
                        "job_id": "",
                        "run_id": "",
                        "status": "skipped",
                        "srt_path": str(item.base_srt),
                        "cue_count": 0,
                        "duration_s": 0.0,
                        "error_code": "",
                        "error_message": "",
                    }
                )
                if not args.json_output and not args.dry_run:
                    print(
                        f"[{item.input_path.name}] 已存在字幕 {item.base_srt.name}，按 --on-exists skip 跳过",
                        flush=True,
                    )
                continue
            explicit_out = (
                str(item.resolved_srt)
                if (item.protected_input_redirected or str(item.resolved_srt).lower() != str(item.base_srt).lower())
                else ""
            )
            reqs.append(
                NewJobRequest(
                    video_path=item.input_path,
                    output_dir=args.output_dir,
                    mode=args.mode,
                    target_lang=target_lang,
                    backend=backend,
                    max_workers=workers,
                    job_kind=item.job_kind,
                    explicit_output_srt=explicit_out,
                    on_exists=args.on_exists,
                )
            )
    return (reqs, pre_skipped, dry_items, has_blocking_conflict, 0)


def _handle_run(ws: WorkspacePaths, settings: SettingsManager, args: argparse.Namespace) -> int:
    stream = not bool(args.dry_run)
    if args.output and args.output_dir:
        return _emit_error(
            "--output 与 --output-dir 不能同时使用。",
            code="INVALID_ARGS",
            json_output=args.json_output,
            stream=stream,
        )
    dir_rc = _validate_output_dir_safe(
        args.output_dir,
        forbidden_dir=ws.outputs_dir,
        json_output=args.json_output,
        stream=stream,
    )
    if dir_rc != 0:
        return dir_rc

    raw_paths = _expand_run_inputs(args.videos, recursive=bool(args.recursive))
    if args.output and len(raw_paths) != 1:
        return _emit_error(
            f"--output 仅支持单文件输入，当前解析出 {len(raw_paths)} 个输入文件；批量处理请改用 --output-dir。",
            code="INVALID_ARGS",
            json_output=args.json_output,
            stream=stream,
        )

    for vp in raw_paths:
        if vp.suffix.lower() in SUBTITLE_EXTENSIONS and args.mode == "ja_only":
            msg = f"[{vp.name}] 导入日文 SRT 仅支持译文或双语模式，无法使用 --mode ja_only"
            return _emit_error(msg, code="INVALID_MODE", json_output=args.json_output, stream=stream)

    snap = settings.current()
    backend, overrides, eff_snap = _resolve_effective_backend_and_overrides(args, ws, snap)
    target_lang = args.target_lang or eff_snap.target_lang
    workers = args.max_workers if args.max_workers > 0 else int(eff_snap.get("TRANSLATION_MAX_WORKERS", 4))

    if args.dry_run:
        ro_store = JobStore(ws.web_db_path, recover_interrupted=False, advance_epoch=False)
        try:
            _reqs, _pre_skipped, dry_items, has_blocking_conflict, err_rc = _plan_run_requests(
                ws,
                ro_store,
                raw_paths,
                args,
                backend=backend,
                target_lang=target_lang,
                workers=workers,
                stream=False,
            )
            if err_rc != 0:
                return err_rc
        finally:
            ro_store.close()
        payload = {
            "ok": not has_blocking_conflict,
            "dry_run": True,
            "mode": args.mode,
            "backend": backend,
            "source_lang": eff_snap.asr_source_lang,
            "target_lang": target_lang,
            "max_workers": workers,
            "on_exists": args.on_exists,
            "overrides": _mask_overrides_for_output(overrides),
            "items": dry_items,
        }
        if args.json_output:
            _emit_json(payload)
        else:
            print(
                f"[DRY-RUN] 共 {len(dry_items)} 个输入（模式={args.mode}，后端={backend}，"
                f"源语言={eff_snap.asr_source_lang or '默认(日语)'}，目标语言={target_lang}）"
            )
            for item in dry_items:
                tag = "SKIP" if item["skipped"] else ("CONFLICT" if item["conflict_reason"] in ("batch", "active") and args.on_exists == "overwrite" else "PLAN")
                print(f"  [{tag}] {item['input_path']} -> {item['output_path']}")
        return 0 if not has_blocking_conflict else 2

    def _planner(store: JobStore) -> tuple[list[NewJobRequest], list[dict[str, Any]], int]:
        reqs, pre_skipped, _dry, _conflict, err_rc = _plan_run_requests(
            ws,
            store,
            raw_paths,
            args,
            backend=backend,
            target_lang=target_lang,
            workers=workers,
            stream=True,
        )
        return (reqs, pre_skipped, err_rc)

    return _run_cli_session(
        ws,
        settings,
        _planner,
        snapshot_overrides=overrides,
        json_output=args.json_output,
    )


def run_cli(argv: list[str], *, paths: WorkspacePaths | None = None) -> int:
    ws = paths or default_paths()
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)

    wants_json = _argv_wants_json(argv)
    wants_stream = _argv_uses_stream(argv)
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
        if args.subcommand == "doctor":
            return _handle_doctor(ws, settings, args)
        if args.subcommand == "config":
            return _handle_config(ws, settings, args)
        if args.subcommand == "jobs":
            return _handle_jobs(ws, settings, args)
        if args.subcommand == "models":
            return _handle_models(ws, settings, args)
        if args.subcommand == "storage":
            return _handle_storage(ws, settings, args)
        return _handle_run(ws, settings, args)
    except _CliUsageError as exc:
        return _emit_error(
            exc.message,
            code=exc.code,
            json_output=wants_json,
            stream=wants_stream,
            exit_code=exc.exit_code,
        )
