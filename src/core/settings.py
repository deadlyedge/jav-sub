"""Declarative settings schema, config/config.json persistence, and runtime snapshots."""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import os
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlsplit

from core.paths import WorkspacePaths, default_paths, write_json_atomic

logger = logging.getLogger(__name__)

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
VALID_TRANSLATION_BACKENDS = ("llamacpp", "openai")
VALID_GPU_BACKENDS = ("auto", "cuda", "vulkan")
VALID_ASR_DEGRADED_TOLERANCES = ("strict", "auto", "relaxed")
VALID_PROXY_PROTOCOLS = ("http", "https", "socks5")
VALID_SUBTITLE_MODES = ("zh", "bilingual", "ja_only")
VALID_DEGRADATION_MODES = ("warn", "strict", "off")
DEFAULT_TERM_MALE = "肉棒"
DEFAULT_TERM_FEMALE = "小穴"
MAX_TRANSLATION_STYLE_CHARS = 400
MAX_TRANSLATION_TERM_CHARS = 16


@dataclass(frozen=True)
class SettingSpec:
    key: str
    kind: str  # text | int | float | bool | choice | auto_or_int | opt_int
    default: str
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()
    clamp: bool = True
    secret: bool = False
    ui_writable: bool = False


@dataclass(frozen=True)
class ConfigIssue:
    key: str
    raw_value: str
    message: str


DEFAULT_HF_ENDPOINT = "https://huggingface.co"
CN_DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"

SETTINGS_SPECS: tuple[SettingSpec, ...] = (
    # Network & Hub
    SettingSpec("CN_MIRROR_ENABLED", "bool", "0", ui_writable=True),
    SettingSpec("HF_ENDPOINT", "text", "", ui_writable=True),
    SettingSpec(
        "PROXY_PROTOCOL",
        "choice",
        "http",
        choices=VALID_PROXY_PROTOCOLS,
        ui_writable=True,
    ),
    SettingSpec("PROXY_HOST", "text", "", ui_writable=True),
    SettingSpec("PROXY_PORT", "text", "", ui_writable=True),
    # ASR (MOSS-Transcribe-Diarize GGUF)
    SettingSpec("ASR_MODEL_REPO", "text", "jaykwok/MOSS-Transcribe-Diarize-JA-NSFW-GGUF"),
    SettingSpec("ASR_MODEL_FILE", "text", "MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"),
    SettingSpec("ASR_MMPROJ_FILE", "text", "mmproj-MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"),
    SettingSpec("ASR_GGUF_PATH", "text", ""),
    SettingSpec("ASR_MMPROJ_PATH", "text", ""),
    SettingSpec("ASR_CHUNK_MAX_S", "float", "180.0", minimum=10.0, maximum=3600.0),
    SettingSpec("ASR_CHUNK_MIN_S", "float", "30.0", minimum=2.0, maximum=3600.0),
    SettingSpec("ASR_CHUNK_MIN_PAUSE_S", "float", "0.6", minimum=0.0, maximum=30.0),
    SettingSpec(
        "ASR_DECODE_TOKENS_PER_SECOND",
        "float",
        "22.0",
        minimum=2.0,
        maximum=60.0,
        clamp=False,
    ),
    SettingSpec(
        "ASR_REPETITION_PENALTY",
        "float",
        "1.10",
        minimum=1.0,
        maximum=2.0,
    ),
    SettingSpec(
        "ASR_RECENT_REPEAT_WINDOW",
        "int",
        "160",
        minimum=0,
        maximum=512,
    ),
    SettingSpec(
        "ASR_RECENT_REPEAT_MIN_COUNT",
        "int",
        "5",
        minimum=2,
        maximum=64,
    ),
    SettingSpec(
        "ASR_RECENT_REPEAT_PENALTY",
        "float",
        "0.60",
        minimum=0.0,
        maximum=5.0,
    ),
    SettingSpec(
        "ASR_TRANSCRIPTION_TIMEOUT_S",
        "float",
        "600.0",
        minimum=5.0,
        maximum=7200.0,
    ),
    SettingSpec("ASR_SOURCE_LANG", "text", ""),
    SettingSpec("ASR_PROMPT", "text", ""),
    SettingSpec("ASR_HOTWORDS", "text", ""),
    SettingSpec("ASR_MAX_NEW_TOKENS", "opt_int", "", minimum=64, maximum=65536),
    SettingSpec("ASR_PARALLEL", "auto_or_int", "auto", minimum=1, maximum=8),
    SettingSpec("ASR_WORKER_MAX_IDLE_S", "float", "300.0", minimum=0.0, maximum=86400.0),
    SettingSpec("ASR_RESULT_CACHE_ENABLED", "bool", "1"),
    SettingSpec("ASR_DEGRADED_MODE", "choice", "warn", choices=VALID_DEGRADATION_MODES, ui_writable=True),
    SettingSpec("ASR_DEGRADED_WARN_SECONDS", "float", "60.0", minimum=0.0, maximum=86400.0),
    SettingSpec("ASR_DEGRADED_WARN_RATIO", "float", "0.05", minimum=0.0, maximum=1.0),
    SettingSpec("ASR_DEGRADED_HARD_SECONDS", "float", "600.0", minimum=0.0, maximum=86400.0),
    SettingSpec("ASR_DEGRADED_HARD_RATIO", "float", "0.30", minimum=0.0, maximum=1.0),
    # Upstream v1.1.22 compatibility preset (see degradation.policy_from_snapshot):
    # `strict` aborts on any unresolved empty range; `relaxed` caps tolerance at min(360s, 20% of film);
    # `auto` defers to the ASR_DEGRADED_* keys above.
    SettingSpec(
        "ASR_DEGRADED_TOLERANCE",
        "choice",
        "auto",
        choices=VALID_ASR_DEGRADED_TOLERANCES,
    ),
    # Subtitle planning & timing
    SettingSpec("SUBTITLE_MAX_SOURCE_CHARS", "int", "32", minimum=10, maximum=120),
    SettingSpec("SUBTITLE_MAX_DISPLAY_DURATION_S", "float", "7.0", minimum=1.5, maximum=30.0),
    SettingSpec("SUBTITLE_MIN_DURATION_S", "float", "0.6", minimum=0.1, maximum=5.0),
    SettingSpec("SUBTITLE_LINGER_S", "float", "0.35", minimum=0.0, maximum=3.0),
    SettingSpec("SUBTITLE_FILTER_VOCALISATIONS", "bool", "0", ui_writable=True),
    SettingSpec("SUBTITLE_STRIP_PUNCTUATION", "bool", "0", ui_writable=True),
    # Translation settings
    SettingSpec(
        "TRANSLATION_BACKEND",
        "choice",
        "llamacpp",
        choices=VALID_TRANSLATION_BACKENDS,
        ui_writable=True,
    ),
    SettingSpec("API_KEY", "text", "", secret=True, ui_writable=True),
    SettingSpec(
        "OPENAI_COMPATIBILITY_BASE_URL",
        "text",
        "https://openrouter.ai/api/v1",
        ui_writable=True,
    ),
    SettingSpec("LLM_MODEL_NAME", "text", "deepseek/deepseek-v4.1-flash-1214", ui_writable=True),
    SettingSpec("TRANSLATION_BATCH_SIZE", "int", "200", minimum=8, maximum=400),
    SettingSpec("TRANSLATION_BATCH_MAX_SOURCE_CHARS", "int", "6000", minimum=400, maximum=30000),
    SettingSpec("TRANSLATION_MAX_WORKERS", "int", "4", minimum=1, maximum=64, ui_writable=True),
    SettingSpec("TARGET_LANG", "text", "简体中文", ui_writable=True),
    SettingSpec(
        "TRANSLATION_STYLE",
        "text",
        "",
        maximum=MAX_TRANSLATION_STYLE_CHARS,
        ui_writable=True,
    ),
    SettingSpec(
        "TRANSLATION_TERM_MALE",
        "text",
        DEFAULT_TERM_MALE,
        maximum=MAX_TRANSLATION_TERM_CHARS,
        ui_writable=True,
    ),
    SettingSpec(
        "TRANSLATION_TERM_FEMALE",
        "text",
        DEFAULT_TERM_FEMALE,
        maximum=MAX_TRANSLATION_TERM_CHARS,
        ui_writable=True,
    ),
    SettingSpec("TRANSLATION_CUSTOM_GLOSSARY", "text", "", ui_writable=True),
    # Shared managed llama.cpp runtime & local translation settings
    SettingSpec("GPU_BACKEND", "choice", "auto", choices=VALID_GPU_BACKENDS),
    SettingSpec("GPU_MAX_WORKERS", "auto_or_int", "auto", minimum=1, maximum=8),
    SettingSpec("GPU_MIN_PHYSICAL_VRAM_MB", "int", "7168", minimum=1024, maximum=131072),
    SettingSpec("LLAMACPP_SERVER_PATH", "text", ""),
    SettingSpec("LLAMACPP_AUTO_DOWNLOAD", "bool", "1"),
    SettingSpec("LOCAL_TRANSLATION_MODEL_REPO", "text", "tencent/Hy-MT3-7B-GGUF", ui_writable=True),
    SettingSpec("LOCAL_TRANSLATION_MODEL_FILE", "text", "Hy-MT3-7B-Q4_K_M.gguf", ui_writable=True),
    SettingSpec("LOCAL_TRANSLATION_GGUF_PATH", "text", "", ui_writable=True),
    SettingSpec("LOCAL_TRANSLATION_BATCH_SIZE", "int", "12", minimum=1, maximum=128),
    SettingSpec("LOCAL_TRANSLATION_BATCH_MAX_SOURCE_CHARS", "int", "1200", minimum=200, maximum=12000),
    SettingSpec("LOCAL_TRANSLATION_CTX_SIZE", "auto_or_int", "auto", minimum=512, maximum=131072),
    SettingSpec("LOCAL_TRANSLATION_PARALLEL", "auto_or_int", "auto", minimum=1, maximum=16),
    SettingSpec("LOCAL_TRANSLATION_N_GPU_LAYERS", "int", "999", minimum=1, maximum=999),
    SettingSpec("LOCAL_TRANSLATION_STARTUP_TIMEOUT_S", "float", "300.0", minimum=10.0, maximum=1800.0),
    SettingSpec("LOCAL_BACKEND_WAIT_TIMEOUT_S", "float", "600.0", minimum=5.0, maximum=7200.0),
    # Audio & system
    SettingSpec("AUDIO_DYNAUDNORM", "bool", "1"),
    SettingSpec("AUDIO_LOUDNORM", "bool", "0"),
    SettingSpec("AUDIO_PREFETCH_CONCURRENCY", "auto_or_int", "auto", minimum=0, maximum=3),
    SettingSpec("FFPROBE_TIMEOUT_S", "float", "60.0", minimum=5.0, maximum=600.0),
    SettingSpec("RUN_LOG_ENABLED", "bool", "1"),
    SettingSpec("JAV_SUB_PORT", "int", "2233", minimum=1024, maximum=65535),
    SettingSpec("JAV_SUB_DISABLE_UPDATE_CHECK", "bool", "0", ui_writable=True),
)

SPEC_BY_KEY: dict[str, SettingSpec] = {spec.key: spec for spec in SETTINGS_SPECS}
DEFAULT_SETTINGS: dict[str, str] = {spec.key: spec.default for spec in SETTINGS_SPECS}
UI_WRITABLE_KEYS: frozenset[str] = frozenset(
    spec.key for spec in SETTINGS_SPECS if spec.ui_writable
)


_EXPLICIT_JA_LANG_TOKENS: frozenset[str] = frozenset(
    {"ja", "jp", "jpn", "japanese", "日语", "日語", "日文", "日本語"}
)
_DEFAULT_JA_SOURCE_TOKENS: frozenset[str] = _EXPLICIT_JA_LANG_TOKENS | frozenset({""})


def is_japanese_language(lang: str) -> bool:
    """Return True when a non-empty language string denotes Japanese (e.g. `ja`, `jp`, `日语`, `日本語`)."""
    cleaned = str(lang or "").strip().lower()
    if not cleaned:
        return False
    return cleaned in _EXPLICIT_JA_LANG_TOKENS or cleaned.startswith(("ja-", "ja_")) or "日本" in cleaned


def is_default_japanese_source(source_lang: str) -> bool:
    """Return True when source language is empty (default) or explicitly Japanese."""
    cleaned = str(source_lang or "").strip().lower()
    return not cleaned or cleaned in _DEFAULT_JA_SOURCE_TOKENS or cleaned.startswith(("ja-", "ja_"))


def mask_secret(value: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}...{cleaned[-4:]}"


def validate_proxy_host(host: str) -> str:
    cleaned = (host or "").strip()
    if not cleaned:
        return ""
    if "://" in cleaned or "/" in cleaned or "?" in cleaned or "@" in cleaned or ":" in cleaned:
        try:
            ipaddress.ip_address(cleaned.strip("[]"))
        except ValueError as exc:
            raise ValueError("代理地址只需填写主机名或 IP，不要包含协议、端口或路径") from exc
    return cleaned


def validate_proxy_port(port: str | int | None) -> str:
    raw = str(port if port is not None else "").strip()
    if not raw:
        return ""
    if not raw.isdigit():
        raise ValueError("代理端口必须是 1–65535 之间的整数")
    num = int(raw)
    if not (1 <= num <= 65535):
        raise ValueError("代理端口必须是 1–65535 之间的整数")
    return str(num)


def build_proxy_url(protocol: str, host: str, port: str) -> str:
    h = (host or "").strip()
    p = (port or "").strip()
    if not h or not p:
        return ""
    proto = (protocol or "http").strip().lower()
    if proto not in VALID_PROXY_PROTOCOLS:
        proto = "http"
    if ":" in h and not h.startswith("["):
        h = f"[{h}]"
    return f"{proto}://{h}:{p}"


def normalize_base_url(url: str) -> str:
    cleaned = (url or "").strip()
    if not cleaned:
        return DEFAULT_SETTINGS["OPENAI_COMPATIBILITY_BASE_URL"]
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("API Base URL 必须是以 http:// 或 https:// 开头的有效地址")
    return cleaned.rstrip("/")


def validate_hf_endpoint(endpoint: str) -> str:
    cleaned = (endpoint or "").strip().rstrip("/")
    if not cleaned:
        return ""
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("HF_ENDPOINT 必须是以 http:// 或 https:// 开头的有效地址")
    return cleaned


def normalize_hf_endpoint(endpoint: str) -> str:
    cleaned = (endpoint or "").strip().rstrip("/")
    if not cleaned:
        return DEFAULT_HF_ENDPOINT
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return DEFAULT_HF_ENDPOINT
    return cleaned


def _parse_bool(raw: str, default: bool) -> tuple[bool, str | None]:
    text = raw.strip().lower()
    if not text:
        return default, None
    if text in ("1", "true", "yes", "on"):
        return True, None
    if text in ("0", "false", "no", "off"):
        return False, None
    return default, f"布尔配置值 {raw!r} 无效，已回退默认值"


def _parse_int(
    raw: str,
    default: int,
    *,
    minimum: float | None,
    maximum: float | None,
    clamp: bool,
) -> tuple[int, str | None]:
    text = raw.strip()
    if not text:
        return default, None
    try:
        val = int(text)
    except ValueError:
        return default, f"整数配置值 {raw!r} 无法解析，已使用默认值 {default}"
    if minimum is not None and val < int(minimum):
        if clamp:
            return int(minimum), f"低于最小值 {int(minimum)}，已按边界处理"
        return default, f"低于最小值 {int(minimum)}，已回退默认值 {default}"
    if maximum is not None and val > int(maximum):
        if clamp:
            return int(maximum), f"高于最大值 {int(maximum)}，已按边界处理"
        return default, f"高于最大值 {int(maximum)}，已回退默认值 {default}"
    return val, None


def _parse_float(
    raw: str,
    default: float,
    *,
    minimum: float | None,
    maximum: float | None,
    clamp: bool,
) -> tuple[float, str | None]:
    text = raw.strip()
    if not text:
        return default, None
    try:
        val = float(text)
    except ValueError:
        return default, f"数值配置值 {raw!r} 无法解析，已使用默认值 {default}"
    if not math.isfinite(val):
        return default, f"数值配置值 {raw!r} 非有限实数，已使用默认值 {default}"
    if minimum is not None and val < minimum:
        if clamp:
            return float(minimum), f"低于允许的最小值 {minimum:g}，已按该边界处理"
        return default, f"低于允许的最小值 {minimum:g}，已回退默认值 {default}"
    if maximum is not None and val > maximum:
        if clamp:
            return float(maximum), f"高于允许的最大值 {maximum:g}，已按该边界处理"
        return default, f"高于允许的最大值 {maximum:g}，已回退默认值 {default}"
    return val, None


class ConfigSnapshot:
    """Immutable, validated configuration snapshot frozen for a single job or request."""

    def __init__(
        self,
        raw: dict[str, str],
        resolved: dict[str, Any],
        issues: tuple[ConfigIssue, ...] = (),
    ) -> None:
        self._raw = dict(raw)
        self._resolved = dict(resolved)
        self.issues = issues

    def get(self, key: str, default: Any = None) -> Any:
        return self._resolved.get(key, default)

    def raw(self, key: str, default: str = "") -> str:
        return self._raw.get(key, default)

    @property
    def proxy_url(self) -> str:
        env_proxy = (
            os.getenv("JAV_SUB_CLI_PROXY", "").strip()
            or build_proxy_url(
                self.get("PROXY_PROTOCOL", "http"),
                self.get("PROXY_HOST", ""),
                self.get("PROXY_PORT", ""),
            )
        )
        return env_proxy

    @property
    def cn_mirror_enabled(self) -> bool:
        return bool(self.get("CN_MIRROR_ENABLED", False))

    @property
    def hf_endpoint(self) -> str:
        raw = self.raw("HF_ENDPOINT", "").strip()
        if raw:
            return normalize_hf_endpoint(raw)
        if self.cn_mirror_enabled:
            return CN_DEFAULT_HF_ENDPOINT
        return DEFAULT_HF_ENDPOINT

    @property
    def translation_backend(self) -> str:
        return str(self.get("TRANSLATION_BACKEND", "llamacpp"))

    @property
    def target_lang(self) -> str:
        return str(self.get("TARGET_LANG", "简体中文")).strip() or "简体中文"

    @property
    def asr_source_lang(self) -> str:
        return str(self.get("ASR_SOURCE_LANG", "")).strip()

    @property
    def translation_style(self) -> str:
        return str(self.get("TRANSLATION_STYLE", ""))

    @property
    def term_male(self) -> str:
        return str(self.get("TRANSLATION_TERM_MALE", ""))

    @property
    def term_female(self) -> str:
        return str(self.get("TRANSLATION_TERM_FEMALE", ""))

    @property
    def glossary(self) -> str:
        return str(self.get("TRANSLATION_CUSTOM_GLOSSARY", ""))

    @property
    def filter_vocalisations(self) -> bool:
        return bool(self.get("SUBTITLE_FILTER_VOCALISATIONS", False))

    @property
    def strip_punctuation(self) -> bool:
        return bool(self.get("SUBTITLE_STRIP_PUNCTUATION", False))

    @property
    def audio_prefetch_concurrency(self) -> str | int:
        val = self.get("AUDIO_PREFETCH_CONCURRENCY", "auto")
        if val == "auto":
            return "auto"
        return max(0, min(3, int(val)))

    @property
    def gpu_max_workers(self) -> str | int:
        val = self.get("GPU_MAX_WORKERS", "auto")
        if val == "auto":
            return "auto"
        return max(1, min(8, int(val)))

    @property
    def asr_degraded_tolerance(self) -> str:
        val = str(self.get("ASR_DEGRADED_TOLERANCE", "auto")).strip().lower()
        return val if val in VALID_ASR_DEGRADED_TOLERANCES else "auto"

    def with_overrides(self, **overrides: Any) -> ConfigSnapshot:
        merged_raw = dict(self._raw)
        for key, value in overrides.items():
            if value is not None:
                merged_raw[key] = str(value)
        resolved, issues = evaluate_settings(merged_raw)
        return ConfigSnapshot(merged_raw, resolved, issues)


def evaluate_settings(raw_values: dict[str, str]) -> tuple[dict[str, Any], tuple[ConfigIssue, ...]]:
    resolved: dict[str, Any] = {}
    issues: list[ConfigIssue] = []
    for spec in SETTINGS_SPECS:
        raw = str(raw_values.get(spec.key, spec.default))
        issue_msg: str | None = None
        if spec.kind == "text":
            cleaned_text = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
            if spec.key in ("TRANSLATION_TERM_MALE", "TRANSLATION_TERM_FEMALE"):
                cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()
            if spec.maximum is not None and len(cleaned_text) > int(spec.maximum):
                max_chars = int(spec.maximum)
                issue_msg = f"超出最大长度 {max_chars} 字，已自动截断"
                cleaned_text = cleaned_text[:max_chars].strip()
            val: Any = cleaned_text
        elif spec.kind == "bool":
            val, issue_msg = _parse_bool(raw, spec.default == "1")
        elif spec.kind == "int":
            val, issue_msg = _parse_int(
                raw,
                int(spec.default),
                minimum=spec.minimum,
                maximum=spec.maximum,
                clamp=spec.clamp,
            )
        elif spec.kind == "opt_int":
            if not raw.strip():
                val = None
            else:
                parsed_int, issue_msg = _parse_int(
                    raw,
                    0,
                    minimum=spec.minimum,
                    maximum=spec.maximum,
                    clamp=spec.clamp,
                )
                if issue_msg and parsed_int == 0:
                    val = None
                    issue_msg = f"整数配置值 {raw!r} 无法解析，已忽略覆盖"
                else:
                    val = parsed_int
        elif spec.kind == "auto_or_int":
            cleaned = raw.strip().lower()
            if not cleaned or cleaned == "auto":
                val = "auto"
            else:
                try:
                    parsed_num = int(cleaned)
                except ValueError:
                    val = "auto"
                    issue_msg = f"配置值 {raw!r} 无法解析，已回退默认值 'auto'"
                else:
                    if spec.minimum is not None and parsed_num < int(spec.minimum):
                        if spec.clamp:
                            val = int(spec.minimum)
                            issue_msg = f"低于最小值 {int(spec.minimum)}，已按边界处理"
                        else:
                            val = "auto"
                            issue_msg = f"低于最小值 {int(spec.minimum)}，已回退默认值 'auto'"
                    elif spec.maximum is not None and parsed_num > int(spec.maximum):
                        if spec.clamp:
                            val = int(spec.maximum)
                            issue_msg = f"高于最大值 {int(spec.maximum)}，已按边界处理"
                        else:
                            val = "auto"
                            issue_msg = f"高于最大值 {int(spec.maximum)}，已回退默认值 'auto'"
                    else:
                        val = parsed_num
        elif spec.kind == "float":
            val, issue_msg = _parse_float(
                raw,
                float(spec.default),
                minimum=spec.minimum,
                maximum=spec.maximum,
                clamp=spec.clamp,
            )
        elif spec.kind == "choice":
            cleaned = raw.strip()
            if not cleaned:
                val = spec.default
            elif cleaned in spec.choices:
                val = cleaned
            elif cleaned.lower() in spec.choices:
                val = cleaned.lower()
            else:
                val = spec.default
                issue_msg = f"取值 {raw!r} 不在允许集合 {spec.choices} 内，已回退默认值 {spec.default!r}"
        else:
            val = raw.strip()
        resolved[spec.key] = val
        if issue_msg:
            issues.append(ConfigIssue(spec.key, raw, issue_msg))
    return resolved, tuple(issues)


def settings_schema_list() -> list[dict[str, Any]]:
    """Return machine-readable metadata for all supported configuration keys."""
    items: list[dict[str, Any]] = []
    for spec in SETTINGS_SPECS:
        entry: dict[str, Any] = {
            "key": spec.key,
            "kind": spec.kind,
            "default": "" if spec.secret else spec.default,
            "ui_writable": spec.ui_writable,
            "secret": spec.secret,
        }
        if spec.choices:
            entry["choices"] = list(spec.choices)
        if spec.minimum is not None:
            entry["minimum"] = spec.minimum
        if spec.maximum is not None:
            entry["maximum"] = spec.maximum
        items.append(entry)
    return items


class SettingsManager:
    """Thread-safe owner of ``config/config.json`` and process proxy environment."""

    def __init__(self, paths: WorkspacePaths | None = None) -> None:
        self.paths = paths or default_paths()
        self._lock = threading.RLock()
        self._process_env_keys: set[str] = {
            key for key in SPEC_BY_KEY if key in os.environ
        }
        self._file_error: str = ""
        self._file_signature: tuple[int, int] | None = None
        self._external_change_listener: Callable[[ConfigSnapshot], None] | None = None
        self._snapshot: ConfigSnapshot = self.reload()

    @property
    def file_error(self) -> str:
        with self._lock:
            return self._file_error

    def set_external_change_listener(
        self, listener: Callable[[ConfigSnapshot], None] | None
    ) -> None:
        """Register a callback invoked when `current()` detects an external config file change."""
        with self._lock:
            self._external_change_listener = listener

    def _config_file_signature(self) -> tuple[int, int] | None:
        try:
            st = self.paths.config_file.stat()
        except OSError:
            return None
        return (int(st.st_mtime_ns), int(st.st_size))

    def current(self) -> ConfigSnapshot:
        listener: Callable[[ConfigSnapshot], None] | None = None
        with self._lock:
            if self._config_file_signature() != self._file_signature:
                # Hot reload is read-only: never rewrite the file just because someone is reading settings.
                snap = self._reload_locked(prune_obsolete=False)
                listener = self._external_change_listener
            else:
                snap = self._snapshot
        if listener is not None:
            try:
                listener(snap)
            except Exception:
                logger.warning("External settings change listener failed", exc_info=True)
        return snap

    def reload(self) -> ConfigSnapshot:
        with self._lock:
            return self._reload_locked()

    def _reload_locked(self, *, prune_obsolete: bool = True) -> ConfigSnapshot:
        file_values, err = self._read_config_file()
        if prune_obsolete and not err and file_values:
            cleaned = {k: v for k, v in file_values.items() if k in SPEC_BY_KEY}
            if len(cleaned) != len(file_values):
                try:
                    write_json_atomic(self.paths.config_file, cleaned)
                except OSError as exc:
                    logger.warning("Failed to prune obsolete keys from config.json: %s", exc)
                file_values = cleaned
        self._file_error = err

        merged = dict(DEFAULT_SETTINGS)
        merged.update(file_values)
        for key in self._process_env_keys:
            if key in os.environ:
                merged[key] = os.environ[key]

        resolved, issues = evaluate_settings(merged)
        snap = ConfigSnapshot(merged, resolved, issues)
        self._snapshot = snap
        self._apply_process_environment(snap)
        self._file_signature = self._config_file_signature()
        return snap

    def save(self, updates: dict[str, Any]) -> ConfigSnapshot:
        with self._lock:
            current_disk, err = self._read_config_file()
            if err:
                raise ValueError(
                    f"配置文件 config/config.json 格式损坏，已拒绝覆盖保存：{err}"
                )
            next_disk = {k: v for k, v in current_disk.items() if k in SPEC_BY_KEY}
            for key, raw_val in updates.items():
                if not _KEY_RE.match(key):
                    raise ValueError(f"非法配置项名称：{key!r}")
                if key not in SPEC_BY_KEY:
                    raise ValueError(f"未知配置项：{key!r}")
                if raw_val is None:
                    continue
                str_val = str(raw_val).replace("\r\n", "\n").replace("\r", "\n").strip()
                if key in ("TRANSLATION_TERM_MALE", "TRANSLATION_TERM_FEMALE"):
                    str_val = re.sub(r"\s+", " ", str_val).strip()
                if key == "PROXY_HOST":
                    str_val = validate_proxy_host(str_val)
                elif key == "PROXY_PORT":
                    str_val = validate_proxy_port(str_val)
                elif key == "OPENAI_COMPATIBILITY_BASE_URL" and str_val:
                    str_val = normalize_base_url(str_val)
                elif key == "HF_ENDPOINT" and str_val:
                    str_val = validate_hf_endpoint(str_val)
                next_disk[key] = str_val

            write_json_atomic(self.paths.config_file, next_disk)
            return self.reload()

    def reset(self, keys: list[str]) -> ConfigSnapshot:
        """Remove specified keys from `config/config.json` so they revert to built-in defaults."""
        with self._lock:
            current_disk, err = self._read_config_file()
            if err:
                raise ValueError(
                    f"配置文件 config/config.json 格式损坏，已拒绝覆盖保存：{err}"
                )
            next_disk = {k: v for k, v in current_disk.items() if k in SPEC_BY_KEY}
            for raw_key in keys:
                key = str(raw_key or "").strip()
                if not _KEY_RE.match(key):
                    raise ValueError(f"非法配置项名称：{key!r}")
                if key not in SPEC_BY_KEY:
                    raise ValueError(f"未知配置项：{key!r}")
                next_disk.pop(key, None)
            write_json_atomic(self.paths.config_file, next_disk)
            return self.reload()

    def _read_config_file(self) -> tuple[dict[str, str], str]:
        cfg = self.paths.config_file
        if not cfg.exists():
            return {}, ""
        try:
            text = cfg.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            return {}, f"文件不是有效的 UTF-8 编码 ({exc})"
        except OSError as exc:
            return {}, f"无法读取配置文件 ({exc})"
        if not text.strip():
            return {}, ""
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            return {}, f"JSON 语法错误 (第 {exc.lineno} 行): {exc.msg}"
        if not isinstance(parsed, dict):
            return {}, "根节点必须是 JSON 对象 {...}"
        out: dict[str, str] = {}
        for k, v in parsed.items():
            if isinstance(k, str) and _KEY_RE.match(k) and v is not None:
                if isinstance(v, bool):
                    out[k] = "1" if v else "0"
                else:
                    out[k] = str(v)
        return out, ""

    def _apply_process_environment(self, snap: ConfigSnapshot) -> None:
        os.environ["HF_HOME"] = str(self.paths.models_dir.resolve())
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

        raw_endpoint = snap.raw("HF_ENDPOINT", "").strip()
        if raw_endpoint:
            os.environ["HF_ENDPOINT"] = normalize_hf_endpoint(raw_endpoint)
        elif "HF_ENDPOINT" not in self._process_env_keys:
            os.environ.pop("HF_ENDPOINT", None)

        proxy = snap.proxy_url
        for env_name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            if proxy:
                os.environ[env_name] = proxy
            else:
                os.environ.pop(env_name, None)
        if proxy:
            os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
            os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
        else:
            os.environ.pop("NO_PROXY", None)
            os.environ.pop("no_proxy", None)
