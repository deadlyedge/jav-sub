"""Local translation model catalogue: presets, installed GGUFs, and VRAM estimates."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from core.gpu import GpuDeviceInfo
from core.hub import find_local_gguf_safe, repo_dir_slug
from core.paths import WorkspacePaths
from core.settings import ConfigSnapshot
from llm.vram import DEFAULT_HYMT3_GEOMETRY, estimate_vram_mib, inspect_gguf_geometry

DEFAULT_LOCAL_MODEL_REPO = "tencent/Hy-MT3-7B-GGUF"
DEFAULT_LOCAL_MODEL_FILE = "Hy-MT3-7B-Q4_K_M.gguf"
_DEFAULT_CTX_PER_SLOT = 2048


@dataclass(frozen=True)
class LocalModelPreset:
    repo: str
    filename: str
    label: str
    size_bytes: int


PRESET_LOCAL_MODELS: tuple[LocalModelPreset, ...] = (
    LocalModelPreset(
        repo=DEFAULT_LOCAL_MODEL_REPO,
        filename=DEFAULT_LOCAL_MODEL_FILE,
        label="Hy-MT3-7B Q4_K_M",
        size_bytes=5145531232,
    ),
    LocalModelPreset(
        repo=DEFAULT_LOCAL_MODEL_REPO,
        filename="Hy-MT3-7B-Q8_0.gguf",
        label="Hy-MT3-7B Q8_0",
        size_bytes=8725748608,
    ),
)


def preset_for(repo: str, filename: str) -> LocalModelPreset | None:
    for preset in PRESET_LOCAL_MODELS:
        if preset.repo == repo and preset.filename == filename:
            return preset
    return None


def local_model_required_disk_bytes(size_bytes: int) -> int:
    """Disk headroom required before switching to a model of `size_bytes` (size × 1.1)."""
    return int(max(0, int(size_bytes)) * 1.1) + 1


def models_free_bytes(paths: WorkspacePaths) -> int | None:
    """Free bytes on the volume that holds the managed models directory (None when unknown)."""
    probe = paths.models_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        return int(shutil.disk_usage(str(probe)).free)
    except OSError:
        return None


def resolve_model_size_bytes(paths: WorkspacePaths, repo: str, filename: str, explicit_path: str) -> int:
    """Best-known size for a target model: installed file, else declared preset size, else 0 (unknown)."""
    found, _ok = find_local_gguf_safe(paths, repo, filename, explicit_path)
    if found is not None and found.is_file():
        return int(found.stat().st_size)
    if not str(explicit_path or "").strip():
        preset = preset_for(repo, filename)
        if preset is not None:
            return int(preset.size_bytes)
    return 0


def _ctx_per_slot(snapshot: ConfigSnapshot) -> int:
    cfg_ctx = snapshot.get("LOCAL_TRANSLATION_CTX_SIZE", "auto")
    if isinstance(cfg_ctx, int):
        return int(cfg_ctx)
    batch_size = int(snapshot.get("LOCAL_TRANSLATION_BATCH_SIZE", 12))
    return 1024 if batch_size <= 1 else _DEFAULT_CTX_PER_SLOT


def _vram_estimate_mib(
    path: Path | None, *, size_bytes: int, ctx_per_slot: int
) -> tuple[float, bool]:
    """Return `(estimate_mib, is_estimate)`; installed files use GGUF geometry, else a size heuristic."""
    if path is not None and path.is_file():
        geom = inspect_gguf_geometry(path)
        return (round(estimate_vram_mib(geom, 1, ctx_per_slot), 1), False)
    if size_bytes > 0:
        geom = replace(DEFAULT_HYMT3_GEOMETRY, weights_mib=size_bytes / (1024.0 * 1024.0))
        return (round(estimate_vram_mib(geom, 1, ctx_per_slot), 1), True)
    return (0.0, True)


def _iter_hub_ggufs(hub_dir: Path) -> list[Path]:
    found: list[Path] = []
    for snapshot_dir in sorted(hub_dir.glob("models--*/snapshots/*"), key=lambda p: str(p).lower()):
        if snapshot_dir.is_dir():
            found.extend(sorted(snapshot_dir.glob("*.gguf"), key=lambda p: p.name.lower()))
    return found


def iter_installed_ggufs(paths: WorkspacePaths) -> list[Path]:
    """Every GGUF already downloaded under the managed models directory (excluding runtime binaries)."""
    root = paths.models_dir
    if not root.is_dir():
        return []
    found: list[Path] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir():
            continue
        name = child.name.lower()
        if name == "runtime":
            continue
        if name == "hub":
            found.extend(_iter_hub_ggufs(child))
            continue
        found.extend(sorted(child.glob("*.gguf"), key=lambda p: p.name.lower()))
    return found


def _repo_from_path(paths: WorkspacePaths, path: Path) -> str:
    for part in path.parts:
        if part.startswith("models--"):
            return part[len("models--") :].replace("--", "/", 1)
    parent = path.parent
    if parent.parent == paths.models_dir and parent.name == repo_dir_slug(DEFAULT_LOCAL_MODEL_REPO):
        return DEFAULT_LOCAL_MODEL_REPO
    return ""


def _describe_candidate(
    *,
    candidate_id: str,
    source: str,
    repo: str,
    filename: str,
    label: str,
    size_bytes: int,
    installed: bool,
    path: str,
    ctx_per_slot: int,
    gpu: GpuDeviceInfo | None,
) -> dict[str, Any]:
    resolved = Path(path) if path else None
    vram_estimate_mb, vram_estimated = _vram_estimate_mib(
        resolved, size_bytes=size_bytes, ctx_per_slot=ctx_per_slot
    )
    fits: bool | None = None
    if gpu is not None:
        fits = vram_estimate_mb <= max(0.0, float(gpu.free_mb))
    return {
        "id": candidate_id,
        "source": source,
        "repo": repo,
        "filename": filename,
        "label": label,
        "path": path,
        "size_bytes": int(size_bytes),
        "installed": bool(installed),
        "vram_estimate_mb": vram_estimate_mb,
        "vram_estimated": bool(vram_estimated),
        "fits": fits,
    }


def collect_local_models(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    *,
    gpu: GpuDeviceInfo | None = None,
) -> dict[str, Any]:
    """Build the `GET /api/local-models` payload: current model, candidates, and defaults."""
    ctx_per_slot = _ctx_per_slot(snapshot)
    repo = str(snapshot.get("LOCAL_TRANSLATION_MODEL_REPO", DEFAULT_LOCAL_MODEL_REPO))
    filename = str(snapshot.get("LOCAL_TRANSLATION_MODEL_FILE", DEFAULT_LOCAL_MODEL_FILE))
    explicit_raw = snapshot.raw("LOCAL_TRANSLATION_GGUF_PATH").strip()
    explicit_found, _explicit_ok = (
        find_local_gguf_safe(paths, repo, filename, explicit_raw) if explicit_raw else (None, True)
    )

    candidates: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    # 1. Built-in presets, installed or not.
    for preset in PRESET_LOCAL_MODELS:
        found, _ok = find_local_gguf_safe(paths, preset.repo, preset.filename, "")
        path_str = str(found) if found is not None else ""
        size_bytes = found.stat().st_size if found is not None else preset.size_bytes
        candidates.append(
            _describe_candidate(
                candidate_id=f"preset:{preset.repo}:{preset.filename}",
                source="preset",
                repo=preset.repo,
                filename=preset.filename,
                label=preset.label,
                size_bytes=size_bytes,
                installed=found is not None,
                path=path_str,
                ctx_per_slot=ctx_per_slot,
                gpu=gpu,
            )
        )
        if path_str:
            seen_paths.add(str(Path(path_str).resolve()).lower())

    # 2. Other GGUFs already downloaded on this machine (managed dirs + HF hub cache).
    for path in iter_installed_ggufs(paths):
        key = str(path.resolve()).lower()
        if key in seen_paths:
            continue
        seen_paths.add(key)
        size_bytes = path.stat().st_size if path.is_file() else 0
        candidates.append(
            _describe_candidate(
                candidate_id=f"installed:{path}",
                source="installed",
                repo=_repo_from_path(paths, path),
                filename=path.name,
                label=path.stem,
                size_bytes=size_bytes,
                installed=True,
                path=str(path),
                ctx_per_slot=ctx_per_slot,
                gpu=gpu,
            )
        )

    # 3. Explicit external path currently configured.
    if explicit_raw:
        path_str = str(explicit_found) if explicit_found is not None else ""
        size_bytes = explicit_found.stat().st_size if explicit_found is not None else 0
        candidates.append(
            _describe_candidate(
                candidate_id=f"external:{path_str or explicit_raw}",
                source="external",
                repo=repo,
                filename=Path(explicit_raw).name,
                label=Path(explicit_raw).stem,
                size_bytes=size_bytes,
                installed=explicit_found is not None,
                path=path_str,
                ctx_per_slot=ctx_per_slot,
                gpu=gpu,
            )
        )

    preset = preset_for(repo, filename)
    if explicit_raw:
        current_source = "external"
        current_found = explicit_found
        current_filename = Path(explicit_raw).name
        current_label = Path(explicit_raw).stem
    else:
        current_source = "preset" if preset is not None else "installed"
        current_found, _ok = find_local_gguf_safe(paths, repo, filename, "")
        current_filename = filename
        current_label = preset.label if preset is not None else Path(filename).stem

    if current_found is not None and current_found.is_file():
        current_size = current_found.stat().st_size
    elif preset is not None and not explicit_raw:
        current_size = preset.size_bytes
    else:
        current_size = 0
    current_path = str(current_found) if current_found is not None else ""
    current = _describe_candidate(
        candidate_id=(
            f"external:{current_path or explicit_raw}"
            if current_source == "external"
            else f"{current_source}:{repo}:{current_filename}"
        ),
        source=current_source,
        repo=repo,
        filename=current_filename,
        label=current_label,
        size_bytes=current_size,
        installed=current_found is not None,
        path=current_path,
        ctx_per_slot=ctx_per_slot,
        gpu=gpu,
    )

    return {
        "current": current,
        "candidates": candidates,
        "defaults": {"repo": DEFAULT_LOCAL_MODEL_REPO, "filename": DEFAULT_LOCAL_MODEL_FILE},
    }

