"""纯策略：语音识别降级空段的告警线、硬顶与降级模式判定。"""

from __future__ import annotations

from dataclasses import dataclass

from core.settings import ConfigSnapshot, VALID_DEGRADATION_MODES

MODE_WARN = "warn"
MODE_STRICT = "strict"
MODE_OFF = "off"

ACTION_NONE = "none"
ACTION_WARN = "warn"
ACTION_ABORT = "abort"

TOLERANCE_STRICT = "strict"
TOLERANCE_AUTO = "auto"
TOLERANCE_RELAXED = "relaxed"

# Upstream v1.1.22 relaxed preset: total unresolved empty ranges may not exceed
# min(360s, 20% of the film). Mirrors the previous `_DEGRADED_TOLERANCE_LIMITS["relaxed"]`.
_RELAXED_MAX_SECONDS = 360.0
_RELAXED_MAX_RATIO = 0.20

_EPSILON = 1e-6


def compute_warn_line_s(*, total_duration_s: float, warn_seconds: float, warn_ratio: float) -> float:
    """告警线 = min(max(WARN_SECONDS, 全片时长 × WARN_RATIO), 全片时长 × 0.5)。"""
    total = max(0.0, float(total_duration_s))
    return min(max(float(warn_seconds), total * float(warn_ratio)), total * 0.5)


def compute_hard_cap_s(*, total_duration_s: float, hard_seconds: float, hard_ratio: float) -> float:
    """硬顶 = max(HARD_SECONDS, 全片时长 × HARD_RATIO)，不夹取。"""
    total = max(0.0, float(total_duration_s))
    return max(float(hard_seconds), total * float(hard_ratio))


@dataclass(frozen=True)
class DegradationDecision:
    action: str
    threshold_s: float
    accumulated_empty_s: float
    mode: str


class DegradationPolicy:
    """按**降级模式**判定继续 / 告警 / 中止；首次越过**告警线**只告警一次。"""

    def __init__(self, *, mode: str, warn_line_s: float, hard_cap_s: float) -> None:
        self.mode = mode if mode in VALID_DEGRADATION_MODES else MODE_WARN
        self.warn_line_s = max(0.0, float(warn_line_s))
        self.hard_cap_s = max(0.0, float(hard_cap_s))
        self._warned = False

    def evaluate(self, accumulated_empty_s: float, *, has_new_empty: bool) -> DegradationDecision:
        acc = max(0.0, float(accumulated_empty_s))
        if not has_new_empty or self.mode == MODE_OFF:
            return DegradationDecision(ACTION_NONE, 0.0, acc, self.mode)
        if self.mode == MODE_STRICT:
            if acc > self.warn_line_s + _EPSILON:
                return DegradationDecision(ACTION_ABORT, self.warn_line_s, acc, self.mode)
            return DegradationDecision(ACTION_NONE, 0.0, acc, self.mode)
        if acc > self.hard_cap_s + _EPSILON:
            return DegradationDecision(ACTION_ABORT, self.hard_cap_s, acc, self.mode)
        if acc > self.warn_line_s + _EPSILON and not self._warned:
            self._warned = True
            return DegradationDecision(ACTION_WARN, self.warn_line_s, acc, self.mode)
        return DegradationDecision(ACTION_NONE, 0.0, acc, self.mode)


def policy_from_snapshot(snapshot: ConfigSnapshot, *, total_duration_s: float) -> DegradationPolicy:
    """从**配置快照**构建降级策略（缺失的键回落到 ADR-0001 的默认值）。

    `ASR_DEGRADED_TOLERANCE`（上游 v1.1.22 兼容预设）在上述五个键之上生效：
    - `strict`：强制严格模式，告警线 0，任何未恢复空段即中止；
    - `relaxed`：硬顶收紧为 `min(360s, 全片时长 × 20%)`（其余键不变）；
    - `auto`（默认）：完全由 `ASR_DEGRADED_*` 五个键决定。
    """
    tolerance = str(snapshot.get("ASR_DEGRADED_TOLERANCE", TOLERANCE_AUTO) or TOLERANCE_AUTO).strip().lower()
    if tolerance == TOLERANCE_STRICT:
        return DegradationPolicy(mode=MODE_STRICT, warn_line_s=0.0, hard_cap_s=0.0)
    warn_line_s = compute_warn_line_s(
        total_duration_s=total_duration_s,
        warn_seconds=float(snapshot.get("ASR_DEGRADED_WARN_SECONDS", 60.0)),
        warn_ratio=float(snapshot.get("ASR_DEGRADED_WARN_RATIO", 0.05)),
    )
    if tolerance == TOLERANCE_RELAXED:
        total = max(0.0, float(total_duration_s))
        hard_cap_s = min(_RELAXED_MAX_SECONDS, total * _RELAXED_MAX_RATIO)
    else:
        hard_cap_s = compute_hard_cap_s(
            total_duration_s=total_duration_s,
            hard_seconds=float(snapshot.get("ASR_DEGRADED_HARD_SECONDS", 600.0)),
            hard_ratio=float(snapshot.get("ASR_DEGRADED_HARD_RATIO", 0.30)),
        )
    return DegradationPolicy(
        mode=str(snapshot.get("ASR_DEGRADED_MODE", MODE_WARN)),
        warn_line_s=warn_line_s,
        hard_cap_s=hard_cap_s,
    )
