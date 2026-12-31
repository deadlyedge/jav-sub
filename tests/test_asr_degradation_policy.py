"""Pure-policy tests for ASR degraded-empty thresholds and degradation modes."""

from __future__ import annotations

from asr.degradation import (
    ACTION_ABORT,
    ACTION_NONE,
    ACTION_WARN,
    MODE_OFF,
    MODE_STRICT,
    MODE_WARN,
    TOLERANCE_AUTO,
    TOLERANCE_RELAXED,
    TOLERANCE_STRICT,
    DegradationPolicy,
    compute_hard_cap_s,
    compute_warn_line_s,
    policy_from_snapshot,
)
from core.settings import ConfigSnapshot


def _snapshot(**values: str) -> ConfigSnapshot:
    """Build a raw config snapshot without touching disk (mirrors SettingsManager.current())."""
    return ConfigSnapshot(raw=dict(values), resolved=dict(values))


def test_warn_line_scales_with_film_length_and_clamps_short_clips() -> None:
    # 1h film: 5% = 180s beats the 60s floor.
    assert compute_warn_line_s(total_duration_s=3600.0, warn_seconds=60.0, warn_ratio=0.05) == 180.0
    # 2h film: 5% = 360s.
    assert compute_warn_line_s(total_duration_s=7200.0, warn_seconds=60.0, warn_ratio=0.05) == 360.0
    # 30s short clip: clamped to half the film instead of an unreachable 60s.
    assert compute_warn_line_s(total_duration_s=30.0, warn_seconds=60.0, warn_ratio=0.05) == 15.0
    # 40s clip: 5% = 2s but the 60s floor would exceed the film; half film = 20s.
    assert compute_warn_line_s(total_duration_s=40.0, warn_seconds=60.0, warn_ratio=0.05) == 20.0
    # Zero-length audio stays at zero.
    assert compute_warn_line_s(total_duration_s=0.0, warn_seconds=60.0, warn_ratio=0.05) == 0.0


def test_hard_cap_scales_by_ratio_without_short_clip_clamp() -> None:
    assert compute_hard_cap_s(total_duration_s=3600.0, hard_seconds=600.0, hard_ratio=0.30) == 1080.0
    assert compute_hard_cap_s(total_duration_s=120.0, hard_seconds=600.0, hard_ratio=0.30) == 600.0
    # Short clips: the hard cap is intentionally unreachable.
    assert compute_hard_cap_s(total_duration_s=30.0, hard_seconds=600.0, hard_ratio=0.30) == 600.0


def test_strict_mode_aborts_the_moment_the_warn_line_is_crossed() -> None:
    policy = DegradationPolicy(mode=MODE_STRICT, warn_line_s=60.0, hard_cap_s=600.0)
    assert policy.evaluate(59.0, has_new_empty=True).action == ACTION_NONE
    decision = policy.evaluate(61.0, has_new_empty=True)
    assert decision.action == ACTION_ABORT
    assert decision.threshold_s == 60.0
    assert decision.mode == MODE_STRICT


def test_warn_mode_warns_once_at_the_warn_line_and_continues() -> None:
    policy = DegradationPolicy(mode=MODE_WARN, warn_line_s=60.0, hard_cap_s=600.0)
    assert policy.evaluate(40.0, has_new_empty=True).action == ACTION_NONE
    first = policy.evaluate(61.0, has_new_empty=True)
    assert first.action == ACTION_WARN
    assert first.threshold_s == 60.0
    # Same accumulated value on a later chunk does not warn twice.
    assert policy.evaluate(61.0, has_new_empty=True).action == ACTION_NONE
    assert policy.evaluate(200.0, has_new_empty=True).action == ACTION_NONE


def test_warn_mode_aborts_only_above_the_hard_cap() -> None:
    policy = DegradationPolicy(mode=MODE_WARN, warn_line_s=60.0, hard_cap_s=600.0)
    decision = policy.evaluate(601.0, has_new_empty=True)
    assert decision.action == ACTION_ABORT
    assert decision.threshold_s == 600.0
    assert decision.mode == MODE_WARN


def test_off_mode_never_warns_or_aborts() -> None:
    policy = DegradationPolicy(mode=MODE_OFF, warn_line_s=60.0, hard_cap_s=600.0)
    assert policy.evaluate(10.0, has_new_empty=True).action == ACTION_NONE
    assert policy.evaluate(100000.0, has_new_empty=True).action == ACTION_NONE


def test_chunks_without_new_empty_ranges_do_not_trigger_decisions() -> None:
    policy = DegradationPolicy(mode=MODE_STRICT, warn_line_s=60.0, hard_cap_s=600.0)
    assert policy.evaluate(999.0, has_new_empty=False).action == ACTION_NONE


def test_tolerance_preset_strict_aborts_on_any_unresolved_empty() -> None:
    policy = policy_from_snapshot(
        _snapshot(ASR_DEGRADED_TOLERANCE=TOLERANCE_STRICT),
        total_duration_s=3600.0,
    )
    assert policy.mode == MODE_STRICT
    assert policy.warn_line_s == 0.0
    assert policy.evaluate(1.0, has_new_empty=True).action == ACTION_ABORT


def test_tolerance_preset_relaxed_caps_hard_cap_at_min_360s_or_20_percent() -> None:
    # 20min film: 20% = 240s beats the 360s ceiling -> hard cap 240s; warn line stays at the fork default 60s.
    short = policy_from_snapshot(
        _snapshot(ASR_DEGRADED_TOLERANCE=TOLERANCE_RELAXED),
        total_duration_s=1200.0,
    )
    assert short.mode == MODE_WARN
    assert short.warn_line_s == 60.0
    assert short.hard_cap_s == 240.0
    assert short.evaluate(100.0, has_new_empty=True).action == ACTION_WARN
    assert short.evaluate(241.0, has_new_empty=True).action == ACTION_ABORT

    # 2h film: 20% = 1440s, so the 360s ceiling wins.
    long = policy_from_snapshot(
        _snapshot(ASR_DEGRADED_TOLERANCE=TOLERANCE_RELAXED),
        total_duration_s=7200.0,
    )
    assert long.warn_line_s == 360.0
    assert long.hard_cap_s == 360.0

    # 10min film: 20% = 120s wins over the 360s ceiling; tolerance values are case-insensitive.
    clip = policy_from_snapshot(
        _snapshot(ASR_DEGRADED_TOLERANCE="Relaxed"),
        total_duration_s=600.0,
    )
    assert clip.hard_cap_s == 120.0


def test_tolerance_auto_defers_to_the_five_keys_and_defaults_to_warn() -> None:
    default = policy_from_snapshot(_snapshot(), total_duration_s=3600.0)
    assert default.mode == MODE_WARN
    assert default.warn_line_s == 180.0
    assert default.hard_cap_s == 1080.0
    assert default.evaluate(200.0, has_new_empty=True).action == ACTION_WARN
    assert default.evaluate(200.0, has_new_empty=False).action == ACTION_NONE

    custom = policy_from_snapshot(
        _snapshot(
            ASR_DEGRADED_TOLERANCE=TOLERANCE_AUTO,
            ASR_DEGRADED_MODE=MODE_OFF,
            ASR_DEGRADED_WARN_SECONDS="10",
            ASR_DEGRADED_WARN_RATIO="0",
            ASR_DEGRADED_HARD_SECONDS="20",
            ASR_DEGRADED_HARD_RATIO="0",
        ),
        total_duration_s=100.0,
    )
    assert custom.mode == MODE_OFF
    assert custom.warn_line_s == 10.0
    assert custom.hard_cap_s == 20.0
    assert custom.evaluate(999.0, has_new_empty=True).action == ACTION_NONE
