"""Pure-policy tests for ASR degraded-empty thresholds and degradation modes."""

from __future__ import annotations

from asr.degradation import (
    ACTION_ABORT,
    ACTION_NONE,
    ACTION_WARN,
    MODE_OFF,
    MODE_STRICT,
    MODE_WARN,
    DegradationPolicy,
    compute_hard_cap_s,
    compute_warn_line_s,
)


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
