"""Fixed safety floor enforcement for HeatGuard AI.

Guarantees that user feedback (`false_alarm`, `confirmed_fine`, etc.) and any
runtime threshold update can NEVER weaken alert thresholds below (i.e. make
alerts harder to trigger than) the fixed safety floor.

PROVISIONAL NOTE (Rule 2):
`docs/patent_application.pdf` is not present in this workspace. Floor values
match `ml/alert_engine.py` and `configs/default.yaml` and remain PROVISIONAL
pending patent PDF verification.
"""

from __future__ import annotations

from dataclasses import dataclass

from ml.alert_engine import (
    THR_CORE_TEMP_STAGE_2_C,
    THR_STAGE_1,
    THR_STAGE_2,
    THR_STAGE_3,
)

# Immutable fixed safety floors — feedback must NEVER relax these thresholds.
FLOOR_STAGE_1_PROB: float = THR_STAGE_1          # 0.40 (cannot be raised above 0.40)
FLOOR_STAGE_2_PROB: float = THR_STAGE_2          # 0.65 (cannot be raised above 0.65)
FLOOR_STAGE_3_PROB: float = THR_STAGE_3          # 0.85 (cannot be raised above 0.85)
FLOOR_CORE_TEMP_STAGE_2_C: float = THR_CORE_TEMP_STAGE_2_C  # 38.5 C (cannot be raised above 38.5)
FLOOR_BODY_TEMP_SOS_C: float = 39.8              # Hard safety override floor (PROVISIONAL)
FLOOR_HR_RESTING_SOS_BPM: float = 175.0          # Hard safety override floor (PROVISIONAL)


@dataclass(frozen=True)
class SafetyThresholds:
    stage_1_prob: float = FLOOR_STAGE_1_PROB
    stage_2_prob: float = FLOOR_STAGE_2_PROB
    stage_3_prob: float = FLOOR_STAGE_3_PROB
    core_temp_stage_2_c: float = FLOOR_CORE_TEMP_STAGE_2_C
    body_temp_sos_c: float = FLOOR_BODY_TEMP_SOS_C
    hr_resting_sos_bpm: float = FLOOR_HR_RESTING_SOS_BPM


def enforce_safety_floor(candidate: SafetyThresholds) -> SafetyThresholds:
    """Clamp candidate thresholds so they can NEVER be less sensitive than the safety floor."""
    return SafetyThresholds(
        stage_1_prob=min(float(candidate.stage_1_prob), FLOOR_STAGE_1_PROB),
        stage_2_prob=min(float(candidate.stage_2_prob), FLOOR_STAGE_2_PROB),
        stage_3_prob=min(float(candidate.stage_3_prob), FLOOR_STAGE_3_PROB),
        core_temp_stage_2_c=min(float(candidate.core_temp_stage_2_c), FLOOR_CORE_TEMP_STAGE_2_C),
        body_temp_sos_c=min(float(candidate.body_temp_sos_c), FLOOR_BODY_TEMP_SOS_C),
        hr_resting_sos_bpm=min(float(candidate.hr_resting_sos_bpm), FLOOR_HR_RESTING_SOS_BPM),
    )


def apply_feedback_threshold_guard(
    current: SafetyThresholds,
    _user_feedback: str | None,
) -> SafetyThresholds:
    """User feedback NEVER alters runtime safety thresholds (offline human review only)."""
    return enforce_safety_floor(current)
