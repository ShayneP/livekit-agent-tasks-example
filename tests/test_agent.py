import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from agent import Assistant, CandidateScreeningState


def test_candidate_screening_state_defaults() -> None:
    state = CandidateScreeningState()

    assert state.has_personal_car is None
    assert state.can_travel_to_work_area is None
    assert state.can_commit_full_time is None
    assert state.can_start_within_window is None
    assert state.comfortable_in_person is None
    assert state.sales_experience_years is None
    assert state.total_experience_years is None
    assert state.disqualification_reason is None


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, "not provided"),
        (0.0, "0"),
        (4.0, "4"),
        (4.02, "4.02"),
        (3.995, "4"),
    ],
)
def test_format_years(value: float | None, expected: str) -> None:
    assert Assistant._format_years(value) == expected


def test_assistant_configuration_overrides() -> None:
    assistant = Assistant(
        work_area="Downtown territory",
        weekly_hours=45,
        start_window_weeks=3,
    )

    assert assistant.work_area == "Downtown territory"
    assert assistant.weekly_hours == 45
    assert assistant.start_window_weeks == 3
