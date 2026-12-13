"""Read only the frozen file. Corruption tests operate on a temporary copy."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.dashboard.api.frozen_replay import FrozenReplay
from src.dashboard.api.state_manager import GlobalSimulationState


@pytest.mark.parametrize("eol", [b"\n", b"\r\n"])
def test_pinned_replay_with_checkout_line_endings(tmp_path, eol):
    source = Path(__file__).parents[1] / FrozenReplay.DEFAULT_ARTIFACT
    copy = tmp_path / "copy.csv"
    data = source.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", eol)
    copy.write_bytes(data)
    args = (str(tmp_path), {"A": "Anayirankal"}, copy.name)
    assert FrozenReplay(*args).available_dates
    copy.write_bytes(data + eol)
    with pytest.raises(ValueError, match="digest mismatch"):
        FrozenReplay(*args)


def test_dashboard_refuses_to_validate_changed_predictions(tmp_path):
    path = tmp_path / "changed.csv"
    source = Path(__file__).parents[1] / FrozenReplay.DEFAULT_ARTIFACT
    path.write_bytes(source.read_bytes() + b"\n")
    live = GlobalSimulationState.__new__(GlobalSimulationState)
    live.V3_PREDICTIONS_ARTIFACT = str(path)
    live._v3_replay_adapter = None
    live.res_mapping = {"A": "Anayirankal"}
    record = live._validated_replay_forecasts()["A"]
    assert record["validated_metrics_apply"] is False
    assert "REPLAY_SOURCE_ERROR" in record["forecast_provenance"]
    assert live._v3_replay_adapter is None


def test_blocked_auto_is_not_reported_as_manual():
    live = SimpleNamespace(mode="AI", last_control_decision=SimpleNamespace(control_applied=False))
    result = GlobalSimulationState._verify_applied_action(live, {})
    assert "AUTO" in result["action_check_note"]
    assert "manual" not in result["action_check_note"].lower()
    assert not result["controller_action_checked"]
