import json

import pytest

from src.hardware.shadow import Shadow, Tank


def frame(**changes):
    f = dict(v=1, boot="0123456789abcdef", seq=1, ms=1000, age_ms=[210,140,70,0],
             mm=[110,150,150,150], sump_ok=True, faults=0)
    return json.dumps({**f, **changes}).encode() + b"\n"


def rig():
    return Shadow([Tank(200, 80)] * 4)


def test_receiver_veto_changes_decision_with_same_upstream_depth():
    s = rig()
    assert s.inspect(frame())["release_demand_only"][0]
    r = s.inspect(frame(seq=2, ms=1280, mm=[110,104,155,155]))
    assert r["release_demand_only"] == (False, True, False, False)


def test_hysteresis_and_channel_calibration():
    s = rig()
    s.inspect(frame())
    assert s.inspect(frame(ms=1280,seq=2,mm=[130]*4))["release_demand_only"][0]
    assert not s.inspect(frame(ms=1560,seq=3,mm=[140]*4))["release_demand_only"][0]
    assert Tank(210,90).depth_fraction(150) == .5


@pytest.mark.parametrize("bad", [
    frame(v=True), frame(ms=False), frame(seq=1.5), frame(seq="1"), frame(seq=-1),
    frame(mm=[None]*4), frame(mm=[float("nan")]*4), frame(mm=[float("inf")]*4),
    frame(mm=[80]*4), frame(mm=[201]*4), frame(mm=[150]*3), frame(age_ms=[501]*4),
    frame(sump_ok=1), frame(sump_ok=False), frame(faults=1), frame(faults=False),
    frame(extra=0), frame()[:-1], b"x"*385+b"\n", b"\xff\n", b"[]\n",
    frame().replace(b'{"v":', b'{"v":1,"v":'),
])
def test_invalid_latches_without_demand(bad):
    s = rig()
    assert s.inspect(bad)["fault"]
    assert "release_demand_only" not in s.inspect(frame())


@pytest.mark.parametrize("change", [dict(seq=1), dict(seq=3), dict(ms=900),
                                     dict(ms=1751), dict(boot="f"*16)])
def test_discontinuity(change):
    s = rig()
    s.inspect(frame())
    assert s.inspect(frame(**{"seq":2,"ms":1280,**change}))["fault"]


def test_calibration_and_size():
    with pytest.raises(ValueError):
        Tank(100,110)
    with pytest.raises(ValueError):
        Shadow([])
