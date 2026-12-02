from __future__ import annotations

import threading
from typing import Dict, List

import numpy as np
import pytest

from coincam.gcode import export_side_gcode
from coincam.models import (
    BlankSetup,
    CoinProject,
    OperationParams,
    SideReliefSetup,
    StrategyType,
    ToolCategory,
    ToolDefinition,
    ToolType,
)
from coincam.server import (
    GenerateToolpathsRequest,
    SESSION,
    _iter_generate_toolpaths_events,
)
from coincam.toolpath import OperationResult, OperationStats, ToolpathMove


def _make_two_op_project() -> CoinProject:
    tool = ToolDefinition(
        id="t_flat",
        name="1mm Flat",
        tool_number=1,
        tool_type=ToolType.FLAT,
        category=ToolCategory.END_MILL,
        diameter=1.0,
        flute_length=6.0,
    )
    ops = [
        OperationParams(
            id="op_face",
            name="Face Top",
            strategy=StrategyType.FACE_TOP,
            tool_id=tool.id,
            enabled=True,
            stepover=0.5,
            max_stepdown=0.2,
            rpm=12000,
            feed_xy=400.0,
            feed_z=120.0,
        ),
        OperationParams(
            id="op_last",
            name="Final Finish",
            strategy=StrategyType.SPIRAL_FINISH,
            tool_id=tool.id,
            enabled=True,
            stepover=0.25,
            max_stepdown=0.2,
            rpm=12000,
            feed_xy=400.0,
            feed_z=120.0,
        ),
    ]
    return CoinProject(
        name="DupOpRegression",
        blank=BlankSetup(diameter=20.0, thickness=3.0, grid_resolution=0.25, safe_z=4.0),
        obverse=SideReliefSetup(source_type="procedural", relief_depth=0.4, face_depth=0.1),
        reverse=SideReliefSetup(source_type="procedural", relief_depth=0.4, face_depth=0.1),
        tools=[tool],
        operations_obverse=ops,
        operations_reverse=[],
    )


def _fake_plan_result(op: OperationParams, grid) -> OperationResult:
    stock_after = np.full(grid.shape, -0.1, dtype=np.float32)
    rest_thick = np.zeros(grid.shape, dtype=np.float32)
    moves = [
        ToolpathMove(x=0.0, y=0.0, z=4.0, kind="rapid", role="finish", feed=1200.0),
        ToolpathMove(x=0.0, y=0.0, z=-0.1, kind="plunge", role="finish", feed=120.0),
        ToolpathMove(x=2.0, y=0.0, z=-0.1, kind="cut", role="finish", feed=400.0),
        ToolpathMove(x=2.0, y=0.0, z=4.0, kind="rapid", role="finish", feed=1200.0),
    ]
    stats = OperationStats(
        operation_id=op.id,
        operation_name=op.name,
        tool_name="1mm Flat",
        strategy=op.strategy.value,
        cut_distance_mm=2.0,
        rapid_distance_mm=8.0,
        plunge_distance_mm=4.1,
        estimated_time_sec=3.0,
        pre_relief_passes=0,
        pre_relief_cut_mm=0.0,
        main_cut_mm=2.0,
        air_cut_saved_pct=0.0,
        volume_removed_mm3=0.5,
        remaining_uncut_area_pct=0.0,
    )
    return OperationResult(
        op_id=op.id,
        moves=moves,
        chains=[],
        stats=stats,
        stock_after=stock_after,
        rest_thickness=rest_thick,
    )


def test_superseded_last_op_does_not_duplicate_cache_or_gcode(monkeypatch):
    """
    Regression test for the concurrent/superseded last-op duplication bug:
    Request A starts generating [op_face, op_last] and is inside plan_operation(op_last)
    when Request B supersedes it (reusing op_face and starting plan_operation(op_last)).
    Request A finishes plan_operation(op_last) BEFORE Request B finishes.
    Previously, Request A appended op_last to shared cache.steps and Request B appended
    op_last again, resulting in [op_face, op_last, op_last] in cache.steps,
    SESSION.cached_results, and exported G-code!
    """
    import coincam.server as server_mod

    proj = _make_two_op_project()
    SESSION.invalidate_side_cache("obverse")
    monkeypatch.setattr(SESSION, "_save_persisted_session", lambda **kwargs: None)

    req_a_in_last_op = threading.Event()
    req_b_in_last_op = threading.Event()
    allow_req_a_finish = threading.Event()
    allow_req_b_finish = threading.Event()

    last_op_call_count = 0
    call_lock = threading.Lock()

    def _mock_plan_operation(*, op, grid, **kwargs):
        nonlocal last_op_call_count
        if op.id == "op_last":
            with call_lock:
                last_op_call_count += 1
                call_num = last_op_call_count
            if call_num == 1:
                req_a_in_last_op.set()
                assert allow_req_a_finish.wait(timeout=5.0), "Timed out waiting to release Request A"
            elif call_num == 2:
                req_b_in_last_op.set()
                assert allow_req_b_finish.wait(timeout=5.0), "Timed out waiting to release Request B"
        return _fake_plan_result(op, grid)

    monkeypatch.setattr(server_mod, "plan_operation", _mock_plan_operation)

    events_a: List[Dict] = []
    events_b: List[Dict] = []
    errors: List[BaseException] = []

    def _run_a():
        ev_a = SESSION.register_gen_cancel_event("obverse")
        try:
            req = GenerateToolpathsRequest(project=proj, side="obverse", force_regenerate=False)
            for evt in _iter_generate_toolpaths_events(req, cancel_event=ev_a):
                events_a.append(evt)
        except BaseException as exc:
            errors.append(exc)
        finally:
            SESSION.clear_gen_cancel_event("obverse", ev_a)

    def _run_b():
        ev_b = SESSION.register_gen_cancel_event("obverse")
        try:
            req = GenerateToolpathsRequest(project=proj, side="obverse", force_regenerate=False)
            for evt in _iter_generate_toolpaths_events(req, cancel_event=ev_b):
                events_b.append(evt)
        except BaseException as exc:
            errors.append(exc)
        finally:
            SESSION.clear_gen_cancel_event("obverse", ev_b)

    t_a = threading.Thread(target=_run_a)
    t_a.start()
    assert req_a_in_last_op.wait(timeout=5.0), "Request A never reached op_last"

    # Request B starts while Request A is blocked inside plan_operation(op_last)
    t_b = threading.Thread(target=_run_b)
    t_b.start()
    assert req_b_in_last_op.wait(timeout=5.0), "Request B never reached op_last"

    # Let Request A finish plan_operation(op_last) FIRST, then Request B
    allow_req_a_finish.set()
    t_a.join(timeout=5.0)
    assert not t_a.is_alive()

    allow_req_b_finish.set()
    t_b.join(timeout=5.0)
    assert not t_b.is_alive()

    assert not errors, f"Unexpected thread errors: {errors}"

    # Request A must have terminated with cancelled, NOT done
    assert any(e.get("event") == "cancelled" for e in events_a)
    assert not any(e.get("event") == "done" for e in events_a)

    # Request B must have succeeded with exact non-duplicated ops
    assert any(e.get("event") == "done" for e in events_b)
    b_op_ids = [e["operation"]["op_id"] for e in events_b if e.get("event") == "op"]
    assert b_op_ids == ["op_face", "op_last"]

    # Cache and cached_results must have exact non-duplicated ops
    cache = SESSION.cam_cache["obverse"]
    assert [s.op_id for s in cache.steps] == ["op_face", "op_last"]
    cached_res = SESSION.cached_results["obverse"]
    assert [r.op_id for r in cached_res] == ["op_face", "op_last"]

    # Exported G-code must contain each operation exactly once
    files = export_side_gcode(proj, "obverse", cached_res)
    assert len(files) == 1
    nc = files[0].content
    assert nc.count("; Operation: Face Top") == 1
    assert nc.count("; Operation: Final Finish") == 1


def test_user_cancel_mid_last_op_preserves_only_completed_prefix(monkeypatch):
    """Explicit user cancel while computing op_last keeps only op_face without duplicating or appending op_last."""
    import coincam.server as server_mod

    proj = _make_two_op_project()
    SESSION.invalidate_side_cache("obverse")
    monkeypatch.setattr(SESSION, "_save_persisted_session", lambda **kwargs: None)

    def _mock_plan_operation(*, op, grid, **kwargs):
        if op.id == "op_last":
            SESSION.cancel_generation("obverse")
        return _fake_plan_result(op, grid)

    monkeypatch.setattr(server_mod, "plan_operation", _mock_plan_operation)

    ev = SESSION.register_gen_cancel_event("obverse")
    events: List[Dict] = []
    try:
        req = GenerateToolpathsRequest(project=proj, side="obverse", force_regenerate=False)
        for evt in _iter_generate_toolpaths_events(req, cancel_event=ev):
            events.append(evt)
    finally:
        SESSION.clear_gen_cancel_event("obverse", ev)

    assert any(e.get("event") == "cancelled" for e in events)
    assert [s.op_id for s in SESSION.cam_cache["obverse"].steps] == ["op_face"]
    assert [r.op_id for r in SESSION.cached_results["obverse"]] == ["op_face"]


def test_export_side_gcode_deduplicates_duplicate_op_ids():
    """Defensive check: export_side_gcode must never emit duplicate operations if op_results has duplicate op_ids."""
    proj = _make_two_op_project()
    grid_shape = (10, 10)
    stock = np.zeros(grid_shape, dtype=np.float32)

    class _DummyGrid:
        shape = grid_shape

    r1 = _fake_plan_result(proj.operations_obverse[0], _DummyGrid())
    r2_old = _fake_plan_result(proj.operations_obverse[1], _DummyGrid())
    r2_new = _fake_plan_result(proj.operations_obverse[1], _DummyGrid())
    # Give r2_new a distinct X coordinate so we verify the latest result is kept
    r2_new.moves[2] = ToolpathMove(x=4.5, y=0.0, z=-0.1, kind="cut", role="finish", feed=400.0)

    files = export_side_gcode(proj, "obverse", [r1, r2_old, r2_new])
    assert len(files) == 1
    nc = files[0].content
    assert nc.count("; Operation: Face Top") == 1
    assert nc.count("; Operation: Final Finish") == 1
    assert "X4.500" in nc
    assert "X2.000" in nc  # from r1 (Face Top), not duplicated from r2_old
