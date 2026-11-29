from __future__ import annotations

import email.parser
import email.policy
import hashlib
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
from fastapi.testclient import TestClient

import coincam.server as server_mod
from coincam.server import (
    CACHE_DIR,
    WorkspaceSession,
    app,
    build_default_project,
)
from coincam.toolpath import OperationResult, OperationStats, ToolpathMove
from coincam.z1_client import (
    compute_gcode_xy_bbox,
    compute_probe_offsets,
    resolve_z1_monitor_url,
)


def _snapshot_real_cache_files() -> dict[str, tuple[int, str]]:
    snap: dict[str, tuple[int, str]] = {}
    for name in (
        "project.json",
        "tools_library.json",
        "assets_meta.json",
        "asset_obverse.bin",
        "asset_reverse.bin",
    ):
        p = CACHE_DIR / name
        if p.exists():
            raw = p.read_bytes()
            snap[name] = (len(raw), hashlib.sha256(raw).hexdigest())
    return snap


@pytest.fixture(autouse=True)
def isolated_workspace_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    before = _snapshot_real_cache_files()
    tmp_cache = tmp_path / "coincam_test_cache"
    monkeypatch.setenv("COINCAM_CACHE_DIR", str(tmp_cache))

    prev_session = server_mod.SESSION
    server_mod.SESSION = WorkspaceSession(cache_dir=tmp_cache, persist=True)
    try:
        yield tmp_cache
    finally:
        server_mod.SESSION.machine.disconnect()
        server_mod.SESSION = prev_session
        after = _snapshot_real_cache_files()
        assert after == before, "Running pytest modified files inside real `.coincam_cache`!"


def _parse_multipart(content_type: str, body: bytes) -> Tuple[Dict[str, str], Optional[str], Optional[bytes]]:
    header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(header_block + body)
    fields: Dict[str, str] = {}
    filename: Optional[str] = None
    file_bytes: Optional[bytes] = None
    for part in msg.iter_parts():
        name = part.get_param("name", header="Content-Disposition")
        fname = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if fname is not None:
            filename = fname
            file_bytes = payload
        elif name is not None:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, filename, file_bytes


class MockZ1Monitor:
    def __init__(self) -> None:
        self.status_code: int = 200
        self.status_payload: Dict[str, Any] = {
            "connected": True,
            "state": "Idle",
        }
        self.job_status_code: int = 200
        self.job_response: Dict[str, Any] = {
            "ok": True,
            "uploaded": True,
            "skipped_md5": False,
            "started": False,
        }
        self.received_jobs: List[Dict[str, Any]] = []
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.base_url: str = ""

    def start(self) -> None:
        monitor = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path.startswith("/api/z1/status"):
                    self._send_json(monitor.status_code, monitor.status_payload)
                else:
                    self._send_json(404, {"detail": "Not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                if self.path.startswith("/api/z1/jobs"):
                    ct = self.headers.get("Content-Type", "")
                    fields, filename, file_bytes = _parse_multipart(ct, body)
                    monitor.received_jobs.append(
                        {
                            "fields": fields,
                            "filename": filename,
                            "file_bytes": file_bytes,
                            "content_type": ct,
                        }
                    )
                    resp = dict(monitor.job_response)
                    if monitor.job_status_code == 200 and "started" not in resp:
                        resp["started"] = fields.get("start") == "true"
                    self._send_json(monitor.job_status_code, resp)
                else:
                    self._send_json(404, {"detail": "Not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


@pytest.fixture()
def mock_z1() -> MockZ1Monitor:
    m = MockZ1Monitor()
    m.start()
    try:
        yield m
    finally:
        m.stop()


def _seed_cached_obverse_op():
    project = build_default_project()
    # Keep thumbnail off so export is fast & deterministic
    project.post.include_thumbnail = False
    # Pick the first enabled obverse op
    op = next(o for o in project.operations_obverse if o.enabled)
    # Disable all other obverse ops so export produces a single clean file
    for o in project.operations_obverse:
        o.enabled = (o.id == op.id)

    moves = [
        ToolpathMove("rapid", -12.5, -8.25, 3.0, "finish"),
        ToolpathMove("plunge", -12.5, -8.25, -0.2, "finish"),
        ToolpathMove("cut", 14.0, -8.25, -0.2, "finish"),
        ToolpathMove("cut", 14.0, 9.75, -0.2, "finish"),
        ToolpathMove("cut", -12.5, 9.75, -0.2, "finish"),
        ToolpathMove("rapid", -12.5, 9.75, 3.0, "finish"),
    ]
    stats = OperationStats(
        operation_id=op.id,
        operation_name=op.name,
        tool_name="Test Tool",
        strategy=op.strategy.value,
        cut_distance_mm=70.0,
        rapid_distance_mm=10.0,
        plunge_distance_mm=3.2,
        estimated_time_sec=20.0,
        pre_relief_passes=0,
        pre_relief_cut_mm=0.0,
        main_cut_mm=70.0,
        air_cut_saved_pct=0.0,
        volume_removed_mm3=5.0,
        remaining_uncut_area_pct=0.0,
    )
    dummy_grid = np.zeros((4, 4), dtype=np.float32)
    res = OperationResult(
        op_id=op.id,
        moves=moves,
        chains=[],
        stats=stats,
        stock_after=dummy_grid,
        rest_thickness=dummy_grid,
    )
    server_mod.SESSION.cached_results["obverse"] = [res]
    return project


def _unused_localhost_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def test_z1_client_helpers(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("Z1_MONITOR_URL", raising=False)
    assert resolve_z1_monitor_url(None) == "http://127.0.0.1:8421"
    assert resolve_z1_monitor_url("http://127.0.0.1:9999/monitor/") == "http://127.0.0.1:9999"
    assert resolve_z1_monitor_url("http://127.0.0.1:9999/") == "http://127.0.0.1:9999"
    monkeypatch.setenv("Z1_MONITOR_URL", "http://192.168.1.50:8421/monitor")
    assert resolve_z1_monitor_url(None) == "http://192.168.1.50:8421"

    sample_nc = """
    ; comment with X999 Y999
    (another comment X-500 Y-500)
    G90 G21
    G53 G0 Z0
    G0 X-10.5 Y-4.25
    G1 Z-0.5 F100
    X12.75
    Y8.5
    G2 X0.0 Y0.0 I-6.0 J-4.0
    """
    assert compute_gcode_xy_bbox(sample_nc) == (-10.5, -4.25, 12.75, 8.5)
    assert compute_gcode_xy_bbox("; only comments\nG90\nM30\n") == (0.0, 0.0, 0.0, 0.0)
    assert compute_probe_offsets(-10.5, -4.25, 0.0, 0.0) == (10.5, 4.25)


def test_z1_status_idle_busy_and_offline(mock_z1: MockZ1Monitor):
    client = TestClient(app)

    # 1. Idle
    mock_z1.status_payload = {"connected": True, "state": "Idle"}
    r = client.get("/api/z1/status", params={"url": mock_z1.base_url})
    assert r.status_code == 200
    data = r.json()
    assert data["reachable"] is True
    assert data["connected"] is True
    assert data["state"] == "Idle"
    assert data["is_idle"] is True
    assert data["badge"] == "Connected / Idle"
    assert data["error"] is None

    # 2. Busy (Run)
    mock_z1.status_payload = {"connected": True, "machine_state": "Run"}
    r = client.get("/api/z1/status", params={"url": mock_z1.base_url})
    assert r.status_code == 200
    data = r.json()
    assert data["reachable"] is True
    assert data["connected"] is True
    assert data["state"] == "Run"
    assert data["is_idle"] is False
    assert data["badge"] == "Busy (Run)"

    # 3. Busy (generic)
    mock_z1.status_payload = {"connected": True, "state": "Busy"}
    r = client.get("/api/z1/status", params={"url": mock_z1.base_url})
    assert r.status_code == 200
    assert r.json()["badge"] == "Busy"

    # 4. Offline / unreachable
    dead_url = _unused_localhost_url()
    r = client.get("/api/z1/status", params={"url": dead_url})
    assert r.status_code == 200
    data = r.json()
    assert data["reachable"] is False
    assert data["connected"] is False
    assert data["state"] == "Offline"
    assert data["is_idle"] is False
    assert data["badge"] == "Offline"
    assert data["error"]


def test_send_job_unmodified_nc_and_probe_modes(mock_z1: MockZ1Monitor):
    client = TestClient(app)
    project = _seed_cached_obverse_op()
    proj_dict = project.model_dump()

    # Export directly via /api/export-gcode for byte-for-byte comparison
    export_resp = client.post(
        "/api/export-gcode",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "zero_at_post_facing_rim": False,
        },
    )
    assert export_resp.status_code == 200
    exported_file = export_resp.json()["files"][0]
    expected_nc_bytes = exported_file["content"].encode("utf-8")
    assert b"M495" not in expected_nc_bytes
    assert b"M331.1" not in expected_nc_bytes

    # 1. probe_mode = "origin", start = False ("Upload Only")
    mock_z1.job_response = {"ok": True, "uploaded": True, "skipped_md5": False, "started": False}
    r = client.post(
        "/api/z1/send-job",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "zero_at_post_facing_rim": False,
            "z1_monitor_url": mock_z1.base_url,
            "auto_z_probe": True,
            "auto_blow": True,
            "start": False,
            "probe_mode": "origin",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["uploaded"] is True
    assert body["skipped_md5"] is False
    assert body["started"] is False
    assert body["probe_mode"] == "origin"
    assert body["probe_x"] == 0.0
    assert body["probe_y"] == 0.0
    assert body["xmin"] + body["z_probe_offset_x"] == pytest.approx(0.0, abs=1e-4)
    assert body["ymin"] + body["z_probe_offset_y"] == pytest.approx(0.0, abs=1e-4)

    assert len(mock_z1.received_jobs) == 1
    sent = mock_z1.received_jobs[-1]
    assert sent["filename"] == exported_file["filename"]
    assert sent["file_bytes"] == expected_nc_bytes
    assert b"M495" not in sent["file_bytes"]
    assert b"M331.1" not in sent["file_bytes"]
    assert sent["fields"]["auto_z_probe"] == "true"
    assert sent["fields"]["auto_blow"] == "true"
    assert sent["fields"]["start"] == "false"
    assert float(sent["fields"]["xmin"]) + float(sent["fields"]["z_probe_offset_x"]) == pytest.approx(0.0, abs=1e-4)
    assert float(sent["fields"]["ymin"]) + float(sent["fields"]["z_probe_offset_y"]) == pytest.approx(0.0, abs=1e-4)

    # 2. probe_mode = "rim" (independent of zero_at_post_facing_rim=False), start = True ("Upload & Run")
    outer_r = project.blank.diameter / 2.0
    inner_r = max(0.5, outer_r - project.blank.rim_margin)
    r_rim_mid = round((inner_r + outer_r) / 2.0, 4)

    mock_z1.job_response = {"ok": True, "uploaded": True, "skipped_md5": False, "started": True}
    r = client.post(
        "/api/z1/send-job",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "zero_at_post_facing_rim": False,
            "z1_monitor_url": mock_z1.base_url,
            "auto_z_probe": True,
            "auto_blow": False,
            "start": True,
            "probe_mode": "rim",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["started"] is True
    assert body["probe_mode"] == "rim"
    assert body["probe_x"] == pytest.approx(r_rim_mid, abs=1e-4)
    assert body["probe_y"] == 0.0
    assert body["xmin"] + body["z_probe_offset_x"] == pytest.approx(r_rim_mid, abs=1e-4)
    assert body["ymin"] + body["z_probe_offset_y"] == pytest.approx(0.0, abs=1e-4)
    sent = mock_z1.received_jobs[-1]
    assert sent["fields"]["start"] == "true"
    assert sent["fields"]["auto_blow"] == "false"
    assert sent["file_bytes"] == expected_nc_bytes

    # 3. probe_mode = "custom" (probe_x=5.0, probe_y=-3.0)
    r = client.post(
        "/api/z1/send-job",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "z1_monitor_url": mock_z1.base_url,
            "auto_z_probe": True,
            "auto_blow": True,
            "start": False,
            "probe_mode": "custom",
            "probe_x": 5.0,
            "probe_y": -3.0,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["probe_mode"] == "custom"
    assert body["probe_x"] == 5.0
    assert body["probe_y"] == -3.0
    assert body["xmin"] + body["z_probe_offset_x"] == pytest.approx(5.0, abs=1e-4)
    assert body["ymin"] + body["z_probe_offset_y"] == pytest.approx(-3.0, abs=1e-4)


def test_send_job_md5_skipped_and_upstream_errors(mock_z1: MockZ1Monitor):
    client = TestClient(app)
    project = _seed_cached_obverse_op()
    proj_dict = project.model_dump()

    # 1. MD5-skipped response
    mock_z1.job_status_code = 200
    mock_z1.job_response = {
        "ok": True,
        "already_exists": True,
        "started": False,
        "md5": "abc123",
    }
    r = client.post(
        "/api/z1/send-job",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "z1_monitor_url": mock_z1.base_url,
            "start": False,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["skipped_md5"] is True
    assert body["uploaded"] is False
    assert body["started"] is False
    assert body["error"] is None

    # 2. Upstream 409 Conflict
    mock_z1.job_status_code = 409
    mock_z1.job_response = {"detail": "Machine is busy (Run)"}
    r = client.post(
        "/api/z1/send-job",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "z1_monitor_url": mock_z1.base_url,
            "start": True,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["status_code"] == 409
    assert body["uploaded"] is False
    assert body["started"] is False
    assert "Machine is busy" in (body["error"] or "")

    # 3. Upstream 500 Internal Server Error
    mock_z1.job_status_code = 500
    mock_z1.job_response = {"error": "SD card upload failed"}
    r = client.post(
        "/api/z1/send-job",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "z1_monitor_url": mock_z1.base_url,
            "start": False,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["status_code"] == 500
    assert "SD card upload failed" in (body["error"] or "")
