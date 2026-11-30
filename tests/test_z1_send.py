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
    _detect_skipped_md5,
    cancel_z1_job,
    compute_gcode_xy_bbox,
    compute_probe_offsets,
    poll_z1_job_status,
    resolve_z1_monitor_url,
    start_z1_job_async,
    submit_z1_job,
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
        self.async_job_status_code: int = 202
        self.async_job_response: Optional[Dict[str, Any]] = None
        self.async_tasks: Dict[str, List[Dict[str, Any]]] = {}
        self.cancel_calls: List[str] = []
        self._next_job_seq: int = 0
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
                elif self.path.startswith("/api/z1/jobs/"):
                    job_id = self.path[len("/api/z1/jobs/") :].split("?", 1)[0].strip("/")
                    seq = monitor.async_tasks.get(job_id)
                    if not seq:
                        self._send_json(404, {"ok": False, "detail": f"Unknown Z1 job id: {job_id}"})
                        return
                    snap = seq.pop(0) if len(seq) > 1 else seq[0]
                    self._send_json(200, snap)
                else:
                    self._send_json(404, {"detail": "Not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                if self.path.startswith("/api/z1/jobs/") and self.path.rstrip("/").endswith("/cancel"):
                    job_id = self.path[len("/api/z1/jobs/") :].rsplit("/cancel", 1)[0].strip("/")
                    monitor.cancel_calls.append(job_id)
                    seq = monitor.async_tasks.get(job_id)
                    if not seq:
                        self._send_json(404, {"ok": False, "cancelling": False, "detail": f"Unknown Z1 job id: {job_id}"})
                        return
                    cur = seq[0]
                    cur_status = str(cur.get("status") or "")
                    if cur_status in ("completed", "cancelled", "failed"):
                        self._send_json(
                            409,
                            {
                                "ok": False,
                                "cancelling": False,
                                "status": cur_status,
                                "detail": "No active upload to cancel",
                            },
                        )
                        return
                    monitor.async_tasks[job_id] = [
                        {
                            **cur,
                            "ok": False,
                            "status": "cancelled",
                            "stage": "cancelled",
                            "cancelled": True,
                            "cancel_requested": True,
                            "cancelable": False,
                            "error": "Upload cancelled",
                        }
                    ]
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "job_id": job_id,
                            "cancelling": True,
                            "status": cur_status,
                        },
                    )
                elif self.path.startswith("/api/z1/jobs"):
                    is_async = "async=1" in self.path
                    ct = self.headers.get("Content-Type", "")
                    fields, filename, file_bytes = _parse_multipart(ct, body)
                    monitor.received_jobs.append(
                        {
                            "path": self.path,
                            "async": is_async,
                            "fields": fields,
                            "filename": filename,
                            "file_bytes": file_bytes,
                            "content_type": ct,
                        }
                    )
                    if is_async:
                        if monitor.async_job_status_code >= 400:
                            err_resp = (
                                dict(monitor.async_job_response)
                                if monitor.async_job_response is not None
                                else {"detail": "Async upload rejected"}
                            )
                            self._send_json(monitor.async_job_status_code, err_resp)
                            return
                        if monitor.async_job_response is not None:
                            resp = dict(monitor.async_job_response)
                        else:
                            monitor._next_job_seq += 1
                            job_id = f"job{monitor._next_job_seq:04x}"
                            total_b = len(file_bytes or b"")
                            resp = {
                                "ok": True,
                                "job_id": job_id,
                                "status": "checking_md5",
                                "stage": "checking_md5",
                                "filename": filename or "job.nc",
                                "remote_path": f"/sd/gcodes/{filename or 'job.nc'}",
                                "bytes_sent": 0,
                                "bytes_total": total_b,
                                "blocks_done": 0,
                                "blocks_total": max(1, (total_b + 4095) // 4096),
                                "pct": 0.0,
                                "uploaded": False,
                                "skipped_md5": False,
                                "started": False,
                                "cancelled": False,
                                "cancel_requested": False,
                                "cancelable": True,
                                "error": None,
                                "status_code": None,
                            }
                            if job_id not in monitor.async_tasks:
                                monitor.async_tasks[job_id] = [dict(resp)]
                        self._send_json(monitor.async_job_status_code, resp)
                        return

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


def test_detect_skipped_md5_and_timeout_scaling(monkeypatch: pytest.MonkeyPatch):
    # Sync response where uploaded=False & ok=True -> MD5 skipped
    assert _detect_skipped_md5({"ok": True, "uploaded": False}) is True
    assert _detect_skipped_md5({"uploaded": False}) is True
    assert _detect_skipped_md5({"ok": True, "status": "completed", "uploaded": False}) is True
    # In-progress / error / cancelled states must NOT be mistaken for MD5 skip
    assert _detect_skipped_md5({"ok": True, "status": "checking_md5", "uploaded": False}) is False
    assert _detect_skipped_md5({"ok": True, "status": "uploading", "uploaded": False}) is False
    assert _detect_skipped_md5({"ok": False, "uploaded": False, "error": "Busy"}) is False
    assert _detect_skipped_md5({"ok": False, "status": "cancelled", "cancelled": True, "uploaded": False}) is False

    # Verify submit_z1_job timeout scaling when timeout=None vs explicit timeout
    observed_timeouts: List[float] = []

    class _FakeResp:
        status = 200

        def read(self) -> bytes:
            return json.dumps({"ok": True, "uploaded": True, "started": False}).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args: Any):
            return False

    def _fake_urlopen(req: Any, timeout: float = 0.0):
        observed_timeouts.append(float(timeout))
        return _FakeResp()

    monkeypatch.setattr("coincam.z1_client.urllib.request.urlopen", _fake_urlopen)

    # Small payload -> floor of 300s
    submit_z1_job(
        "http://127.0.0.1:8421",
        "small.nc",
        b"G0 X0 Y0\n",
        auto_z_probe=True,
        xmin=0.0,
        ymin=0.0,
        z_probe_offset_x=0.0,
        z_probe_offset_y=0.0,
        auto_blow=True,
        start=False,
    )
    assert observed_timeouts[-1] == pytest.approx(300.0)

    # Large payload (~10 MB) -> scaled > 300s
    big_bytes = b"0" * (10 * 1024 * 1024)
    submit_z1_job(
        "http://127.0.0.1:8421",
        "big.nc",
        big_bytes,
        auto_z_probe=True,
        xmin=0.0,
        ymin=0.0,
        z_probe_offset_x=0.0,
        z_probe_offset_y=0.0,
        auto_blow=True,
        start=False,
    )
    assert observed_timeouts[-1] == pytest.approx(len(big_bytes) / (25 * 1024) + 120.0)

    # Explicit timeout respected
    submit_z1_job(
        "http://127.0.0.1:8421",
        "explicit.nc",
        b"G0 X0 Y0\n",
        auto_z_probe=True,
        xmin=0.0,
        ymin=0.0,
        z_probe_offset_x=0.0,
        z_probe_offset_y=0.0,
        auto_blow=True,
        start=False,
        timeout=12.5,
    )
    assert observed_timeouts[-1] == pytest.approx(12.5)


def test_z1_client_async_poll_and_cancel(mock_z1: MockZ1Monitor):
    sample_bytes = b"G90\nG0 X-5 Y-5\nG1 X5 Y5 F200\nM30\n"
    init = start_z1_job_async(
        mock_z1.base_url,
        "coin_test.nc",
        sample_bytes,
        auto_z_probe=True,
        xmin=-5.0,
        ymin=-5.0,
        z_probe_offset_x=5.0,
        z_probe_offset_y=5.0,
        auto_blow=True,
        start=True,
    )
    assert init["ok"] is True
    assert init["status_code"] == 202
    assert init["job_id"]
    assert init["status"] == "checking_md5"
    assert init["stage"] == "checking_md5"
    assert init["bytes_total"] == len(sample_bytes)
    assert init["cancelable"] is True
    assert mock_z1.received_jobs[-1]["async"] is True

    job_id = init["job_id"]
    mock_z1.async_tasks[job_id] = [
        {
            "ok": True,
            "job_id": job_id,
            "status": "uploading",
            "stage": "uploading",
            "filename": "coin_test.nc",
            "bytes_sent": 12,
            "bytes_total": len(sample_bytes),
            "blocks_done": 1,
            "blocks_total": 2,
            "pct": 45.0,
            "uploaded": False,
            "skipped_md5": False,
            "started": False,
            "cancelled": False,
            "cancel_requested": False,
            "cancelable": True,
            "error": None,
            "status_code": None,
        },
        {
            "ok": True,
            "job_id": job_id,
            "status": "completed",
            "stage": "completed",
            "filename": "coin_test.nc",
            "bytes_sent": len(sample_bytes),
            "bytes_total": len(sample_bytes),
            "blocks_done": 2,
            "blocks_total": 2,
            "pct": 100.0,
            "uploaded": True,
            "skipped_md5": False,
            "started": True,
            "cancelled": False,
            "cancel_requested": False,
            "cancelable": False,
            "error": None,
            "status_code": None,
        },
    ]

    p1 = poll_z1_job_status(mock_z1.base_url, job_id)
    assert p1["ok"] is True
    assert p1["status"] == "uploading"
    assert p1["pct"] == pytest.approx(45.0)
    assert p1["skipped_md5"] is False
    assert p1["cancelable"] is True

    p2 = poll_z1_job_status(mock_z1.base_url, job_id)
    assert p2["ok"] is True
    assert p2["status"] == "completed"
    assert p2["pct"] == pytest.approx(100.0)
    assert p2["uploaded"] is True
    assert p2["skipped_md5"] is False
    assert p2["started"] is True

    # Unknown job returns 404 normalized error
    missing = poll_z1_job_status(mock_z1.base_url, "doesnotexist")
    assert missing["ok"] is False
    assert missing["status_code"] == 404
    assert missing["status"] == "failed"

    # Cancellation flow on a second async job
    init2 = start_z1_job_async(
        mock_z1.base_url,
        "cancel_me.nc",
        sample_bytes,
        auto_z_probe=True,
        xmin=-5.0,
        ymin=-5.0,
        z_probe_offset_x=5.0,
        z_probe_offset_y=5.0,
        auto_blow=True,
        start=False,
    )
    job_id2 = init2["job_id"]
    c_res = cancel_z1_job(mock_z1.base_url, job_id2)
    assert c_res["ok"] is True
    assert c_res["cancelling"] is True
    assert job_id2 in mock_z1.cancel_calls

    p_cancel = poll_z1_job_status(mock_z1.base_url, job_id2)
    assert p_cancel["ok"] is False
    assert p_cancel["status"] == "cancelled"
    assert p_cancel["cancelled"] is True
    assert "cancelled" in (p_cancel["error"] or "").lower()


def test_server_async_send_poll_md5_skip_and_cancel(mock_z1: MockZ1Monitor):
    client = TestClient(app)
    project = _seed_cached_obverse_op()
    proj_dict = project.model_dump()

    # 1. Start async upload & poll through uploading -> starting -> completed (uploaded=True)
    r = client.post(
        "/api/z1/send-job-async",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "z1_monitor_url": mock_z1.base_url,
            "auto_z_probe": True,
            "auto_blow": True,
            "start": True,
            "probe_mode": "origin",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["status_code"] == 202
    assert body["job_id"]
    assert body["status"] == "checking_md5"
    assert body["stage"] == "checking_md5"
    assert body["bytes_total"] > 0
    assert body["cancelable"] is True
    assert body["z1_monitor_url"] == mock_z1.base_url
    assert body["probe_mode"] == "origin"
    assert body["xmin"] + body["z_probe_offset_x"] == pytest.approx(0.0, abs=1e-4)
    assert body["ymin"] + body["z_probe_offset_y"] == pytest.approx(0.0, abs=1e-4)

    job_id = body["job_id"]
    total = body["bytes_total"]
    mock_z1.async_tasks[job_id] = [
        {
            "ok": True,
            "job_id": job_id,
            "status": "uploading",
            "stage": "uploading",
            "filename": body["filename"],
            "bytes_sent": total // 2,
            "bytes_total": total,
            "blocks_done": 1,
            "blocks_total": 2,
            "pct": 50.0,
            "uploaded": False,
            "skipped_md5": False,
            "started": False,
            "cancelled": False,
            "cancel_requested": False,
            "cancelable": True,
            "error": None,
            "status_code": None,
        },
        {
            "ok": True,
            "job_id": job_id,
            "status": "starting",
            "stage": "starting",
            "filename": body["filename"],
            "bytes_sent": total,
            "bytes_total": total,
            "blocks_done": 2,
            "blocks_total": 2,
            "pct": 100.0,
            "uploaded": True,
            "skipped_md5": False,
            "started": False,
            "cancelled": False,
            "cancel_requested": False,
            "cancelable": False,
            "error": None,
            "status_code": None,
        },
        {
            "ok": True,
            "job_id": job_id,
            "status": "completed",
            "stage": "completed",
            "filename": body["filename"],
            "bytes_sent": total,
            "bytes_total": total,
            "blocks_done": 2,
            "blocks_total": 2,
            "pct": 100.0,
            "uploaded": True,
            "skipped_md5": False,
            "started": True,
            "cancelled": False,
            "cancel_requested": False,
            "cancelable": False,
            "error": None,
            "status_code": None,
        },
    ]

    st1 = client.get(f"/api/z1/job-status/{job_id}", params={"url": mock_z1.base_url}).json()
    assert st1["ok"] is True
    assert st1["status"] == "uploading"
    assert st1["pct"] == pytest.approx(50.0)
    assert st1["cancelable"] is True

    st2 = client.get(f"/api/z1/job-status/{job_id}", params={"url": mock_z1.base_url}).json()
    assert st2["status"] == "starting"
    assert st2["cancelable"] is False

    st3 = client.get(f"/api/z1/job-status/{job_id}", params={"url": mock_z1.base_url}).json()
    assert st3["ok"] is True
    assert st3["status"] == "completed"
    assert st3["uploaded"] is True
    assert st3["skipped_md5"] is False
    assert st3["started"] is True
    assert st3["pct"] == pytest.approx(100.0)

    # 2. Async completion via MD5 skip (uploaded=False, skipped_md5=True)
    r_md5 = client.post(
        "/api/z1/send-job-async",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "z1_monitor_url": mock_z1.base_url,
            "start": False,
        },
    )
    assert r_md5.status_code == 200
    job_md5 = r_md5.json()["job_id"]
    mock_z1.async_tasks[job_md5] = [
        {
            "ok": True,
            "job_id": job_md5,
            "status": "completed",
            "stage": "completed",
            "filename": r_md5.json()["filename"],
            "bytes_sent": 0,
            "bytes_total": r_md5.json()["bytes_total"],
            "blocks_done": 0,
            "blocks_total": 0,
            "pct": 100.0,
            "uploaded": False,
            "skipped_md5": True,
            "started": False,
            "cancelled": False,
            "cancel_requested": False,
            "cancelable": False,
            "error": None,
            "status_code": None,
        }
    ]
    st_md5 = client.get(f"/api/z1/job-status/{job_md5}", params={"url": mock_z1.base_url}).json()
    assert st_md5["ok"] is True
    assert st_md5["status"] == "completed"
    assert st_md5["uploaded"] is False
    assert st_md5["skipped_md5"] is True
    assert st_md5["started"] is False

    # 3. Cancel active upload via CoinCAM server route
    r_cancel_job = client.post(
        "/api/z1/send-job-async",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "z1_monitor_url": mock_z1.base_url,
            "start": False,
        },
    )
    assert r_cancel_job.status_code == 200
    job_cancel = r_cancel_job.json()["job_id"]
    c_resp = client.post(f"/api/z1/job-cancel/{job_cancel}", params={"url": mock_z1.base_url})
    assert c_resp.status_code == 200
    c_body = c_resp.json()
    assert c_body["ok"] is True
    assert c_body["cancelling"] is True

    st_cancelled = client.get(
        f"/api/z1/job-status/{job_cancel}", params={"url": mock_z1.base_url}
    ).json()
    assert st_cancelled["ok"] is False
    assert st_cancelled["status"] == "cancelled"
    assert st_cancelled["cancelled"] is True

    # 4. Upstream 409 Conflict on async submit
    mock_z1.async_job_status_code = 409
    mock_z1.async_job_response = {"detail": "Another upload is already in progress"}
    r_conflict = client.post(
        "/api/z1/send-job-async",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "z1_monitor_url": mock_z1.base_url,
            "start": False,
        },
    )
    assert r_conflict.status_code == 200
    conflict_body = r_conflict.json()
    assert conflict_body["ok"] is False
    assert conflict_body["status_code"] == 409
    assert conflict_body["status"] == "failed"
    assert "already in progress" in (conflict_body["error"] or "")
