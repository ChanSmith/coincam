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


def test_gcode_safety_g54_initial_retract_m370_and_suppress_probing():
    from coincam.gcode import export_side_gcode
    from coincam.models import AutoLevelMode

    project = _seed_cached_obverse_op()
    op_results = server_mod.SESSION.cached_results["obverse"]

    # 1. AutoLevelMode.NONE -> G90 G21 G54, M370 clear mesh, and M6 -> G53 G0 Z-1.0000 -> G0 X Y -> G0 Z{safe_z}
    project.autolevel.mode = AutoLevelMode.NONE
    project.autolevel.z_probe_enabled = False
    files = export_side_gcode(project, "obverse", op_results)
    assert len(files) == 1
    nc = files[0].content
    lines = [ln.strip() for ln in nc.splitlines() if ln.strip()]
    assert "G90 G21 G54" in lines
    assert any(ln.startswith("M370") for ln in lines)

    idx_m6 = next(i for i, ln in enumerate(lines) if ln.endswith(" M6"))
    idx_g53 = lines.index("G53 G0 Z-1.0000")
    idx_xy = next(i for i, ln in enumerate(lines) if ln.startswith("G0 X") and "Y" in ln)
    safe_z_cmd = f"G0 Z{float(project.blank.safe_z):.4f}"
    idx_safe_z = lines.index(safe_z_cmd)
    assert idx_m6 < idx_g53 < idx_xy < idx_safe_z, (
        f"Expected T<n> M6 -> G53 G0 Z-1.0000 -> G0 X Y -> {safe_z_cmd}, "
        f"got indices m6={idx_m6}, g53={idx_g53}, xy={idx_xy}, safe_z={idx_safe_z}"
    )

    # 2. suppress_probing=True suppresses G38.2 and G32 even when autolevel/z_probe are enabled;
    #    when suppress_probing=False, pre-probe T<n> M6 also emits G53 G0 Z-1.0000 before probe G0 X Y.
    project.autolevel.mode = AutoLevelMode.INSCRIBED_G32
    project.autolevel.z_probe_enabled = True
    files_with_probe = export_side_gcode(project, "obverse", op_results, suppress_probing=False)
    probe_lines = [ln.strip() for ln in files_with_probe[0].content.splitlines() if ln.strip()]
    assert "G38.2" in files_with_probe[0].content
    assert "G32" in files_with_probe[0].content
    idx_pre_m6 = next(i for i, ln in enumerate(probe_lines) if ln.endswith(" M6"))
    idx_pre_g53 = probe_lines.index("G53 G0 Z-1.0000")
    idx_pre_xy = next(i for i, ln in enumerate(probe_lines) if ln.startswith("G0 X") and "Y" in ln)
    assert idx_pre_m6 < idx_pre_g53 < idx_pre_xy, (
        "Expected pre-probe T<n> M6 -> G53 G0 Z-1.0000 -> G0 X Y before G38.2 probing"
    )

    files_suppressed = export_side_gcode(project, "obverse", op_results, suppress_probing=True)
    nc_sup = files_suppressed[0].content
    exec_sup = [ln.strip() for ln in nc_sup.splitlines() if ln.strip() and not ln.strip().startswith(";")]
    assert not any("G38.2" in ln for ln in exec_sup)
    assert not any(ln.startswith("G32") for ln in exec_sup)
    assert "G90 G21 G54" in exec_sup


def test_gcode_m6_safe_retract_initial_same_tool_and_cross_tool():
    from coincam.gcode import export_side_gcode
    from coincam.models import AutoLevelMode, OperationParams, StrategyType

    project = build_default_project()
    project.autolevel.mode = AutoLevelMode.NONE
    project.autolevel.z_probe_enabled = False
    project.blank.safe_z = 5.0
    project.post.tool_change_mode = "m6_combined"
    project.post.use_air_assist = False

    t1 = project.tools[0]
    t2 = next(t for t in project.tools if t.tool_number != t1.tool_number)

    op1 = OperationParams(
        id="op_init_t1",
        name="Op1 Initial T1",
        enabled=True,
        tool_id=t1.id,
        strategy=StrategyType.FACE_TOP,
        rpm=12000,
    )
    op2 = OperationParams(
        id="op_same_t1",
        name="Op2 Same Tool T1",
        enabled=True,
        tool_id=t1.id,
        strategy=StrategyType.WATERLINE_ROUGH,
        rpm=12000,
    )
    op3 = OperationParams(
        id="op_swap_t2",
        name="Op3 Cross Tool T2",
        enabled=True,
        tool_id=t2.id,
        strategy=StrategyType.SPIRAL_FINISH,
        rpm=14000,
    )
    project.operations_obverse = [op1, op2, op3]

    def _make_res(op_id: str, x: float, y: float) -> OperationResult:
        return OperationResult(
            op_id=op_id,
            moves=[
                ToolpathMove("rapid", x, y, 5.0),
                ToolpathMove("plunge", x, y, -0.2),
                ToolpathMove("cut", x + 2.0, y, -0.2),
                ToolpathMove("rapid", x + 2.0, y, 5.0),
            ],
            stats=OperationStats(
                operation_id=op_id,
                operation_name=op_id,
                tool_name="t",
                strategy="face_top",
                cut_distance_mm=2.0,
                rapid_distance_mm=1.0,
                plunge_distance_mm=0.2,
                estimated_time_sec=1.0,
                pre_relief_passes=0,
                pre_relief_cut_mm=0.0,
                main_cut_mm=2.0,
                air_cut_saved_pct=0.0,
                volume_removed_mm3=0.1,
                remaining_uncut_area_pct=0.0,
            ),
            chains=[],
            stock_after=np.zeros((8, 8), dtype=np.float32),
            rest_thickness=np.zeros((8, 8), dtype=np.float32),
        )

    results = [
        _make_res(op1.id, 10.0, 2.0),
        _make_res(op2.id, -8.0, 3.0),
        _make_res(op3.id, 4.0, -6.0),
    ]
    files = export_side_gcode(project, "obverse", results)
    assert len(files) == 1
    raw = files[0].content.splitlines()

    idx_op1 = next(i for i, ln in enumerate(raw) if ln.strip() == "; Operation: Op1 Initial T1")
    idx_op2 = next(i for i, ln in enumerate(raw) if ln.strip() == "; Operation: Op2 Same Tool T1")
    idx_op3 = next(i for i, ln in enumerate(raw) if ln.strip() == "; Operation: Op3 Cross Tool T2")

    def _exec(chunk: List[str]) -> List[str]:
        return [ln.strip() for ln in chunk if ln.strip() and not ln.strip().startswith(";")]

    op1_exec = _exec(raw[idx_op1:idx_op2])
    op2_exec = _exec(raw[idx_op2:idx_op3])
    op3_exec = _exec(raw[idx_op3:])

    # Op1 (initial entry): T<t1> M6 -> G53 G0 Z-1.0000 -> G0 X10 Y2 -> S12000 M3 -> G0 Z15.0000 -> G0 Z5.0000
    assert op1_exec[:6] == [
        f"T{t1.tool_number} M6",
        "G53 G0 Z-1.0000",
        "G0 X10.0000 Y2.0000",
        "S12000 M3",
        "G0 Z15.0000",
        "G0 Z5.0000",
    ]

    # Op2 (same tool already over workpiece): NO M6, NO G53 G0 Z-1.0000
    assert not any(ln.endswith(" M6") for ln in op2_exec)
    assert "G53 G0 Z-1.0000" not in op2_exec
    assert op2_exec[0] == "G0 X-8.0000 Y3.0000"

    # Op3 (cross-tool swap): T<t2> M6 -> G53 G0 Z-1.0000 -> G0 X4 Y-6 -> S14000 M3 -> G0 Z15.0000 -> G0 Z5.0000
    assert op3_exec[:6] == [
        f"T{t2.tool_number} M6",
        "G53 G0 Z-1.0000",
        "G0 X4.0000 Y-6.0000",
        "S14000 M3",
        "G0 Z15.0000",
        "G0 Z5.0000",
    ]


def test_compute_gcode_xyz_bbox_and_z1_send_forwards_bbox_and_subset_disabled_op(mock_z1: MockZ1Monitor):
    from coincam.models import AutoLevelMode
    from coincam.z1_client import compute_gcode_xyz_bbox

    sample_nc = """
    G90 G21 G54
    G0 Z5.0
    G0 X-10.5 Y-4.25
    G1 Z-0.75 F100
    X12.75 Y8.5
    G0 Z15.0
    """
    bb = compute_gcode_xyz_bbox(sample_nc)
    assert bb == {"xmin": -10.5, "xmax": 12.75, "ymin": -4.25, "ymax": 8.5, "zmin": -0.75, "zmax": 15.0}

    client = TestClient(app)
    project = _seed_cached_obverse_op()
    project.autolevel.mode = AutoLevelMode.INSCRIBED_G32
    project.autolevel.z_probe_enabled = True

    # Disable the cached op in the project config, then explicitly request it by op_ids / selected_op_ids!
    cached_op_id = server_mod.SESSION.cached_results["obverse"][0].op_id
    for o in project.operations_obverse:
        o.enabled = False
    proj_dict = project.model_dump()

    # /api/export-gcode honors explicit selected_op_ids even for disabled ops
    r_exp = client.post(
        "/api/export-gcode",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "selected_op_ids": [cached_op_id],
        },
    )
    assert r_exp.status_code == 200
    assert r_exp.json()["file_count"] == 1

    # /api/download-gcode honors explicit selected_op_ids even for disabled ops
    r_dl = client.post(
        "/api/download-gcode",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "selected_op_ids": [cached_op_id],
        },
    )
    assert r_dl.status_code == 200
    assert "G90 G21 G54" in r_dl.text

    # /api/z1/send-job honors explicit op_ids, suppresses probing when auto_z_probe=False, and forwards 3D bbox
    r_send = client.post(
        "/api/z1/send-job",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "op_ids": [cached_op_id],
            "z1_monitor_url": mock_z1.base_url,
            "auto_z_probe": False,
            "start": False,
        },
    )
    assert r_send.status_code == 200
    body = r_send.json()
    assert body["ok"] is True
    assert isinstance(body.get("bbox"), dict)
    assert body["bbox"]["xmin"] == -12.5
    assert body["bbox"]["xmax"] == 14.0
    assert body["bbox"]["ymin"] == -8.25
    assert body["bbox"]["ymax"] == 9.75
    assert body["bbox"]["zmin"] == -0.2
    assert body["bbox"]["zmax"] >= 5.0

    assert len(mock_z1.received_jobs) == 1
    sent = mock_z1.received_jobs[0]
    assert "bbox" in sent["fields"]
    parsed_bbox = json.loads(sent["fields"]["bbox"])
    assert parsed_bbox == body["bbox"]
    nc_sent = (sent["file_bytes"] or b"").decode("utf-8")
    exec_sent = [ln.strip() for ln in nc_sent.splitlines() if ln.strip() and not ln.strip().startswith(";")]
    assert not any("G38.2" in ln for ln in exec_sent)
    assert not any(ln.startswith("G32") for ln in exec_sent)
    assert "G90 G21 G54" in exec_sent


def test_skip_tool_change_single_tool_and_multi_tool_safety(mock_z1: MockZ1Monitor) -> None:
    """
    1. skip_tool_change=True on single-tool export suppresses T<n> M6 while preserving
       G53 G0 Z-1.0000 before initial G0 X Y and adding a clear safety comment.
    2. skip_tool_change=True on multi-tool export is ignored for safety so multi-tool jobs
       never cut with the wrong tool.
    3. /api/export-gcode, /api/download-gcode, and /api/z1/send-job forward skip_tool_change.
    """
    from coincam.gcode import export_side_gcode

    project = _seed_cached_obverse_op()
    cached_res = server_mod.SESSION.cached_results["obverse"]
    assert len(cached_res) == 1

    # Single-tool export with skip_tool_change=True
    files_skip = export_side_gcode(project, "obverse", cached_res, skip_tool_change=True)
    assert len(files_skip) == 1
    nc_skip = files_skip[0].content
    exec_lines = [ln.strip() for ln in nc_skip.splitlines() if ln.strip() and not ln.strip().startswith(";")]
    assert not any("M6" in ln for ln in exec_lines), f"Unexpected M6 in single-tool skip_tool_change: {exec_lines}"
    assert "; M6 SKIPPED (Tool already loaded & Z-calibrated)" in nc_skip
    idx_g53 = next(i for i, ln in enumerate(exec_lines) if ln.startswith("G53 G0 Z-1.0000"))
    idx_xy = next(i for i, ln in enumerate(exec_lines) if ln.startswith("G0 X"))
    assert idx_g53 < idx_xy, "G53 G0 Z-1.0000 must precede initial G0 X Y rapid"

    # Multi-tool export with skip_tool_change=True must NOT suppress M6
    op1 = project.operations_obverse[0]
    op2 = next(o for o in project.operations_obverse if o.id != op1.id and o.tool_id != op1.tool_id)
    op1.enabled = True
    op2.enabled = True
    res2 = OperationResult(
        op_id=op2.id,
        moves=list(cached_res[0].moves),
        chains=cached_res[0].chains,
        stats=cached_res[0].stats,
        stock_after=cached_res[0].stock_after,
        rest_thickness=cached_res[0].rest_thickness,
    )
    files_multi = export_side_gcode(project, "obverse", [cached_res[0], res2], skip_tool_change=True)
    assert len(files_multi) == 1
    nc_multi = files_multi[0].content
    exec_multi = [ln.strip() for ln in nc_multi.splitlines() if ln.strip() and not ln.strip().startswith(";")]
    m6_lines = [ln for ln in exec_multi if "M6" in ln]
    assert len(m6_lines) >= 2, f"Multi-tool export must retain M6 tool changes, got: {m6_lines}"
    assert "skip_tool_change ignored" in nc_multi

    # Restore single-op enabled for API tests
    for o in project.operations_obverse:
        o.enabled = (o.id == cached_res[0].op_id)
    proj_dict = project.model_dump()
    client = TestClient(app)

    r_exp = client.post(
        "/api/export-gcode",
        json={"project": proj_dict, "side": "obverse", "only_cached": True, "skip_tool_change": True},
    )
    assert r_exp.status_code == 200
    exp_nc = r_exp.json()["files"][0]["content"]
    assert "; M6 SKIPPED (Tool already loaded & Z-calibrated)" in exp_nc
    assert not any("M6" in ln for ln in exp_nc.splitlines() if ln.strip() and not ln.strip().startswith(";"))

    r_dl = client.post(
        "/api/download-gcode",
        json={"project": proj_dict, "side": "obverse", "only_cached": True, "skip_tool_change": True},
    )
    assert r_dl.status_code == 200
    assert "; M6 SKIPPED (Tool already loaded & Z-calibrated)" in r_dl.text

    r_send = client.post(
        "/api/z1/send-job",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "z1_monitor_url": mock_z1.base_url,
            "auto_z_probe": False,
            "skip_tool_change": True,
            "start": False,
        },
    )
    assert r_send.status_code == 200
    assert r_send.json()["ok"] is True
    sent_nc = (mock_z1.received_jobs[-1]["file_bytes"] or b"").decode("utf-8")
    assert "; M6 SKIPPED (Tool already loaded & Z-calibrated)" in sent_nc
    assert not any("M6" in ln for ln in sent_nc.splitlines() if ln.strip() and not ln.strip().startswith(";"))


def test_z_calibration_gcode_ultra_fine_steps_and_rim_zero(mock_z1: MockZ1Monitor) -> None:
    """
    generate_z_calibration_gcode with step_mm=0.005 emits exact expected step Z values,
    M0 pauses, G53 safe entry, zero_at_post_facing_rim shift, and works via API + Send-to-Z1.
    """
    from coincam.gcode import generate_z_calibration_gcode

    project = build_default_project()
    project.obverse.face_depth = 0.20
    project.obverse.top_offset = 0.10
    project.obverse.add_coin_rim = True
    project.obverse.rim_width = 1.3

    # Nominal flat_field ref Z = -(0.20 + 0.10) = -0.3000 mm
    g_nom = generate_z_calibration_gcode(
        project=project,
        side="obverse",
        patch_x_mm=1.5,
        patch_y_mm=-0.5,
        patch_diameter_mm=4.0,
        ref_surface="flat_field",
        start_offset_mm=0.01,
        end_offset_mm=-0.01,
        step_mm=0.005,
        pause_mode="m0",
        zero_at_post_facing_rim=False,
        skip_tool_change=False,
    )
    nc = g_nom.content
    exec_lines = [ln.strip() for ln in nc.splitlines() if ln.strip() and not ln.strip().startswith(";")]
    assert "G90 G21 G54" in exec_lines
    assert any("M6" in ln for ln in exec_lines), "Default calibration pass should emit 1x T<n> M6"
    idx_g53 = next(i for i, ln in enumerate(exec_lines) if ln.startswith("G53 G0 Z-1.0000"))
    idx_xy = next(i for i, ln in enumerate(exec_lines) if ln.startswith("G0 X1.5000 Y-0.5000"))
    assert idx_g53 < idx_xy

    expected_z_nom = ["-0.2900", "-0.2950", "-0.3000", "-0.3050", "-0.3100"]
    for ez in expected_z_nom:
        assert any(ln.startswith(f"G1 Z{ez}") for ln in exec_lines), f"Missing expected plunge G1 Z{ez}"
    m0_lines = [ln for ln in exec_lines if ln == "M0" or ln.startswith("M0 ")]
    assert len(m0_lines) == 5

    # With zero_at_post_facing_rim=True, ref Z shifts by +0.20 -> -0.1000 mm
    g_rim = generate_z_calibration_gcode(
        project=project,
        side="obverse",
        patch_x_mm=0.0,
        patch_y_mm=0.0,
        patch_diameter_mm=4.0,
        ref_surface="flat_field",
        start_offset_mm=0.01,
        end_offset_mm=-0.01,
        step_mm=0.005,
        pause_mode="m0",
        zero_at_post_facing_rim=True,
        skip_tool_change=True,
    )
    exec_rim = [ln.strip() for ln in g_rim.content.splitlines() if ln.strip() and not ln.strip().startswith(";")]
    assert not any("M6" in ln for ln in exec_rim)
    assert "; M6 SKIPPED (Tool already loaded & Z-calibrated)" in g_rim.content
    for ez in ["-0.0900", "-0.0950", "-0.1000", "-0.1050", "-0.1100"]:
        assert any(ln.startswith(f"G1 Z{ez}") for ln in exec_rim), f"Missing shifted plunge G1 Z{ez}"

    # API /api/z-calibration/generate + /api/z-calibration/send-z1
    client = TestClient(app)
    proj_dict = project.model_dump()
    r_gen = client.post(
        "/api/z-calibration/generate",
        json={
            "project": proj_dict,
            "side": "obverse",
            "patch_x_mm": 0.0,
            "patch_y_mm": 0.0,
            "patch_diameter_mm": 4.0,
            "ref_surface": "flat_field",
            "start_offset_mm": 0.01,
            "end_offset_mm": -0.01,
            "step_mm": 0.005,
            "pause_mode": "m0",
            "zero_at_post_facing_rim": True,
        },
    )
    assert r_gen.status_code == 200
    gen_data = r_gen.json()
    assert gen_data["ok"] is True
    assert gen_data["step_count"] == 5
    assert gen_data["ref_z_mm"] == pytest.approx(-0.1, abs=1e-6)

    r_z1 = client.post(
        "/api/z-calibration/send-z1",
        json={
            "project": proj_dict,
            "side": "obverse",
            "step_mm": 0.005,
            "start_offset_mm": 0.01,
            "end_offset_mm": -0.01,
            "z1_monitor_url": mock_z1.base_url,
        },
    )
    assert r_z1.status_code == 200
    z1_data = r_z1.json()
    assert z1_data["ok"] is True
    assert z1_data["auto_z_probe"] is False
    assert mock_z1.received_jobs[-1]["fields"].get("auto_z_probe") == "false"
