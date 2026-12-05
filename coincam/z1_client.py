from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, Optional, Tuple

DEFAULT_Z1_MONITOR_URL = "http://127.0.0.1:8421"

_PARENS_COMMENT_RE = re.compile(r"\([^)]*\)")
_GCODE_WORD_RE = re.compile(r"([A-Za-z])\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")


def resolve_z1_monitor_url(override_url: Optional[str] = None) -> str:
    """Resolve the z1-monitor base URL, stripping trailing `/` and `/monitor`."""
    raw = (override_url or "").strip()
    if not raw:
        raw = os.environ.get("Z1_MONITOR_URL", "").strip()
    if not raw:
        raw = DEFAULT_Z1_MONITOR_URL
    url = raw.rstrip("/")
    if url.lower().endswith("/monitor"):
        url = url[: -len("/monitor")].rstrip("/")
    return url or DEFAULT_Z1_MONITOR_URL


def query_z1_status(base_url: str, timeout: float = 1.5) -> Dict[str, Any]:
    """Query `GET <base_url>/api/z1/status` and normalize machine state for the UI."""
    resolved = resolve_z1_monitor_url(base_url)
    endpoint = f"{resolved}/api/z1/status"
    req = urllib.request.Request(
        endpoint,
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status_code = getattr(resp, "status", 200)
            body = resp.read().decode("utf-8", errors="replace")
            if status_code < 200 or status_code >= 300:
                raise RuntimeError(f"HTTP {status_code}")
            raw = json.loads(body) if body.strip() else {}
            if not isinstance(raw, dict):
                raise ValueError("Expected JSON object from /api/z1/status")
    except Exception as exc:
        return {
            "reachable": False,
            "connected": False,
            "state": "Offline",
            "is_idle": False,
            "badge": "Offline",
            "z1_monitor_url": resolved,
            "raw": None,
            "error": str(exc),
        }

    raw_state = raw.get("state") or raw.get("machine_state") or raw.get("status") or ""
    state = str(raw_state).strip()
    if "connected" in raw and raw["connected"] is not None:
        connected = bool(raw["connected"])
    elif "is_connected" in raw and raw["is_connected"] is not None:
        connected = bool(raw["is_connected"])
    else:
        connected = bool(state) and state.lower() not in ("offline", "disconnected", "unknown")

    is_idle = bool(connected and state.lower() == "idle")
    if is_idle:
        badge = "Connected / Idle"
    elif not connected:
        badge = "Offline"
    elif state.lower() not in ("busy", ""):
        badge = f"Busy ({state})"
    else:
        badge = "Busy"

    return {
        "reachable": True,
        "connected": connected,
        "state": state,
        "is_idle": is_idle,
        "badge": badge,
        "z1_monitor_url": resolved,
        "raw": raw,
        "error": None,
    }


def compute_gcode_xyz_bbox(nc_text: str) -> Dict[str, float]:
    """Parse G0/G1/G2/G3 work-coordinate X/Y/Z moves and return {xmin, xmax, ymin, ymax, zmin, zmax}."""
    if not nc_text:
        return {"xmin": 0.0, "xmax": 0.0, "ymin": 0.0, "ymax": 0.0, "zmin": 0.0, "zmax": 0.0}

    motion_mode: Optional[int] = None
    is_relative = False
    cur_x: Optional[float] = None
    cur_y: Optional[float] = None
    cur_z: Optional[float] = None
    xmin = math.inf
    ymin = math.inf
    zmin = math.inf
    xmax = -math.inf
    ymax = -math.inf
    zmax = -math.inf

    for raw_line in nc_text.splitlines():
        line = _PARENS_COMMENT_RE.sub(" ", raw_line)
        semi = line.find(";")
        if semi != -1:
            line = line[:semi]
        line = line.strip()
        if not line or line.startswith("%"):
            continue

        words = _GCODE_WORD_RE.findall(line)
        if not words:
            continue

        non_work_line = False
        x_val: Optional[float] = None
        y_val: Optional[float] = None
        z_val: Optional[float] = None

        for letter, num_str in words:
            code = letter.upper()
            if code == "G":
                try:
                    g_val = float(num_str)
                except ValueError:
                    continue
                g_int = int(round(g_val))
                if abs(g_val - g_int) < 1e-6:
                    if g_int in (0, 1, 2, 3):
                        motion_mode = g_int
                    elif g_int == 90:
                        is_relative = False
                    elif g_int == 91:
                        is_relative = True
                    elif g_int == 80:
                        motion_mode = None
                    elif g_int in (10, 28, 30, 53, 92):
                        non_work_line = True
                elif int(g_val) == 38:
                    non_work_line = True
            elif code == "X":
                try:
                    x_val = float(num_str)
                except ValueError:
                    pass
            elif code == "Y":
                try:
                    y_val = float(num_str)
                except ValueError:
                    pass
            elif code == "Z":
                try:
                    z_val = float(num_str)
                except ValueError:
                    pass

        if non_work_line:
            continue

        if motion_mode in (0, 1, 2, 3) and (x_val is not None or y_val is not None or z_val is not None):
            if x_val is not None:
                cur_x = (cur_x or 0.0) + x_val if is_relative else x_val
            if y_val is not None:
                cur_y = (cur_y or 0.0) + y_val if is_relative else y_val
            if z_val is not None:
                cur_z = (cur_z or 0.0) + z_val if is_relative else z_val

            if cur_x is not None:
                if cur_x < xmin:
                    xmin = cur_x
                if cur_x > xmax:
                    xmax = cur_x
            if cur_y is not None:
                if cur_y < ymin:
                    ymin = cur_y
                if cur_y > ymax:
                    ymax = cur_y
            if cur_z is not None:
                if cur_z < zmin:
                    zmin = cur_z
                if cur_z > zmax:
                    zmax = cur_z

    if xmin == math.inf:
        xmin = xmax = 0.0
    if ymin == math.inf:
        ymin = ymax = 0.0
    if zmin == math.inf:
        zmin = zmax = 0.0
    return {
        "xmin": round(xmin, 4),
        "xmax": round(xmax, 4),
        "ymin": round(ymin, 4),
        "ymax": round(ymax, 4),
        "zmin": round(zmin, 4),
        "zmax": round(zmax, 4),
    }


def compute_gcode_xy_bbox(nc_text: str) -> Tuple[float, float, float, float]:
    """Parse G0/G1/G2/G3 work-coordinate X/Y moves and return (xmin, ymin, xmax, ymax)."""
    bb = compute_gcode_xyz_bbox(nc_text)
    return (bb["xmin"], bb["ymin"], bb["xmax"], bb["ymax"])


def compute_probe_offsets(
    xmin: float,
    ymin: float,
    probe_x: float,
    probe_y: float,
) -> Tuple[float, float]:
    """Compute (z_probe_offset_x, z_probe_offset_y) so xmin + ox == probe_x and ymin + oy == probe_y."""
    return (
        round(float(probe_x) - float(xmin), 4),
        round(float(probe_y) - float(ymin), 4),
    )


def _sanitize_header_value(value: str) -> str:
    return value.replace("\r", "").replace("\n", "").replace('"', "_")


def encode_multipart_form_data(
    fields: Dict[str, str],
    file_field: str,
    filename: str,
    file_bytes: bytes,
    content_type: str = "text/plain",
) -> Tuple[bytes, str]:
    """Encode form fields and a single file upload as `multipart/form-data` using stdlib only."""
    boundary = f"----CoinCamZ1Boundary{uuid.uuid4().hex}"
    body = bytearray()

    for key, val in fields.items():
        safe_key = _sanitize_header_value(str(key))
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(f'Content-Disposition: form-data; name="{safe_key}"\r\n\r\n'.encode("utf-8"))
        body.extend(str(val).encode("utf-8"))
        body.extend(b"\r\n")

    safe_file_field = _sanitize_header_value(str(file_field))
    safe_filename = _sanitize_header_value(str(filename))
    safe_ct = _sanitize_header_value(str(content_type))
    body.extend(f"--{boundary}\r\n".encode("utf-8"))
    body.extend(
        f'Content-Disposition: form-data; name="{safe_file_field}"; filename="{safe_filename}"\r\n'.encode("utf-8")
    )
    body.extend(f"Content-Type: {safe_ct}\r\n\r\n".encode("utf-8"))
    body.extend(file_bytes)
    body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode("utf-8"))

    return bytes(body), f"multipart/form-data; boundary={boundary}"


def _extract_error_message(parsed: Any, raw_text: str, fallback: str) -> str:
    if isinstance(parsed, dict):
        for key in ("detail", "error", "message"):
            val = parsed.get(key)
            if val is not None and str(val).strip():
                if isinstance(val, (dict, list)):
                    return json.dumps(val)
                return str(val).strip()
    text = raw_text.strip()
    return text if text else fallback


def _detect_skipped_md5(resp: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(resp, dict):
        return False
    flag_keys = ("skipped", "skipped_md5", "upload_skipped", "already_exists")
    for k in flag_keys:
        if resp.get(k):
            return True
    nested = resp.get("upload")
    if isinstance(nested, dict):
        for k in flag_keys:
            if nested.get(k):
                return True
    if resp.get("uploaded") is False:
        ok_val = resp.get("ok")
        has_error = bool(resp.get("error")) or bool(resp.get("cancelled"))
        status = str(resp.get("status") or "").strip().lower()
        in_progress_or_failed = status in ("checking_md5", "uploading", "starting", "cancelled", "failed")
        if not has_error and not in_progress_or_failed and (ok_val is None or bool(ok_val)):
            return True
    return False


def _parse_json_dict(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text or not raw_text.strip():
        return None
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    return None


def _build_z1_job_multipart(
    filename: str,
    nc_bytes: bytes,
    *,
    auto_z_probe: bool,
    xmin: float,
    ymin: float,
    z_probe_offset_x: float,
    z_probe_offset_y: float,
    auto_blow: bool,
    start: bool,
    bbox: Optional[Dict[str, float]] = None,
) -> Tuple[bytes, str]:
    fields = {
        "auto_z_probe": "true" if auto_z_probe else "false",
        "xmin": f"{float(xmin):.4f}",
        "ymin": f"{float(ymin):.4f}",
        "z_probe_offset_x": f"{float(z_probe_offset_x):.4f}",
        "z_probe_offset_y": f"{float(z_probe_offset_y):.4f}",
        "auto_blow": "true" if auto_blow else "false",
        "start": "true" if start else "false",
    }
    if bbox is not None:
        fields["bbox"] = json.dumps(
            {k: round(float(v), 4) for k, v in bbox.items() if k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")}
        )
    return encode_multipart_form_data(
        fields=fields,
        file_field="file",
        filename=filename,
        file_bytes=nc_bytes,
        content_type="text/plain",
    )


def submit_z1_job(
    base_url: str,
    filename: str,
    nc_bytes: bytes,
    *,
    auto_z_probe: bool,
    xmin: float,
    ymin: float,
    z_probe_offset_x: float,
    z_probe_offset_y: float,
    auto_blow: bool,
    start: bool,
    bbox: Optional[Dict[str, float]] = None,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """POST multipart/form-data job upload/run request to `<base_url>/api/z1/jobs`."""
    resolved = resolve_z1_monitor_url(base_url)
    endpoint = f"{resolved}/api/z1/jobs"
    eff_timeout = (
        float(timeout)
        if timeout is not None
        else max(300.0, len(nc_bytes) / (25 * 1024) + 120.0)
    )
    payload, content_type = _build_z1_job_multipart(
        filename=filename,
        nc_bytes=nc_bytes,
        auto_z_probe=auto_z_probe,
        xmin=xmin,
        ymin=ymin,
        z_probe_offset_x=z_probe_offset_x,
        z_probe_offset_y=z_probe_offset_y,
        auto_blow=auto_blow,
        start=start,
        bbox=bbox,
    )
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={
            "Content-Type": content_type,
            "Accept": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
            status_code = int(getattr(resp, "status", 200))
            raw_text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raw_text = ""
        try:
            raw_text = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        parsed_err = _parse_json_dict(raw_text)
        err_msg = _extract_error_message(parsed_err, raw_text, f"HTTP {exc.code}: {exc.reason}")
        return {
            "ok": False,
            "status_code": int(exc.code),
            "uploaded": False,
            "skipped_md5": False,
            "started": False,
            "z1_response": parsed_err,
            "error": err_msg,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status_code": None,
            "uploaded": False,
            "skipped_md5": False,
            "started": False,
            "z1_response": None,
            "error": str(exc),
        }

    z1_response = _parse_json_dict(raw_text)

    skipped_md5 = _detect_skipped_md5(z1_response)
    if isinstance(z1_response, dict) and "uploaded" in z1_response and z1_response["uploaded"] is not None:
        uploaded = bool(z1_response["uploaded"])
    else:
        uploaded = not skipped_md5

    if isinstance(z1_response, dict) and "started" in z1_response and z1_response["started"] is not None:
        started = bool(z1_response["started"])
    elif isinstance(z1_response, dict) and "running" in z1_response and z1_response["running"] is not None:
        started = bool(z1_response["running"])
    else:
        started = bool(start)

    return {
        "ok": True,
        "status_code": status_code,
        "uploaded": uploaded,
        "skipped_md5": skipped_md5,
        "started": started,
        "z1_response": z1_response,
        "error": None,
    }


def start_z1_job_async(
    base_url: str,
    filename: str,
    nc_bytes: bytes,
    *,
    auto_z_probe: bool,
    xmin: float,
    ymin: float,
    z_probe_offset_x: float,
    z_probe_offset_y: float,
    auto_blow: bool,
    start: bool,
    bbox: Optional[Dict[str, float]] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Start an async Z1 upload/run task via `POST <base_url>/api/z1/jobs?async=1`."""
    resolved = resolve_z1_monitor_url(base_url)
    endpoint = f"{resolved}/api/z1/jobs?async=1"
    total_bytes = len(nc_bytes)
    payload, content_type = _build_z1_job_multipart(
        filename=filename,
        nc_bytes=nc_bytes,
        auto_z_probe=auto_z_probe,
        xmin=xmin,
        ymin=ymin,
        z_probe_offset_x=z_probe_offset_x,
        z_probe_offset_y=z_probe_offset_y,
        auto_blow=auto_blow,
        start=start,
        bbox=bbox,
    )
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={
            "Content-Type": content_type,
            "Accept": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status_code = int(getattr(resp, "status", 202))
            raw_text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raw_text = ""
        try:
            raw_text = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        parsed_err = _parse_json_dict(raw_text)
        err_msg = _extract_error_message(parsed_err, raw_text, f"HTTP {exc.code}: {exc.reason}")
        return {
            "ok": False,
            "status_code": int(exc.code),
            "job_id": None,
            "status": "failed",
            "stage": "failed",
            "bytes_sent": 0,
            "bytes_total": total_bytes,
            "blocks_done": 0,
            "blocks_total": 0,
            "pct": 0.0,
            "uploaded": False,
            "skipped_md5": False,
            "started": False,
            "cancelled": False,
            "cancel_requested": False,
            "cancelable": False,
            "z1_response": parsed_err,
            "error": err_msg,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status_code": None,
            "job_id": None,
            "status": "failed",
            "stage": "failed",
            "bytes_sent": 0,
            "bytes_total": total_bytes,
            "blocks_done": 0,
            "blocks_total": 0,
            "pct": 0.0,
            "uploaded": False,
            "skipped_md5": False,
            "started": False,
            "cancelled": False,
            "cancel_requested": False,
            "cancelable": False,
            "z1_response": None,
            "error": str(exc),
        }

    z1_response = _parse_json_dict(raw_text) or {}
    job_id_raw = z1_response.get("job_id")
    job_id = str(job_id_raw).strip() if job_id_raw else None

    if job_id:
        status = str(z1_response.get("status") or z1_response.get("stage") or "checking_md5").strip()
        stage = str(z1_response.get("stage") or status).strip()
        skipped_md5 = _detect_skipped_md5(z1_response)
        uploaded = bool(z1_response.get("uploaded", False))
        started = bool(z1_response.get("started", False))
        cancelled = bool(z1_response.get("cancelled", False) or status == "cancelled")
        cancel_requested = bool(z1_response.get("cancel_requested", False))
        cancelable = bool(
            z1_response.get("cancelable", status in ("checking_md5", "uploading"))
        )
        bytes_sent = int(z1_response.get("bytes_sent") or 0)
        bytes_total = int(z1_response.get("bytes_total") or total_bytes)
        blocks_done = int(z1_response.get("blocks_done") or 0)
        blocks_total = int(z1_response.get("blocks_total") or 0)
        pct = float(z1_response.get("pct") or 0.0)
        ok = bool(z1_response.get("ok", True)) and not cancelled and status != "failed"
        err = z1_response.get("error")
    else:
        # Backward-compatible sync response from an older z1-monitor ignoring ?async=1
        status = "completed"
        stage = "completed"
        skipped_md5 = _detect_skipped_md5(z1_response)
        if "uploaded" in z1_response and z1_response["uploaded"] is not None:
            uploaded = bool(z1_response["uploaded"])
        else:
            uploaded = not skipped_md5
        if "started" in z1_response and z1_response["started"] is not None:
            started = bool(z1_response["started"])
        elif "running" in z1_response and z1_response["running"] is not None:
            started = bool(z1_response["running"])
        else:
            started = bool(start)
        cancelled = False
        cancel_requested = False
        cancelable = False
        bytes_sent = total_bytes
        bytes_total = total_bytes
        blocks_done = 0
        blocks_total = 0
        pct = 100.0
        ok = bool(z1_response.get("ok", True))
        err = z1_response.get("error")

    return {
        "ok": ok,
        "status_code": status_code,
        "job_id": job_id,
        "status": status,
        "stage": stage,
        "bytes_sent": bytes_sent,
        "bytes_total": bytes_total,
        "blocks_done": blocks_done,
        "blocks_total": blocks_total,
        "pct": pct,
        "uploaded": uploaded,
        "skipped_md5": skipped_md5,
        "started": started,
        "cancelled": cancelled,
        "cancel_requested": cancel_requested,
        "cancelable": cancelable,
        "z1_response": z1_response if z1_response else None,
        "error": err,
    }


def poll_z1_job_status(base_url: str, job_id: str, timeout: float = 5.0) -> Dict[str, Any]:
    """Poll live async job progress via `GET <base_url>/api/z1/jobs/<job_id>`."""
    resolved = resolve_z1_monitor_url(base_url)
    safe_id = urllib.parse.quote(str(job_id).strip(), safe="")
    endpoint = f"{resolved}/api/z1/jobs/{safe_id}"
    req = urllib.request.Request(
        endpoint,
        headers={"Accept": "application/json"},
        method="GET",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            http_status = int(getattr(resp, "status", 200))
            raw_text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raw_text = ""
        try:
            raw_text = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        parsed_err = _parse_json_dict(raw_text)
        err_msg = _extract_error_message(parsed_err, raw_text, f"HTTP {exc.code}: {exc.reason}")
        return {
            "ok": False,
            "status_code": int(exc.code),
            "job_id": str(job_id),
            "status": "failed",
            "stage": "failed",
            "filename": None,
            "remote_path": None,
            "bytes_sent": 0,
            "bytes_total": 0,
            "blocks_done": 0,
            "blocks_total": 0,
            "pct": 0.0,
            "uploaded": False,
            "skipped_md5": False,
            "started": False,
            "cancelled": False,
            "cancel_requested": False,
            "cancelable": False,
            "z1_response": parsed_err,
            "error": err_msg,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status_code": None,
            "job_id": str(job_id),
            "status": "failed",
            "stage": "failed",
            "filename": None,
            "remote_path": None,
            "bytes_sent": 0,
            "bytes_total": 0,
            "blocks_done": 0,
            "blocks_total": 0,
            "pct": 0.0,
            "uploaded": False,
            "skipped_md5": False,
            "started": False,
            "cancelled": False,
            "cancel_requested": False,
            "cancelable": False,
            "z1_response": None,
            "error": str(exc),
        }

    raw = _parse_json_dict(raw_text) or {}
    status = str(raw.get("status") or raw.get("stage") or "uploading").strip()
    stage = str(raw.get("stage") or status).strip()
    cancelled = bool(raw.get("cancelled", False) or status == "cancelled")
    skipped_md5 = _detect_skipped_md5(raw)
    if "uploaded" in raw and raw["uploaded"] is not None:
        uploaded = bool(raw["uploaded"])
    else:
        uploaded = bool(status == "completed" and not skipped_md5)
    started = bool(raw.get("started", False))
    cancel_requested = bool(raw.get("cancel_requested", False))
    cancelable = bool(raw.get("cancelable", status in ("checking_md5", "uploading")))
    resp_status_code = raw.get("status_code") if raw.get("status_code") is not None else http_status
    if cancelled or status == "failed":
        ok = False
    else:
        ok = bool(raw.get("ok", True))

    return {
        "ok": ok,
        "status_code": resp_status_code,
        "job_id": str(raw.get("job_id") or job_id),
        "status": status,
        "stage": stage,
        "filename": raw.get("filename"),
        "remote_path": raw.get("remote_path"),
        "bytes_sent": int(raw.get("bytes_sent") or 0),
        "bytes_total": int(raw.get("bytes_total") or 0),
        "blocks_done": int(raw.get("blocks_done") or 0),
        "blocks_total": int(raw.get("blocks_total") or 0),
        "pct": float(raw.get("pct") or 0.0),
        "uploaded": uploaded,
        "skipped_md5": skipped_md5,
        "started": started,
        "cancelled": cancelled,
        "cancel_requested": cancel_requested,
        "cancelable": cancelable,
        "z1_response": raw if raw else None,
        "error": raw.get("error"),
    }


def cancel_z1_job(base_url: str, job_id: str, timeout: float = 5.0) -> Dict[str, Any]:
    """Request cancellation of an active async upload via `POST <base_url>/api/z1/jobs/<job_id>/cancel`."""
    resolved = resolve_z1_monitor_url(base_url)
    safe_id = urllib.parse.quote(str(job_id).strip(), safe="")
    endpoint = f"{resolved}/api/z1/jobs/{safe_id}/cancel"
    req = urllib.request.Request(
        endpoint,
        data=b"",
        headers={"Accept": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status_code = int(getattr(resp, "status", 200))
            raw_text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raw_text = ""
        try:
            raw_text = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        parsed_err = _parse_json_dict(raw_text)
        err_msg = _extract_error_message(parsed_err, raw_text, f"HTTP {exc.code}: {exc.reason}")
        return {
            "ok": False,
            "status_code": int(exc.code),
            "job_id": str(job_id),
            "cancelling": False,
            "status": str(parsed_err.get("status") or "") if isinstance(parsed_err, dict) else "",
            "z1_response": parsed_err,
            "error": err_msg,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status_code": None,
            "job_id": str(job_id),
            "cancelling": False,
            "status": "",
            "z1_response": None,
            "error": str(exc),
        }

    raw = _parse_json_dict(raw_text) or {}
    return {
        "ok": bool(raw.get("ok", True)),
        "status_code": status_code,
        "job_id": str(raw.get("job_id") or job_id),
        "cancelling": bool(raw.get("cancelling", False)),
        "status": str(raw.get("status") or ""),
        "z1_response": raw if raw else None,
        "error": raw.get("error"),
    }
