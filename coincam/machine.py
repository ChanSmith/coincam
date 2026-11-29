from __future__ import annotations

import math
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import serial
import serial.tools.list_ports

from .autolevel import PRB_REGEX, generate_circular_probe_xy
from .models import AutoLevelConfig, ProbePointMeasurement


ConnectionType = Literal["disconnected", "serial", "wifi", "simulator"]


@dataclass
class ProbeRunState:
    running: bool = False
    aborted: bool = False
    completed: bool = False
    error: Optional[str] = None
    side: str = "obverse"
    total_points: int = 0
    current_index: int = 0
    measurements: List[ProbePointMeasurement] = field(default_factory=list)
    raw_log: List[str] = field(default_factory=list)


class MakeraZ1Connection:
    """
    Direct USB Serial & Wi-Fi TCP controller client for Makera Z1 / Carvera (Smoothieware),
    plus a built-in realistic hardware simulator for bench testing circular auto-leveling.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.conn_type: ConnectionType = "disconnected"
        self.target: str = ""
        self._serial: Optional[serial.Serial] = None
        self._sock: Optional[socket.socket] = None
        self._rx_buffer: str = ""
        self.probe_state = ProbeRunState()
        self._probe_thread: Optional[threading.Thread] = None
        # Simulated machine position (MPos) when in simulator mode
        self._sim_mpos = [120.0, -85.0, -25.0]

    @staticmethod
    def list_serial_ports() -> List[Dict[str, str]]:
        ports = []
        for p in serial.tools.list_ports.comports():
            ports.append(
                {
                    "device": p.device,
                    "description": p.description or p.device,
                    "hwid": p.hwid or "",
                }
            )
        return ports

    def status(self) -> Dict:
        return {
            "connected": self.conn_type != "disconnected",
            "connection_type": self.conn_type,
            "target": self.target,
            "probe": {
                "running": self.probe_state.running,
                "completed": self.probe_state.completed,
                "aborted": self.probe_state.aborted,
                "error": self.probe_state.error,
                "side": self.probe_state.side,
                "total_points": self.probe_state.total_points,
                "current_index": self.probe_state.current_index,
                "measurements": [m.model_dump() for m in self.probe_state.measurements],
                "recent_log": self.probe_state.raw_log[-30:],
            },
        }

    def connect_serial(self, port: str, baudrate: int = 115200) -> None:
        self.disconnect()
        with self._lock:
            ser = serial.Serial(port=port, baudrate=baudrate, timeout=0.5, write_timeout=2.0)
            time.sleep(0.4)
            ser.reset_input_buffer()
            self._serial = ser
            self.conn_type = "serial"
            self.target = f"{port} @ {baudrate}"
        # Wake & check status
        self.send_command("\n", wait_ok=False)

    def connect_wifi(self, host: str, port: int = 2222) -> None:
        self.disconnect()
        with self._lock:
            sock = socket.create_connection((host, port), timeout=3.0)
            sock.settimeout(0.5)
            self._sock = sock
            self.conn_type = "wifi"
            self.target = f"{host}:{port}"

    def connect_simulator(self) -> None:
        self.disconnect()
        with self._lock:
            self.conn_type = "simulator"
            self.target = "Makera Z1 Virtual Simulator"
            self._sim_mpos = [120.0, -85.0, -25.0]

    def disconnect(self) -> None:
        if self.probe_state.running:
            self.abort_probe()
            if self._probe_thread and self._probe_thread.is_alive():
                self._probe_thread.join(timeout=2.0)
        with self._lock:
            if self._serial is not None:
                try:
                    self._serial.close()
                except Exception:
                    pass
                self._serial = None
            if self._sock is not None:
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None
            self.conn_type = "disconnected"
            self.target = ""
            self._rx_buffer = ""

    def _write_raw(self, data: str) -> None:
        if self.conn_type == "serial" and self._serial is not None:
            self._serial.write(data.encode("ascii", errors="ignore"))
            self._serial.flush()
        elif self.conn_type == "wifi" and self._sock is not None:
            self._sock.sendall(data.encode("ascii", errors="ignore"))

    def _read_lines(self, timeout: float = 5.0, until_ok: bool = True) -> List[str]:
        deadline = time.monotonic() + timeout
        lines: List[str] = []
        while time.monotonic() < deadline:
            chunk = ""
            try:
                if self.conn_type == "serial" and self._serial is not None:
                    raw = self._serial.read(max(1, self._serial.in_waiting or 1))
                    chunk = raw.decode("utf-8", errors="ignore")
                elif self.conn_type == "wifi" and self._sock is not None:
                    raw = self._sock.recv(1024)
                    chunk = raw.decode("utf-8", errors="ignore")
            except TimeoutError:
                chunk = ""
            except socket.timeout:
                chunk = ""

            if chunk:
                self._rx_buffer += chunk
                while "\n" in self._rx_buffer:
                    line, self._rx_buffer = self._rx_buffer.split("\n", 1)
                    s = line.strip()
                    if s:
                        lines.append(s)
                        low = s.lower()
                        if low.startswith("error") or low.startswith("alarm") or "probe fail" in low:
                            raise RuntimeError(f"Machine reported error: {s}")
                        if until_ok and (low == "ok" or low.startswith("ok ")):
                            return lines
            else:
                if not until_ok:
                    break
                time.sleep(0.02)

        if until_ok:
            raise TimeoutError("Timed out waiting for 'ok' from Makera Z1 controller.")
        return lines

    def send_command(self, gcode_line: str, timeout: float = 15.0, wait_ok: bool = True) -> List[str]:
        cmd = gcode_line.strip()
        if self.conn_type == "disconnected":
            raise RuntimeError("Not connected to Makera Z1.")

        if self.conn_type == "simulator":
            time.sleep(0.04)
            return self._simulate_command(cmd)

        with self._lock:
            self._write_raw(cmd + "\n")
            if not wait_ok:
                return []
            return self._read_lines(timeout=timeout, until_ok=True)

    def _simulate_command(self, cmd: str) -> List[str]:
        """Simulate realistic tilted + slightly dished brass coin blank on Makera Z1."""
        up = cmd.upper()
        # Track XY motion
        for token in up.split():
            if token.startswith("X"):
                try:
                    self._sim_mpos[0] = 120.0 + float(token[1:])
                except ValueError:
                    pass
            elif token.startswith("Y"):
                try:
                    self._sim_mpos[1] = -85.0 + float(token[1:])
                except ValueError:
                    pass
        if up.startswith("G38.2"):
            time.sleep(0.08)
            wx = self._sim_mpos[0] - 120.0
            wy = self._sim_mpos[1] - (-85.0)
            # Realistic 0.09mm vise tilt across 40mm blank + 0.025mm slight coin blank crown/dish
            r_norm = math.hypot(wx, wy) / 20.0
            dz = 0.0022 * wx - 0.0014 * wy - 0.022 * (r_norm ** 2)
            mz = -25.0 + dz
            return [f"[PRB:{self._sim_mpos[0]:.4f},{self._sim_mpos[1]:.4f},{mz:.4f}:1]", "ok"]
        return ["ok"]

    def abort_probe(self) -> None:
        self.probe_state.aborted = True
        if self.conn_type in ("serial", "wifi"):
            try:
                self._write_raw("!\n")
            except Exception:
                pass

    def start_live_circular_probe(
        self,
        blank_diameter: float,
        cfg: AutoLevelConfig,
        side: str = "obverse",
    ) -> None:
        if self.conn_type == "disconnected":
            raise RuntimeError("Connect to Makera Z1 (USB, Wi-Fi, or Simulator) before probing.")
        if self.probe_state.running:
            raise RuntimeError("A circular probing routine is already running.")

        pts = generate_circular_probe_xy(blank_diameter, cfg)
        self.probe_state = ProbeRunState(
            running=True,
            side=side,
            total_points=len(pts),
            current_index=0,
            measurements=[],
            raw_log=[f"Starting circular probe ({len(pts)} points) on {self.target}..."],
        )

        self._probe_thread = threading.Thread(
            target=self._run_probe_worker,
            args=(pts, cfg),
            daemon=True,
        )
        self._probe_thread.start()

    def _run_probe_worker(self, pts: List[Tuple[float, float]], cfg: AutoLevelConfig) -> None:
        zc = float(cfg.probe_clearance_z)
        z_min = float(cfg.probe_max_depth)
        feed = float(cfg.probe_feed)
        ref_mpos: Optional[Tuple[float, float, float]] = None

        try:
            for init_cmd in ("M370", "G21", "G90", "G17", "G54", "M5", f"G0 Z{zc:.3f}", "M400"):
                if self.probe_state.aborted:
                    raise RuntimeError("Probing aborted by user.")
                resp = self.send_command(init_cmd, timeout=20.0)
                self.probe_state.raw_log.extend(resp)

            for idx, (px, py) in enumerate(pts):
                if self.probe_state.aborted:
                    raise RuntimeError("Probing aborted by user.")
                self.probe_state.current_index = idx + 1

                self.send_command(f"G0 X{px:.4f} Y{py:.4f}", timeout=20.0)
                self.send_command("M400", timeout=20.0)
                prb_lines = self.send_command(f"G38.2 Z{z_min:.3f} F{feed:.1f}", timeout=30.0)
                self.probe_state.raw_log.extend(prb_lines)

                # Extract [PRB:mx,my,mz:1]
                joined = "\n".join(prb_lines)
                m = PRB_REGEX.search(joined)
                if not m:
                    raise RuntimeError(f"No [PRB:...] response received at point {idx + 1} ({px}, {py}).")
                if m.group(4) is not None and int(m.group(4)) == 0:
                    raise RuntimeError(f"Probe failed to contact coin blank at point {idx + 1} ({px}, {py}).")

                mx, my, mz = float(m.group(1)), float(m.group(2)), float(m.group(3))
                if ref_mpos is None:
                    ref_mpos = (mx, my, mz)

                dz = round(mz - ref_mpos[2], 5)
                self.probe_state.measurements.append(ProbePointMeasurement(x=px, y=py, z=dz))

                # Retract cleanly before moving to next circular point
                self.send_command(f"G0 Z{zc:.3f}", timeout=15.0)

            self.send_command(f"G0 X0.0000 Y0.0000 Z{max(zc + 3.0, 6.0):.3f}", timeout=20.0)
            self.probe_state.completed = True
            self.probe_state.raw_log.append("Circular stock auto-leveling probe completed successfully.")
        except Exception as exc:
            self.probe_state.error = str(exc)
            self.probe_state.raw_log.append(f"ERROR: {exc}")
        finally:
            self.probe_state.running = False
