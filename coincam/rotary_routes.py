from __future__ import annotations

import hashlib
import io
import json
import queue
import re
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, ValidationError

from .geometry import decode_image_to_float_array, parse_mesh_bytes, summarize_mesh_bounds
from .kernels import get_backend_info
from .models import ToolDefinition
from .rotary_gcode import export_rotary_gcode
from .rotary_geometry import RotaryGrid, build_rotary_target_grid, pack_rotary_grid_preview
from .rotary_models import RotaryProject, build_default_rotary_project
from .rotary_toolpath import (
    RotaryOperationResult,
    pack_rotary_moves_soa,
    plan_rotary_operation,
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

_MESH_EXTENSIONS = {"stl", "obj"}
_IMAGE_EXTENSIONS = {"png", "tif", "tiff", "jpg", "jpeg", "webp", "bmp"}
_VALID_PRESETS = {"fluted_column", "helical_ring", "knurled_cylinder", "chess_pawn"}


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return slug or "rotary_project"


def _stats_to_dict(stats: Any) -> Dict[str, Any]:
    if stats is None:
        return {}
    if isinstance(stats, dict):
        return dict(stats)
    if hasattr(stats, "model_dump"):
        return stats.model_dump()
    if hasattr(stats, "__dict__"):
        return dict(stats.__dict__)
    return {}


def _extract_cycle_time(res: Any) -> float:
    stats = getattr(res, "stats", None)
    if isinstance(stats, dict):
        return float(stats.get("estimated_time_sec", stats.get("cycle_time_sec", 0.0)) or 0.0)
    if stats is not None:
        val = getattr(stats, "estimated_time_sec", None)
        if val is None:
            val = getattr(stats, "cycle_time_sec", 0.0)
        return float(val or 0.0)
    return 0.0


@dataclass
class CachedRotaryStep:
    op_id: str
    step_sig: str
    result: RotaryOperationResult
    stock_after: np.ndarray
    client_payload: Dict[str, Any]


@dataclass
class RotaryCamCache:
    env_sig: str
    grid: Optional[RotaryGrid] = None
    steps: List[CachedRotaryStep] = field(default_factory=list)


def _compute_rotary_env_sig(project: RotaryProject, source_bytes: Optional[bytes]) -> str:
    src_hash = hashlib.sha256(source_bytes).hexdigest() if source_bytes else ""
    stock = project.stock
    src = project.source
    payload = {
        "v": 1,
        "stock": {
            "diameter": round(float(stock.diameter), 6),
            "length": round(float(stock.length), 6),
            "chuck_margin_x": round(float(stock.chuck_margin_x), 6),
            "tailstock_margin_x": round(float(stock.tailstock_margin_x), 6),
            "rotary_axis": stock.rotary_axis,
            "grid_resolution": round(float(stock.grid_resolution), 6),
            "safe_z": round(float(stock.safe_z), 6),
            "skim_clearance": round(float(stock.skim_clearance), 6),
            "min_core_radius": round(float(stock.min_core_radius), 6),
        },
        "source": {
            "source_type": src.source_type,
            "procedural_preset": src.procedural_preset,
            "relief_depth": round(float(src.relief_depth), 6),
            "wrap_repeats": int(src.wrap_repeats),
            "offset_x": round(float(src.offset_x), 6),
            "angle_offset_deg": round(float(src.angle_offset_deg), 6),
            "scale_x_pct": round(float(src.scale_x_pct), 6),
            "invert": bool(src.invert),
            "smoothing_sigma": round(float(src.smoothing_sigma), 6),
            "mesh_axis": src.mesh_axis,
            "asset_sha256": src_hash,
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _compute_rotary_step_sigs(
    env_sig: str,
    ops: List[Any],
    tools_by_id: Dict[str, ToolDefinition],
) -> List[str]:
    sigs: List[str] = []
    prev_sig = env_sig
    for op in ops:
        tool = tools_by_id[op.tool_id]
        op_payload = {
            "strategy": op.strategy.value if hasattr(op.strategy, "value") else str(op.strategy),
            "stepover": round(float(op.stepover), 6),
            "stepdown": round(float(op.stepdown), 6),
            "stock_to_leave": round(float(op.stock_to_leave), 6),
            "rpm": int(op.rpm),
            "feed_xy": round(float(op.feed_xy), 4),
            "feed_z": round(float(op.feed_z), 4),
            "cut_direction": op.cut_direction,
            "smart_pre_relief": bool(op.smart_pre_relief),
            "rest_threshold": round(float(op.rest_threshold), 6),
            "tool": {
                "tool_type": tool.tool_type.value if hasattr(tool.tool_type, "value") else str(tool.tool_type),
                "diameter": round(float(tool.diameter), 6),
                "tip_diameter": round(float(tool.tip_diameter), 6),
                "included_angle_deg": round(float(tool.included_angle_deg), 6),
                "flute_length": round(float(tool.flute_length), 6),
            },
        }
        op_sig = hashlib.sha256(
            json.dumps(op_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        cur_sig = hashlib.sha256(f"{prev_sig}|{op_sig}".encode("utf-8")).hexdigest()
        sigs.append(cur_sig)
        prev_sig = cur_sig
    return sigs


class RotarySession:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._get_tools_fn: Optional[Callable[[], List[ToolDefinition]]] = None
        self._get_cache_dir_fn: Optional[Callable[[], Optional[Path]]] = None
        self.project: Optional[RotaryProject] = None
        self.source_bytes: Optional[bytes] = None
        self.source_filename: Optional[str] = None
        self.target_grid: Optional[RotaryGrid] = None
        self.cached_results: List[RotaryOperationResult] = []
        self.cam_cache: Optional[RotaryCamCache] = None
        self._cancel_event: Optional[threading.Event] = None
        self._loaded_from_disk: bool = False

    def configure(
        self,
        get_tools: Callable[[], List[ToolDefinition]],
        get_cache_dir: Optional[Callable[[], Optional[Path]]] = None,
    ) -> None:
        with self._lock:
            self._get_tools_fn = get_tools
            self._get_cache_dir_fn = get_cache_dir

    def get_shared_tools(self) -> List[ToolDefinition]:
        fn = self._get_tools_fn
        if fn is None:
            return []
        return fn()

    def _effective_cache_dir(self) -> Optional[Path]:
        fn = self._get_cache_dir_fn
        if fn is None:
            return None
        return fn()

    def _load_from_disk_if_needed(self) -> None:
        if self._loaded_from_disk:
            return
        self._loaded_from_disk = True
        cache_dir = self._effective_cache_dir()
        if cache_dir is None:
            return
        proj_path = cache_dir / "rotary_project.json"
        if proj_path.exists():
            try:
                raw = json.loads(proj_path.read_text(encoding="utf-8-sig"))
                self.project = RotaryProject.model_validate(raw)
            except Exception:
                self.project = None

        meta_path = cache_dir / "rotary_source_meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
                stored_name = meta.get("stored_filename")
                orig_name = meta.get("original_filename")
                if stored_name:
                    src_path = cache_dir / stored_name
                    if src_path.exists():
                        self.source_bytes = src_path.read_bytes()
                        self.source_filename = orig_name or stored_name
            except Exception:
                self.source_bytes = None
                self.source_filename = None

    def get_project(self) -> RotaryProject:
        with self._lock:
            self._load_from_disk_if_needed()
            if self.project is None:
                self.project = build_default_rotary_project(self.get_shared_tools())
            return self.project

    def set_project(self, project: RotaryProject, persist: bool = True) -> RotaryProject:
        with self._lock:
            self._loaded_from_disk = True
            self.project = project
            if persist:
                self._persist_project()
            return self.project

    def _persist_project(self) -> None:
        if self.project is None:
            return
        cache_dir = self._effective_cache_dir()
        if cache_dir is None:
            return
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "rotary_project.json").write_text(
                self.project.model_dump_json(indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    def save_source(self, raw_bytes: bytes, filename: str) -> None:
        with self._lock:
            self.source_bytes = raw_bytes
            self.source_filename = filename
            cache_dir = self._effective_cache_dir()
            if cache_dir is None:
                return
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                for old in cache_dir.glob("rotary_source_*"):
                    try:
                        old.unlink()
                    except OSError:
                        pass
                ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else "bin"
                clean_ext = re.sub(r"[^a-z0-9]", "", ext) or "bin"
                stored_name = f"rotary_source_asset.{clean_ext}"
                (cache_dir / stored_name).write_bytes(raw_bytes)
                meta = {
                    "original_filename": filename,
                    "stored_filename": stored_name,
                }
                (cache_dir / "rotary_source_meta.json").write_text(
                    json.dumps(meta, indent=2), encoding="utf-8"
                )
            except Exception:
                pass

    def clear_source(self) -> None:
        with self._lock:
            self.source_bytes = None
            self.source_filename = None
            cache_dir = self._effective_cache_dir()
            if cache_dir is None:
                return
            for old in cache_dir.glob("rotary_source_*"):
                try:
                    old.unlink()
                except OSError:
                    pass

    def invalidate_results(self) -> None:
        with self._lock:
            self.cached_results = []
            self.cam_cache = None

    def register_cancel_event(self) -> threading.Event:
        ev = threading.Event()
        with self._lock:
            if self._cancel_event is not None:
                self._cancel_event.set()
            self._cancel_event = ev
        return ev

    def clear_cancel_event(self, ev: threading.Event) -> None:
        with self._lock:
            if self._cancel_event is ev:
                self._cancel_event = None

    def is_cancel_owner(self, ev: Optional[threading.Event]) -> bool:
        if ev is None:
            return True
        with self._lock:
            return self._cancel_event is ev

    def is_cancel_active(self, ev: Optional[threading.Event]) -> bool:
        if ev is None:
            return True
        with self._lock:
            return (not ev.is_set()) and (self._cancel_event is ev)

    def cancel_generation(self) -> bool:
        with self._lock:
            if self._cancel_event is not None:
                self._cancel_event.set()
        return True


ROTARY_SESSION = RotarySession()
rotary_router = APIRouter()


def configure_rotary_router(
    get_tools: Callable[[], List[ToolDefinition]],
    get_cache_dir: Optional[Callable[[], Optional[Path]]] = None,
) -> APIRouter:
    ROTARY_SESSION.configure(get_tools=get_tools, get_cache_dir=get_cache_dir)
    return rotary_router


async def _parse_optional_project_body(
    request: Request,
    *,
    require_body: bool = False,
) -> Tuple[RotaryProject, Dict[str, Any]]:
    raw = await request.body()
    if not raw or not raw.strip():
        if require_body:
            raise HTTPException(status_code=422, detail="RotaryProject payload is required.")
        return ROTARY_SESSION.get_project(), {}

    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

    if not isinstance(data, dict):
        raise HTTPException(status_code=422, detail="Expected JSON object.")

    proj_data: Optional[Dict[str, Any]] = None
    if "project" in data and isinstance(data["project"], dict) and "stock" not in data:
        proj_data = data["project"]
    elif "stock" in data or "source" in data or "operations" in data or "post" in data:
        proj_data = data
    elif require_body:
        proj_data = data

    if proj_data is None:
        return ROTARY_SESSION.get_project(), data

    try:
        project = RotaryProject.model_validate(proj_data)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc

    return project, data


def _build_and_cache_target_grid(project: RotaryProject) -> RotaryGrid:
    with ROTARY_SESSION._lock:
        raw_bytes = ROTARY_SESSION.source_bytes
        src_fname = ROTARY_SESSION.source_filename or project.source.source_filename
    grid = build_rotary_target_grid(project, raw_bytes=raw_bytes, filename=src_fname)
    with ROTARY_SESSION._lock:
        ROTARY_SESSION.target_grid = grid
    return grid


def _run_rotary_generation_sync(project: RotaryProject) -> List[RotaryOperationResult]:
    tools = ROTARY_SESSION.get_shared_tools()
    tools_by_id = {t.id: t for t in tools}
    enabled_ops = [op for op in project.operations if op.enabled]
    if not enabled_ops:
        return []

    for op in enabled_ops:
        if op.tool_id not in tools_by_id:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown tool_id '{op.tool_id}' in rotary operation '{op.name}'.",
            )

    grid = _build_and_cache_target_grid(project)
    virtual_stock = np.full(grid.radii.shape, float(grid.stock_radius), dtype=np.float32)
    results: List[RotaryOperationResult] = []
    for op in enabled_ops:
        tool = tools_by_id[op.tool_id]
        res = plan_rotary_operation(
            op=op,
            tool=tool,
            grid=grid,
            virtual_stock=virtual_stock,
            stock_setup=project.stock,
        )
        virtual_stock = res.stock_after.copy()
        results.append(res)

    with ROTARY_SESSION._lock:
        ROTARY_SESSION.cached_results = results
    return results


@rotary_router.get("/rotary")
@rotary_router.get("/rotary/", include_in_schema=False)
def serve_rotary_page() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "rotary.html"))


@rotary_router.get("/api/rotary/backend-info")
def get_rotary_backend_info() -> Dict[str, Any]:
    return get_backend_info()


@rotary_router.get("/api/rotary/project")
def get_rotary_project() -> Dict[str, Any]:
    project = ROTARY_SESSION.get_project()
    return {
        "project": project.model_dump(),
        "backend": get_backend_info(),
    }


@rotary_router.post("/api/rotary/project")
async def update_rotary_project(request: Request) -> Dict[str, Any]:
    project, _ = await _parse_optional_project_body(request, require_body=True)
    ROTARY_SESSION.set_project(project, persist=True)
    return {"project": project.model_dump()}


@rotary_router.post("/api/rotary/preview")
async def rotary_preview(request: Request) -> Dict[str, Any]:
    project, _ = await _parse_optional_project_body(request, require_body=False)
    ROTARY_SESSION.set_project(project, persist=True)
    grid = _build_and_cache_target_grid(project)
    return {
        "grid": pack_rotary_grid_preview(grid),
        "backend": get_backend_info(),
    }


@rotary_router.post("/api/rotary/upload-source")
async def rotary_upload_source(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    fname = file.filename or "rotary_source.stl"
    ext = fname.lower().rsplit(".", 1)[-1] if "." in fname else ""

    if ext in _MESH_EXTENSIONS:
        try:
            tris = parse_mesh_bytes(raw, fname)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse 3D mesh: {exc}") from exc
        source_type = "mesh"
        info_str = summarize_mesh_bounds(tris)
    elif ext in _IMAGE_EXTENSIONS:
        try:
            img = decode_image_to_float_array(raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode heightmap image: {exc}") from exc
        source_type = "heightmap"
        ih, iw = img.shape
        info_str = f"{iw}×{ih} px heightmap"
    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload .stl, .obj, .png, .tif/.tiff, .jpg/.jpeg, or .webp.",
        )

    ROTARY_SESSION.save_source(raw, fname)
    with ROTARY_SESSION._lock:
        project = ROTARY_SESSION.get_project()
        project.source.source_type = source_type
        project.source.source_filename = fname
        project.source.mesh_info = info_str
        ROTARY_SESSION.set_project(project, persist=True)
        ROTARY_SESSION.invalidate_results()

    grid = _build_and_cache_target_grid(project)
    return {
        "filename": fname,
        "source_type": source_type,
        "info": info_str,
        "project": project.model_dump(),
        "grid": pack_rotary_grid_preview(grid),
    }


class ResetProceduralRequest(BaseModel):
    preset: str = "fluted_column"


@rotary_router.post("/api/rotary/reset-procedural")
def rotary_reset_procedural(req: Optional[ResetProceduralRequest] = None) -> Dict[str, Any]:
    with ROTARY_SESSION._lock:
        project = ROTARY_SESSION.get_project()
        preset = req.preset if (req is not None and req.preset) else project.source.procedural_preset
        if preset not in _VALID_PRESETS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid procedural preset '{preset}'. Expected one of {sorted(_VALID_PRESETS)}.",
            )
        ROTARY_SESSION.clear_source()
        project.source.source_type = "procedural"
        project.source.procedural_preset = preset
        project.source.source_filename = None
        project.source.mesh_info = None
        ROTARY_SESSION.set_project(project, persist=True)
        ROTARY_SESSION.invalidate_results()

    grid = _build_and_cache_target_grid(project)
    return {
        "project": project.model_dump(),
        "grid": pack_rotary_grid_preview(grid),
    }


@rotary_router.post("/api/rotary/generate-toolpaths/cancel")
def rotary_cancel_generation() -> Dict[str, bool]:
    ROTARY_SESSION.cancel_generation()
    return {"cancelled": True}


@rotary_router.post("/api/rotary/generate-toolpaths-stream")
async def rotary_generate_toolpaths_stream(request: Request) -> StreamingResponse:
    project, raw_data = await _parse_optional_project_body(request, require_body=False)
    ROTARY_SESSION.set_project(project, persist=True)

    force_regenerate = bool(raw_data.get("force_regenerate", False)) if isinstance(raw_data, dict) else False
    up_to_op_id = raw_data.get("up_to_op_id") if isinstance(raw_data, dict) else None
    force_target_op = bool(raw_data.get("force_target_op", False)) if isinstance(raw_data, dict) else False

    tools = ROTARY_SESSION.get_shared_tools()
    tools_by_id = {t.id: t for t in tools}
    enabled_ops = [op for op in project.operations if op.enabled]

    if up_to_op_id is not None:
        target_idx = next(
            (i for i, op in enumerate(enabled_ops) if op.id == up_to_op_id),
            None,
        )
        if target_idx is None:
            raise HTTPException(
                status_code=400,
                detail=f"Enabled rotary operation '{up_to_op_id}' not found.",
            )
        run_ops = enabled_ops[: target_idx + 1]
    else:
        run_ops = enabled_ops

    for op in run_ops:
        if op.tool_id not in tools_by_id:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown tool_id '{op.tool_id}' in rotary operation '{op.name}'.",
            )

    if force_regenerate:
        ROTARY_SESSION.invalidate_results()

    cancel_event = ROTARY_SESSION.register_cancel_event()
    ev_queue: queue.Queue[Optional[Dict[str, Any]]] = queue.Queue()

    def _worker() -> None:
        t0 = time.perf_counter()
        computed_cycle_time_sec = 0.0
        results: List[RotaryOperationResult] = []
        reused_op_ids: List[str] = []
        computed_op_ids: List[str] = []
        try:
            with ROTARY_SESSION._lock:
                raw_bytes = ROTARY_SESSION.source_bytes
                existing_cache = ROTARY_SESSION.cam_cache

            env_sig = _compute_rotary_env_sig(project, raw_bytes)
            if existing_cache is None or existing_cache.env_sig != env_sig:
                cache = RotaryCamCache(env_sig=env_sig)
                with ROTARY_SESSION._lock:
                    ROTARY_SESSION.cam_cache = cache
            else:
                cache = existing_cache

            step_sigs = _compute_rotary_step_sigs(env_sig, run_ops, tools_by_id)

            if cache.grid is None:
                ev_queue.put(
                    {
                        "event": "progress",
                        "pct": 2.0,
                        "message": "Building cylindrical relief surface...",
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                        "computed_cycle_time_sec": 0.0,
                    }
                )
                if cancel_event.is_set():
                    ev_queue.put({"event": "cancelled", "message": "Generation cancelled"})
                    return
                cache.grid = _build_and_cache_target_grid(project)

            grid = cache.grid
            total_ops = len(run_ops)
            if total_ops == 0:
                with ROTARY_SESSION._lock:
                    ROTARY_SESSION.cached_results = []
                    cache.steps = []
                ev_queue.put(
                    {
                        "event": "done",
                        "total_cycle_time_sec": 0.0,
                        "ops_count": 0,
                        "reused_op_ids": [],
                        "computed_op_ids": [],
                        "backend": get_backend_info(),
                    }
                )
                return

            # Longest matching upstream cache prefix
            with ROTARY_SESSION._lock:
                existing_steps = list(cache.steps)

            prefix_len = 0
            if not force_regenerate:
                for i, op in enumerate(run_ops):
                    if force_target_op and up_to_op_id is not None and op.id == up_to_op_id:
                        break
                    if i >= len(existing_steps) or existing_steps[i].step_sig != step_sigs[i]:
                        break
                    prefix_len += 1

            local_steps: List[CachedRotaryStep] = list(existing_steps[:prefix_len])
            with ROTARY_SESSION._lock:
                if not ROTARY_SESSION.is_cancel_active(cancel_event):
                    ev_queue.put({"event": "cancelled", "message": "Generation cancelled"})
                    return
                cache.steps = list(local_steps)
                ROTARY_SESSION.cam_cache = cache

            # Emit cached prefix passes instantly
            for idx in range(prefix_len):
                op = run_ops[idx]
                tool = tools_by_id[op.tool_id]
                step = local_steps[idx]
                results.append(step.result)
                reused_op_ids.append(op.id)
                computed_cycle_time_sec += _extract_cycle_time(step.result)

                payload = dict(step.client_payload)
                payload["op_id"] = op.id
                payload["op_name"] = op.name
                payload["tool_name"] = tool.name
                payload["cached"] = True
                ev_queue.put(payload)

                pct_done = 5.0 + (90.0 * (idx + 1) / total_ops)
                ev_queue.put(
                    {
                        "event": "progress",
                        "pct": round(pct_done, 1),
                        "message": f"Reused cached Op {idx + 1}/{total_ops}: {op.name}",
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                        "computed_cycle_time_sec": round(computed_cycle_time_sec, 2),
                    }
                )

            if prefix_len > 0:
                virtual_stock = local_steps[prefix_len - 1].stock_after.copy()
            else:
                virtual_stock = np.full(grid.radii.shape, float(grid.stock_radius), dtype=np.float32)

            def _commit_rotary_if_user_cancelled() -> None:
                with ROTARY_SESSION._lock:
                    if ROTARY_SESSION.is_cancel_owner(cancel_event):
                        cache.steps = list(local_steps)
                        ROTARY_SESSION.cam_cache = cache
                        ROTARY_SESSION.cached_results = list(results)

            # Compute remaining uncached / downstream passes
            for idx in range(prefix_len, total_ops):
                op = run_ops[idx]
                if not ROTARY_SESSION.is_cancel_active(cancel_event):
                    _commit_rotary_if_user_cancelled()
                    ev_queue.put({"event": "cancelled", "message": "Generation cancelled"})
                    return

                tool = tools_by_id[op.tool_id]
                base_pct = 5.0 + (90.0 * idx / total_ops)
                span_pct = 90.0 / total_ops

                ev_queue.put(
                    {
                        "event": "progress",
                        "pct": round(base_pct, 1),
                        "message": f"Op {idx + 1}/{total_ops}: {op.name} ({tool.name})...",
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                        "computed_cycle_time_sec": round(computed_cycle_time_sec, 2),
                    }
                )

                def _make_progress_cb(op_base: float, op_span: float, op_title: str):
                    def _cb(pct_val: float, msg: str = "") -> None:
                        v = float(pct_val)
                        f = max(0.0, min(1.0, (v / 100.0) if v > 1.0 else v))
                        ev_queue.put(
                            {
                                "event": "progress",
                                "pct": round(op_base + op_span * f, 1),
                                "message": msg or f"{op_title} ({int(round(f * 100))}%)...",
                                "elapsed_sec": round(time.perf_counter() - t0, 2),
                                "computed_cycle_time_sec": round(computed_cycle_time_sec, 2),
                            }
                        )

                    return _cb

                res = plan_rotary_operation(
                    op=op,
                    tool=tool,
                    grid=grid,
                    virtual_stock=virtual_stock,
                    stock_setup=project.stock,
                    progress_cb=_make_progress_cb(base_pct, span_pct, op.name),
                    cancel_event=cancel_event,
                )

                if not ROTARY_SESSION.is_cancel_active(cancel_event):
                    _commit_rotary_if_user_cancelled()
                    ev_queue.put({"event": "cancelled", "message": "Generation cancelled"})
                    return

                virtual_stock = res.stock_after.copy()
                results.append(res)
                computed_op_ids.append(op.id)
                computed_cycle_time_sec += _extract_cycle_time(res)
                rest_delta = (
                    res.rest_delta
                    if getattr(res, "rest_delta", None) is not None
                    else np.maximum(0.0, virtual_stock - grid.radii).astype(np.float32)
                )

                client_payload = {
                    "event": "op_result",
                    "op_id": op.id,
                    "op_name": op.name,
                    "strategy": op.strategy.value,
                    "tool_name": tool.name,
                    "cached": False,
                    "stats": _stats_to_dict(res.stats),
                    "stock_grid": pack_rotary_grid_preview(
                        grid,
                        radii_override=virtual_stock,
                        rest_delta=rest_delta,
                    ),
                    "moves": pack_rotary_moves_soa(res.moves),
                }
                new_step = CachedRotaryStep(
                    op_id=op.id,
                    step_sig=step_sigs[idx],
                    result=res,
                    stock_after=virtual_stock.copy(),
                    client_payload=client_payload,
                )
                for s_idx, existing in enumerate(local_steps):
                    if existing.op_id == op.id:
                        local_steps[s_idx] = new_step
                        break
                else:
                    local_steps.append(new_step)

                with ROTARY_SESSION._lock:
                    if not ROTARY_SESSION.is_cancel_active(cancel_event):
                        _commit_rotary_if_user_cancelled()
                        ev_queue.put({"event": "cancelled", "message": "Generation cancelled"})
                        return
                    cache.steps = list(local_steps)
                    ROTARY_SESSION.cam_cache = cache

                ev_queue.put(client_payload)

                ev_queue.put(
                    {
                        "event": "progress",
                        "pct": round(base_pct + span_pct, 1),
                        "message": f"Finished Op {idx + 1}/{total_ops}: {op.name}",
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                        "computed_cycle_time_sec": round(computed_cycle_time_sec, 2),
                    }
                )

            with ROTARY_SESSION._lock:
                if not ROTARY_SESSION.is_cancel_active(cancel_event):
                    _commit_rotary_if_user_cancelled()
                    ev_queue.put({"event": "cancelled", "message": "Generation cancelled"})
                    return
                cache.steps = list(local_steps)
                ROTARY_SESSION.cached_results = list(results)
                ROTARY_SESSION.cam_cache = cache

            ev_queue.put(
                {
                    "event": "done",
                    "total_cycle_time_sec": round(computed_cycle_time_sec, 2),
                    "ops_count": len(results),
                    "reused_op_ids": list(reused_op_ids),
                    "computed_op_ids": list(computed_op_ids),
                    "backend": get_backend_info(),
                }
            )
        except InterruptedError:
            with ROTARY_SESSION._lock:
                if ROTARY_SESSION.is_cancel_owner(cancel_event):
                    ROTARY_SESSION.cached_results = list(results)
            ev_queue.put({"event": "cancelled", "message": "Generation cancelled"})
        except HTTPException as exc:
            ev_queue.put({"event": "error", "detail": str(exc.detail)})
        except Exception as exc:
            ev_queue.put({"event": "error", "detail": str(exc)})
        finally:
            ROTARY_SESSION.clear_cancel_event(cancel_event)
            ev_queue.put(None)

    worker_thread = threading.Thread(
        target=_worker,
        name="coincam-rotary-gen",
        daemon=True,
    )
    worker_thread.start()

    def _ndjson_stream() -> Iterator[bytes]:
        try:
            while True:
                evt = ev_queue.get()
                if evt is None:
                    break
                yield (json.dumps(evt) + "\n").encode("utf-8")
        finally:
            cancel_event.set()
            ROTARY_SESSION.clear_cancel_event(cancel_event)

    return StreamingResponse(
        _ndjson_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _export_rotary_files(
    project: RotaryProject,
    *,
    only_cached: bool = False,
    selected_op_ids: Optional[List[str]] = None,
    z_offset: float = 0.0,
) -> Tuple[Dict[str, str], str]:
    with ROTARY_SESSION._lock:
        raw_results = list(ROTARY_SESSION.cached_results)

    # Defensive deduplication by op_id (keep latest entry per op_id while preserving order)
    op_results: List[RotaryOperationResult] = []
    seen_op_idx: Dict[str, int] = {}
    for r in raw_results:
        prev_idx = seen_op_idx.get(r.op_id)
        if prev_idx is not None:
            op_results[prev_idx] = r
        else:
            seen_op_idx[r.op_id] = len(op_results)
            op_results.append(r)

    if not op_results:
        if only_cached or selected_op_ids is not None:
            raise HTTPException(
                status_code=400,
                detail="No computed rotary toolpaths in cache. Generate toolpaths first.",
            )
        op_results = _run_rotary_generation_sync(project)
        if not op_results:
            raise HTTPException(
                status_code=400,
                detail="No enabled rotary operations with toolpaths to export.",
            )

    tools_by_id = {t.id: t for t in ROTARY_SESSION.get_shared_tools()}
    gcode_map = export_rotary_gcode(
        project,
        op_results,
        tools_by_id,
        z_offset=z_offset,
        selected_op_ids=selected_op_ids,
    )
    if not gcode_map:
        raise HTTPException(status_code=400, detail="No rotary G-code files generated.")

    sel_set = set(selected_op_ids) if selected_op_ids is not None else None
    exported_results = [
        r for r in op_results if sel_set is None or r.op_id in sel_set
    ]
    total_lines = sum(len(content.splitlines()) for content in gcode_map.values())
    total_sec = sum(_extract_cycle_time(r) for r in exported_results)
    z_off_note = f", Z-offset: {z_offset:+.3f}mm" if abs(z_offset) > 1e-6 else ""
    summary = (
        f"{len(gcode_map)} file(s), {len(exported_results)} op(s), "
        f"{total_lines:,} lines, est. {total_sec:.1f}s "
        f"({project.post.feed_mode}, Z-origin: {project.stock.z_origin}{z_off_note})"
    )
    return gcode_map, summary


@rotary_router.post("/api/rotary/export-gcode")
async def rotary_export_gcode(request: Request) -> Dict[str, Any]:
    project, raw_data = await _parse_optional_project_body(request, require_body=False)
    if raw_data:
        ROTARY_SESSION.set_project(project, persist=True)
    only_cached = bool(raw_data.get("only_cached", False)) if isinstance(raw_data, dict) else False
    selected_op_ids = raw_data.get("selected_op_ids") if isinstance(raw_data, dict) else None
    z_offset = float(raw_data.get("z_offset", 0.0) or 0.0) if isinstance(raw_data, dict) else 0.0
    gcode_map, summary = _export_rotary_files(
        project,
        only_cached=only_cached,
        selected_op_ids=selected_op_ids,
        z_offset=z_offset,
    )
    return {
        "files": [
            {
                "filename": fname,
                "content": content,
                "line_count": len(content.splitlines()),
            }
            for fname, content in gcode_map.items()
        ],
        "summary": summary,
    }


@rotary_router.post("/api/rotary/download-gcode")
async def rotary_download_gcode(request: Request) -> Response:
    project, raw_data = await _parse_optional_project_body(request, require_body=False)
    if raw_data:
        ROTARY_SESSION.set_project(project, persist=True)
    only_cached = bool(raw_data.get("only_cached", False)) if isinstance(raw_data, dict) else False
    selected_op_ids = raw_data.get("selected_op_ids") if isinstance(raw_data, dict) else None
    z_offset = float(raw_data.get("z_offset", 0.0) or 0.0) if isinstance(raw_data, dict) else 0.0
    gcode_map, _ = _export_rotary_files(
        project,
        only_cached=only_cached,
        selected_op_ids=selected_op_ids,
        z_offset=z_offset,
    )

    items = list(gcode_map.items())
    if len(items) == 1:
        fname, content = items[0]
        return Response(
            content=content.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, content in items:
            zf.writestr(fname, content)
    buf.seek(0)
    zip_name = f"{_slugify(project.name)}_rotary_nc.zip"
    return Response(
        content=buf.read(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{zip_name}"'},
    )


@rotary_router.post("/api/rotary/project/export")
async def export_rotary_project_bundle(
    request: Request,
    fmt: str = Query(default="json", pattern="^(json|zip)$"),
) -> Response:
    project, raw_data = await _parse_optional_project_body(request, require_body=False)
    if raw_data:
        ROTARY_SESSION.set_project(project, persist=True)
    slug = _slugify(project.name)
    proj_json = project.model_dump_json(indent=2)

    if fmt == "json":
        return Response(
            content=proj_json.encode("utf-8"),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{slug}_rotary.json"'},
        )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("rotary_project.json", proj_json)
        with ROTARY_SESSION._lock:
            raw_bytes = ROTARY_SESSION.source_bytes
            src_name = ROTARY_SESSION.source_filename or project.source.source_filename
        if raw_bytes and src_name:
            safe_name = Path(src_name).name
            zf.writestr(f"assets/{safe_name}", raw_bytes)
    buf.seek(0)
    return Response(
        content=buf.read(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{slug}_rotary.zip"'},
    )


@rotary_router.post("/api/rotary/project/import")
async def import_rotary_project_bundle(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded project file is empty.")

    filename = (file.filename or "rotary_project.json").strip()
    lower = filename.lower()
    restored_source = False

    if lower.endswith(".zip") or raw_bytes[:2] == b"PK":
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
                names = zf.namelist()
                proj_member = next(
                    (n for n in names if n.lower().endswith("rotary_project.json") or n.lower().endswith(".json")),
                    None,
                )
                if not proj_member:
                    raise HTTPException(status_code=400, detail="ZIP bundle missing rotary_project.json.")
                proj_raw = json.loads(zf.read(proj_member).decode("utf-8-sig"))
                project = RotaryProject.model_validate(proj_raw)

                asset_members = [n for n in names if n.startswith("assets/") and not n.endswith("/")]
                if asset_members:
                    asset_member = asset_members[0]
                    asset_bytes = zf.read(asset_member)
                    asset_name = Path(asset_member).name
                    ROTARY_SESSION.save_source(asset_bytes, asset_name)
                    project.source.source_filename = asset_name
                    restored_source = True
                elif project.source.source_type == "procedural":
                    ROTARY_SESSION.clear_source()
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to import rotary ZIP: {exc}") from exc
    else:
        try:
            proj_raw = json.loads(raw_bytes.decode("utf-8-sig"))
            project = RotaryProject.model_validate(proj_raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid rotary project JSON: {exc}") from exc
        if project.source.source_type == "procedural":
            ROTARY_SESSION.clear_source()

    ROTARY_SESSION.set_project(project, persist=True)
    ROTARY_SESSION.invalidate_results()
    grid = _build_and_cache_target_grid(project)
    return {
        "project": project.model_dump(),
        "grid": pack_rotary_grid_preview(grid),
        "restored_source": restored_source,
    }
