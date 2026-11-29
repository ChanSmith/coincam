from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from .models import ToolDefinition
from .rotary_models import (
    RotaryOperationParams,
    RotaryPostConfig,
    RotaryProject,
    RotaryStockSetup,
)
from .rotary_toolpath import (
    ROLE_PLUNGE,
    ROLE_RAPID,
    RotaryMove,
    RotaryOperationResult,
)


def _slugify(text: str) -> str:
    keep = [c.lower() if c.isalnum() else "_" for c in (text or "").strip()]
    s = "".join(keep)
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_") or "rotary_job"


def _to_work_z(r_centerline: float, stock: RotaryStockSetup, z_offset: float = 0.0) -> float:
    """Convert centerline radial Z (mm) to work Z coordinate based on `stock.z_origin` plus optional export Z offset."""
    base = float(r_centerline) - 0.5 * float(stock.diameter) if stock.z_origin == "surface" else float(r_centerline)
    return base + float(z_offset)


def _to_work_a(a_deg: float, post: RotaryPostConfig) -> float:
    a_val = float(a_deg) * float(post.a_axis_direction)
    if not post.continuous_a:
        a_val = a_val % 360.0
    return a_val


def _emit_header(
    project: RotaryProject,
    title: str,
    tools_used: List[ToolDefinition],
    z_offset: float = 0.0,
) -> List[str]:
    stock = project.stock
    post = project.post
    lines = [
        f"; Program  : {title}",
        "; Generator: CoinCAM 4-Axis Rotary CAM for Makera Z1 (Smoothieware)",
        f"; Stock    : Cylinder D={stock.diameter:.2f}mm, L={stock.length:.2f}mm, Material={stock.material_preset}",
        f"; Axis     : Rotary A along {stock.rotary_axis} | Z-Origin={stock.z_origin} | FeedMode={post.feed_mode}",
    ]
    if abs(float(z_offset)) > 1e-6:
        lines.append(f"; Z-Offset : {float(z_offset):+.4f}mm (export shift)")
    seen: set[int] = set()
    for t in tools_used:
        if t.tool_number not in seen:
            seen.add(t.tool_number)
            lines.append(
                f"; Tool T{int(t.tool_number):02d} : {t.name} (D={t.diameter:.3f}mm, {t.tool_type.value})"
            )
    lines.extend([
        "",
        "G21 G90 G17",
        "G94",
    ])
    return lines


def _emit_footer(
    stock: RotaryStockSetup,
    post: RotaryPostConfig,
    in_g93: bool,
) -> List[str]:
    safe_z_work = _to_work_z(0.5 * float(stock.diameter) + float(stock.safe_z), stock)
    lines: List[str] = []
    if in_g93:
        lines.append("G94")
    lines.append(f"G0 Z{safe_z_work:.4f}")
    lines.append("M5")
    if post.air_assist:
        lines.append("M9")
    if post.return_g28:
        lines.append("G28")
    lines.append("M30")
    return lines


def _emit_operation_block(
    lines: List[str],
    op: RotaryOperationParams,
    tool: ToolDefinition,
    moves: List[RotaryMove],
    stock: RotaryStockSetup,
    post: RotaryPostConfig,
    *,
    prev_tool_num: Optional[int],
    is_first_op: bool,
    in_g93: bool,
    z_offset: float = 0.0,
) -> Tuple[int, bool]:
    """Emit a single 4-axis operation block, returning `(active_tool_number, in_g93)`."""
    stock_r = 0.5 * float(stock.diameter)
    safe_z_work = _to_work_z(stock_r + float(stock.safe_z), stock, max(0.0, float(z_offset)))

    lines.append("")
    lines.append(f"; === Operation: {op.name} ({op.strategy.value}) ===")
    lines.append(
        f"; Tool: T{int(tool.tool_number)} {tool.name} | RPM={int(op.rpm)} | "
        f"Feed={op.feed_xy:.1f}mm/min | Plunge={op.feed_z:.1f}mm/min"
    )

    if in_g93:
        lines.append("G94")
        in_g93 = False

    need_tool_change = is_first_op or (prev_tool_num != int(tool.tool_number))
    if need_tool_change:
        if not is_first_op:
            lines.append(f"G0 Z{safe_z_work:.4f}")
            lines.append("M5")
        lines.append(f"T{int(tool.tool_number)} M6")

    if post.air_assist and is_first_op:
        lines.append("M7")

    # Position to safe Z and initial X/Y0/A before starting spindle
    first_mv = moves[0]
    init_x = float(first_mv.x)
    init_a = _to_work_a(first_mv.a, post)

    lines.append(f"G0 Z{safe_z_work:.4f}")
    lines.append(f"G0 X{init_x:.4f} Y0.000 Z{safe_z_work:.4f} A{init_a:.3f}")
    lines.append(f"M3 S{int(op.rpm)}")
    if float(post.spindle_warmup_sec) > 0.05:
        lines.append(f"G4 P{float(post.spindle_warmup_sec):.1f}")

    cur_x = init_x
    cur_z = safe_z_work
    cur_a = init_a
    cur_r_cl = stock_r + float(stock.safe_z)
    active_feed: Optional[float] = None
    use_g93 = post.feed_mode == "g93_inverse_time"

    for mv in moves:
        nx = float(mv.x)
        nz = _to_work_z(mv.z, stock, z_offset)
        na = _to_work_a(mv.a, post)
        nr_cl = float(mv.z)

        has_x = abs(nx - cur_x) > 1e-5
        has_z = abs(nz - cur_z) > 1e-5
        has_a = abs(na - cur_a) > 1e-4

        if not (has_x or has_z or has_a):
            continue

        if mv.role == ROLE_RAPID:
            if in_g93:
                lines.append("G94")
                in_g93 = False
            active_feed = None

            # Safe retract-first / approach-second ordering on simultaneous Z + XA rapids
            if (has_x or has_a) and has_z:
                xa_parts = ["G0"]
                if has_x:
                    xa_parts.append(f"X{nx:.4f}")
                if has_a:
                    xa_parts.append(f"A{na:.3f}")
                if nz > cur_z + 1e-5:
                    lines.append(f"G0 Z{nz:.4f}")
                    lines.append(" ".join(xa_parts))
                else:
                    lines.append(" ".join(xa_parts))
                    lines.append(f"G0 Z{nz:.4f}")
            else:
                parts = ["G0"]
                if has_x:
                    parts.append(f"X{nx:.4f}")
                if has_z:
                    parts.append(f"Z{nz:.4f}")
                if has_a:
                    parts.append(f"A{na:.3f}")
                lines.append(" ".join(parts))

            cur_x, cur_z, cur_a, cur_r_cl = nx, nz, na, nr_cl
            continue

        # Cutting / plunge / pre-relief G1 move
        dx = nx - cur_x
        dz = nz - cur_z
        da_deg = na - cur_a
        da_rad = math.radians(da_deg)
        r_mid = max(1.0, 0.5 * (cur_r_cl + nr_cl))

        d_phys = math.sqrt(dx * dx + dz * dz + (r_mid * da_rad) ** 2)
        target_feed = float(op.feed_z) if mv.role == ROLE_PLUNGE else float(op.feed_xy)
        target_feed = max(10.0, target_feed)

        parts = ["G1"]
        if has_x:
            parts.append(f"X{nx:.4f}")
        if has_z:
            parts.append(f"Z{nz:.4f}")
        if has_a:
            parts.append(f"A{na:.3f}")

        if use_g93:
            if not in_g93:
                lines.append("G93")
                in_g93 = True
            # dt in seconds = (d_phys / target_feed) * 60.0 -> F = 60 / dt = target_feed / d_phys
            dt_sec = max(1e-3, (d_phys / target_feed) * 60.0)
            f_inv = min(9999.0, max(0.1, 60.0 / dt_sec))
            parts.append(f"F{f_inv:.2f}")
            active_feed = None
        else:
            if in_g93:
                lines.append("G94")
                in_g93 = False
            if abs(da_deg) > 1e-4 and d_phys > 1e-6:
                d_ctrl = math.sqrt(dx * dx + dz * dz + da_deg * da_deg)
                f_cmd = target_feed * (d_ctrl / d_phys)
                f_cmd = min(36000.0, max(10.0, f_cmd))
            else:
                f_cmd = target_feed
            if active_feed is None or abs(f_cmd - active_feed) > 0.5:
                parts.append(f"F{f_cmd:.1f}")
                active_feed = f_cmd

        lines.append(" ".join(parts))
        cur_x, cur_z, cur_a, cur_r_cl = nx, nz, na, nr_cl

    if in_g93:
        lines.append("G94")
        in_g93 = False
    if cur_z < safe_z_work - 1e-4:
        lines.append(f"G0 Z{safe_z_work:.4f}")

    return int(tool.tool_number), in_g93


def export_rotary_gcode(
    project: RotaryProject,
    op_results: List[RotaryOperationResult],
    tools_by_id: Dict[str, ToolDefinition],
    *,
    z_offset: float = 0.0,
    selected_op_ids: Optional[List[str]] = None,
) -> Dict[str, str]:
    """
    Post-process computed 4th-axis `op_results` into Makera Z1 / Smoothieware `.nc` G-code.
    Returns a dictionary mapping `filename -> G-code text`.
    Supports:
      - `tool_change_mode`: `'m6_combined'` (single multi-tool file) or `'separate_files'`
      - `feed_mode`: `'g94_scaled'` or `'g93_inverse_time'`
      - `z_origin`: `'centerline'` or `'surface'`
      - `a_axis_direction`: `+1` or `-1`
      - `z_offset`: optional export-time Z shift (mm) without regenerating toolpaths
      - `selected_op_ids`: optional explicit subset of operation IDs to export
    """
    op_map: Dict[str, RotaryOperationParams] = {op.id: op for op in project.operations}
    selected_set = set(selected_op_ids) if selected_op_ids is not None else None
    blocks: List[Tuple[RotaryOperationParams, ToolDefinition, List[RotaryMove]]] = []

    for res in op_results:
        if selected_set is not None and res.op_id not in selected_set:
            continue
        op = op_map.get(res.op_id)
        if op is None or not res.moves:
            continue
        if selected_set is None and not op.enabled:
            continue
        tool = tools_by_id.get(op.tool_id)
        if tool is None:
            continue
        blocks.append((op, tool, res.moves))

    if not blocks:
        return {}

    base_slug = _slugify(project.name)
    stock = project.stock
    post = project.post
    files: Dict[str, str] = {}

    if post.tool_change_mode == "separate_files":
        for idx, (op, tool, moves) in enumerate(blocks, start=1):
            op_slug = _slugify(op.name)
            fname = f"{base_slug}_op{idx:02d}_T{int(tool.tool_number)}_{op_slug}.nc"
            lines = _emit_header(project, f"{project.name} - {op.name}", [tool], z_offset=z_offset)
            _, in_g93 = _emit_operation_block(
                lines,
                op,
                tool,
                moves,
                stock,
                post,
                prev_tool_num=None,
                is_first_op=True,
                in_g93=False,
                z_offset=z_offset,
            )
            lines.extend(_emit_footer(stock, post, in_g93))
            files[fname] = "\n".join(lines) + "\n"
        return files

    # Combined multi-tool M6 file
    fname = f"{base_slug}_rotary.nc"
    lines = _emit_header(project, project.name, [t for _, t, _ in blocks], z_offset=z_offset)
    prev_tool_num: Optional[int] = None
    in_g93 = False
    for idx, (op, tool, moves) in enumerate(blocks):
        prev_tool_num, in_g93 = _emit_operation_block(
            lines,
            op,
            tool,
            moves,
            stock,
            post,
            prev_tool_num=prev_tool_num,
            is_first_op=(idx == 0),
            in_g93=in_g93,
            z_offset=z_offset,
        )
    lines.extend(_emit_footer(stock, post, in_g93))
    files[fname] = "\n".join(lines) + "\n"
    return files
