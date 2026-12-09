from __future__ import annotations

import base64
import io
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from PIL import Image, PngImagePlugin

from .autolevel import (
    ThinPlateSplineSurface,
    build_z_probe_gcode_lines,
    compute_inscribed_g32,
    warp_toolpath_moves,
)
from .models import (
    AutoLevelConfig,
    AutoLevelMode,
    BlankSetup,
    CoinProject,
    OperationParams,
    PostProcessorConfig,
    StrategyType,
    ToolCategory,
    ToolDefinition,
    ToolType,
)
from .toolpath import (
    CHAIN_ROLE_CHAMFER,
    CHAIN_ROLE_FACE,
    CHAIN_ROLE_FINISH,
    CHAIN_ROLE_PRE_RELIEF,
    CHAIN_ROLE_REST_DETAIL,
    CHAIN_ROLE_ROUGH_LAYER,
    MOVE_KIND_CUT,
    MOVE_KIND_PLUNGE,
    MOVE_KIND_RAPID,
    MOVE_KIND_SKIM,
    OperationResult,
    OperationStats,
    ToolpathMove,
    _CHAIN_ROLE_TO_CODE,
)


THUMBNAIL_SIZE: Tuple[int, int] = (800, 600)
THUMBNAIL_BG_RGBA: Tuple[int, int, int, int] = (17, 21, 29, 255)  # #11151d

_MATERIAL_METALLIC_RGB: Dict[str, Tuple[float, float, float]] = {
    "brass": (218.0, 181.0, 92.0),
    "copper": (206.0, 126.0, 90.0),
    "aluminum": (200.0, 207.0, 216.0),
    "aluminium": (200.0, 207.0, 216.0),
    "silver": (214.0, 219.0, 226.0),
    "gold": (232.0, 194.0, 78.0),
}


@dataclass
class GeneratedGcodeFile:
    filename: str
    content: str
    line_count: int
    auto_level_summary: str
    tag_bytes_delta: int = 0


def _slugify(text: str) -> str:
    keep = [c.lower() if c.isalnum() else "_" for c in text.strip()]
    s = "".join(keep)
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_") or "coin_job"


def _fmt_mkr_num(val: float) -> str:
    """Format floating-point metadata cleanly without trailing zeros like Makera Studio."""
    v = round(float(val), 4)
    if abs(v) < 1e-9:
        return "0"
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0", "-0.0") else s


def _sanitize_mkr_text(text: str) -> str:
    """Strip CR/LF and replace pipe '|' with '/' so ';@MKR|' structured fields never break."""
    return str(text or "").replace("\r", "").replace("\n", " ").replace("|", "/").strip()


def _resolve_blank_material_raw(blank: BlankSetup) -> str:
    raw = getattr(blank, "material", None)
    if raw is None or str(raw).strip() == "":
        raw = getattr(blank, "material_preset", "brass")
    return str(raw or "")


def _format_mkr_material(blank: BlankSetup) -> Tuple[str, str]:
    clean = _sanitize_mkr_text(_resolve_blank_material_raw(blank))
    key = clean.lower()
    if key == "brass":
        return ("Copper Alloys", "Brass")
    if key == "copper":
        return ("Copper Alloys", "Copper")
    if key in ("aluminum", "aluminium"):
        return ("Aluminum Alloys", "Aluminum")
    if key == "silver":
        return ("Precious Metals", "Silver")
    if key == "gold":
        return ("Precious Metals", "Gold")
    return ("Metals", clean.title() if clean else "Metal")


def _is_chamfer_tool(tool: ToolDefinition) -> bool:
    ttype_val = getattr(tool.tool_type, "value", str(tool.tool_type)).lower()
    if ttype_val == "chamfer":
        return True
    if tool.category == ToolCategory.CHAMFER:
        return True
    if tool.category is None and tool.tool_type == ToolType.V_ENGRAVE:
        if "chamfer" in (tool.name or "").lower() or float(tool.included_angle_deg) >= 80.0:
            return True
    return False


def _format_mkr_tool_line(tool: ToolDefinition) -> str:
    clean_name = _sanitize_mkr_text(tool.name)
    fl = _fmt_mkr_num(tool.flute_length)
    d = _fmt_mkr_num(tool.diameter)
    tip_d = _fmt_mkr_num(tool.tip_diameter)
    inc_deg = float(tool.included_angle_deg)

    if tool.tool_type == ToolType.FLAT:
        mkr_type = "Flat End"
        shoulder = fl
        flute = fl
        diam = d
        tip = d
        corner_r = "0"
        angle = "0"
        half_angle = "0"
    elif tool.tool_type == ToolType.BALL:
        mkr_type = "Ball Nose"
        shoulder = fl
        flute = fl
        diam = d
        tip = "0"
        corner_r = _fmt_mkr_num(0.5 * float(tool.diameter))
        angle = "0"
        half_angle = "0"
    elif _is_chamfer_tool(tool):
        mkr_type = "V-Bit"
        shoulder = "0"
        flute = fl
        diam = d
        tip = tip_d
        corner_r = "0"
        angle = _fmt_mkr_num(inc_deg)
        half_angle = "0"
    elif tool.tool_type == ToolType.TAPERED_BALL:
        mkr_type = "Engraving"
        shoulder = "0"
        flute = fl
        diam = d
        tip = tip_d
        corner_r = _fmt_mkr_num(0.5 * float(tool.tip_diameter))
        angle = "0"
        half_angle = _fmt_mkr_num(0.5 * inc_deg)
    else:
        # ToolType.V_ENGRAVE (and any conical engraving bit)
        mkr_type = "Engraving"
        shoulder = "0"
        flute = fl
        diam = d
        tip = tip_d
        corner_r = "0"
        angle = "0"
        half_angle = _fmt_mkr_num(0.5 * inc_deg)

    return (
        f";@MKR|TOOL|number={int(tool.tool_number)}|id=|name={clean_name}|type={mkr_type}|"
        f"handlediameter=3.175|sticklength=0|shoulderlength={shoulder}|flutelength={flute}|"
        f"diameter={diam}|tipdiameter={tip}|cornerradius={corner_r}|angle={angle}|halfAngle={half_angle}"
    )


def _build_mkr_header_lines(
    blank: BlankSetup,
    file_blocks: List[Tuple[OperationParams, ToolDefinition, List[ToolpathMove], float]],
) -> List[str]:
    mat_group, mat_name = _format_mkr_material(blank)
    d_str = _fmt_mkr_num(blank.diameter)
    h_str = _fmt_mkr_num(blank.thickness)
    z_orig_str = _fmt_mkr_num(0.5 * float(blank.thickness))

    unique_tools_by_num: Dict[int, ToolDefinition] = {}
    for _, tool, _, _ in file_blocks:
        t_num = int(tool.tool_number)
        if t_num not in unique_tools_by_num:
            unique_tools_by_num[t_num] = tool

    file_est_seconds = max(0.0, sum(float(est_s) for _, _, _, est_s in file_blocks))

    mkr_lines = [
        ";@MKR|BEGIN",
        ";@MKR|SCHEMA|v=1.0.0",
        ";@MKR|MACHINE|id=Z1|name=Makera Z1",
        f";@MKR|MATERIAL|id=|name3=other|name1={mat_group}|name2={mat_name}",
        f";@MKR|STOCK|id=cuboid|length={d_str}|width={d_str}|height={h_str}|diameter={d_str}",
        f";@MKR|ORIGIN|id=2|type_name=topCenter|x=0|y=0|z={z_orig_str}",
        ";@MKR|CAM|id=MakeraStudio|name=MakeraStudio|v=0.1.3.0",
        ";@MKR|UNIT|value=mm",
        ";@MKR|MAXFEEDRATE|value=1200",
    ]
    for t_num in sorted(unique_tools_by_num.keys()):
        mkr_lines.append(_format_mkr_tool_line(unique_tools_by_num[t_num]))

    mkr_lines.append(f";@MKR|TIME|seconds={file_est_seconds:.2f}")

    for idx, (op, tool, _, _) in enumerate(file_blocks, start=1):
        t_num = int(tool.tool_number)
        clean_op_name = _sanitize_mkr_text(op.name)
        t_prefix = f"[T{t_num}]"
        tp_name = clean_op_name if clean_op_name.startswith(t_prefix) else f"{t_prefix}{clean_op_name}"
        mkr_lines.append(f";@MKR|TOOLPATH|number={idx}|tool_number={t_num}|name={tp_name}")

    mkr_lines.append(";@MKR|END")
    return mkr_lines


_WORD_FEED_RE = re.compile(r"\bF([0-9]+)")


def _is_clean_thumbnail_b64(b64: str) -> bool:
    if "M30" in b64:
        return False
    wrapped = "\n".join(";" + b64[i : i + 100] for i in range(0, len(b64), 100))
    for m in _WORD_FEED_RE.finditer(wrapped):
        if int(m.group(1)) > 1200:
            return False
    return True


def _encode_png_bytes_avoiding_m30(img: Image.Image) -> Tuple[bytes, str]:
    """Encode an 800x600 RGBA PIL Image to PNG bytes & continuous ASCII base64."""
    rgba_img = img if img.mode == "RGBA" and img.size == THUMBNAIL_SIZE else img.convert("RGBA").resize(THUMBNAIL_SIZE)
    for level in (6, 7, 5, 8, 4, 9, 3, 2, 1):
        buf = io.BytesIO()
        rgba_img.save(buf, format="PNG", compress_level=level)
        raw_bytes = buf.getvalue()
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        if _is_clean_thumbnail_b64(b64):
            return raw_bytes, b64

    for salt in range(64):
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Software", f"CoinCAM-{salt}")
        buf = io.BytesIO()
        rgba_img.save(buf, format="PNG", pnginfo=meta, compress_level=6)
        raw_bytes = buf.getvalue()
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        if _is_clean_thumbnail_b64(b64):
            return raw_bytes, b64

    buf = io.BytesIO()
    rgba_img.save(buf, format="PNG", compress_level=6)
    raw_bytes = buf.getvalue()
    return raw_bytes, base64.b64encode(raw_bytes).decode("ascii")


def render_coin_thumbnail_png_bytes(
    project: CoinProject,
    side: Literal["obverse", "reverse"],
    op_results: List[OperationResult],
) -> bytes:
    """
    Server-side fallback renderer producing an exact 800x600 8-bit RGBA PNG top-down
    preview of the machined coin relief (`op_results[-1].stock_after`) filling 96% of
    the vertical frame height (`576 px` diameter centered at `(400, 300)`) on `#11151d`.
    """
    canvas_w, canvas_h = THUMBNAIL_SIZE
    coin_px_diameter = int(round(canvas_h * 0.96))  # 576 px (96% of 600 px height)
    disc_radius_px = 0.5 * float(coin_px_diameter)  # 288.0 px
    patch_size = min(canvas_w, canvas_h, coin_px_diameter + 8)  # 584 px
    x0_px = (canvas_w - patch_size) // 2  # 108
    y0_px = (canvas_h - patch_size) // 2  # 8

    r_blank = max(2.5, 0.5 * float(project.blank.diameter))
    mm_per_px = r_blank / disc_radius_px

    # Patch pixel coordinates relative to coin center (400, 300), with +Y pointing upward
    px = (np.arange(patch_size, dtype=np.float32) + float(x0_px) + 0.5) - (0.5 * canvas_w)
    py = (0.5 * canvas_h) - (np.arange(patch_size, dtype=np.float32) + float(y0_px) + 0.5)
    wx = px * mm_per_px
    wy = py * mm_per_px
    rr_px = np.hypot(px[None, :], py[:, None])

    stock_arr: Optional[np.ndarray] = None
    if op_results:
        cand = op_results[-1].stock_after
        if isinstance(cand, np.ndarray) and cand.ndim == 2 and cand.shape[0] >= 4 and cand.shape[1] >= 4:
            stock_arr = cand

    if stock_arr is not None:
        ny, nx = stock_arr.shape
        half_y = max(1.0, 0.5 * float(ny - 1))
        half_x = max(1.0, 0.5 * float(nx - 1))
        eff_dy = (r_blank + 1.0) / max(1.0, half_y - 2.0) if ny > 10 else (2.0 * r_blank / max(1.0, float(ny - 1)))
        eff_dx = (r_blank + 1.0) / max(1.0, half_x - 2.0) if nx > 10 else (2.0 * r_blank / max(1.0, float(nx - 1)))

        fx = wx / eff_dx + half_x
        fy = wy / eff_dy + half_y
        j0 = np.floor(fx).astype(np.int32)
        i0 = np.floor(fy).astype(np.int32)
        du = np.clip(fx - j0, 0.0, 1.0).astype(np.float32)
        dv = np.clip(fy - i0, 0.0, 1.0).astype(np.float32)

        j0c = np.clip(j0, 0, nx - 1)
        j1c = np.clip(j0 + 1, 0, nx - 1)
        i0c = np.clip(i0, 0, ny - 1)
        i1c = np.clip(i0 + 1, 0, ny - 1)

        s00 = np.nan_to_num(stock_arr[i0c][:, j0c], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        s01 = np.nan_to_num(stock_arr[i0c][:, j1c], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        s10 = np.nan_to_num(stock_arr[i1c][:, j0c], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        s11 = np.nan_to_num(stock_arr[i1c][:, j1c], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        row0 = s00 * (1.0 - du)[None, :] + s01 * du[None, :]
        row1 = s10 * (1.0 - du)[None, :] + s11 * du[None, :]
        z_patch = (1.0 - dv)[:, None] * row0 + dv[:, None] * row1
    else:
        r_norm = np.clip(rr_px / disc_radius_px, 0.0, 1.2)
        z_patch = (-0.5 * (1.0 - np.clip(1.0 - (r_norm / 0.85) ** 2, 0.0, 1.0))).astype(np.float32)

    # Add a subtle outer rim bevel near disc_radius_px so edge silhouette gleams cleanly
    edge_t = np.clip((rr_px - (disc_radius_px - 4.5)) / 4.5, 0.0, 1.0)
    z_shaded = z_patch - (edge_t ** 2) * (0.18 * mm_per_px * 4.5)

    # Compute surface normals for directional hillshading + metallic specular highlight
    dz_drow, dz_dcol = np.gradient(z_shaded, mm_per_px)
    dz_dx = dz_dcol
    dz_dy = -dz_drow  # row index increases downward (-Y)

    z_exag = 2.2
    nx_u = -dz_dx * z_exag
    ny_u = -dz_dy * z_exag
    nz_u = np.ones_like(z_shaded, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx_u * nx_u + ny_u * ny_u + nz_u * nz_u + 1e-12)
    nx_n = nx_u * inv_len
    ny_n = ny_u * inv_len
    nz_n = nz_u * inv_len

    # Key light from upper-left + soft fill from lower-right + Blinn-Phong specular
    lx, ly, lz = -0.48, 0.56, 0.67498
    l2x, l2y, l2z = 0.52, -0.42, 0.74377
    hx, hy, hz = -0.2615, 0.3051, 0.9154

    ndotl = np.clip(nx_n * lx + ny_n * ly + nz_n * lz, 0.0, 1.0)
    fill = np.clip(nx_n * l2x + ny_n * l2y + nz_n * l2z, 0.0, 1.0)
    ndoth = np.clip(nx_n * hx + ny_n * hy + nz_n * hz, 0.0, 1.0)
    spec = ndoth ** 28.0

    inside_disc = rr_px <= disc_radius_px
    if np.any(inside_disc):
        z_in = z_patch[inside_disc]
        z_min = float(np.min(z_in))
        z_max = float(np.max(z_in))
        z_span = max(0.05, z_max - z_min)
        height_factor = np.clip((z_patch - z_min) / z_span, 0.0, 1.0)
    else:
        height_factor = np.ones_like(z_patch, dtype=np.float32)

    mat_key = _sanitize_mkr_text(_resolve_blank_material_raw(project.blank)).lower()
    base_rgb = _MATERIAL_METALLIC_RGB.get(mat_key, (205.0, 210.0, 218.0))

    shade = (0.24 + 0.66 * ndotl + 0.16 * fill) * (0.84 + 0.16 * height_factor)
    rim_ring = np.exp(-0.5 * ((rr_px - (disc_radius_px - 2.0)) / 1.4) ** 2) * (0.35 + 0.65 * ndotl)

    bg_r, bg_g, bg_b, _ = THUMBNAIL_BG_RGBA
    img_arr = np.empty((canvas_h, canvas_w, 4), dtype=np.uint8)
    img_arr[:, :, 0] = bg_r
    img_arr[:, :, 1] = bg_g
    img_arr[:, :, 2] = bg_b
    img_arr[:, :, 3] = 255

    alpha_disc = np.clip(disc_radius_px + 0.6 - rr_px, 0.0, 1.0)
    spec_boost = spec * 92.0 + rim_ring * 28.0

    for ch_idx, (c_metal, c_bg) in enumerate(zip(base_rgb, (bg_r, bg_g, bg_b))):
        lit = np.clip(c_metal * shade + spec_boost, 0.0, 255.0)
        blended = c_bg * (1.0 - alpha_disc) + lit * alpha_disc
        img_arr[y0_px : y0_px + patch_size, x0_px : x0_px + patch_size, ch_idx] = np.clip(
            np.rint(blended), 0.0, 255.0
        ).astype(np.uint8)

    pil_img = Image.fromarray(img_arr, mode="RGBA")
    png_bytes, _ = _encode_png_bytes_avoiding_m30(pil_img)
    return png_bytes


def _normalize_client_thumbnail_to_rgba_800x600(thumbnail_png_b64: str) -> Optional[Image.Image]:
    raw_b64 = thumbnail_png_b64.strip()
    if not raw_b64:
        return None
    if "," in raw_b64 and raw_b64[:40].lower().startswith("data:image"):
        raw_b64 = raw_b64.split(",", 1)[1].strip()
    if not raw_b64:
        return None

    try:
        decoded = base64.b64decode(raw_b64, validate=False)
        with Image.open(io.BytesIO(decoded)) as opened:
            rgba = opened.convert("RGBA")
    except Exception:
        return None

    src_w, src_h = rgba.size
    if src_w <= 0 or src_h <= 0:
        return None

    target_w, target_h = THUMBNAIL_SIZE
    if (src_w, src_h) == (target_w, target_h):
        canvas = Image.new("RGBA", THUMBNAIL_SIZE, THUMBNAIL_BG_RGBA)
        canvas.alpha_composite(rgba, dest=(0, 0))
        return canvas

    scale = min(float(target_w) / float(src_w), float(target_h) / float(src_h))
    new_w = max(1, min(target_w, int(round(src_w * scale))))
    new_h = max(1, min(target_h, int(round(src_h * scale))))
    resized = rgba.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", THUMBNAIL_SIZE, THUMBNAIL_BG_RGBA)
    off_x = (target_w - new_w) // 2
    off_y = (target_h - new_h) // 2
    canvas.alpha_composite(resized, dest=(off_x, off_y))
    return canvas


def _build_thumbnail_gcode_lines(
    project: CoinProject,
    side: Literal["obverse", "reverse"],
    op_results: List[OperationResult],
    thumbnail_png_b64: Optional[str],
) -> List[str]:
    if not project.post.include_thumbnail:
        return []

    norm_img: Optional[Image.Image] = None
    if thumbnail_png_b64:
        norm_img = _normalize_client_thumbnail_to_rgba_800x600(thumbnail_png_b64)

    if norm_img is not None:
        _, b64_str = _encode_png_bytes_avoiding_m30(norm_img)
    else:
        fallback_bytes = render_coin_thumbnail_png_bytes(project, side, op_results)
        b64_str = base64.b64encode(fallback_bytes).decode("ascii")

    lines = [";(thumbnail_image_begin)"]
    for idx in range(0, len(b64_str), 100):
        lines.append(";" + b64_str[idx : idx + 100])
    lines.append(";(thumbnail_image_end)")
    return lines


def _emit_operation_block(
    lines: List[str],
    op: OperationParams,
    tool: ToolDefinition,
    moves: List[ToolpathMove],
    blank: BlankSetup,
    post: PostProcessorConfig,
    emit_tool_change: bool = True,
    current_tool_num: Optional[int] = None,
    is_first_op_in_file: Optional[bool] = None,
    prev_z: Optional[float] = None,
    toolpath_number: int = 1,
    safe_z_override: Optional[float] = None,
    include_coincam_tags: bool = False,
    tag_bytes_acc: Optional[List[int]] = None,
) -> int:
    """Append G-code lines for one operation; returns active tool_number."""
    first_op = (current_tool_num is None) if is_first_op_in_file is None else bool(is_first_op_in_file)
    has_prior_op = not first_op
    need_swap = emit_tool_change and (current_tool_num != tool.tool_number)
    is_initial_entry = first_op or need_swap

    clean_tool_name = _sanitize_mkr_text(tool.name)
    clean_op_name = _sanitize_mkr_text(op.name)
    tag_bytes = 0

    # Match Makera Studio per-operation marker & cross-tool transition ordering
    if has_prior_op and need_swap:
        if post.use_air_assist:
            lines.append("M9")
        lines.append(f";@MKR|TOOLPATH_START|toolpath_number={int(toolpath_number)}")
        lines.append("M5")
    else:
        lines.append(f";@MKR|TOOLPATH_START|toolpath_number={int(toolpath_number)}")

    lines.append("")
    lines.append(f"; T{tool.tool_number}-{clean_tool_name}")
    lines.append(f"; Operation: {clean_op_name}")
    lines.append(
        f"; Strategy : {op.strategy.value} | Stepover: {op.stepover:.3f}mm | Max Stepdown: {op.max_stepdown:.3f}mm"
    )
    op_tag_line = f";@COINCAM|OP|id={_sanitize_mkr_text(op.id)}|strategy={op.strategy.value}|name={clean_op_name}"
    tag_bytes += len(op_tag_line.encode("utf-8")) + 1
    if include_coincam_tags:
        lines.append(op_tag_line)
    lines.append("")

    if need_swap:
        lines.append(f"T{tool.tool_number} M6")
    elif not emit_tool_change and first_op:
        lines.append("; M6 SKIPPED (Tool already loaded & Z-calibrated)")

    if post.use_air_assist and is_initial_entry:
        lines.append("M7")

    safe_z = float(safe_z_override) if safe_z_override is not None else float(blank.safe_z)
    entry_x = float(moves[0].x) if moves else 0.0
    entry_y = float(moves[0].y) if moves else 0.0

    # Retract to machine Z-top (G53 G0 Z-1.0000) on initial entry / after T<n> M6 so the
    # horizontal transit from the Makera Z1 tool-setting probe to the workpiece clears
    # clamps, vises, and stock at full Z clearance. When continuing with the same tool
    # already over the workpiece, ensure Z >= safe_z before moving horizontally.
    if is_initial_entry:
        lines.append("G53 G0 Z-1.0000")
        cur_z: Optional[float] = None
    else:
        cur_z = prev_z
        if cur_z is None or cur_z < safe_z - 1e-4:
            lines.append(f"G0 Z{safe_z:.4f}")
            cur_z = safe_z

    # Move horizontally to operation entry XY — strictly after Z retract and before spindle M3 / Z descent!
    lines.append(f"G0 X{entry_x:.4f} Y{entry_y:.4f}")
    if tool.tool_type == ToolType.DIAMOND_DRAG or int(op.rpm) <= 0:
        lines.append("M5 ; Spindle OFF (Diamond Drag Bit)")
    else:
        lines.append(f"S{int(op.rpm)} M3")
        if post.spindle_warmup_sec > 0.05:
            lines.append(f"G4 P{post.spindle_warmup_sec:.1f}")

    if is_initial_entry:
        high_z = max(15.0, safe_z)
        if high_z > safe_z + 1e-4:
            lines.append(f"G0 Z{high_z:.4f}")
        lines.append(f"G0 Z{safe_z:.4f}")
        last_z: Optional[float] = safe_z
    else:
        last_z = cur_z

    active_feed: Optional[float] = None
    active_role: Optional[str] = None
    last_x: Optional[float] = entry_x
    last_y: Optional[float] = entry_y

    for mv in moves:
        is_rapid = mv.kind == "rapid"
        has_x = last_x is None or abs(mv.x - last_x) > 1e-5
        has_y = last_y is None or abs(mv.y - last_y) > 1e-5
        has_z = last_z is None or abs(mv.z - last_z) > 1e-5

        if not (has_x or has_y or has_z):
            continue

        if is_rapid:
            active_feed = None
            if (has_x or has_y) and has_z:
                xy_parts = ["G0"]
                if has_x:
                    xy_parts.append(f"X{mv.x:.4f}")
                if has_y:
                    xy_parts.append(f"Y{mv.y:.4f}")
                z_line = f"G0 Z{mv.z:.4f}"
                if last_z is not None and mv.z > last_z + 1e-5:
                    lines.append(z_line)
                    lines.append(" ".join(xy_parts))
                else:
                    lines.append(" ".join(xy_parts))
                    lines.append(z_line)
            else:
                parts = ["G0"]
                if has_x:
                    parts.append(f"X{mv.x:.4f}")
                if has_y:
                    parts.append(f"Y{mv.y:.4f}")
                if has_z:
                    parts.append(f"Z{mv.z:.4f}")
                lines.append(" ".join(parts))

            if has_x:
                last_x = mv.x
            if has_y:
                last_y = mv.y
            if has_z:
                last_z = mv.z
            continue

        if mv.kind in ("cut", "plunge"):
            mv_role = _sanitize_mkr_text(getattr(mv, "role", "finish") or "finish")
            if mv_role != active_role:
                role_tag_line = f";@COINCAM|ROLE|{mv_role}"
                tag_bytes += len(role_tag_line.encode("utf-8")) + 1
                if include_coincam_tags:
                    lines.append(role_tag_line)
                active_role = mv_role

        if mv.kind == "plunge":
            target_feed = float(mv.feed) if (mv.feed is not None and mv.feed > 0.0) else float(op.feed_z)
        elif mv.kind == "skim":
            target_feed = 1000.0
        else:
            target_feed = float(mv.feed) if (mv.feed is not None and mv.feed > 0.0) else float(op.feed_xy)

        parts = ["G1"]
        if has_x:
            parts.append(f"X{mv.x:.4f}")
            last_x = mv.x
        if has_y:
            parts.append(f"Y{mv.y:.4f}")
            last_y = mv.y
        if has_z:
            parts.append(f"Z{mv.z:.4f}")
            last_z = mv.z

        if active_feed is None or abs(target_feed - active_feed) > 0.1:
            parts.append(f"F{target_feed:.1f}")
            active_feed = target_feed

        lines.append(" ".join(parts))

    if last_z is None or abs(last_z - safe_z) > 1e-4:
        if last_z is None or last_z < safe_z - 1e-4:
            lines.append(f"G0 Z{safe_z:.4f}")
            last_z = safe_z
    if tag_bytes_acc is not None:
        tag_bytes_acc.append(tag_bytes)
    return tool.tool_number


def export_side_gcode(
    project: CoinProject,
    side: Literal["obverse", "reverse"],
    op_results: List[OperationResult],
    thumbnail_png_b64: Optional[str] = None,
    selected_op_ids: Optional[List[str]] = None,
    zero_at_post_facing_rim: bool = False,
    z_offset_mm: float = 0.0,
    include_coincam_tags: Optional[bool] = None,
    suppress_probing: bool = False,
    skip_tool_change: bool = False,
) -> List[GeneratedGcodeFile]:
    """
    Post-process computed `op_results` for `side` into Makera Z1 `.nc` G-code file(s),
    emitting Makera `;@MKR|` metadata, circular stock auto-leveling, and optional 800x600 PNG thumbnail.
    When `selected_op_ids` is provided, filters `op_results` to that subset (preserving execution order)
    independently of `op.enabled` before building `;@MKR|` headers and toolpath blocks.
    """
    if selected_op_ids is not None:
        selected_set = set(selected_op_ids)
        raw_results = [r for r in op_results if r.op_id in selected_set]
    else:
        raw_results = list(op_results)

    # Defensive deduplication by op_id (keep latest result per op_id while preserving order)
    effective_results: List[OperationResult] = []
    seen_op_idx: Dict[str, int] = {}
    for r in raw_results:
        prev_idx = seen_op_idx.get(r.op_id)
        if prev_idx is not None:
            effective_results[prev_idx] = r
        else:
            seen_op_idx[r.op_id] = len(effective_results)
            effective_results.append(r)

    ops_cfg = project.operations_obverse if side == "obverse" else project.operations_reverse
    side_setup = project.obverse if side == "obverse" else project.reverse
    op_map: Dict[str, OperationParams] = {o.id: o for o in ops_cfg}
    tool_map: Dict[str, ToolDefinition] = {t.id: t for t in project.tools}
    al: AutoLevelConfig = project.autolevel
    measurements = al.measurements_obverse if side == "obverse" else al.measurements_reverse

    z_probe_lines: List[str] = []
    z_probe_summary = ""
    effective_z_probe = bool(al.z_probe_enabled) and not bool(suppress_probing)
    if effective_z_probe:
        z_probe_lines, z_probe_summary = build_z_probe_gcode_lines(project.blank, side_setup, al)

    # Prepare Z-warp surface if in circular 3D compensation mode
    tps_surface: Optional[ThinPlateSplineSurface] = None
    al_header_lines: List[str] = []
    al_summary = "Auto-leveling disabled (flat nominal Z)"

    if al.mode == AutoLevelMode.INSCRIBED_G32:
        if suppress_probing:
            al_summary = "In-file G32 probing suppressed (using active WCS / machine state)"
            al_header_lines = [
                "; In-file G32 probing suppressed (auto_z_probe=False)",
            ]
        else:
            g32 = compute_inscribed_g32(project.blank.diameter, al)
            al_summary = f"Inscribed-Square Firmware G32 ({g32.width_a:.2f}x{g32.length_b:.2f}mm, {g32.grid_points_x}x{g32.grid_points_y} pts)"
            al_header_lines = [
                f"; Auto-Leveling: Safe Inscribed-Square G32 inside {project.blank.diameter:.1f}mm round blank",
                "M370",
                g32.gcode_command,
            ]
            if effective_z_probe and al.z_probe_pause_prompt:
                retract_after_g32 = max(
                    float(project.blank.safe_z),
                    float(al.probe_clearance_z) + float(al.z_probe_offset),
                )
                al_header_lines.extend(
                    [
                        f"G0 Z{retract_after_g32:.3f}",
                        "; Detach Z-probe clip/puck before spindle start!",
                        "M0",
                    ]
                )
    elif al.mode in (AutoLevelMode.OFFLINE_CIRCULAR, AutoLevelMode.LIVE_Z1_PROBE):
        valid_meas = [m for m in measurements if m.z is not None]
        if len(valid_meas) >= 3:
            tps_surface = ThinPlateSplineSurface(valid_meas)
            zs = [float(m.z) for m in valid_meas]
            z_span = max(zs) - min(zs)
            al_summary = (
                f"Baked 3D Circular Thin-Plate Spline Warp ({len(valid_meas)} circular pts, ΔZ={z_span:.4f}mm)"
            )
            al_header_lines = [
                f"; Auto-Leveling: CoinCAM 3D Circular Surface Warp from {len(valid_meas)} polar points, span={z_span:.4f}mm",
                "M370",
            ]
        else:
            al_summary = "WARNING: Circular Z-warp selected, but <3 probe points loaded (output is unwarped!)"
            al_header_lines = [
                "; WARNING: Fewer than 3 circular probe measurements provided; toolpath Z is UNCOMPENSATED",
                "M370",
            ]
    else:
        al_header_lines = ["M370 ; Clear active bed-leveling mesh"]

    combined_summary = f"{z_probe_summary} + {al_summary}" if effective_z_probe else al_summary
    rim_z_shift = float(side_setup.face_depth) if (zero_at_post_facing_rim and float(side_setup.face_depth) > 0.0) else 0.0
    extra_z_offset = float(z_offset_mm) if math.isfinite(float(z_offset_mm)) else 0.0
    z_shift = rim_z_shift + extra_z_offset
    effective_safe_z = max(0.5, float(project.blank.safe_z) + z_shift)
    if zero_at_post_facing_rim:
        if rim_z_shift > 0.0:
            combined_summary = f"Z=0 at Post-Facing Rim (+{rim_z_shift:.4f}mm) · {combined_summary}"
        else:
            combined_summary = f"Z=0 at Post-Facing Rim (0.0000mm) · {combined_summary}"
    if abs(extra_z_offset) > 1e-9:
        combined_summary = f"Export Z Offset ({extra_z_offset:+.4f}mm) · {combined_summary}"

    # Optionally warp moves for each operation
    prepared_blocks: List[Tuple[OperationParams, ToolDefinition, List[ToolpathMove], float]] = []
    for res in effective_results:
        op = op_map.get(res.op_id)
        if op is None or not res.moves:
            continue
        if selected_op_ids is None and not op.enabled:
            continue
        tool = tool_map.get(op.tool_id)
        if tool is None:
            continue
        moves = res.moves
        if tps_surface is not None:
            moves = warp_toolpath_moves(
                moves=moves,
                surface=tps_surface,
                max_segment_length=al.max_segment_length,
                safe_z_threshold=max(2.5, project.blank.safe_z - 0.5),
            )
        if abs(z_shift) > 1e-9:
            moves = [
                ToolpathMove(x=mv.x, y=mv.y, z=mv.z + z_shift, kind=mv.kind, role=mv.role, feed=mv.feed)
                for mv in moves
            ]
        est_sec = float(res.stats.estimated_time_sec) if getattr(res, "stats", None) is not None else 0.0
        prepared_blocks.append((op, tool, moves, est_sec))

    eff_coincam_tags = (
        bool(project.post.include_coincam_tags)
        if include_coincam_tags is None
        else bool(include_coincam_tags)
    )

    distinct_tool_numbers = {int(t.tool_number) for _, t, _, _ in prepared_blocks}
    effective_skip_m6 = bool(skip_tool_change) and len(distinct_tool_numbers) == 1
    skip_m6_ignored_multi_tool = bool(skip_tool_change) and len(distinct_tool_numbers) > 1
    if effective_skip_m6:
        combined_summary = f"M6 Skipped (Tool already loaded) · {combined_summary}"
    elif skip_m6_ignored_multi_tool:
        combined_summary = f"M6 Skip ignored (multi-tool export: {len(distinct_tool_numbers)} tools) · {combined_summary}"

    thumbnail_lines: List[str] = (
        _build_thumbnail_gcode_lines(project, side, effective_results, thumbnail_png_b64)
        if prepared_blocks
        else []
    )

    base_slug = f"{_slugify(project.name)}_{side}"

    def make_preamble(
        mkr_header_lines: List[str],
        title_suffix: str,
        tool_req_tags: List[str],
        first_tool_for_probing: Optional[ToolDefinition],
        include_probing: bool,
    ) -> List[str]:
        prog_title = f"{project.name} - {side.upper()}{title_suffix}".replace("\r", "").replace("\n", " ")
        if zero_at_post_facing_rim:
            if rim_z_shift > 0.0:
                origin_note = f"Post-Facing Rim Top (Z=0 shifted +{rim_z_shift:.4f}mm from un-faced stock top)"
            else:
                origin_note = "Post-facing rim Z=0 enabled (face_depth=0.0000mm, no shift)"
        else:
            origin_note = "Center Top X0 Y0 Z0"
        if abs(extra_z_offset) > 1e-9:
            origin_note = f"{origin_note}, Export Z Offset={extra_z_offset:+.4f}mm"
        hdr = [
            *mkr_header_lines,
            f"; Program  : {prog_title}",
            "; Generator: CoinCAM for Makera Z1 - Stock-Aware 3D Coin Relief CAM",
            f"; Blank    : Circular D={project.blank.diameter:.2f}mm, Thickness={project.blank.thickness:.2f}mm, Origin={origin_note}",
        ]
        for tag in tool_req_tags:
            hdr.append(f"; Tool Req : {tag}")
        if side == "reverse":
            hdr.append(f"; Two-Sided: Flip coin blank across {project.blank.flip_axis}-axis keeping center at X0 Y0")
        hdr.append("")
        hdr.append("G90 G21 G54")
        if include_probing and not suppress_probing:
            if first_tool_for_probing is not None:
                if effective_skip_m6:
                    hdr.append("; M6 SKIPPED (Tool already loaded & Z-calibrated)")
                    hdr.append("G53 G0 Z-1.0000")
                else:
                    hdr.append(f"; Initial tool calibration before probing: T{first_tool_for_probing.tool_number}")
                    hdr.append(f"T{first_tool_for_probing.tool_number} M6")
                    hdr.append("G53 G0 Z-1.0000")
            if effective_z_probe:
                hdr.extend(z_probe_lines)
            hdr.extend(al_header_lines)
        elif suppress_probing:
            if al.z_probe_enabled:
                hdr.append("; In-file Z-probe suppressed (auto_z_probe=False)")
            hdr.extend(al_header_lines)
        else:
            if al.z_probe_enabled:
                hdr.append("; Retaining probed G54 Z=0 origin from Operation 1")
            if al.mode != AutoLevelMode.INSCRIBED_G32:
                # Keep M370 for baked circular warp; for G32 separate files, only File #1 probes G32!
                hdr.extend(al_header_lines)
            else:
                hdr.append("; Retaining active G32 leveling mesh from Operation 1")
        if skip_m6_ignored_multi_tool:
            hdr.append(
                f"; WARNING: skip_tool_change ignored because {len(distinct_tool_numbers)} distinct tools are exported"
            )
        return hdr

    def make_footer() -> List[str]:
        ftr: List[str] = []
        if project.post.use_air_assist:
            ftr.append("M9")
        ftr.append("M05")
        if project.post.return_g28_at_end:
            ftr.append("G28")
        ftr.append("M02")
        if thumbnail_lines:
            ftr.extend(thumbnail_lines)
        return ftr

    out_files: List[GeneratedGcodeFile] = []

    if project.post.tool_change_mode == "m6_combined":
        if not prepared_blocks:
            return out_files

        seen_tools: List[str] = []
        for _, t, _, _ in prepared_blocks:
            tag = f"T{t.tool_number}: {_sanitize_mkr_text(t.name)} (D={t.diameter}mm)"
            if tag not in seen_tools:
                seen_tools.append(tag)

        needs_pre_probe_tool_cal = (
            bool(prepared_blocks)
            and not bool(suppress_probing)
            and (effective_z_probe or al.mode == AutoLevelMode.INSCRIBED_G32)
        )
        pre_cal_tool = prepared_blocks[0][1] if needs_pre_probe_tool_cal else None
        mkr_hdr = _build_mkr_header_lines(project.blank, prepared_blocks)

        lines = make_preamble(
            mkr_hdr,
            "",
            seen_tools,
            first_tool_for_probing=pre_cal_tool,
            include_probing=True,
        )

        curr_t: Optional[int] = pre_cal_tool.tool_number if pre_cal_tool is not None else None
        file_tag_bytes_acc: List[int] = []
        for op_idx, (op, tool, moves, _) in enumerate(prepared_blocks):
            curr_t = _emit_operation_block(
                lines,
                op,
                tool,
                moves,
                project.blank,
                project.post,
                emit_tool_change=(not effective_skip_m6),
                current_tool_num=curr_t,
                is_first_op_in_file=(op_idx == 0),
                prev_z=effective_safe_z if op_idx > 0 else None,
                toolpath_number=op_idx + 1,
                safe_z_override=effective_safe_z,
                include_coincam_tags=eff_coincam_tags,
                tag_bytes_acc=file_tag_bytes_acc,
            )
        lines.extend(make_footer())
        text = "\n".join(lines) + "\n"
        out_files.append(
            GeneratedGcodeFile(
                filename=f"{base_slug}.nc",
                content=text,
                line_count=len(lines),
                auto_level_summary=combined_summary,
                tag_bytes_delta=int(sum(file_tag_bytes_acc)),
            )
        )
    else:
        for idx, (op, tool, moves, est_sec) in enumerate(prepared_blocks):
            is_first_file = idx == 0
            needs_pre_probe_tool_cal = (
                is_first_file
                and not bool(suppress_probing)
                and (effective_z_probe or al.mode == AutoLevelMode.INSCRIBED_G32)
            )
            pre_cal_tool = tool if needs_pre_probe_tool_cal else None
            tool_tag = [f"T{tool.tool_number}: {_sanitize_mkr_text(tool.name)} (D={tool.diameter}mm)"]
            single_block = [(op, tool, moves, est_sec)]
            mkr_hdr = _build_mkr_header_lines(project.blank, single_block)

            lines = make_preamble(
                mkr_hdr,
                f" - Op {idx + 1}: {op.name}",
                tool_tag,
                first_tool_for_probing=pre_cal_tool,
                include_probing=is_first_file,
            )
            initial_curr_t = pre_cal_tool.tool_number if pre_cal_tool is not None else None
            file_tag_bytes_acc = []
            _emit_operation_block(
                lines,
                op,
                tool,
                moves,
                project.blank,
                project.post,
                emit_tool_change=(not effective_skip_m6),
                current_tool_num=initial_curr_t,
                is_first_op_in_file=True,
                prev_z=None,
                toolpath_number=1,
                safe_z_override=effective_safe_z,
                include_coincam_tags=eff_coincam_tags,
                tag_bytes_acc=file_tag_bytes_acc,
            )
            lines.extend(make_footer())
            text = "\n".join(lines) + "\n"
            fname = f"{base_slug}_{idx + 1:02d}_{_slugify(op.name)}_T{tool.tool_number}.nc"
            out_files.append(
                GeneratedGcodeFile(
                    filename=fname,
                    content=text,
                    line_count=len(lines),
                    auto_level_summary=combined_summary,
                    tag_bytes_delta=int(sum(file_tag_bytes_acc)),
                )
            )

    return out_files


@dataclass
class ParsedNcOp:
    index: int
    op_id: Optional[str]
    strategy: Optional[str]
    name: str
    tool_number: int
    tool_name: str
    move_xyz: np.ndarray        # (N, 3) float32 in CoinCAM nominal stock-top Z=0 frame
    move_kind: np.ndarray       # (N,) uint8 MOVE_KIND_*
    move_role: np.ndarray       # (N,) uint8 CHAIN_ROLE_*
    stats: OperationStats
    move_count: int
    rpm: int = 12000
    feed_xy: float = 300.0
    feed_z: float = 100.0


@dataclass
class ParsedNcFile:
    tools_by_number: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    ops: List[ParsedNcOp] = field(default_factory=list)
    z_shift_mm: float = 0.0
    rim_z_shift_mm: float = 0.0
    export_z_offset_mm: float = 0.0
    has_baked_tps_warp: bool = False
    has_coincam_tags: bool = False
    warnings: List[str] = field(default_factory=list)
    program_title: str = ""
    blank_diameter_mm: Optional[float] = None
    blank_thickness_mm: Optional[float] = None


_GCODE_PAREN_RE = re.compile(r"\([^)]*\)")
_GCODE_WORD_RE = re.compile(r"([GMXYZFST])([+-]?\d+(?:\.\d+)?)")
_RIM_SHIFT_RE = re.compile(
    r"Post-Facing\s+Rim\s+Top\s*\(Z=0\s+shifted\s+([+-]?\d+(?:\.\d+)?)mm",
    re.IGNORECASE,
)
_EXPORT_Z_OFFSET_RE = re.compile(
    r"Export\s+Z\s+Offset\s*=\s*([+-]?\d+(?:\.\d+)?)mm",
    re.IGNORECASE,
)
_BLANK_DIMS_RE = re.compile(
    r"Circular\s+D\s*=\s*([+-]?\d+(?:\.\d+)?)mm.*?Thickness\s*=\s*([+-]?\d+(?:\.\d+)?)mm",
    re.IGNORECASE,
)
_TOOL_COMMENT_RE = re.compile(r"^;\s*T(\d+)\s*[-:]\s*(.+)$")
_LEGACY_OP_RE = re.compile(r"^;\s*(?:---\s*Op\b[^:]*:?\s*|Operation\s*:\s*)(.+)$", re.IGNORECASE)
_STRATEGY_COMMENT_RE = re.compile(r"^;\s*Strategy\s*:\s*([a-zA-Z0-9_]+)", re.IGNORECASE)


def _default_role_code_for_strategy(strategy: Optional[str]) -> int:
    s = (strategy or "").strip().lower()
    if s == "face_top":
        return CHAIN_ROLE_FACE
    if s == "waterline_rough":
        return CHAIN_ROLE_ROUGH_LAYER
    if s == "rest_detail":
        return CHAIN_ROLE_REST_DETAIL
    if s == "chamfer_rim":
        return CHAIN_ROLE_CHAMFER
    return CHAIN_ROLE_FINISH


def _parse_kv_fields(payload: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for token in payload.split("|"):
        if "=" in token:
            k, v = token.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def parse_coincam_nc_file(nc_text: str) -> ParsedNcFile:
    """
    Parse a CoinCAM (or Makera Z1) `.nc` G-code file into structured tool definitions,
    metadata, and compact per-operation NumPy SoA toolpath arrays (`move_xyz`, `move_kind`,
    `move_role`) + `OperationStats`, automatically reversing any post-facing rim Z=0 shift.
    """
    result = ParsedNcFile()
    mkr_toolpaths: Dict[int, Dict[str, Any]] = {}

    @dataclass
    class _OpBuilder:
        index: int
        op_id: Optional[str] = None
        strategy: Optional[str] = None
        name: str = ""
        tool_number: int = 0
        tool_name: str = ""
        rpm: int = 12000
        feed_xy: float = 300.0
        feed_z: float = 100.0
        cur_role_code: int = CHAIN_ROLE_FINISH
        role_explicit: bool = False
        xs: List[float] = field(default_factory=list)
        ys: List[float] = field(default_factory=list)
        zs: List[float] = field(default_factory=list)
        kinds: List[int] = field(default_factory=list)
        roles: List[int] = field(default_factory=list)
        cut_dist: float = 0.0
        pre_cut_dist: float = 0.0
        main_cut_dist: float = 0.0
        plunge_dist: float = 0.0
        rapid_dist: float = 0.0
        est_sec: float = 0.0
        pre_relief_transitions: int = 0
        prev_was_pre_relief: bool = False

    builders: List[_OpBuilder] = []
    cur_op: Optional[_OpBuilder] = None

    active_tool_num: int = 0
    in_probing: bool = False
    motion_mode: Optional[int] = None  # 0=G0, 1=G1
    cur_x: float = 0.0
    cur_y: float = 0.0
    cur_z: Optional[float] = None
    cur_f: float = 300.0

    def start_new_op(
        *,
        op_id: Optional[str] = None,
        strategy: Optional[str] = None,
        name: str = "",
        tool_number: Optional[int] = None,
        tool_name: str = "",
    ) -> _OpBuilder:
        nonlocal cur_op, in_probing
        in_probing = False
        t_num = tool_number if (tool_number is not None and tool_number > 0) else active_tool_num
        t_name = tool_name
        if not t_name and t_num in result.tools_by_number:
            t_name = str(result.tools_by_number[t_num].get("name", ""))
        b = _OpBuilder(
            index=len(builders),
            op_id=op_id,
            strategy=strategy,
            name=name,
            tool_number=t_num,
            tool_name=t_name,
            cur_role_code=_default_role_code_for_strategy(strategy),
        )
        builders.append(b)
        cur_op = b
        return b

    for raw_line in nc_text.splitlines():
        s = raw_line.strip()
        if not s:
            continue

        # 1. Stop immediately at embedded PNG thumbnail block
        if s.lower().startswith(";(thumbnail_image_begin)"):
            break

        # 2. Structured comment tags & headers
        if s.startswith(";"):
            if s.startswith(";@MKR|TOOL|"):
                kv = _parse_kv_fields(s[len(";@MKR|TOOL|") :])
                t_num = _safe_int(kv.get("number"), 0)
                if t_num > 0:
                    result.tools_by_number[t_num] = {
                        "number": t_num,
                        "name": kv.get("name", f"Tool T{t_num}"),
                        "type": kv.get("type", "Flat End"),
                        "diameter": _safe_float(kv.get("diameter"), 3.175),
                        "tipdiameter": _safe_float(kv.get("tipdiameter"), 0.0),
                        "cornerradius": _safe_float(kv.get("cornerradius"), 0.0),
                        "angle": _safe_float(kv.get("angle"), 0.0),
                        "halfAngle": _safe_float(kv.get("halfAngle"), 0.0),
                        "flutelength": _safe_float(kv.get("flutelength"), 10.0),
                    }
                continue

            if s.startswith(";@MKR|TOOLPATH|"):
                kv = _parse_kv_fields(s[len(";@MKR|TOOLPATH|") :])
                tp_num = _safe_int(kv.get("number"), 0)
                if tp_num > 0:
                    mkr_toolpaths[tp_num] = {
                        "number": tp_num,
                        "tool_number": _safe_int(kv.get("tool_number"), 0),
                        "name": kv.get("name", ""),
                    }
                continue

            if s.startswith(";@MKR|TOOLPATH_START|"):
                kv = _parse_kv_fields(s[len(";@MKR|TOOLPATH_START|") :])
                tp_num = _safe_int(kv.get("toolpath_number"), 0)
                tp_info = mkr_toolpaths.get(tp_num, {})
                tp_name = str(tp_info.get("name", ""))
                tp_name = re.sub(r"^\[T\d+\]\s*", "", tp_name).strip()
                tp_tnum = _safe_int(tp_info.get("tool_number"), 0)
                start_new_op(name=tp_name, tool_number=tp_tnum if tp_tnum > 0 else None)
                continue

            if s.startswith(";@COINCAM|OP|"):
                result.has_coincam_tags = True
                kv = _parse_kv_fields(s[len(";@COINCAM|OP|") :])
                oid = kv.get("id") or None
                strat = kv.get("strategy") or None
                oname = kv.get("name") or ""
                if cur_op is None or len(cur_op.xs) > 0 or (cur_op.op_id is not None and cur_op.op_id != oid):
                    start_new_op(op_id=oid, strategy=strat, name=oname)
                else:
                    cur_op.op_id = oid
                    if strat:
                        cur_op.strategy = strat
                        if not cur_op.role_explicit:
                            cur_op.cur_role_code = _default_role_code_for_strategy(strat)
                    if oname:
                        cur_op.name = oname
                continue

            if s.startswith(";@COINCAM|ROLE|"):
                result.has_coincam_tags = True
                role_str = s[len(";@COINCAM|ROLE|") :].split("|", 1)[0].strip().lower()
                if cur_op is None:
                    start_new_op()
                assert cur_op is not None
                cur_op.cur_role_code = _CHAIN_ROLE_TO_CODE.get(role_str, CHAIN_ROLE_FINISH)
                cur_op.role_explicit = True
                continue

            # Header metadata comments
            low = s.lower()
            if "coincam 3d circular surface warp" in low:
                result.has_baked_tps_warp = True
                continue
            if "z=0 height probe" in low or "z-probe" in low:
                if cur_op is None:
                    in_probing = True
                continue
            if s.startswith("; Program"):
                _, _, rhs = s.partition(":")
                result.program_title = rhs.strip()
                continue
            if s.startswith("; Blank"):
                m_dims = _BLANK_DIMS_RE.search(s)
                if m_dims:
                    result.blank_diameter_mm = _safe_float(m_dims.group(1), 0.0) or None
                    result.blank_thickness_mm = _safe_float(m_dims.group(2), 0.0) or None
                m_rim = _RIM_SHIFT_RE.search(s)
                if m_rim:
                    result.rim_z_shift_mm = _safe_float(m_rim.group(1), 0.0)
                m_off = _EXPORT_Z_OFFSET_RE.search(s)
                if m_off:
                    result.export_z_offset_mm = _safe_float(m_off.group(1), 0.0)
                result.z_shift_mm = result.rim_z_shift_mm + result.export_z_offset_mm
                continue

            m_tool = _TOOL_COMMENT_RE.match(s)
            if m_tool:
                t_num = _safe_int(m_tool.group(1), 0)
                t_name = m_tool.group(2).strip()
                if cur_op is not None and len(cur_op.xs) == 0:
                    if t_num > 0:
                        cur_op.tool_number = t_num
                    if t_name:
                        cur_op.tool_name = t_name
                continue

            m_op = _LEGACY_OP_RE.match(s)
            if m_op:
                op_name = m_op.group(1).strip()
                if cur_op is None or len(cur_op.xs) > 0:
                    start_new_op(name=op_name)
                else:
                    if not cur_op.name:
                        cur_op.name = op_name
                continue

            m_strat = _STRATEGY_COMMENT_RE.match(s)
            if m_strat and cur_op is not None and len(cur_op.xs) == 0:
                strat_val = m_strat.group(1).strip()
                if not cur_op.strategy:
                    cur_op.strategy = strat_val
                    if not cur_op.role_explicit:
                        cur_op.cur_role_code = _default_role_code_for_strategy(strat_val)
                continue

            continue

        # 3. Strip inline comments for G-code execution lines
        code_part = s.split(";", 1)[0]
        if "(" in code_part:
            code_part = _GCODE_PAREN_RE.sub("", code_part)
        code_part = code_part.strip().upper()
        if not code_part:
            continue

        words = _GCODE_WORD_RE.findall(code_part)
        if not words:
            continue

        g_codes: List[float] = []
        m_codes: List[int] = []
        t_val: Optional[int] = None
        s_val: Optional[int] = None
        x_val: Optional[float] = None
        y_val: Optional[float] = None
        z_val: Optional[float] = None
        f_val: Optional[float] = None

        for letter, num_str in words:
            if letter == "G":
                g_codes.append(float(num_str))
            elif letter == "M":
                m_codes.append(int(float(num_str)))
            elif letter == "T":
                t_val = int(float(num_str))
            elif letter == "S":
                s_val = int(float(num_str))
            elif letter == "X":
                x_val = float(num_str)
            elif letter == "Y":
                y_val = float(num_str)
            elif letter == "Z":
                z_val = float(num_str)
            elif letter == "F":
                f_val = float(num_str)

        # Handle tool change T<n> M6
        if t_val is not None and 6 in m_codes:
            active_tool_num = t_val
            if cur_op is not None:
                if len(cur_op.xs) > 0 and cur_op.tool_number != t_val:
                    start_new_op(tool_number=t_val)
                else:
                    cur_op.tool_number = t_val
                    if not cur_op.tool_name and t_val in result.tools_by_number:
                        cur_op.tool_name = str(result.tools_by_number[t_val].get("name", ""))
            continue

        # Ignore non-motion / probing / dwell / homing / machine-coord / end commands
        if any(g in (4.0, 10.0, 28.0, 32.0, 38.2, 38.3, 38.4, 38.5, 53.0) for g in g_codes):
            if any(g in (32.0, 38.2, 38.3) for g in g_codes) and cur_op is None:
                in_probing = True
            continue

        if s_val is not None and 3 in m_codes:
            in_probing = False
            if cur_op is None:
                start_new_op()
            assert cur_op is not None
            cur_op.rpm = max(0, min(30000, s_val))

        if 5 in m_codes and cur_op is not None and len(cur_op.xs) == 0 and "diamond drag" in raw_line.lower():
            cur_op.rpm = 0

        if any(m in (0, 2, 5, 30) for m in m_codes) and x_val is None and y_val is None and z_val is None:
            continue

        # Update modal motion mode
        for g in g_codes:
            if g == 0.0:
                motion_mode = 0
            elif g == 1.0:
                motion_mode = 1

        if f_val is not None and f_val > 0.0:
            cur_f = f_val

        if x_val is None and y_val is None and z_val is None:
            continue
        if motion_mode not in (0, 1):
            continue

        # Skip preamble Z-probe positioning moves before any operation starts
        if in_probing and cur_op is None:
            if x_val is not None:
                cur_x = x_val
            if y_val is not None:
                cur_y = y_val
            if z_val is not None:
                cur_z = z_val
            continue

        # Lazily create an operation if raw G-code has moves without headers
        if cur_op is None:
            start_new_op()
        assert cur_op is not None

        prev_x = cur_x
        prev_y = cur_y
        prev_z = cur_z

        new_x = x_val if x_val is not None else cur_x
        new_y = y_val if y_val is not None else cur_y
        new_z = z_val if z_val is not None else cur_z

        cur_x = new_x
        cur_y = new_y
        cur_z = new_z

        # Wait until Z is known on the very first rapid XY positioning move so we don't invent Z=0
        if new_z is None:
            continue

        nom_z = new_z - result.z_shift_mm
        if prev_z is None:
            # First point with known XYZ in this op
            cur_op.xs.append(new_x)
            cur_op.ys.append(new_y)
            cur_op.zs.append(nom_z)
            cur_op.kinds.append(MOVE_KIND_RAPID)
            cur_op.roles.append(cur_op.cur_role_code)
            continue

        dx = new_x - prev_x
        dy = new_y - prev_y
        dz = new_z - prev_z
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        if motion_mode == 0:
            kd = MOVE_KIND_RAPID
            cur_op.rapid_dist += dist
            cur_op.est_sec += (dist / 2500.0) * 60.0 * 1.15
        else:
            dxy = math.hypot(dx, dy)
            if dxy < 1e-5 and dz < -1e-5:
                kd = MOVE_KIND_PLUNGE
                cur_op.plunge_dist += dist
                cur_op.feed_z = cur_f
                cur_op.est_sec += (dist / max(cur_f, 1.0)) * 60.0 * 1.15
            elif abs(cur_f - 1000.0) < 0.5 and nom_z > 0.05:
                kd = MOVE_KIND_SKIM
                cur_op.rapid_dist += dist
                cur_op.est_sec += (dist / max(cur_f, 1.0)) * 60.0 * 1.15
            else:
                kd = MOVE_KIND_CUT
                cur_op.cut_dist += dist
                cur_op.feed_xy = cur_f
                cur_op.est_sec += (dist / max(cur_f, 1.0)) * 60.0 * 1.15
                if cur_op.cur_role_code == CHAIN_ROLE_PRE_RELIEF:
                    cur_op.pre_cut_dist += dist
                    if not cur_op.prev_was_pre_relief:
                        cur_op.pre_relief_transitions += 1
                    cur_op.prev_was_pre_relief = True
                else:
                    cur_op.main_cut_dist += dist
                    cur_op.prev_was_pre_relief = False

        cur_op.xs.append(new_x)
        cur_op.ys.append(new_y)
        cur_op.zs.append(nom_z)
        cur_op.kinds.append(kd)
        cur_op.roles.append(cur_op.cur_role_code)

    # Finalize non-empty operations into compact NumPy SoA arrays
    out_ops: List[ParsedNcOp] = []
    for b in builders:
        n = len(b.xs)
        if n == 0:
            continue
        xyz = np.empty((n, 3), dtype=np.float32)
        xyz[:, 0] = np.asarray(b.xs, dtype=np.float32)
        xyz[:, 1] = np.asarray(b.ys, dtype=np.float32)
        xyz[:, 2] = np.asarray(b.zs, dtype=np.float32)
        kind_arr = np.asarray(b.kinds, dtype=np.uint8)
        role_arr = np.asarray(b.roles, dtype=np.uint8)

        op_idx = len(out_ops)
        eff_op_id = b.op_id or f"imported_op_{op_idx + 1}"
        eff_name = b.name or f"Imported Op {op_idx + 1}"
        eff_tool_name = b.tool_name or (f"T{b.tool_number}" if b.tool_number > 0 else "Unknown Tool")
        eff_strategy = b.strategy or "spiral_finish"

        stats = OperationStats(
            operation_id=eff_op_id,
            operation_name=eff_name,
            tool_name=eff_tool_name,
            strategy=eff_strategy,
            cut_distance_mm=round(b.cut_dist, 1),
            rapid_distance_mm=round(b.rapid_dist, 1),
            plunge_distance_mm=round(b.plunge_dist, 1),
            estimated_time_sec=round(b.est_sec, 1),
            pre_relief_passes=b.pre_relief_transitions,
            pre_relief_cut_mm=round(b.pre_cut_dist, 1),
            main_cut_mm=round(b.main_cut_dist, 1),
            air_cut_saved_pct=0.0,
            volume_removed_mm3=0.0,
            remaining_uncut_area_pct=0.0,
        )
        out_ops.append(
            ParsedNcOp(
                index=op_idx,
                op_id=b.op_id,
                strategy=b.strategy,
                name=eff_name,
                tool_number=b.tool_number,
                tool_name=eff_tool_name,
                move_xyz=xyz,
                move_kind=kind_arr,
                move_role=role_arr,
                stats=stats,
                move_count=n,
                rpm=b.rpm,
                feed_xy=b.feed_xy,
                feed_z=b.feed_z,
            )
        )

    result.ops = out_ops
    if result.has_baked_tps_warp:
        result.warnings.append(
            "This .nc file contains baked 3D Circular Surface Warp (TPS) Z offsets; imported Z heights and simulated stock include the warped surface compensation."
        )
    return result


def compute_z_calibration_steps(
    project: CoinProject,
    side: Literal["obverse", "reverse"] = "obverse",
    ref_surface: Literal["flat_field", "rim"] = "flat_field",
    start_offset_mm: float = 0.05,
    end_offset_mm: float = -0.05,
    step_mm: float = 0.01,
    zero_at_post_facing_rim: bool = False,
) -> Dict[str, Any]:
    """Compute reference Z, rim shift, and step list for a Z-Skim Calibration pass."""
    side_setup = project.obverse if side == "obverse" else project.reverse
    face_depth = float(side_setup.face_depth)
    top_offset = float(side_setup.top_offset)
    is_proud_rim = (
        bool(side_setup.add_coin_rim)
        and float(side_setup.rim_width) > 0.0
        and top_offset > 0.0
    )

    if ref_surface == "rim":
        ref_z_nominal = -face_depth
    else:
        ref_z_nominal = -(face_depth + top_offset) if is_proud_rim else -face_depth

    rim_z_shift = face_depth if (zero_at_post_facing_rim and face_depth > 0.0) else 0.0
    ref_z = round(ref_z_nominal + rim_z_shift, 6)

    start_off = max(-1.0, min(2.0, float(start_offset_mm)))
    end_off = max(-1.0, min(2.0, float(end_offset_mm)))
    step = max(0.001, min(0.5, float(step_mm)))

    span = abs(start_off - end_off)
    n_intervals = int(math.floor(span / step + 1e-9))
    if n_intervals > 500:
        raise ValueError(
            f"Z-Skim Calibration step count ({n_intervals + 1}) exceeds maximum of 501 steps. "
            f"Narrow the offset range or increase step_mm."
        )
    direction = -1.0 if start_off >= end_off else 1.0
    offsets: List[float] = [round(start_off + direction * i * step, 6) for i in range(n_intervals + 1)]
    if abs(offsets[-1] - end_off) > 1e-6:
        offsets.append(round(end_off, 6))

    steps = [
        {
            "index": idx + 1,
            "offset_mm": off,
            "z_mm": round(ref_z + off, 6),
        }
        for idx, off in enumerate(offsets)
    ]
    return {
        "ref_surface": ref_surface,
        "is_proud_rim": is_proud_rim,
        "ref_z_nominal_mm": round(ref_z_nominal, 6),
        "rim_z_shift_mm": round(rim_z_shift, 6),
        "ref_z_mm": ref_z,
        "step_mm": step,
        "steps": steps,
    }


def _select_z_calibration_tool(
    project: CoinProject,
    side: Literal["obverse", "reverse"],
    tool_id: Optional[str],
) -> Tuple[ToolDefinition, Optional[OperationParams]]:
    """Resolve the requested tool (or pick a sensible finish/face endmill) and matching op."""
    ops_cfg = project.operations_obverse if side == "obverse" else project.operations_reverse
    tool_map: Dict[str, ToolDefinition] = {t.id: t for t in project.tools}
    if not project.tools:
        raise ValueError("Project has no tools defined.")

    tool: Optional[ToolDefinition] = tool_map.get(tool_id) if tool_id else None
    matched_op: Optional[OperationParams] = None

    if tool is not None:
        for op in ops_cfg:
            if op.tool_id == tool.id:
                matched_op = op
                break
        return tool, matched_op

    # Default: first enabled finish/face op's tool, or first finish/face tool, or first tool
    for op in ops_cfg:
        if op.enabled and op.tool_id in tool_map:
            strat = getattr(op.strategy, "value", str(op.strategy)).lower()
            if any(k in strat for k in ("finish", "face", "skim")):
                return tool_map[op.tool_id], op
    for op in ops_cfg:
        if op.enabled and op.tool_id in tool_map:
            return tool_map[op.tool_id], op
    for t in project.tools:
        if t.tool_type in (ToolType.FLAT, ToolType.BALL, ToolType.TAPERED_BALL):
            return t, None
    return project.tools[0], None


def generate_z_calibration_gcode(
    project: CoinProject,
    side: Literal["obverse", "reverse"] = "obverse",
    tool_id: Optional[str] = None,
    patch_x_mm: float = 0.0,
    patch_y_mm: float = 0.0,
    patch_diameter_mm: float = 4.0,
    ref_surface: Literal["flat_field", "rim"] = "flat_field",
    start_offset_mm: float = 0.05,
    end_offset_mm: float = -0.05,
    step_mm: float = 0.01,
    pause_mode: Literal["m0", "dwell"] = "m0",
    zero_at_post_facing_rim: bool = False,
    skip_tool_change: bool = False,
    rpm_override: Optional[int] = None,
    feed_xy_override: Optional[float] = None,
    feed_z_override: Optional[float] = None,
    stepover_override: Optional[float] = None,
) -> GeneratedGcodeFile:
    """
    Generate a Makera Z1 Z-Skim Calibration `.nc` file that cuts tiny stepped concentric/spiral
    skim patches from `start_offset_mm` down to `end_offset_mm` by `step_mm` (min 0.001 mm),
    pausing after each step (`M0` or `G4 P5`) so the operator can inspect and dial in exact
    sub-0.01 mm finishing Z offset before running a full-area cleanup pass.
    """
    tool, matched_op = _select_z_calibration_tool(project, side, tool_id)
    plan = compute_z_calibration_steps(
        project=project,
        side=side,
        ref_surface=ref_surface,
        start_offset_mm=start_offset_mm,
        end_offset_mm=end_offset_mm,
        step_mm=step_mm,
        zero_at_post_facing_rim=zero_at_post_facing_rim,
    )
    steps: List[Dict[str, float]] = plan["steps"]
    rim_z_shift = float(plan["rim_z_shift_mm"])
    ref_z = float(plan["ref_z_mm"])
    eff_step = float(plan["step_mm"])

    patch_x = float(patch_x_mm)
    patch_y = float(patch_y_mm)
    patch_diam = max(1.0, min(15.0, float(patch_diameter_mm)))
    patch_r = 0.5 * patch_diam

    is_diamond_drag = tool.tool_type == ToolType.DIAMOND_DRAG
    if rpm_override is not None:
        rpm = max(0, int(rpm_override))
    elif is_diamond_drag:
        rpm = 0
    elif matched_op is not None:
        rpm = max(0, int(matched_op.rpm))
    else:
        rpm = max(0, int(getattr(tool, "default_rpm", 16000) or 16000))

    if feed_xy_override is not None and float(feed_xy_override) > 0:
        feed_xy = float(feed_xy_override)
    elif matched_op is not None and float(matched_op.feed_xy) > 0:
        feed_xy = float(matched_op.feed_xy)
    else:
        feed_xy = float(getattr(tool, "default_feed_xy", 240.0) or 240.0)

    if feed_z_override is not None and float(feed_z_override) > 0:
        feed_z = float(feed_z_override)
    elif matched_op is not None and float(matched_op.feed_z) > 0:
        feed_z = float(matched_op.feed_z)
    else:
        feed_z = float(getattr(tool, "default_feed_z", 80.0) or 80.0)

    eff_tool_d = (
        float(tool.tip_diameter)
        if tool.tool_type in (ToolType.V_ENGRAVE, ToolType.TAPERED_BALL, ToolType.DIAMOND_DRAG)
        and float(tool.tip_diameter) > 0.0
        else float(tool.diameter)
    )
    eff_tool_d = max(0.05, eff_tool_d)

    if stepover_override is not None and float(stepover_override) > 0:
        stepover = float(stepover_override)
    elif matched_op is not None and float(matched_op.stepover) > 0:
        stepover = min(float(matched_op.stepover), max(0.05, 0.5 * eff_tool_d))
    else:
        stepover = max(0.05, min(0.45 * eff_tool_d, 0.5))

    max_center_r = max(0.0, patch_r - 0.5 * eff_tool_d)
    effective_safe_z = max(0.5, float(project.blank.safe_z) + rim_z_shift)

    # Build spiral XY points once (reused for every calibration step)
    spiral_pts: List[Tuple[float, float]] = []
    if max_center_r < 0.05:
        tiny_r = min(0.05, 0.25 * patch_r)
        segs = 16
        for k in range(segs + 1):
            ang = 2.0 * math.pi * (k / segs)
            spiral_pts.append((patch_x + tiny_r * math.cos(ang), patch_y + tiny_r * math.sin(ang)))
    else:
        # Archimedean spiral outward from center to max_center_r, then clean perimeter circle
        n_turns = max(1.0, max_center_r / max(0.02, stepover))
        theta_end = 2.0 * math.pi * n_turns
        segs_per_turn = 24
        total_segs = max(24, int(math.ceil(n_turns * segs_per_turn)))
        for k in range(1, total_segs + 1):
            t = k / total_segs
            theta = t * theta_end
            r = t * max_center_r
            spiral_pts.append((patch_x + r * math.cos(theta), patch_y + r * math.sin(theta)))
        # Clean perimeter ring at r = max_center_r
        ring_segs = 32
        start_ang = theta_end
        for k in range(1, ring_segs + 1):
            ang = start_ang + 2.0 * math.pi * (k / ring_segs)
            spiral_pts.append((patch_x + max_center_r * math.cos(ang), patch_y + max_center_r * math.sin(ang)))

    # Estimate cut time for ;@MKR|TIME
    cut_len_per_step = 0.0
    px_prev, py_prev = patch_x, patch_y
    for sx, sy in spiral_pts:
        cut_len_per_step += math.hypot(sx - px_prev, sy - py_prev)
        px_prev, py_prev = sx, sy
    est_sec = len(steps) * (
        (cut_len_per_step / max(1.0, feed_xy)) * 60.0
        + (abs(effective_safe_z - ref_z) / max(1.0, feed_z)) * 60.0
        + (5.0 if pause_mode == "dwell" else 2.0)
    )

    clean_tool_name = _sanitize_mkr_text(tool.name)
    mat_group, mat_name = _format_mkr_material(project.blank)
    d_str = _fmt_mkr_num(project.blank.diameter)
    h_str = _fmt_mkr_num(project.blank.thickness)
    z_orig_str = _fmt_mkr_num(0.5 * float(project.blank.thickness))

    lines: List[str] = [
        ";@MKR|BEGIN",
        ";@MKR|SCHEMA|v=1.0.0",
        ";@MKR|MACHINE|id=Z1|name=Makera Z1",
        f";@MKR|MATERIAL|id=|name3=other|name1={mat_group}|name2={mat_name}",
        f";@MKR|STOCK|id=cuboid|length={d_str}|width={d_str}|height={h_str}|diameter={d_str}",
        f";@MKR|ORIGIN|id=2|type_name=topCenter|x=0|y=0|z={z_orig_str}",
        ";@MKR|CAM|id=MakeraStudio|name=MakeraStudio|v=0.1.3.0",
        ";@MKR|UNIT|value=mm",
        ";@MKR|MAXFEEDRATE|value=1200",
        _format_mkr_tool_line(tool),
        f";@MKR|TIME|seconds={est_sec:.2f}",
        f";@MKR|TOOLPATH|number=1|tool_number={int(tool.tool_number)}|name=[T{int(tool.tool_number)}]Z-Skim Calibration",
        ";@MKR|END",
    ]

    if zero_at_post_facing_rim and rim_z_shift > 0.0:
        origin_note = f"Post-Facing Rim Top (Z=0 shifted +{rim_z_shift:.4f}mm from un-faced stock top)"
    elif zero_at_post_facing_rim:
        origin_note = "Post-facing rim Z=0 enabled (face_depth=0.0000mm, no shift)"
    else:
        origin_note = "Center Top X0 Y0 Z0"

    lines.extend(
        [
            f"; Program  : {project.name} - {side.upper()} Z-Skim Calibration",
            "; Generator: CoinCAM for Makera Z1 - Z-Skim Calibration Pass",
            f"; Blank    : Circular D={project.blank.diameter:.2f}mm, Thickness={project.blank.thickness:.2f}mm, Origin={origin_note}",
            f"; Tool Req : T{int(tool.tool_number)}: {clean_tool_name} (D={tool.diameter}mm)",
            f"; Patch    : Center=({patch_x:.3f}, {patch_y:.3f})mm, D={patch_diam:.2f}mm, Ref={ref_surface} (Z={ref_z:.4f}mm)",
            f"; Steps    : {len(steps)} steps ({steps[0]['offset_mm']:+.4f} -> {steps[-1]['offset_mm']:+.4f}mm by {eff_step:.4f}mm), Pause={pause_mode.upper()}",
            "",
            "G90 G21 G54",
        ]
    )

    if project.autolevel.mode == AutoLevelMode.NONE:
        lines.append("M370 ; Clear active bed-leveling mesh")

    lines.append(";@MKR|TOOLPATH_START|toolpath_number=1")
    lines.append("")
    lines.append(f"; T{int(tool.tool_number)}-{clean_tool_name}")
    lines.append("; Operation: Z-Skim Calibration")
    lines.append("")

    if skip_tool_change:
        lines.append("; M6 SKIPPED (Tool already loaded & Z-calibrated)")
    else:
        lines.append(f"T{int(tool.tool_number)} M6")

    if project.post.use_air_assist:
        lines.append("M7")

    lines.append("G53 G0 Z-1.0000")
    lines.append(f"G0 X{patch_x:.4f} Y{patch_y:.4f}")

    if is_diamond_drag or rpm <= 0:
        lines.append("M5 ; Spindle OFF (Diamond Drag Bit)")
    else:
        lines.append(f"S{rpm} M3")
        if project.post.spindle_warmup_sec > 0.05:
            lines.append(f"G4 P{project.post.spindle_warmup_sec:.1f}")

    high_z = max(15.0, effective_safe_z)
    if high_z > effective_safe_z + 1e-4:
        lines.append(f"G0 Z{high_z:.4f}")
    lines.append(f"G0 Z{effective_safe_z:.4f}")

    total_n = len(steps)
    for st in steps:
        idx = int(st["index"])
        off = float(st["offset_mm"])
        z_cut = float(st["z_mm"])
        lines.append("")
        lines.append(
            f"; === CALIBRATION STEP {idx}/{total_n}: offset = {off:+.4f} mm (Z = {z_cut:.4f} mm) ==="
        )
        lines.append(f"G0 X{patch_x:.4f} Y{patch_y:.4f}")
        lines.append(f"G1 Z{z_cut:.4f} F{feed_z:.1f}")
        first_seg = True
        for sx, sy in spiral_pts:
            if first_seg:
                lines.append(f"G1 X{sx:.4f} Y{sy:.4f} F{feed_xy:.1f}")
                first_seg = False
            else:
                lines.append(f"G1 X{sx:.4f} Y{sy:.4f}")
        lines.append(f"G0 Z{effective_safe_z:.4f}")
        if pause_mode == "dwell":
            lines.append(f"G4 P5 ; Dwell 5s to inspect patch (offset {off:+.4f}mm)")
        else:
            lines.append(
                f"M0 ; Inspect patch (offset {off:+.4f}mm) — Resume for next step or Stop"
            )

    lines.append("")
    if project.post.use_air_assist:
        lines.append("M9")
    lines.append("M05")
    if project.post.return_g28_at_end:
        lines.append("G28")
    lines.append("M02")

    content = "\n".join(lines) + "\n"
    base_slug = f"{_slugify(project.name)}_{side}"
    fname = f"{base_slug}_z_cal_T{int(tool.tool_number)}.nc"
    summary = (
        f"Z-Skim Calibration ({total_n} steps: {steps[0]['offset_mm']:+.4f} → {steps[-1]['offset_mm']:+.4f} mm "
        f"by {eff_step:.4f} mm, ref={ref_surface} @ Z={ref_z:.4f} mm)"
    )
    if skip_tool_change:
        summary = f"M6 Skipped · {summary}"
    return GeneratedGcodeFile(
        filename=fname,
        content=content,
        line_count=len(lines),
        auto_level_summary=summary,
        tag_bytes_delta=0,
    )


def _escape_xml_attr(text: str) -> str:
    return (
        str(text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def _sanitize_svg_id(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(text or "").strip()).strip("_")
    return cleaned or "aniso"


def _fmt_svg_coord(val: float) -> str:
    v = float(val)
    if abs(v) < 0.0005:
        v = 0.0
    return f"{v:.3f}"


def _extract_cut_polylines_xy(res: OperationResult) -> List[List[Tuple[float, float]]]:
    """Reconstruct continuous XY polylines from consecutive Cut moves without decimation."""
    polylines: List[List[Tuple[float, float]]] = []
    cur: List[Tuple[float, float]] = []

    m_xyz = object.__getattribute__(res, "move_xyz")
    m_kind = object.__getattribute__(res, "move_kind")
    if m_xyz is not None and m_kind is not None:
        n = int(m_xyz.shape[0])
        if n == 0:
            return polylines
        xs = m_xyz[:, 0].tolist()
        ys = m_xyz[:, 1].tolist()
        kinds = m_kind.tolist()
        prev_x = 0.0
        prev_y = 0.0
        has_prev = False
        for i in range(n):
            x = float(xs[i])
            y = float(ys[i])
            if kinds[i] == MOVE_KIND_CUT:
                if not cur:
                    if has_prev:
                        cur.append((prev_x, prev_y))
                    if not cur or abs(x - cur[-1][0]) > 1e-6 or abs(y - cur[-1][1]) > 1e-6:
                        cur.append((x, y))
                else:
                    if abs(x - cur[-1][0]) > 1e-6 or abs(y - cur[-1][1]) > 1e-6:
                        cur.append((x, y))
            else:
                if len(cur) >= 2:
                    polylines.append(cur)
                cur = []
            prev_x = x
            prev_y = y
            has_prev = True
        if len(cur) >= 2:
            polylines.append(cur)
        return polylines

    moves = res.moves
    prev_x = 0.0
    prev_y = 0.0
    has_prev = False
    for m in moves:
        x = float(m.x)
        y = float(m.y)
        if m.kind == "cut":
            if not cur:
                if has_prev:
                    cur.append((prev_x, prev_y))
                if not cur or abs(x - cur[-1][0]) > 1e-6 or abs(y - cur[-1][1]) > 1e-6:
                    cur.append((x, y))
            else:
                if abs(x - cur[-1][0]) > 1e-6 or abs(y - cur[-1][1]) > 1e-6:
                    cur.append((x, y))
        else:
            if len(cur) >= 2:
                polylines.append(cur)
            cur = []
        prev_x = x
        prev_y = y
        has_prev = True
    if len(cur) >= 2:
        polylines.append(cur)
    return polylines


def export_anisotropic_svg(
    project: CoinProject,
    side: Literal["obverse", "reverse"],
    op_results: List[OperationResult],
    op_id: Optional[str] = None,
    include_outline: bool = True,
) -> Dict[str, Any]:
    """
    Export full-resolution 1:1 physical millimeter SVG of anisotropic_engrave toolpaths.
    Coordinate transform: svg_x = half_d + x_mm, svg_y = half_d - y_mm (Y flipped to match 3D viewport).
    """
    side_key = "reverse" if side == "reverse" else "obverse"
    side_setup = project.reverse if side_key == "reverse" else project.obverse
    side_ops = project.operations_reverse if side_key == "reverse" else project.operations_obverse
    results_by_id: Dict[str, OperationResult] = {r.op_id: r for r in op_results}

    selected_pairs: List[Tuple[OperationParams, OperationResult]] = []
    target_op_for_slug: Optional[OperationParams] = None

    if op_id is not None and str(op_id).strip() != "":
        req_id = str(op_id).strip()
        op_match = next((o for o in side_ops if o.id == req_id), None)
        if op_match is None:
            raise ValueError(f"Operation '{req_id}' not found on {side_key} side.")
        if op_match.strategy != StrategyType.ANISOTROPIC_ENGRAVE:
            raise ValueError(f"Operation '{op_match.name}' is not an anisotropic_engrave operation.")
        res_match = results_by_id.get(req_id)
        if res_match is None:
            raise ValueError("Generate toolpaths first before exporting SVG.")
        selected_pairs.append((op_match, res_match))
        target_op_for_slug = op_match
    else:
        enabled_aniso = [
            o for o in side_ops if o.enabled and o.strategy == StrategyType.ANISOTROPIC_ENGRAVE
        ]
        if not enabled_aniso:
            raise ValueError("No enabled anisotropic engrave operations on this side.")
        for o in enabled_aniso:
            r = results_by_id.get(o.id)
            if r is not None:
                selected_pairs.append((o, r))
        if not selected_pairs:
            raise ValueError("Generate toolpaths first before exporting SVG.")

    diameter = max(1.0, float(project.blank.diameter))
    half_d = 0.5 * diameter
    d_str = _fmt_svg_coord(diameter)
    half_d_str = _fmt_svg_coord(half_d)

    lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{d_str}mm" height="{d_str}mm" '
            f'viewBox="0 0 {d_str} {d_str}">'
        ),
    ]

    if include_outline:
        lines.append('  <g id="coin_outline" fill="none" stroke="#999999" stroke-width="0.1">')
        lines.append(f'    <circle cx="{half_d_str}" cy="{half_d_str}" r="{half_d_str}"/>')
        if side_setup.add_coin_rim and float(side_setup.rim_width) > 0.0:
            r_cut = max(0.5, half_d - float(project.blank.rim_margin))
            r_inner = max(0.0, r_cut - float(side_setup.rim_width))
            if r_inner > 0.0:
                lines.append(
                    f'    <circle cx="{half_d_str}" cy="{half_d_str}" r="{_fmt_svg_coord(r_inner)}"/>'
                )
        lines.append("  </g>")

    total_polylines = 0
    total_segments = 0

    for op, res in selected_pairs:
        sanitized_id = _sanitize_svg_id(op.id)
        escaped_name = _escape_xml_attr(op.name or op.id)
        lines.append(
            f'  <g id="op_{sanitized_id}" data-op-name="{escaped_name}" '
            f'fill="none" stroke="#000000" stroke-width="0.05" '
            f'stroke-linecap="round" stroke-linejoin="round">'
        )
        polylines = _extract_cut_polylines_xy(res)
        for poly in polylines:
            if len(poly) < 2:
                continue
            total_polylines += 1
            total_segments += len(poly) - 1
            parts: List[str] = []
            for idx, (x_mm, y_mm) in enumerate(poly):
                sx = _fmt_svg_coord(half_d + x_mm)
                sy = _fmt_svg_coord(half_d - y_mm)
                prefix = "M " if idx == 0 else "L "
                parts.append(f"{prefix}{sx},{sy}")
            d_attr = " ".join(parts)
            lines.append(f'    <path d="{d_attr}"/>')
        lines.append("  </g>")

    lines.append("</svg>")
    svg_str = "\n".join(lines) + "\n"

    project_slug = _slugify(project.name)
    if target_op_for_slug is not None:
        op_slug = _slugify(target_op_for_slug.name or target_op_for_slug.id)
        filename = f"{project_slug}_{side_key}_{op_slug}.svg"
    else:
        filename = f"{project_slug}_{side_key}_anisotropic.svg"

    return {
        "ok": True,
        "filename": filename,
        "svg": svg_str,
        "polyline_count": total_polylines,
        "segment_count": total_segments,
        "op_count": len(selected_pairs),
    }
