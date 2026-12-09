use crate::autolevel::{
    build_z_probe_gcode_lines, compute_inscribed_g32, warp_toolpath_moves, ThinPlateSplineSurface,
};
use crate::models::{
    AutoLevelMode, BlankSetup, CoinProject, MoveKind, OperationParams, OperationResult,
    PostProcessorConfig, StrategyType, ToolCategory, ToolDefinition, ToolType, ToolpathMove,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct GeneratedGcodeFile {
    pub filename: String,
    pub content: String,
    pub line_count: usize,
    pub auto_level_summary: String,
}

fn slugify(text: &str) -> String {
    let mut s = String::with_capacity(text.len());
    let mut last_us = false;
    for ch in text.trim().chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                s.push(lc);
            }
            last_us = false;
        } else if !last_us {
            s.push('_');
            last_us = true;
        }
    }
    let trimmed = s.trim_matches('_');
    if trimmed.is_empty() {
        "coin_job".to_string()
    } else {
        trimmed.to_string()
    }
}

fn fmt_mkr_num(val: f64) -> String {
    let v = (val * 10000.0).round() / 10000.0;
    if v.abs() < 1e-9 {
        return "0".to_string();
    }
    let mut s = format!("{v:.4}");
    while s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.pop();
    }
    if s.is_empty() || s == "-0" || s == "-0.0" {
        "0".to_string()
    } else {
        s
    }
}

fn sanitize_mkr_text(text: &str) -> String {
    text.replace('\r', "")
        .replace('\n', " ")
        .replace('|', "/")
        .trim()
        .to_string()
}

fn format_mkr_material(blank: &BlankSetup) -> (&'static str, String) {
    let clean = sanitize_mkr_text(&blank.material_preset);
    let key = clean.to_ascii_lowercase();
    match key.as_str() {
        "brass" => ("Copper Alloys", "Brass".to_string()),
        "copper" => ("Copper Alloys", "Copper".to_string()),
        "aluminum" | "aluminium" => ("Aluminum Alloys", "Aluminum".to_string()),
        "silver" => ("Precious Metals", "Silver".to_string()),
        "gold" => ("Precious Metals", "Gold".to_string()),
        _ => {
            if clean.is_empty() {
                ("Metals", "Metal".to_string())
            } else {
                let mut chars = clean.chars();
                let titled = match chars.next() {
                    Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                    None => "Metal".to_string(),
                };
                ("Metals", titled)
            }
        }
    }
}

fn is_chamfer_tool(tool: &ToolDefinition) -> bool {
    if tool.category == Some(ToolCategory::Chamfer) {
        return true;
    }
    if tool.category.is_none() && tool.tool_type == ToolType::VEngrave {
        if tool.name.to_ascii_lowercase().contains("chamfer") || tool.included_angle_deg >= 80.0 {
            return true;
        }
    }
    false
}

fn format_mkr_tool_line(tool: &ToolDefinition) -> String {
    let clean_name = sanitize_mkr_text(&tool.name);
    let fl = fmt_mkr_num(tool.flute_length);
    let d = fmt_mkr_num(tool.diameter);
    let tip_d = fmt_mkr_num(tool.tip_diameter);
    let inc_deg = tool.included_angle_deg;

    let (mkr_type, shoulder, flute, diam, tip, corner_r, angle, half_angle) =
        if tool.tool_type == ToolType::Flat {
            (
                "Flat End",
                fl.clone(),
                fl,
                d.clone(),
                d,
                "0".to_string(),
                "0".to_string(),
                "0".to_string(),
            )
        } else if tool.tool_type == ToolType::Ball {
            (
                "Ball Nose",
                fl.clone(),
                fl,
                d,
                "0".to_string(),
                fmt_mkr_num(0.5 * tool.diameter),
                "0".to_string(),
                "0".to_string(),
            )
        } else if is_chamfer_tool(tool) {
            (
                "V-Bit",
                "0".to_string(),
                fl,
                d,
                tip_d,
                "0".to_string(),
                fmt_mkr_num(inc_deg),
                "0".to_string(),
            )
        } else if tool.tool_type == ToolType::TaperedBall {
            (
                "Engraving",
                "0".to_string(),
                fl,
                d,
                tip_d,
                fmt_mkr_num(0.5 * tool.tip_diameter),
                "0".to_string(),
                fmt_mkr_num(0.5 * inc_deg),
            )
        } else {
            (
                "Engraving",
                "0".to_string(),
                fl,
                d,
                tip_d,
                "0".to_string(),
                "0".to_string(),
                fmt_mkr_num(0.5 * inc_deg),
            )
        };

    format!(
        ";@MKR|TOOL|number={}|id=|name={}|type={}|handlediameter=3.175|sticklength=0|shoulderlength={}|flutelength={}|diameter={}|tipdiameter={}|cornerradius={}|angle={}|halfAngle={}",
        tool.tool_number,
        clean_name,
        mkr_type,
        shoulder,
        flute,
        diam,
        tip,
        corner_r,
        angle,
        half_angle
    )
}

struct PreparedBlock<'a> {
    op: &'a OperationParams,
    tool: &'a ToolDefinition,
    moves: Vec<ToolpathMove>,
    est_sec: f64,
}

fn build_mkr_header_lines(blank: &BlankSetup, blocks: &[&PreparedBlock<'_>]) -> Vec<String> {
    let (mat_group, mat_name) = format_mkr_material(blank);
    let d_str = fmt_mkr_num(blank.diameter);
    let h_str = fmt_mkr_num(blank.thickness);
    let z_orig_str = fmt_mkr_num(0.5 * blank.thickness);

    let mut unique_tools_by_num: BTreeMap<i32, &ToolDefinition> = BTreeMap::new();
    let mut file_est_seconds = 0.0_f64;
    for blk in blocks {
        unique_tools_by_num
            .entry(blk.tool.tool_number)
            .or_insert(blk.tool);
        file_est_seconds += blk.est_sec;
    }
    file_est_seconds = file_est_seconds.max(0.0);

    let mut mkr_lines = vec![
        ";@MKR|BEGIN".to_string(),
        ";@MKR|SCHEMA|v=1.0.0".to_string(),
        ";@MKR|MACHINE|id=Z1|name=Makera Z1".to_string(),
        format!(";@MKR|MATERIAL|id=|name3=other|name1={mat_group}|name2={mat_name}"),
        format!(";@MKR|STOCK|id=cuboid|length={d_str}|width={d_str}|height={h_str}|diameter={d_str}"),
        format!(";@MKR|ORIGIN|id=2|type_name=topCenter|x=0|y=0|z={z_orig_str}"),
        ";@MKR|CAM|id=MakeraStudio|name=MakeraStudio|v=0.1.3.0".to_string(),
        ";@MKR|UNIT|value=mm".to_string(),
        ";@MKR|MAXFEEDRATE|value=1200".to_string(),
    ];

    for tool in unique_tools_by_num.values() {
        mkr_lines.push(format_mkr_tool_line(tool));
    }

    mkr_lines.push(format!(";@MKR|TIME|seconds={file_est_seconds:.2}"));

    for (idx, blk) in blocks.iter().enumerate() {
        let t_num = blk.tool.tool_number;
        let clean_op_name = sanitize_mkr_text(&blk.op.name);
        let t_prefix = format!("[T{t_num}]");
        let tp_name = if clean_op_name.starts_with(&t_prefix) {
            clean_op_name
        } else {
            format!("{t_prefix}{clean_op_name}")
        };
        mkr_lines.push(format!(
            ";@MKR|TOOLPATH|number={}|tool_number={}|name={}",
            idx + 1,
            t_num,
            tp_name
        ));
    }

    mkr_lines.push(";@MKR|END".to_string());
    mkr_lines
}

fn build_thumbnail_gcode_lines(
    post: &PostProcessorConfig,
    thumbnail_png_b64: Option<&str>,
) -> Vec<String> {
    if !post.include_thumbnail {
        return Vec::new();
    }
    let Some(raw) = thumbnail_png_b64 else {
        return Vec::new();
    };
    let mut b64 = raw.trim();
    if b64.is_empty() {
        return Vec::new();
    }
    if let Some(comma) = b64.find(',') {
        let prefix = &b64[..comma.min(40)];
        if prefix.to_ascii_lowercase().starts_with("data:image") {
            b64 = b64[comma + 1..].trim();
        }
    }
    if b64.is_empty() {
        return Vec::new();
    }

    let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
    if cleaned.is_empty() {
        return Vec::new();
    }

    let mut lines = Vec::with_capacity(cleaned.len() / 100 + 3);
    lines.push(";(thumbnail_image_begin)".to_string());
    let bytes = cleaned.as_bytes();
    for chunk in bytes.chunks(100) {
        let mut line = String::with_capacity(chunk.len() + 1);
        line.push(';');
        line.push_str(std::str::from_utf8(chunk).unwrap_or(""));
        lines.push(line);
    }
    lines.push(";(thumbnail_image_end)".to_string());
    lines
}

#[allow(clippy::too_many_arguments)]
fn emit_operation_block(
    lines: &mut Vec<String>,
    op: &OperationParams,
    tool: &ToolDefinition,
    moves: &[ToolpathMove],
    blank: &BlankSetup,
    post: &PostProcessorConfig,
    emit_tool_change: bool,
    current_tool_num: Option<i32>,
    is_first_op_in_file: bool,
    prev_z: Option<f64>,
    toolpath_number: usize,
    safe_z_override: Option<f64>,
) -> i32 {
    let has_prior_op = !is_first_op_in_file;
    let need_swap = emit_tool_change && (current_tool_num != Some(tool.tool_number));
    let is_initial_entry = is_first_op_in_file || need_swap;

    let clean_tool_name = sanitize_mkr_text(&tool.name);
    let clean_op_name = sanitize_mkr_text(&op.name);

    if has_prior_op && need_swap {
        if post.use_air_assist {
            lines.push("M9".to_string());
        }
        lines.push(format!(
            ";@MKR|TOOLPATH_START|toolpath_number={toolpath_number}"
        ));
        lines.push("M5".to_string());
    } else {
        lines.push(format!(
            ";@MKR|TOOLPATH_START|toolpath_number={toolpath_number}"
        ));
    }

    lines.push(String::new());
    lines.push(format!("; T{}-{clean_tool_name}", tool.tool_number));
    lines.push(format!("; Operation: {clean_op_name}"));
    lines.push(format!(
        "; Strategy : {} | Stepover: {:.3}mm | Max Stepdown: {:.3}mm",
        op.strategy.as_str(),
        op.stepover,
        op.max_stepdown
    ));
    lines.push(String::new());

    if need_swap {
        lines.push(format!("T{} M6", tool.tool_number));
    } else if !emit_tool_change && is_first_op_in_file {
        lines.push("; M6 SKIPPED (Tool already loaded & Z-calibrated)".to_string());
    }

    if post.use_air_assist && is_initial_entry {
        lines.push("M7".to_string());
    }

    let safe_z = safe_z_override.unwrap_or(blank.safe_z);
    let (entry_x, entry_y) = moves.first().map(|m| (m.x, m.y)).unwrap_or((0.0, 0.0));

    let cur_z = if is_initial_entry {
        lines.push("G53 G0 Z-1.0000".to_string());
        None
    } else {
        let mut cz = prev_z;
        if cz.is_none() || cz.unwrap() < safe_z - 1e-4 {
            lines.push(format!("G0 Z{safe_z:.4}"));
            cz = Some(safe_z);
        }
        cz
    };

    lines.push(format!("G0 X{entry_x:.4} Y{entry_y:.4}"));
    if tool.tool_type == ToolType::DiamondDrag || op.rpm == 0 {
        lines.push("M5 ; Spindle OFF (Diamond Drag Bit)".to_string());
    } else {
        lines.push(format!("S{} M3", op.rpm));
        if post.spindle_warmup_sec > 0.05 {
            lines.push(format!("G4 P{:.1}", post.spindle_warmup_sec));
        }
    }

    let mut last_z = if is_initial_entry {
        let high_z = safe_z.max(15.0);
        if high_z > safe_z + 1e-4 {
            lines.push(format!("G0 Z{high_z:.4}"));
        }
        lines.push(format!("G0 Z{safe_z:.4}"));
        Some(safe_z)
    } else {
        cur_z
    };

    let mut active_feed: Option<f64> = None;
    let mut last_x: Option<f64> = Some(entry_x);
    let mut last_y: Option<f64> = Some(entry_y);

    for mv in moves {
        let is_rapid = mv.kind == MoveKind::Rapid;
        let has_x = last_x.map_or(true, |lx| (mv.x - lx).abs() > 1e-5);
        let has_y = last_y.map_or(true, |ly| (mv.y - ly).abs() > 1e-5);
        let has_z = last_z.map_or(true, |lz| (mv.z - lz).abs() > 1e-5);

        if !(has_x || has_y || has_z) {
            continue;
        }

        if is_rapid {
            active_feed = None;
            if (has_x || has_y) && has_z {
                let mut xy_parts = vec!["G0".to_string()];
                if has_x {
                    xy_parts.push(format!("X{:.4}", mv.x));
                }
                if has_y {
                    xy_parts.push(format!("Y{:.4}", mv.y));
                }
                let z_line = format!("G0 Z{:.4}", mv.z);
                if let Some(lz) = last_z {
                    if mv.z > lz + 1e-5 {
                        lines.push(z_line);
                        lines.push(xy_parts.join(" "));
                    } else {
                        lines.push(xy_parts.join(" "));
                        lines.push(z_line);
                    }
                } else {
                    lines.push(xy_parts.join(" "));
                    lines.push(z_line);
                }
            } else {
                let mut parts = vec!["G0".to_string()];
                if has_x {
                    parts.push(format!("X{:.4}", mv.x));
                }
                if has_y {
                    parts.push(format!("Y{:.4}", mv.y));
                }
                if has_z {
                    parts.push(format!("Z{:.4}", mv.z));
                }
                lines.push(parts.join(" "));
            }

            if has_x {
                last_x = Some(mv.x);
            }
            if has_y {
                last_y = Some(mv.y);
            }
            if has_z {
                last_z = Some(mv.z);
            }
            continue;
        }

        let target_feed = match mv.kind {
            MoveKind::Plunge => mv.feed_override.unwrap_or(op.feed_z),
            MoveKind::Skim => 1000.0,
            _ => mv.feed_override.unwrap_or(op.feed_xy),
        };

        let mut parts = vec!["G1".to_string()];
        if has_x {
            parts.push(format!("X{:.4}", mv.x));
            last_x = Some(mv.x);
        }
        if has_y {
            parts.push(format!("Y{:.4}", mv.y));
            last_y = Some(mv.y);
        }
        if has_z {
            parts.push(format!("Z{:.4}", mv.z));
            last_z = Some(mv.z);
        }

        if active_feed.map_or(true, |af| (target_feed - af).abs() > 0.1) {
            parts.push(format!("F{target_feed:.1}"));
            active_feed = Some(target_feed);
        }

        lines.push(parts.join(" "));
    }

    if last_z.map_or(true, |lz| (lz - safe_z).abs() > 1e-4 && lz < safe_z - 1e-4) {
        lines.push(format!("G0 Z{safe_z:.4}"));
    }

    tool.tool_number
}

#[allow(clippy::too_many_arguments)]
pub fn export_side_gcode(
    project: &CoinProject,
    side: &str,
    op_results: &[OperationResult],
    thumbnail_png_b64: Option<&str>,
    selected_op_ids: Option<&[String]>,
    zero_at_post_facing_rim: bool,
    z_offset_mm: f64,
    skip_tool_change: bool,
) -> Vec<GeneratedGcodeFile> {
    let selected_set: Option<HashSet<&str>> =
        selected_op_ids.map(|ids| ids.iter().map(|s| s.as_str()).collect());

    let effective_results: Vec<&OperationResult> = match &selected_set {
        Some(set) => op_results
            .iter()
            .filter(|r| set.contains(r.op_id.as_str()))
            .collect(),
        None => op_results.iter().collect(),
    };

    let is_obverse = side == "obverse";
    let ops_cfg = if is_obverse {
        &project.operations_obverse
    } else {
        &project.operations_reverse
    };
    let side_setup = if is_obverse {
        &project.obverse
    } else {
        &project.reverse
    };
    let op_map: HashMap<&str, &OperationParams> =
        ops_cfg.iter().map(|o| (o.id.as_str(), o)).collect();
    let tool_map: HashMap<&str, &ToolDefinition> =
        project.tools.iter().map(|t| (t.id.as_str(), t)).collect();
    let al = &project.autolevel;
    let measurements = if is_obverse {
        &al.measurements_obverse
    } else {
        &al.measurements_reverse
    };

    let (z_probe_lines, z_probe_summary) = if al.z_probe_enabled {
        build_z_probe_gcode_lines(&project.blank, Some(side_setup), al)
    } else {
        (Vec::new(), String::new())
    };

    let mut tps_surface: Option<ThinPlateSplineSurface> = None;
    let mut al_header_lines: Vec<String> = Vec::new();
    let al_summary: String;

    match al.mode {
        AutoLevelMode::InscribedG32 => {
            let g32 = compute_inscribed_g32(project.blank.diameter, al);
            al_summary = format!(
                "Inscribed-Square Firmware G32 ({:.2}x{:.2}mm, {}x{} pts)",
                g32.width_a, g32.length_b, g32.grid_points_x, g32.grid_points_y
            );
            al_header_lines.push(format!(
                "; Auto-Leveling: Safe Inscribed-Square G32 inside {:.1}mm round blank",
                project.blank.diameter
            ));
            al_header_lines.push("M370".to_string());
            al_header_lines.push(g32.gcode_command);
            if al.z_probe_enabled && al.z_probe_pause_prompt {
                let retract_after_g32 = project
                    .blank
                    .safe_z
                    .max(al.probe_clearance_z + al.z_probe_offset);
                al_header_lines.push(format!("G0 Z{retract_after_g32:.3}"));
                al_header_lines.push("; Detach Z-probe clip/puck before spindle start!".to_string());
                al_header_lines.push("M0".to_string());
            }
        }
        AutoLevelMode::OfflineCircular | AutoLevelMode::LiveZ1Probe => {
            let valid_meas: Vec<_> = measurements.iter().filter(|m| m.z.is_some()).cloned().collect();
            if valid_meas.len() >= 3 {
                let surf = ThinPlateSplineSurface::new(&valid_meas, 1e-5);
                let mut zmin = f64::INFINITY;
                let mut zmax = f64::NEG_INFINITY;
                for m in &valid_meas {
                    if let Some(zv) = m.z {
                        zmin = zmin.min(zv);
                        zmax = zmax.max(zv);
                    }
                }
                let z_span = zmax - zmin;
                al_summary = format!(
                    "Baked 3D Circular Thin-Plate Spline Warp ({} circular pts, ΔZ={:.4}mm)",
                    valid_meas.len(),
                    z_span
                );
                al_header_lines.push(format!(
                    "; Auto-Leveling: CoinCAM 3D Circular Surface Warp from {} polar points, span={:.4}mm",
                    valid_meas.len(),
                    z_span
                ));
                al_header_lines.push("M370".to_string());
                tps_surface = Some(surf);
            } else {
                al_summary = "WARNING: Circular Z-warp selected, but <3 probe points loaded (output is unwarped!)".to_string();
                al_header_lines.push(
                    "; WARNING: Fewer than 3 circular probe measurements provided; toolpath Z is UNCOMPENSATED".to_string(),
                );
                al_header_lines.push("M370".to_string());
            }
        }
        AutoLevelMode::None => {
            al_summary = "Auto-leveling disabled (flat nominal Z)".to_string();
        }
    }

    let mut combined_summary = if al.z_probe_enabled {
        format!("{z_probe_summary} + {al_summary}")
    } else {
        al_summary
    };

    let rim_z_shift = if zero_at_post_facing_rim && side_setup.face_depth > 0.0 {
        side_setup.face_depth
    } else {
        0.0
    };
    let extra_z_offset = if z_offset_mm.is_finite() {
        z_offset_mm
    } else {
        0.0
    };
    let z_shift = rim_z_shift + extra_z_offset;
    let effective_safe_z = (project.blank.safe_z + z_shift).max(0.5);

    if zero_at_post_facing_rim {
        if rim_z_shift > 0.0 {
            combined_summary =
                format!("Z=0 at Post-Facing Rim (+{rim_z_shift:.4}mm) · {combined_summary}");
        } else {
            combined_summary = format!("Z=0 at Post-Facing Rim (0.0000mm) · {combined_summary}");
        }
    }
    if extra_z_offset.abs() > 1e-9 {
        combined_summary = format!("Export Z Offset ({extra_z_offset:+.4}mm) · {combined_summary}");
    }

    let mut prepared_blocks: Vec<PreparedBlock<'_>> = Vec::new();
    for res in &effective_results {
        let Some(&op) = op_map.get(res.op_id.as_str()) else {
            continue;
        };
        if res.moves.is_empty() {
            continue;
        }
        if selected_op_ids.is_none() && !op.enabled {
            continue;
        }
        let Some(&tool) = tool_map.get(op.tool_id.as_str()) else {
            continue;
        };

        let mut moves = if let Some(ref surf) = tps_surface {
            warp_toolpath_moves(
                &res.moves,
                surf,
                al.max_segment_length,
                (project.blank.safe_z - 0.5).max(2.5),
            )
        } else {
            res.moves.clone()
        };

        if z_shift.abs() > 1e-9 {
            for mv in &mut moves {
                mv.z += z_shift;
            }
        }

        prepared_blocks.push(PreparedBlock {
            op,
            tool,
            moves,
            est_sec: res.stats.estimated_time_sec,
        });
    }

    let distinct_tool_nums: HashSet<i32> = prepared_blocks
        .iter()
        .map(|b| b.tool.tool_number)
        .collect();
    let effective_skip_m6 = skip_tool_change && distinct_tool_nums.len() == 1;
    let skip_m6_ignored_multi_tool = skip_tool_change && distinct_tool_nums.len() > 1;
    if effective_skip_m6 {
        combined_summary = format!("M6 Skipped (Tool already loaded) · {combined_summary}");
    } else if skip_m6_ignored_multi_tool {
        combined_summary = format!(
            "M6 Skip ignored (multi-tool export: {} tools) · {combined_summary}",
            distinct_tool_nums.len()
        );
    }

    let thumbnail_lines = if !prepared_blocks.is_empty() {
        build_thumbnail_gcode_lines(&project.post, thumbnail_png_b64)
    } else {
        Vec::new()
    };

    let base_slug = format!("{}_{}", slugify(&project.name), side);

    let make_preamble = |mkr_header_lines: Vec<String>,
                         title_suffix: &str,
                         tool_req_tags: &[String],
                         first_tool_for_probing: Option<&ToolDefinition>,
                         include_probing: bool|
     -> Vec<String> {
        let prog_title = format!(
            "{} - {}{}",
            project.name,
            side.to_ascii_uppercase(),
            title_suffix
        )
        .replace('\r', "")
        .replace('\n', " ");

        let mut origin_note = if zero_at_post_facing_rim {
            if rim_z_shift > 0.0 {
                format!(
                    "Post-Facing Rim Top (Z=0 shifted +{rim_z_shift:.4}mm from un-faced stock top)"
                )
            } else {
                "Post-facing rim Z=0 enabled (face_depth=0.0000mm, no shift)".to_string()
            }
        } else {
            "Center Top X0 Y0 Z0".to_string()
        };
        if extra_z_offset.abs() > 1e-9 {
            origin_note = format!("{origin_note}, Export Z Offset={extra_z_offset:+.4}mm");
        }

        let mut hdr = mkr_header_lines;
        hdr.push(format!("; Program  : {prog_title}"));
        hdr.push("; Generator: CoinCAM for Makera Z1 - Stock-Aware 3D Coin Relief CAM".to_string());
        hdr.push(format!(
            "; Blank    : Circular D={:.2}mm, Thickness={:.2}mm, Origin={}",
            project.blank.diameter, project.blank.thickness, origin_note
        ));
        for tag in tool_req_tags {
            hdr.push(format!("; Tool Req : {tag}"));
        }
        if side == "reverse" {
            hdr.push(format!(
                "; Two-Sided: Flip coin blank across {}-axis keeping center at X0 Y0",
                project.blank.flip_axis
            ));
        }
        hdr.push(String::new());
        hdr.push("G90 G21 G54".to_string());

        if include_probing {
            if let Some(t) = first_tool_for_probing {
                if effective_skip_m6 {
                    hdr.push("; M6 SKIPPED (Tool already loaded & Z-calibrated)".to_string());
                    hdr.push("G53 G0 Z-1.0000".to_string());
                } else {
                    hdr.push(format!(
                        "; Initial tool calibration before probing: T{}",
                        t.tool_number
                    ));
                    hdr.push(format!("T{} M6", t.tool_number));
                    hdr.push("G53 G0 Z-1.0000".to_string());
                }
            }
            if al.z_probe_enabled {
                hdr.extend(z_probe_lines.iter().cloned());
            }
            hdr.extend(al_header_lines.iter().cloned());
        } else {
            if al.z_probe_enabled {
                hdr.push("; Retaining probed G54 Z=0 origin from Operation 1".to_string());
            }
            if al.mode != AutoLevelMode::InscribedG32 {
                hdr.extend(al_header_lines.iter().cloned());
            } else {
                hdr.push("; Retaining active G32 leveling mesh from Operation 1".to_string());
            }
        }
        if skip_m6_ignored_multi_tool {
            hdr.push(format!(
                "; WARNING: skip_tool_change ignored because {} distinct tools are exported",
                distinct_tool_nums.len()
            ));
        }
        hdr
    };

    let make_footer = || -> Vec<String> {
        let mut ftr = Vec::new();
        if project.post.use_air_assist {
            ftr.push("M9".to_string());
        }
        ftr.push("M05".to_string());
        if project.post.return_g28_at_end {
            ftr.push("G28".to_string());
        }
        ftr.push("M02".to_string());
        if !thumbnail_lines.is_empty() {
            ftr.extend(thumbnail_lines.iter().cloned());
        }
        ftr
    };

    let mut out_files: Vec<GeneratedGcodeFile> = Vec::new();

    if project.post.tool_change_mode == "m6_combined" {
        if prepared_blocks.is_empty() {
            return out_files;
        }

        let mut seen_tools: Vec<String> = Vec::new();
        for blk in &prepared_blocks {
            let tag = format!(
                "T{}: {} (D={}mm)",
                blk.tool.tool_number,
                sanitize_mkr_text(&blk.tool.name),
                blk.tool.diameter
            );
            if !seen_tools.contains(&tag) {
                seen_tools.push(tag);
            }
        }

        let needs_pre_probe_tool_cal =
            al.z_probe_enabled || al.mode == AutoLevelMode::InscribedG32;
        let pre_cal_tool = if needs_pre_probe_tool_cal {
            Some(prepared_blocks[0].tool)
        } else {
            None
        };
        let block_refs: Vec<&PreparedBlock<'_>> = prepared_blocks.iter().collect();
        let mkr_hdr = build_mkr_header_lines(&project.blank, &block_refs);

        let mut lines = make_preamble(mkr_hdr, "", &seen_tools, pre_cal_tool, true);

        let mut curr_t = pre_cal_tool.map(|t| t.tool_number);
        for (op_idx, blk) in prepared_blocks.iter().enumerate() {
            curr_t = Some(emit_operation_block(
                &mut lines,
                blk.op,
                blk.tool,
                &blk.moves,
                &project.blank,
                &project.post,
                !effective_skip_m6,
                curr_t,
                op_idx == 0,
                if op_idx > 0 {
                    Some(effective_safe_z)
                } else {
                    None
                },
                op_idx + 1,
                Some(effective_safe_z),
            ));
        }

        lines.extend(make_footer());
        let line_count = lines.len();
        let mut content = lines.join("\n");
        content.push('\n');
        out_files.push(GeneratedGcodeFile {
            filename: format!("{base_slug}.nc"),
            content,
            line_count,
            auto_level_summary: combined_summary,
        });
    } else {
        for (idx, blk) in prepared_blocks.iter().enumerate() {
            let is_first_file = idx == 0;
            let needs_pre_probe_tool_cal =
                is_first_file && (al.z_probe_enabled || al.mode == AutoLevelMode::InscribedG32);
            let pre_cal_tool = if needs_pre_probe_tool_cal {
                Some(blk.tool)
            } else {
                None
            };
            let tool_tag = vec![format!(
                "T{}: {} (D={}mm)",
                blk.tool.tool_number,
                sanitize_mkr_text(&blk.tool.name),
                blk.tool.diameter
            )];
            let single = [blk];
            let mkr_hdr = build_mkr_header_lines(&project.blank, &single);

            let suffix = format!(" - Op {}: {}", idx + 1, blk.op.name);
            let mut lines =
                make_preamble(mkr_hdr, &suffix, &tool_tag, pre_cal_tool, is_first_file);

            let initial_curr_t = pre_cal_tool.map(|t| t.tool_number);
            emit_operation_block(
                &mut lines,
                blk.op,
                blk.tool,
                &blk.moves,
                &project.blank,
                &project.post,
                !effective_skip_m6,
                initial_curr_t,
                true,
                None,
                1,
                Some(effective_safe_z),
            );
            lines.extend(make_footer());
            let line_count = lines.len();
            let mut content = lines.join("\n");
            content.push('\n');
            let fname = format!(
                "{base_slug}_{:02}_{}_T{}.nc",
                idx + 1,
                slugify(&blk.op.name),
                blk.tool.tool_number
            );
            out_files.push(GeneratedGcodeFile {
                filename: fname,
                content,
                line_count,
                auto_level_summary: combined_summary.clone(),
            });
        }
    }

    out_files
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct AnisotropicSvgExport {
    pub ok: bool,
    pub filename: String,
    pub svg: String,
    pub polyline_count: usize,
    pub segment_count: usize,
    pub op_count: usize,
}

fn escape_xml_attr(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn sanitize_svg_id(text: &str) -> String {
    let mut s = String::with_capacity(text.len());
    let mut last_us = false;
    for ch in text.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            s.push(ch);
            last_us = false;
        } else if !last_us {
            s.push('_');
            last_us = true;
        }
    }
    let trimmed = s.trim_matches('_');
    if trimmed.is_empty() {
        "aniso".to_string()
    } else {
        trimmed.to_string()
    }
}

fn fmt_svg_coord(val: f64) -> String {
    let v = if val.abs() < 0.0005 { 0.0 } else { val };
    format!("{v:.3}")
}

fn extract_cut_polylines_xy(moves: &[ToolpathMove]) -> Vec<Vec<(f64, f64)>> {
    let mut polylines: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut cur: Vec<(f64, f64)> = Vec::new();
    let mut prev_x = 0.0_f64;
    let mut prev_y = 0.0_f64;
    let mut has_prev = false;

    for m in moves {
        let x = m.x;
        let y = m.y;
        if m.kind == MoveKind::Cut {
            if cur.is_empty() {
                if has_prev {
                    cur.push((prev_x, prev_y));
                }
                let push_pt = match cur.last() {
                    Some(&(lx, ly)) => (x - lx).abs() > 1e-6 || (y - ly).abs() > 1e-6,
                    None => true,
                };
                if push_pt {
                    cur.push((x, y));
                }
            } else if let Some(&(lx, ly)) = cur.last() {
                if (x - lx).abs() > 1e-6 || (y - ly).abs() > 1e-6 {
                    cur.push((x, y));
                }
            }
        } else {
            if cur.len() >= 2 {
                polylines.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
        prev_x = x;
        prev_y = y;
        has_prev = true;
    }
    if cur.len() >= 2 {
        polylines.push(cur);
    }
    polylines
}

pub fn export_anisotropic_svg(
    project: &CoinProject,
    side: &str,
    op_results: &[OperationResult],
    op_id: Option<&str>,
    include_outline: bool,
) -> Result<AnisotropicSvgExport, String> {
    let side_key = if side == "reverse" {
        "reverse"
    } else {
        "obverse"
    };
    let side_setup = if side_key == "reverse" {
        &project.reverse
    } else {
        &project.obverse
    };
    let side_ops = if side_key == "reverse" {
        &project.operations_reverse
    } else {
        &project.operations_obverse
    };

    let results_by_id: HashMap<&str, &OperationResult> = op_results
        .iter()
        .map(|r| (r.op_id.as_str(), r))
        .collect();

    let mut selected_pairs: Vec<(&OperationParams, &OperationResult)> = Vec::new();
    let mut target_op_for_slug: Option<&OperationParams> = None;

    if let Some(req_id_raw) = op_id {
        let req_id = req_id_raw.trim();
        if !req_id.is_empty() {
            let op_match = side_ops
                .iter()
                .find(|o| o.id == req_id)
                .ok_or_else(|| format!("Operation '{req_id}' not found on {side_key} side."))?;
            if op_match.strategy != StrategyType::AnisotropicEngrave {
                return Err(format!(
                    "Operation '{}' is not an anisotropic_engrave operation.",
                    op_match.name
                ));
            }
            let res_match = results_by_id
                .get(req_id)
                .copied()
                .ok_or_else(|| "Generate toolpaths first before exporting SVG.".to_string())?;
            selected_pairs.push((op_match, res_match));
            target_op_for_slug = Some(op_match);
        }
    }

    if selected_pairs.is_empty() {
        let enabled_aniso: Vec<&OperationParams> = side_ops
            .iter()
            .filter(|o| o.enabled && o.strategy == StrategyType::AnisotropicEngrave)
            .collect();
        if enabled_aniso.is_empty() {
            return Err("No enabled anisotropic engrave operations on this side.".to_string());
        }
        for o in enabled_aniso {
            if let Some(r) = results_by_id.get(o.id.as_str()).copied() {
                selected_pairs.push((o, r));
            }
        }
        if selected_pairs.is_empty() {
            return Err("Generate toolpaths first before exporting SVG.".to_string());
        }
    }

    let diameter = project.blank.diameter.max(1.0);
    let half_d = 0.5 * diameter;
    let d_str = fmt_svg_coord(diameter);
    let half_d_str = fmt_svg_coord(half_d);

    let mut lines: Vec<String> = Vec::with_capacity(64);
    lines.push("<?xml version=\"1.0\" encoding=\"UTF-8\"?>".to_string());
    lines.push(format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{d_str}mm\" height=\"{d_str}mm\" viewBox=\"0 0 {d_str} {d_str}\">"
    ));

    if include_outline {
        lines.push("  <g id=\"coin_outline\" fill=\"none\" stroke=\"#999999\" stroke-width=\"0.1\">".to_string());
        lines.push(format!(
            "    <circle cx=\"{half_d_str}\" cy=\"{half_d_str}\" r=\"{half_d_str}\"/>"
        ));
        if side_setup.add_coin_rim && side_setup.rim_width > 0.0 {
            let r_cut = (half_d - project.blank.rim_margin).max(0.5);
            let r_inner = (r_cut - side_setup.rim_width).max(0.0);
            if r_inner > 0.0 {
                let r_in_str = fmt_svg_coord(r_inner);
                lines.push(format!(
                    "    <circle cx=\"{half_d_str}\" cy=\"{half_d_str}\" r=\"{r_in_str}\"/>"
                ));
            }
        }
        lines.push("  </g>".to_string());
    }

    let mut total_polylines: usize = 0;
    let mut total_segments: usize = 0;

    for (op, res) in &selected_pairs {
        let sanitized_id = sanitize_svg_id(&op.id);
        let op_name_raw = if op.name.is_empty() {
            op.id.as_str()
        } else {
            op.name.as_str()
        };
        let escaped_name = escape_xml_attr(op_name_raw);
        lines.push(format!(
            "  <g id=\"op_{sanitized_id}\" data-op-name=\"{escaped_name}\" fill=\"none\" stroke=\"#000000\" stroke-width=\"0.05\" stroke-linecap=\"round\" stroke-linejoin=\"round\">"
        ));
        let polylines = extract_cut_polylines_xy(&res.moves);
        for poly in polylines {
            if poly.len() < 2 {
                continue;
            }
            total_polylines += 1;
            total_segments += poly.len() - 1;
            let mut d_attr = String::with_capacity(poly.len() * 16);
            for (idx, (x_mm, y_mm)) in poly.iter().enumerate() {
                if idx > 0 {
                    d_attr.push(' ');
                }
                let sx = fmt_svg_coord(half_d + x_mm);
                let sy = fmt_svg_coord(half_d - y_mm);
                if idx == 0 {
                    d_attr.push_str("M ");
                } else {
                    d_attr.push_str("L ");
                }
                d_attr.push_str(&sx);
                d_attr.push(',');
                d_attr.push_str(&sy);
            }
            lines.push(format!("    <path d=\"{d_attr}\"/>"));
        }
        lines.push("  </g>".to_string());
    }

    lines.push("</svg>".to_string());
    let mut svg = lines.join("\n");
    svg.push('\n');

    let project_slug = slugify(&project.name);
    let filename = if let Some(target_op) = target_op_for_slug {
        let name_src = if target_op.name.is_empty() {
            target_op.id.as_str()
        } else {
            target_op.name.as_str()
        };
        format!("{project_slug}_{side_key}_{}.svg", slugify(name_src))
    } else {
        format!("{project_slug}_{side_key}_anisotropic.svg")
    };

    Ok(AnisotropicSvgExport {
        ok: true,
        filename,
        svg,
        polyline_count: total_polylines,
        segment_count: total_segments,
        op_count: selected_pairs.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{default_coin_project, ChainRole, OperationStats, StrategyType};

    #[test]
    fn test_diamond_drag_emits_m5_spindle_off() {
        let mut proj = default_coin_project();
        proj.tools.push(ToolDefinition {
            id: "t19_diamond_drag".to_string(),
            name: "120° Diamond Drag Bit".to_string(),
            tool_number: 19,
            tool_type: ToolType::DiamondDrag,
            category: Some(ToolCategory::Engraving),
            diameter: 3.175,
            tip_diameter: 0.05,
            included_angle_deg: 120.0,
            flute_length: 8.0,
            flutes: 1,
            default_rpm: 0,
            default_feed_xy: 600.0,
            default_feed_z: 150.0,
            default_stepdown: 0.03,
            default_stepover: 0.08,
            spring_loaded: true,
            material_presets: HashMap::new(),
        });
        let op = OperationParams {
            id: "op_aniso".to_string(),
            name: "Anisotropic Scratch".to_string(),
            enabled: true,
            tool_id: "t19_diamond_drag".to_string(),
            strategy: StrategyType::AnisotropicEngrave,
            rpm: 0,
            feed_xy: 600.0,
            feed_z: 150.0,
            ..OperationParams::default()
        };
        proj.operations_obverse = vec![op];
        let res = OperationResult {
            op_id: "op_aniso".to_string(),
            moves: vec![
                ToolpathMove::new(MoveKind::Rapid, 0.0, 0.0, 5.0, ChainRole::Finish),
                ToolpathMove::new(MoveKind::Plunge, 0.0, 0.0, -0.03, ChainRole::Finish),
                ToolpathMove::new(MoveKind::Cut, 5.0, 0.0, -0.03, ChainRole::Finish),
                ToolpathMove::new(MoveKind::Rapid, 5.0, 0.0, 5.0, ChainRole::Finish),
            ],
            stats: OperationStats::default(),
            stock_after: Vec::new(),
            rest_thickness: Vec::new(),
            grid_nx: 0,
            grid_ny: 0,
        };
        let files = export_side_gcode(&proj, "obverse", &[res], None, None, false, 0.0, false);
        assert_eq!(files.len(), 1);
        let content = &files[0].content;
        assert!(
            content.contains("M5 ; Spindle OFF (Diamond Drag Bit)"),
            "expected M5 spindle off comment in G-code:\n{content}"
        );
        assert!(
            !content.contains(" M3"),
            "diamond drag G-code must not turn spindle on with M3:\n{content}"
        );
    }

    #[test]
    fn test_preamble_has_g54_and_safe_z_before_initial_xy_rapid() {
        let mut proj = default_coin_project();
        proj.autolevel.mode = AutoLevelMode::None;
        proj.autolevel.z_probe_enabled = false;
        proj.blank.safe_z = 6.5;
        let op = proj.operations_obverse[0].clone();
        let res = OperationResult {
            op_id: op.id.clone(),
            moves: vec![
                ToolpathMove::new(MoveKind::Rapid, 12.34, -5.67, 6.5, ChainRole::Finish),
                ToolpathMove::new(MoveKind::Plunge, 12.34, -5.67, -0.2, ChainRole::Finish),
                ToolpathMove::new(MoveKind::Cut, 15.0, -5.67, -0.2, ChainRole::Finish),
            ],
            stats: OperationStats::default(),
            stock_after: Vec::new(),
            rest_thickness: Vec::new(),
            grid_nx: 0,
            grid_ny: 0,
        };
        let files = export_side_gcode(&proj, "obverse", &[res], None, None, false, 0.0, false);
        assert_eq!(files.len(), 1);
        let content = &files[0].content;
        assert!(
            content.contains("G90 G21 G54"),
            "expected G90 G21 G54 in preamble:\n{content}"
        );
        let m6_pos = content
            .find("M6")
            .expect("expected initial T<n> M6 tool change");
        let g53_pos = content
            .find("G53 G0 Z-1.0000")
            .expect("expected machine Z-top retract G53 G0 Z-1.0000 after M6");
        let xy_pos = content
            .find("G0 X12.3400 Y-5.6700")
            .expect("expected initial G0 X Y rapid");
        let high_z_pos = content
            .find("G0 Z15.0000")
            .expect("expected G0 Z15.0000 approach above workpiece");
        let safe_z_pos = content
            .find("G0 Z6.5000")
            .expect("expected G0 Z6.5000 safe_z descent above workpiece");
        assert!(
            m6_pos < g53_pos && g53_pos < xy_pos && xy_pos < high_z_pos && high_z_pos < safe_z_pos,
            "Expected M6 -> G53 G0 Z-1.0000 -> G0 X Y -> G0 Z15.0000 -> G0 Z6.5000:\n{content}"
        );
    }

    #[test]
    fn test_pre_probe_m6_emits_g53_z_top_before_probe_xy() {
        let mut proj = default_coin_project();
        proj.autolevel.mode = AutoLevelMode::None;
        proj.autolevel.z_probe_enabled = true;
        proj.blank.safe_z = 5.0;
        let op = proj.operations_obverse[0].clone();
        let res = OperationResult {
            op_id: op.id.clone(),
            moves: vec![
                ToolpathMove::new(MoveKind::Rapid, 10.0, 0.0, 5.0, ChainRole::Finish),
                ToolpathMove::new(MoveKind::Plunge, 10.0, 0.0, -0.1, ChainRole::Finish),
            ],
            stats: OperationStats::default(),
            stock_after: Vec::new(),
            rest_thickness: Vec::new(),
            grid_nx: 0,
            grid_ny: 0,
        };
        let files = export_side_gcode(&proj, "obverse", &[res], None, None, false, 0.0, false);
        assert_eq!(files.len(), 1);
        let content = &files[0].content;
        let m6_pos = content.find("M6").expect("expected pre-probe T<n> M6");
        let g53_pos = content
            .find("G53 G0 Z-1.0000")
            .expect("expected G53 G0 Z-1.0000 after pre-probe M6");
        let probe_xy_pos = content
            .find("G0 X")
            .expect("expected horizontal rapid to probe XY");
        assert!(
            m6_pos < g53_pos && g53_pos < probe_xy_pos,
            "Expected pre-probe M6 -> G53 G0 Z-1.0000 -> G0 X Y:\n{content}"
        );
    }

    #[test]
    fn test_export_anisotropic_svg_format_and_y_flip() {
        let mut proj = default_coin_project();
        proj.name = "Aniso Coin".to_string();
        proj.blank.diameter = 40.0;
        proj.blank.rim_margin = 0.0;
        proj.obverse.add_coin_rim = true;
        proj.obverse.rim_width = 1.5;

        let op = OperationParams {
            id: "op_aniso_1".to_string(),
            name: "Aniso & Glow".to_string(),
            enabled: true,
            strategy: StrategyType::AnisotropicEngrave,
            ..OperationParams::default()
        };
        proj.operations_obverse = vec![op];
        let res = OperationResult {
            op_id: "op_aniso_1".to_string(),
            moves: vec![
                ToolpathMove::new(MoveKind::Rapid, -2.0, 3.0, 5.0, ChainRole::Finish),
                ToolpathMove::new(MoveKind::Plunge, -2.0, 3.0, -0.05, ChainRole::Finish),
                ToolpathMove::new(MoveKind::Cut, 0.0, 4.0, -0.05, ChainRole::Finish),
                ToolpathMove::new(MoveKind::Cut, 2.0, -1.0, -0.05, ChainRole::Finish),
                ToolpathMove::new(MoveKind::Rapid, 2.0, -1.0, 5.0, ChainRole::Finish),
            ],
            stats: OperationStats::default(),
            stock_after: Vec::new(),
            rest_thickness: Vec::new(),
            grid_nx: 0,
            grid_ny: 0,
        };

        let out = export_anisotropic_svg(&proj, "obverse", &[res], None, true).unwrap();
        assert!(out.ok);
        assert_eq!(out.op_count, 1);
        assert_eq!(out.polyline_count, 1);
        assert_eq!(out.segment_count, 2);
        assert_eq!(out.filename, "aniso_coin_obverse_anisotropic.svg");
        assert!(out.svg.contains("width=\"40.000mm\" height=\"40.000mm\" viewBox=\"0 0 40.000 40.000\""));
        assert!(out.svg.contains("<g id=\"coin_outline\""));
        assert!(out.svg.contains("<circle cx=\"20.000\" cy=\"20.000\" r=\"20.000\"/>"));
        assert!(out.svg.contains("<circle cx=\"20.000\" cy=\"20.000\" r=\"18.500\"/>"));
        assert!(out.svg.contains("<g id=\"op_op_aniso_1\" data-op-name=\"Aniso &amp; Glow\""));
        // (-2, 3) -> (18, 17); (0, 4) -> (20, 16); (2, -1) -> (22, 21)
        assert!(out.svg.contains("<path d=\"M 18.000,17.000 L 20.000,16.000 L 22.000,21.000\"/>"));
    }
}
