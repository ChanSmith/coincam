/* tslint:disable */
/* eslint-disable */

export function build_anisotropic_region_mask_wasm(cut_mask: Uint8Array | number[], base_relief_norm: Float32Array | number[], w: number, h: number, res_mm: number, region_mask: string, threshold: number, clearance_mm: number): Uint8Array;

export function clear_aniso_image_b(side: string): void;

export function clear_func_raster(): void;

export function clear_overlay_image(side: string): void;

export function clear_overlay_image_for_layer(side: string, layer_id: string): void;

export function clear_relief_asset(side: string): void;

export function compute_anisotropic_field_json(project_json: string, side: string, op_id?: string | null, asset_bytes?: Uint8Array | number[] | null, filename?: string | null): string;

export function compute_anisotropic_field_wasm(scalar: Float32Array | number[], cut_mask: Uint8Array | number[], w: number, h: number, res_mm: number, relief_depth_mm: number, config_json: string): object;

/**
 * Return current compute engine string ("webgpu" if initialized, else "wasm-cpu").
 */
export function compute_engine(): string;

export function default_project_json(): string;

export function default_tools_json(): string;

export function export_anisotropic_svg_json(req_json: string): string;

export function export_gcode_json(req_json: string): string;

export function func_cancel(): void;

export function func_check(mode: string, code: string, param_names_json: string): any;

export function func_convert(code: string, from_mode: string, to_mode: string, param_names_json: string): any;

export function func_eval_grid(mode: string, code: string, param_names_json: string, param_values: Float32Array | number[], nx: number, ny: number, x0: number, y0: number, dx: number, dy: number, affine: Float64Array | number[], r_mm: number, tile_input: boolean, tile_mirror: boolean, supersample: number, base_z?: Float32Array | null, relief_depth_mm?: number | null): Promise<any>;

export function func_gpu_available(): boolean;

export function func_prelude_names(mode: string): any;

export function func_raster_key(mode: string, code: string, param_names_json: string, param_values: Float32Array | number[]): string;

export function generate_anisotropic_paths_wasm(theta: Float32Array | number[], mask: Uint8Array | number[], w: number, h: number, res_mm: number, algorithm: string, stepover_mm: number, stitch_tol_mm: number): any;

export function generate_toolpaths_stream(req_json: string, obverse_bytes: Uint8Array | number[] | null | undefined, obverse_name: string | null | undefined, reverse_bytes: Uint8Array | number[] | null | undefined, reverse_name: string | null | undefined, on_event: Function): Promise<void>;

/**
 * Optional WebGPU Gaussian blur helper exposed for async WebGPU compute verification.
 */
export function gpu_gaussian_blur_f32(data: Float32Array | number[], ny: number, nx: number, sigma: number): Promise<Float32Array>;

/**
 * Initialize WebGPU context asynchronously once and cache it in thread-local storage.
 * Never panics if WebGPU is unavailable; returns JSON status object.
 */
export function init_gpu(): Promise<string>;

export function parametric_eval_curves(expr_a: string, expr_b: string, expr_z: string, param_names_json: string, param_values: Float64Array | number[], t_min: number, t_max: number, curve_count: number, coord_mode: string, units: string, r_mm: number, chord_tol_mm: number, max_points: number): any;

export function parse_probe_log_json(req_json: string): string;

export function preview_autolevel_json(req_json: string): string;

export function preview_relief_json(project_json: string, side: string, asset_bytes?: Uint8Array | number[] | null, filename?: string | null): string;

export function probe_gcode_json(req_json: string): string;

export function reset_procedural_json(project_json: string, side: string): string;

export function set_aniso_image(side: string, op_id: string, width: number, height: number, data: Float32Array): void;

export function set_aniso_image_b(side: string, width: number, height: number, data: Float32Array): void;

export function set_func_raster(key: string, width: number, height: number, data: Float32Array | number[]): void;

export function set_overlay_image(side: string, width: number, height: number, data: Float32Array): void;

export function set_overlay_image_for_layer(side: string, layer_id: string, width: number, height: number, data: Float32Array): void;

export function set_relief_asset(side: string, filename: string, asset_bytes: Uint8Array | number[]): string;

export function upload_relief_json(project_json: string, side: string, asset_bytes: Uint8Array | number[], filename: string, preserve_settings: boolean): string;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly build_anisotropic_region_mask_wasm: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number, number];
    readonly clear_aniso_image_b: (a: number, b: number) => void;
    readonly clear_func_raster: () => void;
    readonly clear_overlay_image: (a: number, b: number) => void;
    readonly clear_overlay_image_for_layer: (a: number, b: number, c: number, d: number) => void;
    readonly clear_relief_asset: (a: number, b: number) => void;
    readonly compute_anisotropic_field_json: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => [number, number, number, number];
    readonly compute_anisotropic_field_wasm: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => [number, number, number];
    readonly compute_engine: () => [number, number];
    readonly default_project_json: () => [number, number];
    readonly default_tools_json: () => [number, number];
    readonly export_anisotropic_svg_json: (a: number, b: number) => [number, number, number, number];
    readonly export_gcode_json: (a: number, b: number) => [number, number, number, number];
    readonly func_cancel: () => void;
    readonly func_check: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number];
    readonly func_convert: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number];
    readonly func_eval_grid: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number, q: number, r: number, s: number, t: number, u: number, v: number) => any;
    readonly func_gpu_available: () => number;
    readonly func_prelude_names: (a: number, b: number) => [number, number, number];
    readonly func_raster_key: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number, number];
    readonly generate_anisotropic_paths_wasm: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number, number];
    readonly generate_toolpaths_stream: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: any) => any;
    readonly gpu_gaussian_blur_f32: (a: number, b: number, c: number, d: number, e: number) => any;
    readonly init_gpu: () => any;
    readonly parametric_eval_curves: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number, q: number, r: number, s: number, t: number) => [number, number, number];
    readonly parse_probe_log_json: (a: number, b: number) => [number, number, number, number];
    readonly preview_autolevel_json: (a: number, b: number) => [number, number, number, number];
    readonly preview_relief_json: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number, number];
    readonly probe_gcode_json: (a: number, b: number) => [number, number, number, number];
    readonly reset_procedural_json: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly set_aniso_image: (a: number, b: number, c: number, d: number, e: number, f: number, g: any) => [number, number];
    readonly set_aniso_image_b: (a: number, b: number, c: number, d: number, e: any) => [number, number];
    readonly set_func_raster: (a: number, b: number, c: number, d: number, e: number, f: number) => void;
    readonly set_overlay_image: (a: number, b: number, c: number, d: number, e: any) => [number, number];
    readonly set_overlay_image_for_layer: (a: number, b: number, c: number, d: number, e: number, f: number, g: any) => [number, number];
    readonly set_relief_asset: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number, number];
    readonly upload_relief_json: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number, number, number];
    readonly wasm_bindgen_a62a1870ace3ce20___convert__closures_____invoke___js_sys_234e771499475897___Function_fn_wasm_bindgen_a62a1870ace3ce20___JsValue_____wasm_bindgen_a62a1870ace3ce20___sys__Undefined___js_sys_234e771499475897___Function_fn_wasm_bindgen_a62a1870ace3ce20___JsValue_____wasm_bindgen_a62a1870ace3ce20___sys__Undefined_______true_: (a: number, b: number, c: any, d: any) => void;
    readonly wasm_bindgen_a62a1870ace3ce20___convert__closures_____invoke___wasm_bindgen_a62a1870ace3ce20___JsValue__core_d941ad8722425d2e___result__Result_____wasm_bindgen_a62a1870ace3ce20___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_a62a1870ace3ce20___convert__closures_____invoke___wasm_bindgen_a62a1870ace3ce20___JsValue______true_: (a: number, b: number, c: any) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_destroy_closure: (a: number, b: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
