from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .models import CoinProject

DEFAULT_PROJECTS_DIR = Path(__file__).resolve().parent.parent / "projects"

_VALID_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,120}$")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _slugify(name: str, max_len: int = 44) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    if not slug:
        slug = "project"
    return slug[:max_len].rstrip("_") or "project"


def _validate_project_id(project_id: str) -> str:
    pid = (project_id or "").strip()
    if not pid or not _VALID_PROJECT_ID_RE.match(pid):
        raise ValueError(f"Invalid project_id: {project_id!r}")
    return pid


def _safe_ext(filename: Optional[str], default_ext: str = "bin") -> str:
    if filename and "." in filename:
        raw = filename.rsplit(".", 1)[-1].lower()
        clean = re.sub(r"[^a-z0-9]", "", raw)
        if clean:
            return clean[:12]
    return default_ext


def _get_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_raw_bytes(obj: Any) -> Optional[bytes]:
    raw = _get_attr_or_key(obj, "raw_bytes", None)
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    path_val = _get_attr_or_key(obj, "path", None)
    if path_val:
        p = Path(path_val)
        if p.exists() and p.is_file():
            return p.read_bytes()
    return None


class ProjectStore:
    """File-backed Project Library & Template store under `<projects_dir>/<project_id>/`."""

    def __init__(self, projects_dir: Optional[Path] = None) -> None:
        if projects_dir is not None:
            self.projects_dir = Path(projects_dir)
        else:
            env_dir = os.environ.get("COINCAM_PROJECTS_DIR", "").strip()
            self.projects_dir = Path(env_dir) if env_dir else DEFAULT_PROJECTS_DIR

    def _project_dir(self, project_id: str) -> Path:
        pid = _validate_project_id(project_id)
        target = (self.projects_dir / pid).resolve()
        root = self.projects_dir.resolve()
        if target.parent != root:
            raise ValueError(f"Invalid project_id path: {project_id!r}")
        return target

    def _generate_project_id(self, name: str) -> str:
        slug = _slugify(name)
        for _ in range(32):
            cand = f"{slug}_{secrets.token_hex(3)}"
            if not (self.projects_dir / cand).exists():
                return cand
        return f"{slug}_{secrets.token_hex(6)}"

    def _read_assets_manifest(self, proj_dir: Path) -> Dict[str, Any]:
        assets_dir = proj_dir / "assets"
        manifest_path = assets_dir / "manifest.json"
        relief: Dict[str, Dict[str, Any]] = {}
        overlay_images: Dict[str, Dict[str, Any]] = {}
        aniso_images: Dict[str, Dict[str, Any]] = {}

        if manifest_path.exists():
            try:
                raw = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
                if isinstance(raw, dict):
                    for side, info in (raw.get("relief") or {}).items():
                        if not isinstance(info, dict):
                            continue
                        stored = info.get("stored_filename")
                        if not stored:
                            continue
                        fpath = assets_dir / Path(stored).name
                        if fpath.exists() and fpath.is_file():
                            relief[side] = {
                                "kind": info.get("kind", "mesh"),
                                "filename": info.get("filename") or fpath.name,
                                "shared_two_sided": bool(info.get("shared_two_sided", False)),
                                "stored_filename": fpath.name,
                                "path": str(fpath),
                            }
                    for ov_key, info in (raw.get("overlay_images") or {}).items():
                        if not isinstance(info, dict):
                            continue
                        stored = info.get("stored_filename")
                        if not stored:
                            continue
                        fpath = assets_dir / Path(stored).name
                        if fpath.exists() and fpath.is_file():
                            overlay_images[ov_key] = {
                                "filename": info.get("filename") or fpath.name,
                                "stored_filename": fpath.name,
                                "sha256": info.get("sha256", ""),
                                "path": str(fpath),
                            }
                    for a_key, info in (raw.get("aniso_images") or {}).items():
                        if not isinstance(info, dict):
                            continue
                        stored = info.get("stored_filename")
                        if not stored:
                            continue
                        fpath = assets_dir / Path(stored).name
                        if fpath.exists() and fpath.is_file():
                            aniso_images[a_key] = {
                                "filename": info.get("filename") or fpath.name,
                                "stored_filename": fpath.name,
                                "sha256": info.get("sha256", ""),
                                "path": str(fpath),
                            }
            except Exception:
                pass

        return {
            "assets_dir": str(assets_dir),
            "relief": relief,
            "overlay_images": overlay_images,
            "aniso_images": aniso_images,
        }

    def _write_assets(self, proj_dir: Path, active_assets: Dict[str, Any]) -> Dict[str, Any]:
        # Support both structured {"relief": {...}, "overlay_images": {...}, "aniso_images": {...}}
        # and shorthand {"obverse": ..., "reverse": ...}
        relief_src = active_assets.get("relief")
        if relief_src is None:
            relief_src = {
                side: active_assets[side]
                for side in ("obverse", "reverse")
                if side in active_assets and active_assets[side] is not None
            }
        overlay_src = active_assets.get("overlay_images") or {}
        aniso_src = active_assets.get("aniso_images") or {}

        # Read all raw bytes BEFORE clearing assets_dir so path-backed entries inside assets_dir
        # are never deleted before being read.
        staged_relief: List[Tuple[str, bytes, Dict[str, Any]]] = []
        for side in ("obverse", "reverse"):
            entry = relief_src.get(side) if isinstance(relief_src, dict) else None
            if entry is None:
                continue
            raw_bytes = _extract_raw_bytes(entry)
            if raw_bytes is None:
                continue
            kind = str(_get_attr_or_key(entry, "kind", "mesh"))
            filename = str(_get_attr_or_key(entry, "filename", f"{side}.bin"))
            shared_two_sided = bool(_get_attr_or_key(entry, "shared_two_sided", False))
            ext = _safe_ext(filename, "stl" if kind == "mesh" else "png")
            stored_filename = f"relief_{side}.{ext}"
            staged_relief.append(
                (
                    side,
                    raw_bytes,
                    {
                        "kind": kind,
                        "filename": filename,
                        "shared_two_sided": shared_two_sided,
                        "stored_filename": stored_filename,
                    },
                )
            )

        staged_overlays: List[Tuple[str, bytes, Dict[str, Any]]] = []
        if isinstance(overlay_src, dict):
            for ov_key, entry in overlay_src.items():
                if entry is None:
                    continue
                raw_bytes = _extract_raw_bytes(entry)
                if raw_bytes is None:
                    continue
                filename = str(_get_attr_or_key(entry, "filename", "overlay.png"))
                sha = str(
                    _get_attr_or_key(entry, "sha256", "")
                    or hashlib.sha256(raw_bytes).hexdigest()
                )
                ext = _safe_ext(filename, "png")
                safe_key = re.sub(r"[^A-Za-z0-9_-]", "_", str(ov_key))
                stored_filename = f"overlay_{safe_key}.{ext}"
                staged_overlays.append(
                    (
                        str(ov_key),
                        raw_bytes,
                        {
                            "filename": filename,
                            "stored_filename": stored_filename,
                            "sha256": sha,
                        },
                    )
                )

        staged_aniso: List[Tuple[str, bytes, Dict[str, Any]]] = []
        if isinstance(aniso_src, dict):
            for a_key, entry in aniso_src.items():
                if entry is None:
                    continue
                raw_bytes = _extract_raw_bytes(entry)
                if raw_bytes is None:
                    continue
                filename = str(_get_attr_or_key(entry, "filename", "aniso.png"))
                sha = str(
                    _get_attr_or_key(entry, "sha256", "")
                    or hashlib.sha256(raw_bytes).hexdigest()
                )
                ext = _safe_ext(filename, "png")
                safe_key = re.sub(r"[^A-Za-z0-9_-]", "_", str(a_key))
                stored_filename = f"aniso_{safe_key}.{ext}"
                staged_aniso.append(
                    (
                        str(a_key),
                        raw_bytes,
                        {
                            "filename": filename,
                            "stored_filename": stored_filename,
                            "sha256": sha,
                        },
                    )
                )

        assets_dir = proj_dir / "assets"
        if assets_dir.exists():
            shutil.rmtree(assets_dir)
        assets_dir.mkdir(parents=True, exist_ok=True)

        manifest_relief: Dict[str, Dict[str, Any]] = {}
        for side, raw_bytes, info in staged_relief:
            (assets_dir / info["stored_filename"]).write_bytes(raw_bytes)
            manifest_relief[side] = info

        manifest_overlays: Dict[str, Dict[str, Any]] = {}
        for ov_key, raw_bytes, info in staged_overlays:
            (assets_dir / info["stored_filename"]).write_bytes(raw_bytes)
            manifest_overlays[ov_key] = info

        manifest_aniso: Dict[str, Dict[str, Any]] = {}
        for a_key, raw_bytes, info in staged_aniso:
            (assets_dir / info["stored_filename"]).write_bytes(raw_bytes)
            manifest_aniso[a_key] = info

        manifest_disk = {
            "version": 1,
            "relief": manifest_relief,
            "overlay_images": manifest_overlays,
            "aniso_images": manifest_aniso,
        }
        (assets_dir / "manifest.json").write_text(
            json.dumps(manifest_disk, indent=2), encoding="utf-8"
        )
        return self._read_assets_manifest(proj_dir)

    def _build_meta(
        self,
        project_id: str,
        project: CoinProject,
        assets_manifest: Dict[str, Any],
        created_at: str,
        updated_at: str,
    ) -> Dict[str, Any]:
        relief_map = assets_manifest.get("relief") or {}
        return {
            "id": project_id,
            "name": project.name,
            "is_template": bool(project.is_template),
            "template_description": str(project.template_description or ""),
            "created_at": created_at,
            "updated_at": updated_at,
            "blank_diameter_mm": float(project.blank.diameter),
            "source_types": {
                "obverse": project.obverse.source_type,
                "reverse": project.reverse.source_type,
            },
            "has_obverse_asset": "obverse" in relief_map,
            "has_reverse_asset": "reverse" in relief_map,
        }

    def list_projects(self) -> List[Dict[str, Any]]:
        if not self.projects_dir.exists():
            return []
        items: List[Dict[str, Any]] = []
        for entry in self.projects_dir.iterdir():
            if not entry.is_dir():
                continue
            proj_path = entry / "project.json"
            if not proj_path.exists():
                continue
            pid = entry.name
            if not _VALID_PROJECT_ID_RE.match(pid):
                continue
            try:
                assets_manifest = self._read_assets_manifest(entry)
                meta_path = entry / "meta.json"
                meta: Optional[Dict[str, Any]] = None
                if meta_path.exists():
                    raw_meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
                    if isinstance(raw_meta, dict):
                        meta = raw_meta
                if meta is None:
                    proj = CoinProject.model_validate_json(proj_path.read_text(encoding="utf-8-sig"))
                    mtime = datetime.fromtimestamp(proj_path.stat().st_mtime, tz=timezone.utc).isoformat(
                        timespec="microseconds"
                    ).replace("+00:00", "Z")
                    meta = self._build_meta(pid, proj, assets_manifest, mtime, mtime)
                relief_map = assets_manifest.get("relief") or {}
                items.append(
                    {
                        "id": pid,
                        "name": str(meta.get("name") or pid),
                        "is_template": bool(meta.get("is_template", False)),
                        "template_description": str(meta.get("template_description") or ""),
                        "created_at": str(meta.get("created_at") or ""),
                        "updated_at": str(meta.get("updated_at") or ""),
                        "blank_diameter_mm": float(meta.get("blank_diameter_mm", 40.0)),
                        "source_types": meta.get("source_types") or {},
                        "has_obverse_asset": "obverse" in relief_map,
                        "has_reverse_asset": "reverse" in relief_map,
                    }
                )
            except Exception:
                continue
        items.sort(key=lambda m: (m.get("updated_at", ""), m.get("id", "")), reverse=True)
        return items

    def save_project(
        self,
        project: CoinProject,
        project_id: Optional[str] = None,
        active_assets: Optional[Dict[str, Any]] = None,
        is_template: Optional[bool] = None,
        template_description: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        pid = _validate_project_id(project_id) if project_id else self._generate_project_id(project.name)
        proj_dir = self._project_dir(pid)
        proj_dir.mkdir(parents=True, exist_ok=True)

        now = _now_iso()
        created_at = now
        meta_path = proj_dir / "meta.json"
        if meta_path.exists():
            try:
                old_meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
                if isinstance(old_meta, dict) and old_meta.get("created_at"):
                    created_at = str(old_meta["created_at"])
            except Exception:
                pass

        project.project_id = pid
        if is_template is not None:
            project.is_template = bool(is_template)
        if template_description is not None:
            project.template_description = str(template_description)

        if active_assets is not None:
            assets_manifest = self._write_assets(proj_dir, active_assets)
        else:
            assets_manifest = self._read_assets_manifest(proj_dir)

        (proj_dir / "project.json").write_text(
            project.model_dump_json(indent=2), encoding="utf-8"
        )
        meta = self._build_meta(pid, project, assets_manifest, created_at, now)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    def load_project(
        self, project_id: str
    ) -> Tuple[CoinProject, Dict[str, Any], Dict[str, Any]]:
        proj_dir = self._project_dir(project_id)
        proj_path = proj_dir / "project.json"
        if not proj_path.exists():
            raise FileNotFoundError(f"Project not found: {project_id}")

        raw_proj = json.loads(proj_path.read_text(encoding="utf-8-sig"))
        project = CoinProject.model_validate(raw_proj)
        project.project_id = proj_dir.name
        assets_manifest = self._read_assets_manifest(proj_dir)

        meta_path = proj_dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
            meta["id"] = proj_dir.name
            meta["has_obverse_asset"] = "obverse" in (assets_manifest.get("relief") or {})
            meta["has_reverse_asset"] = "reverse" in (assets_manifest.get("relief") or {})
        else:
            now = _now_iso()
            meta = self._build_meta(proj_dir.name, project, assets_manifest, now, now)

        return project, assets_manifest, meta

    def create_from_template(
        self,
        template_id: Optional[str],
        name: str,
        include_assets: bool = True,
        default_project_factory: Optional[Callable[[], CoinProject]] = None,
    ) -> Tuple[CoinProject, Dict[str, Any], Dict[str, Any]]:
        clean_name = (name or "").strip() or "Untitled Coin"

        if not template_id:
            project = (
                default_project_factory().model_copy(deep=True)
                if default_project_factory is not None
                else CoinProject()
            )
            project.name = clean_name
            project.project_id = None
            project.is_template = False
            project.template_description = ""
            meta = self.save_project(
                project,
                project_id=None,
                active_assets={"relief": {}, "overlay_images": {}, "aniso_images": {}},
                is_template=False,
                template_description="",
            )
            new_proj, assets_manifest, loaded_meta = self.load_project(meta["id"])
            return new_proj, assets_manifest, loaded_meta

        tmpl_proj, tmpl_assets, _tmpl_meta = self.load_project(template_id)
        new_proj = tmpl_proj.model_copy(deep=True)
        new_proj.name = clean_name
        new_proj.project_id = None
        new_proj.is_template = False
        new_proj.template_description = ""

        if include_assets:
            active_assets: Dict[str, Any] = {
                "relief": tmpl_assets.get("relief") or {},
                "overlay_images": tmpl_assets.get("overlay_images") or {},
                "aniso_images": tmpl_assets.get("aniso_images") or {},
            }
        else:
            for side_setup in (new_proj.obverse, new_proj.reverse):
                if side_setup.source_type in ("mesh", "heightmap"):
                    side_setup.source_type = "procedural"
                    side_setup.source_filename = None
                    side_setup.mesh_info = None
                    side_setup.shared_two_sided = False
                side_setup.func_overlay_image_filename = None
                side_setup.aniso_image_b_filename = None
                for layer in side_setup.func_overlays:
                    layer.image_filename = None
            for op in (*new_proj.operations_obverse, *new_proj.operations_reverse):
                op.aniso_image_filename = None
            active_assets = {"relief": {}, "overlay_images": {}, "aniso_images": {}}

        meta = self.save_project(
            new_proj,
            project_id=None,
            active_assets=active_assets,
            is_template=False,
            template_description="",
        )
        loaded_proj, assets_manifest, loaded_meta = self.load_project(meta["id"])
        return loaded_proj, assets_manifest, loaded_meta

    def update_meta(
        self,
        project_id: str,
        name: Optional[str] = None,
        is_template: Optional[bool] = None,
        template_description: Optional[str] = None,
    ) -> Tuple[CoinProject, Dict[str, Any]]:
        project, assets_manifest, meta = self.load_project(project_id)
        if name is not None and name.strip():
            project.name = name.strip()
        if is_template is not None:
            project.is_template = bool(is_template)
        if template_description is not None:
            project.template_description = str(template_description)

        proj_dir = self._project_dir(project_id)
        now = _now_iso()
        created_at = str(meta.get("created_at") or now)
        updated_meta = self._build_meta(proj_dir.name, project, assets_manifest, created_at, now)

        (proj_dir / "project.json").write_text(
            project.model_dump_json(indent=2), encoding="utf-8"
        )
        (proj_dir / "meta.json").write_text(
            json.dumps(updated_meta, indent=2), encoding="utf-8"
        )
        return project, updated_meta

    def duplicate_project(
        self,
        project_id: str,
        new_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        src_proj, src_assets, _src_meta = self.load_project(project_id)
        dup_proj = src_proj.model_copy(deep=True)
        dup_proj.name = (new_name or "").strip() or f"{src_proj.name} (Copy)"
        dup_proj.project_id = None
        dup_proj.is_template = False
        dup_proj.template_description = ""

        active_assets = {
            "relief": src_assets.get("relief") or {},
            "overlay_images": src_assets.get("overlay_images") or {},
            "aniso_images": src_assets.get("aniso_images") or {},
        }
        return self.save_project(
            dup_proj,
            project_id=None,
            active_assets=active_assets,
            is_template=False,
            template_description="",
        )

    def delete_project(self, project_id: str) -> bool:
        proj_dir = self._project_dir(project_id)
        if not proj_dir.exists():
            raise FileNotFoundError(f"Project not found: {project_id}")
        shutil.rmtree(proj_dir)
        return True

    def export_library_zip(self) -> bytes:
        buf = io.BytesIO()
        projects = self.list_projects()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "library_manifest.json",
                json.dumps(
                    {
                        "version": 1,
                        "exported_at": _now_iso(),
                        "project_ids": [p["id"] for p in projects],
                    },
                    indent=2,
                ),
            )
            for p in projects:
                pid = p["id"]
                proj_dir = self._project_dir(pid)
                for fpath in sorted(proj_dir.rglob("*")):
                    if fpath.is_file():
                        rel = fpath.relative_to(proj_dir).as_posix()
                        zf.write(fpath, arcname=f"{pid}/{rel}")
        buf.seek(0)
        return buf.read()

    def import_library_zip(self, zip_bytes: bytes) -> Dict[str, Any]:
        if not zip_bytes:
            raise ValueError("Library archive is empty.")
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        imported_metas: List[Dict[str, Any]] = []

        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            # Group entries by top-level project folder containing project.json
            project_folders: Dict[str, List[str]] = {}
            for name in zf.namelist():
                if name.endswith("/"):
                    continue
                parts = Path(name).parts
                if len(parts) < 2:
                    continue
                if any(part in ("..", "") or ":" in part for part in parts):
                    continue
                top = parts[0]
                project_folders.setdefault(top, []).append(name)

            for top_id, members in sorted(project_folders.items()):
                proj_member = f"{top_id}/project.json"
                if proj_member not in members:
                    continue
                raw_proj = json.loads(zf.read(proj_member).decode("utf-8-sig"))
                project = CoinProject.model_validate(raw_proj)

                # Choose a collision-free project_id
                try:
                    cand_id = _validate_project_id(top_id)
                except ValueError:
                    cand_id = self._generate_project_id(project.name)
                if (self.projects_dir / cand_id).exists():
                    cand_id = self._generate_project_id(project.name)

                proj_dir = self._project_dir(cand_id)
                proj_dir.mkdir(parents=True, exist_ok=True)

                # Copy assets/ subtree safely
                assets_prefix = f"{top_id}/assets/"
                for m in members:
                    if m.startswith(assets_prefix):
                        rel_asset = m[len(assets_prefix) :]
                        if not rel_asset or "/" in rel_asset or "\\" in rel_asset or rel_asset in (".", ".."):
                            continue
                        assets_dir = proj_dir / "assets"
                        assets_dir.mkdir(parents=True, exist_ok=True)
                        (assets_dir / rel_asset).write_bytes(zf.read(m))

                # Preserve created_at if present in source meta.json
                now = _now_iso()
                created_at = now
                meta_member = f"{top_id}/meta.json"
                if meta_member in members:
                    try:
                        old_meta = json.loads(zf.read(meta_member).decode("utf-8-sig"))
                        if isinstance(old_meta, dict) and old_meta.get("created_at"):
                            created_at = str(old_meta["created_at"])
                    except Exception:
                        pass

                project.project_id = cand_id
                (proj_dir / "project.json").write_text(
                    project.model_dump_json(indent=2), encoding="utf-8"
                )
                assets_manifest = self._read_assets_manifest(proj_dir)
                meta = self._build_meta(cand_id, project, assets_manifest, created_at, now)
                (proj_dir / "meta.json").write_text(
                    json.dumps(meta, indent=2), encoding="utf-8"
                )
                imported_metas.append(meta)

        return {
            "imported_count": len(imported_metas),
            "projects": imported_metas,
        }

    def migrate_cache_if_needed(self, cache_dir: Path) -> Optional[Dict[str, Any]]:
        """
        Non-destructively copy an existing `.coincam_cache/project.json` (plus any relief
        and overlay assets) into `projects/<id>/` ONLY when `projects/` has zero projects.
        Never deletes or modifies any file in `cache_dir`.
        """
        if self.list_projects():
            return None
        cache_path = Path(cache_dir)
        proj_path = cache_path / "project.json"
        if not proj_path.exists():
            return None

        raw_proj = json.loads(proj_path.read_text(encoding="utf-8-sig"))
        project = CoinProject.model_validate(raw_proj)

        relief_assets: Dict[str, Dict[str, Any]] = {}
        assets_meta_path = cache_path / "assets_meta.json"
        if assets_meta_path.exists():
            try:
                assets_meta = json.loads(assets_meta_path.read_text(encoding="utf-8-sig"))
                if isinstance(assets_meta, dict):
                    for side, info in assets_meta.items():
                        if side not in ("obverse", "reverse") or not isinstance(info, dict):
                            continue
                        bin_name = info.get("bin_name")
                        if not bin_name:
                            continue
                        bin_file = cache_path / Path(bin_name).name
                        if not bin_file.exists() or not bin_file.is_file():
                            continue
                        relief_assets[side] = {
                            "kind": info.get("kind", "mesh"),
                            "filename": info.get("filename") or bin_file.name,
                            "shared_two_sided": bool(info.get("shared_two_sided", False)),
                            "raw_bytes": bin_file.read_bytes(),
                        }
            except Exception:
                pass

        overlay_assets: Dict[str, Dict[str, Any]] = {}
        ov_meta_path = cache_path / "overlay_images_meta.json"
        if ov_meta_path.exists():
            try:
                ov_meta = json.loads(ov_meta_path.read_text(encoding="utf-8-sig"))
                if isinstance(ov_meta, dict):
                    for ov_key, info in ov_meta.items():
                        if not isinstance(info, dict):
                            continue
                        bin_name = info.get("bin_name")
                        if not bin_name:
                            continue
                        bin_file = cache_path / Path(bin_name).name
                        if not bin_file.exists() or not bin_file.is_file():
                            continue
                        raw_bytes = bin_file.read_bytes()
                        overlay_assets[str(ov_key)] = {
                            "filename": info.get("filename") or "overlay.png",
                            "raw_bytes": raw_bytes,
                            "sha256": info.get("sha256") or hashlib.sha256(raw_bytes).hexdigest(),
                        }
            except Exception:
                pass

        aniso_assets: Dict[str, Dict[str, Any]] = {}
        aniso_meta_path = cache_path / "aniso_images_meta.json"
        if aniso_meta_path.exists():
            try:
                aniso_meta = json.loads(aniso_meta_path.read_text(encoding="utf-8-sig"))
                if isinstance(aniso_meta, dict):
                    for a_key, info in aniso_meta.items():
                        if not isinstance(info, dict):
                            continue
                        bin_name = info.get("bin_name")
                        if not bin_name:
                            continue
                        bin_file = cache_path / Path(bin_name).name
                        if not bin_file.exists() or not bin_file.is_file():
                            continue
                        raw_bytes = bin_file.read_bytes()
                        aniso_assets[str(a_key)] = {
                            "filename": info.get("filename") or "aniso.png",
                            "raw_bytes": raw_bytes,
                            "sha256": info.get("sha256") or hashlib.sha256(raw_bytes).hexdigest(),
                        }
            except Exception:
                pass

        active_assets = {
            "relief": relief_assets,
            "overlay_images": overlay_assets,
            "aniso_images": aniso_assets,
        }
        return self.save_project(
            project,
            project_id=project.project_id,
            active_assets=active_assets,
        )
