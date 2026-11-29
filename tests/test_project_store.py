from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from coincam import server
from coincam.models import CoinProject, OverlayLayer
from coincam.project_store import ProjectStore


def _make_png_bytes(width: int = 16, height: int = 16, fill: int = 180) -> bytes:
    arr = np.full((height, width), fill, dtype=np.uint8)
    arr[4:12, 4:12] = 240
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def isolated_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate server.SESSION and server.project_store inside tmp_path so real cache/projects are never touched."""
    cache_dir = tmp_path / "cache"
    projects_dir = tmp_path / "projects"
    session = server.WorkspaceSession(cache_dir=cache_dir, persist=True)
    store = ProjectStore(projects_dir=projects_dir)
    monkeypatch.setattr(server, "SESSION", session)
    monkeypatch.setattr(server, "project_store", store)
    client = TestClient(server.app)
    return client, session, store


def test_non_destructive_cache_migration(tmp_path: Path):
    cache_dir = tmp_path / "legacy_cache"
    cache_dir.mkdir()
    projects_dir = tmp_path / "projects"

    proj = server.build_default_project()
    proj.name = "Legacy Dragon Coin"
    proj.obverse.source_type = "heightmap"
    proj.obverse.source_filename = "dragon.png"
    proj.obverse.func_overlays = [
        OverlayLayer(id="ov_1", name="Texture", enabled=True, source_type="image", image_filename="grain.png")
    ]

    png_bytes = _make_png_bytes(fill=120)
    ov_bytes = _make_png_bytes(fill=60)
    ov_sha = hashlib.sha256(ov_bytes).hexdigest()

    proj_json_bytes = proj.model_dump_json(indent=2).encode("utf-8")
    (cache_dir / "project.json").write_bytes(proj_json_bytes)
    (cache_dir / "asset_obverse.bin").write_bytes(png_bytes)
    assets_meta_bytes = json.dumps(
        {
            "obverse": {
                "kind": "image",
                "filename": "dragon.png",
                "shared_two_sided": False,
                "bin_name": "asset_obverse.bin",
            }
        },
        indent=2,
    ).encode("utf-8")
    (cache_dir / "assets_meta.json").write_bytes(assets_meta_bytes)

    (cache_dir / "overlay_image_obverse_ov_1.bin").write_bytes(ov_bytes)
    ov_meta_bytes = json.dumps(
        {
            "obverse:ov_1": {
                "filename": "grain.png",
                "bin_name": "overlay_image_obverse_ov_1.bin",
                "sha256": ov_sha,
            }
        },
        indent=2,
    ).encode("utf-8")
    (cache_dir / "overlay_images_meta.json").write_bytes(ov_meta_bytes)

    before_files = {p.name: p.read_bytes() for p in cache_dir.iterdir() if p.is_file()}

    store = ProjectStore(projects_dir)
    migrated = store.migrate_cache_if_needed(cache_dir)
    assert migrated is not None
    assert migrated["name"] == "Legacy Dragon Coin"
    assert migrated["has_obverse_asset"] is True
    assert migrated["has_reverse_asset"] is False

    # Verify source cache is 100% untouched
    after_files = {p.name: p.read_bytes() for p in cache_dir.iterdir() if p.is_file()}
    assert after_files == before_files

    # Verify loaded project + assets from store
    loaded_proj, assets_manifest, meta = store.load_project(migrated["id"])
    assert loaded_proj.name == "Legacy Dragon Coin"
    assert loaded_proj.project_id == migrated["id"]
    assert "obverse" in assets_manifest["relief"]
    assert Path(assets_manifest["relief"]["obverse"]["path"]).read_bytes() == png_bytes
    assert "obverse:ov_1" in assets_manifest["overlay_images"]
    assert Path(assets_manifest["overlay_images"]["obverse:ov_1"]["path"]).read_bytes() == ov_bytes
    assert meta["has_obverse_asset"] is True

    # Calling migrate again when projects/ is non-empty must be a no-op
    second = store.migrate_cache_if_needed(cache_dir)
    assert second is None
    assert len(store.list_projects()) == 1


def test_store_crud_and_ordering(tmp_path: Path):
    store = ProjectStore(tmp_path / "projects")
    assert store.list_projects() == []

    p1 = CoinProject(name="First Medallion")
    p1.blank.diameter = 38.0
    m1 = store.save_project(p1)
    assert m1["id"].startswith("first_medallion_")
    assert m1["blank_diameter_mm"] == 38.0
    assert p1.project_id == m1["id"]

    p2 = CoinProject(name="Second Medallion")
    png = _make_png_bytes()
    m2 = store.save_project(
        p2,
        active_assets={
            "relief": {
                "obverse": {
                    "kind": "image",
                    "filename": "face.png",
                    "shared_two_sided": False,
                    "raw_bytes": png,
                }
            }
        },
    )
    assert m2["has_obverse_asset"] is True
    assert m2["has_reverse_asset"] is False

    # Sorted by updated_at desc -> p2 should be first
    listed = store.list_projects()
    assert [item["id"] for item in listed] == [m2["id"], m1["id"]]

    # Rename & update meta on p1
    updated_p1, updated_m1 = store.update_meta(
        m1["id"],
        name="Renamed Medallion",
        is_template=True,
        template_description="38mm brass base",
    )
    assert updated_p1.name == "Renamed Medallion"
    assert updated_p1.is_template is True
    assert updated_p1.template_description == "38mm brass base"
    assert updated_m1["name"] == "Renamed Medallion"
    assert updated_m1["is_template"] is True

    # Duplicate p2 (clones assets, is_template=False)
    dup_m = store.duplicate_project(m2["id"], new_name="Second Clone")
    assert dup_m["id"] != m2["id"]
    assert dup_m["name"] == "Second Clone"
    assert dup_m["is_template"] is False
    assert dup_m["has_obverse_asset"] is True

    dup_proj, dup_assets, _ = store.load_project(dup_m["id"])
    assert dup_proj.name == "Second Clone"
    assert Path(dup_assets["relief"]["obverse"]["path"]).read_bytes() == png

    # Delete p1
    assert store.delete_project(m1["id"]) is True
    remaining_ids = {item["id"] for item in store.list_projects()}
    assert m1["id"] not in remaining_ids
    with pytest.raises(FileNotFoundError):
        store.load_project(m1["id"])


def test_templates_direct_edit_and_clone_with_or_without_assets(tmp_path: Path):
    store = ProjectStore(tmp_path / "projects")
    png_obv = _make_png_bytes(fill=150)
    png_ov = _make_png_bytes(fill=90)

    tmpl = CoinProject(name="40mm Brass Template")
    tmpl.blank.diameter = 40.0
    tmpl.obverse.source_type = "heightmap"
    tmpl.obverse.source_filename = "crest.png"
    tmpl.obverse.func_overlay_image_filename = "legacy_ov.png"
    tmpl.obverse.func_overlays = [
        OverlayLayer(id="ov_1", name="Border", enabled=True, source_type="image", image_filename="border.png")
    ]
    tmpl_meta = store.save_project(
        tmpl,
        is_template=True,
        template_description="Standard brass setup",
        active_assets={
            "relief": {
                "obverse": {
                    "kind": "image",
                    "filename": "crest.png",
                    "shared_two_sided": False,
                    "raw_bytes": png_obv,
                }
            },
            "overlay_images": {
                "obverse:ov_1": {
                    "filename": "border.png",
                    "raw_bytes": png_ov,
                }
            },
        },
    )
    assert tmpl_meta["is_template"] is True

    # Open and edit template directly
    loaded_tmpl, _, _ = store.load_project(tmpl_meta["id"])
    loaded_tmpl.blank.thickness = 3.5
    store.save_project(loaded_tmpl, project_id=tmpl_meta["id"])
    reloaded_tmpl, _, reloaded_meta = store.load_project(tmpl_meta["id"])
    assert reloaded_tmpl.blank.thickness == 3.5
    assert reloaded_tmpl.is_template is True
    assert reloaded_meta["is_template"] is True

    # Create new project from template WITH assets
    p_with, assets_with, meta_with = store.create_from_template(
        tmpl_meta["id"], name="Client Coin A", include_assets=True
    )
    assert p_with.project_id != tmpl_meta["id"]
    assert p_with.name == "Client Coin A"
    assert p_with.is_template is False
    assert p_with.template_description == ""
    assert p_with.blank.thickness == 3.5
    assert p_with.obverse.source_type == "heightmap"
    assert p_with.obverse.source_filename == "crest.png"
    assert meta_with["has_obverse_asset"] is True
    assert Path(assets_with["relief"]["obverse"]["path"]).read_bytes() == png_obv
    assert Path(assets_with["overlay_images"]["obverse:ov_1"]["path"]).read_bytes() == png_ov

    # Create new project from template WITHOUT assets
    p_without, assets_without, meta_without = store.create_from_template(
        tmpl_meta["id"], name="Client Coin B", include_assets=False
    )
    assert p_without.project_id != tmpl_meta["id"]
    assert p_without.name == "Client Coin B"
    assert p_without.is_template is False
    assert p_without.template_description == ""
    assert p_without.blank.thickness == 3.5
    assert p_without.obverse.source_type == "procedural"
    assert p_without.obverse.source_filename is None
    assert p_without.obverse.func_overlay_image_filename is None
    assert p_without.obverse.func_overlays[0].image_filename is None
    assert meta_without["has_obverse_asset"] is False
    assert assets_without["relief"] == {}
    assert assets_without["overlay_images"] == {}

    # Verify original template is completely unchanged
    check_tmpl, check_assets, check_meta = store.load_project(tmpl_meta["id"])
    assert check_tmpl.name == "40mm Brass Template"
    assert check_tmpl.is_template is True
    assert check_tmpl.template_description == "Standard brass setup"
    assert check_tmpl.obverse.source_type == "heightmap"
    assert check_tmpl.obverse.source_filename == "crest.png"
    assert check_meta["has_obverse_asset"] is True
    assert "obverse" in check_assets["relief"]


def test_library_backup_zip_export_and_import(tmp_path: Path):
    src_store = ProjectStore(tmp_path / "src_projects")
    png = _make_png_bytes(fill=200)

    p1 = CoinProject(name="Export Coin 1")
    m1 = src_store.save_project(
        p1,
        active_assets={
            "relief": {
                "obverse": {
                    "kind": "image",
                    "filename": "e1.png",
                    "shared_two_sided": False,
                    "raw_bytes": png,
                }
            }
        },
    )
    p2 = CoinProject(name="Export Template 2")
    m2 = src_store.save_project(p2, is_template=True, template_description="Template backup test")

    zip_bytes = src_store.export_library_zip()
    assert zipfile.is_zipfile(io.BytesIO(zip_bytes))

    # Import into fresh store
    dst_store = ProjectStore(tmp_path / "dst_projects")
    res1 = dst_store.import_library_zip(zip_bytes)
    assert res1["imported_count"] == 2
    assert len(dst_store.list_projects()) == 2

    loaded_p1, loaded_assets, _ = dst_store.load_project(m1["id"])
    assert loaded_p1.name == "Export Coin 1"
    assert Path(loaded_assets["relief"]["obverse"]["path"]).read_bytes() == png

    loaded_p2, _, _ = dst_store.load_project(m2["id"])
    assert loaded_p2.is_template is True
    assert loaded_p2.template_description == "Template backup test"

    # Re-importing the same ZIP avoids ID collisions
    res2 = dst_store.import_library_zip(zip_bytes)
    assert res2["imported_count"] == 2
    assert len(dst_store.list_projects()) == 4
    new_ids = {p["id"] for p in res2["projects"]}
    assert m1["id"] not in new_ids
    assert m2["id"] not in new_ids


def test_fastapi_project_library_endpoints_and_static_root(isolated_api):
    client, session, store = isolated_api

    # 1. Static root compatibility: / serves index.html, /styles.css and /static/styles.css both work
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "text/html" in r_index.headers.get("content-type", "")

    r_css_root = client.get("/styles.css")
    assert r_css_root.status_code == 200
    assert "text/css" in r_css_root.headers.get("content-type", "")

    r_css_static = client.get("/static/styles.css")
    assert r_css_static.status_code == 200
    assert r_css_root.text == r_css_static.text

    # 2. Empty project list initially
    r_list = client.get("/api/projects")
    assert r_list.status_code == 200
    assert r_list.json() == {"projects": [], "active_project_id": None}

    # 3. Upload a heightmap into active session, then save as a template
    png = _make_png_bytes(fill=175)
    r_up = client.post(
        "/api/upload-relief?side=obverse",
        files={"file": ("eagle.png", png, "image/png")},
    )
    assert r_up.status_code == 200

    r_save_tmpl = client.post(
        "/api/projects",
        json={
            "name": "Eagle Template",
            "is_template": True,
            "template_description": "Eagle heightmap template",
            "set_active": True,
        },
    )
    assert r_save_tmpl.status_code == 200
    tmpl_data = r_save_tmpl.json()
    tmpl_id = tmpl_data["meta"]["id"]
    assert tmpl_data["active_project_id"] == tmpl_id
    assert tmpl_data["meta"]["is_template"] is True
    assert tmpl_data["meta"]["has_obverse_asset"] is True

    # 4. Create new project from template WITHOUT assets
    r_new_no_assets = client.post(
        "/api/projects/new",
        json={"name": "Fresh Coin", "template_id": tmpl_id, "include_assets": False},
    )
    assert r_new_no_assets.status_code == 200
    new_data = r_new_no_assets.json()
    fresh_id = new_data["meta"]["id"]
    assert fresh_id != tmpl_id
    assert new_data["active_project_id"] == fresh_id
    assert new_data["project"]["is_template"] is False
    assert new_data["project"]["obverse"]["source_type"] == "procedural"
    assert new_data["asset_status"]["obverse"]["source_type"] == "procedural"

    # 5. Re-open template and verify asset is hydrated back into SESSION
    r_open = client.post(f"/api/projects/{tmpl_id}/open")
    assert r_open.status_code == 200
    open_data = r_open.json()
    assert open_data["active_project_id"] == tmpl_id
    assert open_data["asset_status"]["obverse"]["loaded"] is True
    assert open_data["asset_status"]["obverse"]["source_filename"] == "eagle.png"

    # 6. PATCH project metadata (updates both disk and active SESSION)
    r_patch = client.patch(
        f"/api/projects/{tmpl_id}",
        json={"name": "Eagle Master Template", "template_description": "Updated desc"},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["meta"]["name"] == "Eagle Master Template"
    assert session.project.name == "Eagle Master Template"

    # 7. Duplicate project
    r_dup = client.post(f"/api/projects/{tmpl_id}/duplicate", json={"name": "Eagle Copy"})
    assert r_dup.status_code == 200
    dup_id = r_dup.json()["meta"]["id"]
    assert dup_id != tmpl_id
    assert r_dup.json()["meta"]["is_template"] is False

    # 8. Import project (.coincam.zip) via POST /api/projects/import
    zip_buf = io.BytesIO()
    imp_proj = server.build_default_project()
    imp_proj.name = "Imported Zip Coin"
    imp_proj.obverse.source_type = "heightmap"
    imp_proj.obverse.source_filename = "imp.png"
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project.json", imp_proj.model_dump_json(indent=2))
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "obverse": {
                        "archive_filename": "front_model.png",
                        "original_filename": "imp.png",
                        "kind": "image",
                        "shared_two_sided": False,
                    }
                }
            ),
        )
        zf.writestr("front_model.png", png)
    zip_buf.seek(0)

    r_imp = client.post(
        "/api/projects/import",
        files={"file": ("imported.coincam.zip", zip_buf.getvalue(), "application/zip")},
        data={"open_after": "true"},
    )
    assert r_imp.status_code == 200
    imp_data = r_imp.json()
    imp_id = imp_data["meta"]["id"]
    assert imp_data["active_project_id"] == imp_id
    assert imp_data["asset_status"]["obverse"]["loaded"] is True
    assert imp_data["asset_status"]["obverse"]["source_filename"] == "imp.png"

    # 9. Export library backup ZIP and import it back
    r_exp_lib = client.get("/api/projects/export-library")
    assert r_exp_lib.status_code == 200
    assert "application/zip" in r_exp_lib.headers.get("content-type", "")
    assert "coincam_projects_backup.zip" in r_exp_lib.headers.get("content-disposition", "")

    count_before = len(client.get("/api/projects").json()["projects"])
    r_imp_lib = client.post(
        "/api/projects/import-library",
        files={"file": ("backup.zip", r_exp_lib.content, "application/zip")},
    )
    assert r_imp_lib.status_code == 200
    assert r_imp_lib.json()["imported_count"] == count_before
    assert len(client.get("/api/projects").json()["projects"]) == count_before * 2

    # 10. Delete currently active project -> active_project_id cleared
    r_del = client.delete(f"/api/projects/{imp_id}")
    assert r_del.status_code == 200
    assert r_del.json() == {"deleted": imp_id, "active_project_id": None}
    assert session.active_project_id is None
