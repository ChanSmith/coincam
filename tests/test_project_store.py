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
from coincam.project_store import ProjectStore, normalize_folder_path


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
    examples_dir = tmp_path / "examples"
    session = server.WorkspaceSession(cache_dir=cache_dir, persist=True)
    store = ProjectStore(projects_dir=projects_dir, examples_dir=examples_dir)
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

    store = ProjectStore(projects_dir, examples_dir=tmp_path / "examples")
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
    store = ProjectStore(tmp_path / "projects", examples_dir=tmp_path / "examples")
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
    store = ProjectStore(tmp_path / "projects", examples_dir=tmp_path / "examples")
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
    src_store = ProjectStore(tmp_path / "src_projects", examples_dir=tmp_path / "no_examples")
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
    dst_store = ProjectStore(tmp_path / "dst_projects", examples_dir=tmp_path / "no_examples")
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
    assert r_list.json() == {"projects": [], "folders": [], "active_project_id": None}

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


def test_autosave_persists_settings_and_assets_across_project_switches(isolated_api):
    """Regression test: editing Project A + auto-saving via POST /api/project -> switching to
    Project B -> switching back to Project A must preserve 100% of Project A's settings,
    operations, overlays, relief, overlay images, and anisotropic images (image_b + per-op),
    and must NOT leak Project A's assets into Project B.
    """
    client, session, store = isolated_api

    # 1. Create Project A (regular project)
    r_a = client.post("/api/projects/new", json={"name": "Copper Anisotropy Test"})
    assert r_a.status_code == 200
    id_a = r_a.json()["meta"]["id"]
    proj_a = r_a.json()["project"]

    # 2. Upload relief, overlay image, per-op aniso image, and aniso image_b into Project A
    relief_bytes = _make_png_bytes(fill=140)
    ov_bytes = _make_png_bytes(fill=95)
    aniso_op_bytes = _make_png_bytes(fill=210)
    aniso_b_bytes = _make_png_bytes(fill=65)

    assert (
        client.post(
            "/api/upload-relief?side=obverse",
            files={"file": ("copper_relief.png", relief_bytes, "image/png")},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/upload-overlay-image?side=obverse&layer_id=ov_1",
            files={"file": ("rim_text.png", ov_bytes, "image/png")},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/upload/aniso-image/obverse/op_aniso_1",
            files={"file": ("pattern_a.png", aniso_op_bytes, "image/png")},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/upload/aniso-image-b/obverse",
            files={"file": ("pattern_b.png", aniso_b_bytes, "image/png")},
        ).status_code
        == 200
    )

    # 3. Edit Project A settings/operations/overlays and auto-save via POST /api/project ONLY
    proj_a = client.get("/api/project").json()
    proj_a["blank"]["diameter"] = 36.5
    proj_a["obverse"]["surface_mode"] = "anisotropic"
    proj_a["obverse"]["aniso_image_b_filename"] = "pattern_b.png"
    proj_a["obverse"]["func_overlays"] = [
        OverlayLayer(
            id="ov_1",
            name="Rim Text",
            enabled=True,
            source_type="image",
            image_filename="rim_text.png",
        ).model_dump()
    ]
    proj_a["operations_obverse"].append(
        {
            "id": "op_aniso_1",
            "name": "Anisotropic Hatch",
            "strategy": "anisotropic_engrave",
            "tool_id": proj_a["tools"][0]["id"],
            "enabled": True,
            "aniso_source": "image",
            "aniso_image_filename": "pattern_a.png",
        }
    )

    r_sync = client.post("/api/project", json=proj_a)
    assert r_sync.status_code == 200

    # 4. Create & switch to Project B (default blank project)
    r_b = client.post("/api/projects/new", json={"name": "Default Blank Check"})
    assert r_b.status_code == 200
    id_b = r_b.json()["meta"]["id"]
    assert id_b != id_a
    assert session.active_project_id == id_b
    # Project A's assets must NOT bleed into Project B
    assert session.assets == {}
    assert session.overlay_images == {}
    assert session.aniso_images == {}

    # 5. Switch back to Project A and verify ZERO reversion & 100% asset restoration
    r_back = client.post(f"/api/projects/{id_a}/open")
    assert r_back.status_code == 200
    back = r_back.json()
    assert back["active_project_id"] == id_a
    assert back["project"]["blank"]["diameter"] == 36.5
    assert back["project"]["obverse"]["surface_mode"] == "anisotropic"
    assert back["project"]["obverse"]["source_type"] == "heightmap"
    assert back["project"]["obverse"]["source_filename"] == "copper_relief.png"
    assert back["project"]["obverse"]["aniso_image_b_filename"] == "pattern_b.png"
    assert len(back["project"]["obverse"]["func_overlays"]) == 1
    assert any(op["id"] == "op_aniso_1" for op in back["project"]["operations_obverse"])

    assert "obverse" in session.assets
    assert session.assets["obverse"].raw_bytes == relief_bytes
    assert "obverse:ov_1" in session.overlay_images
    assert session.overlay_images["obverse:ov_1"].raw_bytes == ov_bytes
    assert "obverse:op_aniso_1" in session.aniso_images
    assert session.aniso_images["obverse:op_aniso_1"].raw_bytes == aniso_op_bytes
    assert "obverse:image_b" in session.aniso_images
    assert session.aniso_images["obverse:image_b"].raw_bytes == aniso_b_bytes


def test_stale_cross_project_sync_rejected_and_templates_not_auto_overwritten(isolated_api):
    """Regression test: stale POST /api/project, POST /api/projects, or POST /api/preview-relief
    from Project A after switching to Project B must NEVER clobber Project B or Project A,
    and templates must NEVER be auto-overwritten by POST /api/project.
    """
    client, session, store = isolated_api

    # Create Project A and Project B
    r_a = client.post("/api/projects/new", json={"name": "Project A"})
    assert r_a.status_code == 200
    id_a = r_a.json()["meta"]["id"]
    proj_a = r_a.json()["project"]
    proj_a["blank"]["diameter"] = 33.0
    assert client.post("/api/project", json=proj_a).status_code == 200

    r_b = client.post("/api/projects/new", json={"name": "Project B"})
    assert r_b.status_code == 200
    id_b = r_b.json()["meta"]["id"]
    proj_b = r_b.json()["project"]
    proj_b["blank"]["diameter"] = 45.0
    assert client.post("/api/project", json=proj_b).status_code == 200

    # Stale POST /api/project carrying Project A's ID while Project B is active -> 409 Conflict
    stale_a = dict(proj_a)
    stale_a["blank"] = dict(proj_a["blank"], diameter=99.0)
    r_stale = client.post("/api/project", json=stale_a)
    assert r_stale.status_code == 409
    assert session.active_project_id == id_b
    assert session.project.blank.diameter == 45.0

    # Stale POST /api/projects (save_as=False) targeting Project A while Project B is active -> 409
    r_stale_lib = client.post(
        "/api/projects",
        json={"project": stale_a, "project_id": id_a, "save_as": False, "set_active": True},
    )
    assert r_stale_lib.status_code == 409
    assert session.active_project_id == id_b
    disk_a, _, _ = store.load_project(id_a)
    assert disk_a.blank.diameter == 33.0

    # Stale POST /api/preview-relief carrying Project A's ID while Project B is active must not clobber SESSION
    r_prev = client.post("/api/preview-relief", json={"project": stale_a, "side": "obverse"})
    assert r_prev.status_code == 200
    assert session.active_project_id == id_b
    assert session.project.project_id == id_b
    assert session.project.blank.diameter == 45.0

    # Template must NOT be auto-overwritten by POST /api/project
    r_tpl = client.post(
        "/api/projects",
        json={"name": "Protected Template", "save_as": True, "is_template": True, "set_active": True},
    )
    assert r_tpl.status_code == 200
    tpl_id = r_tpl.json()["meta"]["id"]
    tpl_proj = r_tpl.json()["project"]
    orig_diam = tpl_proj["blank"]["diameter"]
    tpl_proj["blank"]["diameter"] = 25.0
    assert client.post("/api/project", json=tpl_proj).status_code == 200
    disk_tpl, _, _ = store.load_project(tpl_id)
    assert disk_tpl.blank.diameter == orig_diam


def test_store_aniso_images_roundtrip_duplicate_and_template_clone(tmp_path: Path):
    store = ProjectStore(tmp_path / "projects", examples_dir=tmp_path / "examples")
    aniso_bytes = _make_png_bytes(fill=111)
    proj = CoinProject(name="Aniso Master")
    proj.obverse.aniso_image_b_filename = "flip_b.png"
    meta = store.save_project(
        proj,
        is_template=True,
        active_assets={
            "relief": {},
            "overlay_images": {},
            "aniso_images": {
                "obverse:image_b": {"filename": "flip_b.png", "raw_bytes": aniso_bytes},
            },
        },
    )

    loaded, manifest, _ = store.load_project(meta["id"])
    assert "obverse:image_b" in manifest["aniso_images"]
    assert Path(manifest["aniso_images"]["obverse:image_b"]["path"]).read_bytes() == aniso_bytes

    # Duplicate preserves aniso_images
    dup_meta = store.duplicate_project(meta["id"], new_name="Aniso Copy")
    _, dup_manifest, _ = store.load_project(dup_meta["id"])
    assert Path(dup_manifest["aniso_images"]["obverse:image_b"]["path"]).read_bytes() == aniso_bytes

    # Template clone WITH assets preserves aniso_images; WITHOUT assets clears them
    _, m_with, _ = store.create_from_template(meta["id"], name="With Assets", include_assets=True)
    assert Path(m_with["aniso_images"]["obverse:image_b"]["path"]).read_bytes() == aniso_bytes

    p_without, m_without, _ = store.create_from_template(meta["id"], name="No Assets", include_assets=False)
    assert m_without["aniso_images"] == {}
    assert p_without.obverse.aniso_image_b_filename is None


def test_normalize_folder_path():
    assert normalize_folder_path(None) == ""
    assert normalize_folder_path("") == ""
    assert normalize_folder_path("   ///   ") == ""
    assert normalize_folder_path("Examples\\Anisotropic") == "Examples/Anisotropic"
    assert normalize_folder_path(" /Holiday//2026/ ") == "Holiday/2026"
    assert normalize_folder_path("Examples/../Relief & Shaders/./Sub") == "Examples/Relief & Shaders/Sub"
    assert normalize_folder_path("../../..") == ""
    assert normalize_folder_path("Clients/2026!@#$%^*()_+-=Brass") == "Clients/2026_-Brass"
    assert normalize_folder_path("  Folder   With   Spaces  ") == "Folder With Spaces"
    long_path = "A" * 80 + "/" + "B" * 80
    norm_long = normalize_folder_path(long_path)
    assert len(norm_long) <= 120
    assert not norm_long.endswith("/")


def test_subfolders_create_move_list_duplicate_export_import(tmp_path: Path):
    src_store = ProjectStore(tmp_path / "src_projects", examples_dir=tmp_path / "no_examples")

    p1 = CoinProject(name="Winter Coin", folder="  Holiday\\2026/Snow  ")
    m1 = src_store.save_project(p1)
    assert m1["folder"] == "Holiday/2026/Snow"
    assert m1["is_example"] is False
    assert p1.folder == "Holiday/2026/Snow"

    # list_folders includes all parent prefixes
    assert src_store.list_folders() == [
        "Holiday",
        "Holiday/2026",
        "Holiday/2026/Snow",
    ]

    # Move project to another subfolder via update_meta
    moved_proj, moved_meta = src_store.update_meta(m1["id"], folder="Clients/Brass & Copper")
    assert moved_proj.folder == "Clients/Brass & Copper"
    assert moved_meta["folder"] == "Clients/Brass & Copper"
    reloaded_proj, _, reloaded_meta = src_store.load_project(m1["id"])
    assert reloaded_proj.folder == "Clients/Brass & Copper"
    assert reloaded_meta["folder"] == "Clients/Brass & Copper"
    assert src_store.list_folders() == ["Clients", "Clients/Brass & Copper"]

    # Duplicate preserves folder by default, or uses explicit override
    dup_same = src_store.duplicate_project(m1["id"], new_name="Winter Copy")
    assert dup_same["folder"] == "Clients/Brass & Copper"
    dup_moved = src_store.duplicate_project(m1["id"], new_name="Winter Root", folder="")
    assert dup_moved["folder"] == ""

    # create_from_template preserves folder by default, or uses explicit override
    _, _, tmpl_same_meta = src_store.create_from_template(m1["id"], name="From Tmpl Same")
    assert tmpl_same_meta["folder"] == "Clients/Brass & Copper"
    _, _, tmpl_custom_meta = src_store.create_from_template(
        m1["id"], name="From Tmpl Custom", folder="Archive/2026"
    )
    assert tmpl_custom_meta["folder"] == "Archive/2026"

    # Export / Import ZIP roundtrip preserves folders
    zip_bytes = src_store.export_library_zip()
    dst_store = ProjectStore(tmp_path / "dst_projects", examples_dir=tmp_path / "no_examples")
    imp_res = dst_store.import_library_zip(zip_bytes)
    assert imp_res["imported_count"] == 5
    by_name = {p["name"]: p["folder"] for p in dst_store.list_projects()}
    assert by_name["Winter Coin"] == "Clients/Brass & Copper"
    assert by_name["Winter Copy"] == "Clients/Brass & Copper"
    assert by_name["Winter Root"] == ""
    assert by_name["From Tmpl Same"] == "Clients/Brass & Copper"
    assert by_name["From Tmpl Custom"] == "Archive/2026"


def _seed_example_dir(examples_dir: Path) -> dict[str, bytes]:
    """Create a realistic isolated built-in example directory inside tmp_path."""
    ex_id = "example_snowflake_flip"
    assets_dir = examples_dir / "assets"
    ex_proj_dir = examples_dir / ex_id
    assets_dir.mkdir(parents=True, exist_ok=True)
    ex_proj_dir.mkdir(parents=True, exist_ok=True)

    relief_png = _make_png_bytes(fill=160)
    overlay_png = _make_png_bytes(fill=90)
    image_b_png = _make_png_bytes(fill=210)

    (assets_dir / "snowflake.png").write_bytes(relief_png)
    (assets_dir / "rim_legend.png").write_bytes(overlay_png)
    (assets_dir / "compass.png").write_bytes(image_b_png)

    ex_proj = server.build_default_project()
    ex_proj.name = "Snowflake Flip Showcase"
    ex_proj.project_id = ex_id
    ex_proj.folder = "Examples/Anisotropic"
    ex_proj.is_template = True
    ex_proj.is_example = True
    ex_proj.template_description = "Two-image directional flip showcase"
    ex_proj.obverse.surface_mode = "anisotropic"
    ex_proj.obverse.source_type = "heightmap"
    ex_proj.obverse.source_filename = "snowflake.png"
    ex_proj.obverse.aniso_image_b_filename = "compass.png"
    ex_proj.obverse.func_overlays = [
        OverlayLayer(
            id="ov_rim",
            name="Rim Legend",
            enabled=True,
            source_type="image",
            image_filename="rim_legend.png",
        )
    ]
    (ex_proj_dir / "project.json").write_text(ex_proj.model_dump_json(indent=2), encoding="utf-8")

    manifest = {
        "version": 1,
        "examples": [
            {
                "id": ex_id,
                "name": "Snowflake Flip Showcase",
                "folder": "Examples/Anisotropic",
                "is_template": True,
                "is_example": True,
                "template_description": "Two-image directional flip showcase",
                "blank_diameter_mm": 40.0,
                "source_types": {"obverse": "heightmap", "reverse": "procedural"},
                "project_path": f"{ex_id}/project.json",
                "assets": {
                    "relief": {"obverse": "assets/snowflake.png"},
                    "overlay_images": {"obverse:ov_rim": "assets/rim_legend.png"},
                    "aniso_images": {"obverse:image_b": "assets/compass.png"},
                },
            }
        ],
    }
    (examples_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "relief": relief_png,
        "overlay": overlay_png,
        "image_b": image_b_png,
    }


def test_builtin_examples_discovery_load_duplicate_and_readonly_guards(tmp_path: Path):
    projects_dir = tmp_path / "projects"
    examples_dir = tmp_path / "examples"
    asset_bytes = _seed_example_dir(examples_dir)

    store = ProjectStore(projects_dir=projects_dir, examples_dir=examples_dir)

    # Listing discovers the built-in example without creating projects_dir
    listed = store.list_projects()
    assert not projects_dir.exists()
    assert len(listed) == 1
    ex_meta = listed[0]
    assert ex_meta["id"] == "example_snowflake_flip"
    assert ex_meta["is_example"] is True
    assert ex_meta["is_template"] is True
    assert ex_meta["folder"] == "Examples/Anisotropic"
    assert ex_meta["has_obverse_asset"] is True
    assert store.list_folders() == ["Examples", "Examples/Anisotropic"]

    # Loading built-in example returns (CoinProject, assets_manifest) matching load_project shape
    ex_proj, ex_assets = store.load_example_project("example_snowflake_flip")
    assert ex_proj.project_id == "example_snowflake_flip"
    assert ex_proj.is_example is True
    assert ex_proj.is_template is True
    assert ex_proj.folder == "Examples/Anisotropic"
    assert Path(ex_assets["relief"]["obverse"]["path"]).read_bytes() == asset_bytes["relief"]
    assert Path(ex_assets["overlay_images"]["obverse:ov_rim"]["path"]).read_bytes() == asset_bytes["overlay"]
    assert Path(ex_assets["aniso_images"]["obverse:image_b"]["path"]).read_bytes() == asset_bytes["image_b"]
    assert not projects_dir.exists()

    # Read-only guards refuse mutating, overwriting, or deleting built-in examples
    with pytest.raises(PermissionError):
        store.update_meta("example_snowflake_flip", name="Hacked")
    with pytest.raises(PermissionError):
        store.delete_project("example_snowflake_flip")
    with pytest.raises(PermissionError):
        store.save_project(ex_proj, project_id="example_snowflake_flip")

    # Export library ZIP excludes built-in examples
    empty_zip = store.export_library_zip()
    with zipfile.ZipFile(io.BytesIO(empty_zip), "r") as zf:
        lib_manifest = json.loads(zf.read("library_manifest.json").decode("utf-8"))
        assert lib_manifest["project_ids"] == []

    # Duplicating a built-in example creates an editable user copy in projects/
    dup_meta = store.duplicate_project("example_snowflake_flip", new_name="My Snowflake")
    assert dup_meta["id"] != "example_snowflake_flip"
    assert dup_meta["is_example"] is False
    assert dup_meta["is_template"] is False
    assert dup_meta["folder"] == ""
    dup_proj, dup_assets, _ = store.load_project(dup_meta["id"])
    assert dup_proj.is_example is False
    assert Path(dup_assets["relief"]["obverse"]["path"]).read_bytes() == asset_bytes["relief"]
    assert Path(dup_assets["overlay_images"]["obverse:ov_rim"]["path"]).read_bytes() == asset_bytes["overlay"]
    assert Path(dup_assets["aniso_images"]["obverse:image_b"]["path"]).read_bytes() == asset_bytes["image_b"]

    # Creating a new project from a built-in example template works with custom folder
    from_ex_proj, from_ex_assets, from_ex_meta = store.create_from_template(
        "example_snowflake_flip",
        name="Custom Folder Copy",
        include_assets=True,
        folder="Holiday/2026",
    )
    assert from_ex_proj.is_example is False
    assert from_ex_proj.is_template is False
    assert from_ex_meta["folder"] == "Holiday/2026"
    assert Path(from_ex_assets["aniso_images"]["obverse:image_b"]["path"]).read_bytes() == asset_bytes["image_b"]


def test_fastapi_subfolders_and_builtin_examples_endpoints(isolated_api):
    client, session, store = isolated_api
    asset_bytes = _seed_example_dir(store.examples_dir)

    # 1. GET /api/projects includes built-in example and folders
    r_list = client.get("/api/projects")
    assert r_list.status_code == 200
    body = r_list.json()
    assert len(body["projects"]) == 1
    assert body["projects"][0]["id"] == "example_snowflake_flip"
    assert body["projects"][0]["is_example"] is True
    assert body["folders"] == ["Examples", "Examples/Anisotropic"]

    # 2. Open built-in example hydrates SESSION with all assets and keeps is_example=True
    r_open = client.post("/api/projects/example_snowflake_flip/open")
    assert r_open.status_code == 200
    opened = r_open.json()
    assert opened["active_project_id"] == "example_snowflake_flip"
    assert opened["project"]["is_example"] is True
    assert opened["project"]["is_template"] is True
    assert session.assets["obverse"].raw_bytes == asset_bytes["relief"]
    assert session.overlay_images["obverse:ov_rim"].raw_bytes == asset_bytes["overlay"]
    assert session.aniso_images["obverse:image_b"].raw_bytes == asset_bytes["image_b"]

    # Auto-sync via POST /api/project must NOT create a user project or overwrite the example
    tweaked = dict(opened["project"])
    tweaked["blank"] = dict(tweaked["blank"], diameter=38.0)
    assert client.post("/api/project", json=tweaked).status_code == 200
    assert store.list_projects(include_examples=False) == []

    # 3. Direct PATCH / DELETE / in-place POST save on built-in example are rejected with 403
    assert client.patch("/api/projects/example_snowflake_flip", json={"folder": "Other"}).status_code == 403
    assert client.delete("/api/projects/example_snowflake_flip").status_code == 403
    assert (
        client.post(
            "/api/projects",
            json={"project_id": "example_snowflake_flip", "save_as": False},
        ).status_code
        == 403
    )

    # 4. Save As from open example into a user folder creates an editable user copy
    r_save_as = client.post(
        "/api/projects",
        json={"name": "Saved Example Copy", "save_as": True, "folder": "My Coins/2026"},
    )
    assert r_save_as.status_code == 200
    saved = r_save_as.json()
    saved_id = saved["meta"]["id"]
    assert saved_id != "example_snowflake_flip"
    assert saved["meta"]["is_example"] is False
    assert saved["meta"]["folder"] == "My Coins/2026"
    assert saved["project"]["is_example"] is False
    assert saved["project"]["folder"] == "My Coins/2026"

    # 5. PATCH folder moves user project and updates active SESSION
    r_move = client.patch(f"/api/projects/{saved_id}", json={"folder": "Moved/Brass"})
    assert r_move.status_code == 200
    assert r_move.json()["meta"]["folder"] == "Moved/Brass"
    assert session.project.folder == "Moved/Brass"

    r_root = client.patch(f"/api/projects/{saved_id}", json={"folder": ""})
    assert r_root.status_code == 200
    assert r_root.json()["meta"]["folder"] == ""
    assert session.project.folder == ""

    # 6. Duplicate built-in example into requested folder
    r_dup = client.post(
        "/api/projects/example_snowflake_flip/duplicate",
        json={"name": "Dup Example", "folder": "Holiday/Gifts"},
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["meta"]["is_example"] is False
    assert r_dup.json()["meta"]["is_template"] is False
    assert r_dup.json()["meta"]["folder"] == "Holiday/Gifts"

    # 7. New project from built-in example template into requested folder
    r_new = client.post(
        "/api/projects/new",
        json={
            "name": "New From Example",
            "template_id": "example_snowflake_flip",
            "include_assets": True,
            "folder": "Holiday/Custom",
        },
    )
    assert r_new.status_code == 200
    assert r_new.json()["meta"]["is_example"] is False
    assert r_new.json()["meta"]["folder"] == "Holiday/Custom"

    r_list2 = client.get("/api/projects")
    assert r_list2.status_code == 200
    folders = r_list2.json()["folders"]
    assert "Examples" in folders
    assert "Examples/Anisotropic" in folders
    assert "Holiday" in folders
    assert "Holiday/Gifts" in folders
    assert "Holiday/Custom" in folders


def test_duplicate_project_preserves_exact_name_without_copy_suffix(tmp_path: Path):
    from coincam.server import build_default_operations, build_default_tools

    examples_dir = tmp_path / "examples"
    _seed_example_dir(examples_dir)
    store = ProjectStore(tmp_path / "projects", examples_dir=examples_dir)
    proj = CoinProject(
        name="Liberty Medallion",
        tools=build_default_tools(),
        operations_obverse=build_default_operations("obv"),
        operations_reverse=build_default_operations("rev"),
    )
    meta = store.save_project(proj)

    # Default operations should have clean, tool-agnostic names
    for op in proj.operations_obverse:
        assert "(" not in op.name, f"Unexpected parenthetical tool name in default op: {op.name!r}"

    # Duplicating without new_name keeps exact original name (no "(Copy)")
    dup_meta = store.duplicate_project(meta["id"])
    assert dup_meta["id"] != meta["id"]
    assert dup_meta["name"] == "Liberty Medallion"
    dup_proj, _, _ = store.load_project(dup_meta["id"])
    assert dup_proj.name == "Liberty Medallion"

    # Duplicating a built-in example without new_name keeps its exact name too
    ex_dup = store.duplicate_project("example_snowflake_flip")
    assert ex_dup["is_example"] is False
    assert "(Copy)" not in ex_dup["name"]
    ex_proj, _ = store.load_example_project("example_snowflake_flip")
    assert ex_dup["name"] == ex_proj.name


def test_example_snowflake_sparkle_loads_and_fresh_server_startup_defaults(tmp_path: Path):
    """Verify real static/examples/example_snowflake_sparkle loads cleanly and is used only on fresh startup."""
    real_examples_dir = Path(__file__).resolve().parent.parent / "static" / "examples"
    store = ProjectStore(projects_dir=tmp_path / "projects", examples_dir=real_examples_dir)

    assert store.is_example_project("example_snowflake_sparkle")
    proj, assets = store.load_example_project("example_snowflake_sparkle")
    assert proj.project_id == "example_snowflake_sparkle"
    assert proj.is_example is True
    assert proj.is_template is True
    assert proj.folder == "Examples/Anisotropic"
    assert proj.blank.two_sided is False
    assert proj.obverse.surface_mode == "anisotropic"
    assert proj.obverse.source_type == "heightmap"
    assert proj.obverse.source_filename == "snowflake_single.png"
    assert proj.obverse.aniso_mapping_mode == "direct_angle"
    assert proj.obverse.aniso_angle_max_deg == 90.0
    assert proj.obverse.add_coin_rim is False
    assert len(proj.obverse.func_overlays) == 1
    ov = proj.obverse.func_overlays[0]
    assert ov.id == "ov_1"
    assert ov.source_type == "image"
    assert ov.image_filename == "snowflake_tile.png"
    assert ov.blend == "anisotropic"
    assert ov.mask_mode == "field_only"
    assert ov.aniso_island_random_enabled is True
    assert ov.aniso_island_mode == "offset"
    assert ov.aniso_island_threshold == 0.12
    assert ov.aniso_island_seed == 999999

    aniso_ops = [op for op in proj.operations_obverse if op.strategy == "anisotropic_engrave"]
    assert len(aniso_ops) == 2
    assert aniso_ops[0].aniso_region_mask == "model_only"
    assert aniso_ops[1].aniso_region_mask == "field_only"
    assert aniso_ops[1].aniso_skip_dark_bg is True
    assert aniso_ops[1].aniso_dark_threshold == 0.12

    assert "obverse" in assets["relief"]
    assert Path(assets["relief"]["obverse"]["path"]).name == "snowflake_single.png"
    assert "obverse:ov_1" in assets["overlay_images"]
    assert Path(assets["overlay_images"]["obverse:ov_1"]["path"]).name == "snowflake_tile.png"

    # 1) Fresh startup (no cache project.json, no user projects) -> hydrates example_snowflake_sparkle
    fresh_cache = tmp_path / "fresh_cache"
    fresh_session = server.WorkspaceSession(cache_dir=fresh_cache, persist=True)
    loaded = server.initialize_fresh_session_from_example(fresh_session, store)
    assert loaded is True
    assert fresh_session.active_project_id == "example_snowflake_sparkle"
    assert fresh_session.project.project_id == "example_snowflake_sparkle"
    assert "obverse" in fresh_session.assets
    assert fresh_session.assets["obverse"].filename == "snowflake_single.png"
    assert "obverse:ov_1" in fresh_session.overlay_images
    assert fresh_session.overlay_images["obverse:ov_1"].filename == "snowflake_tile.png"

    # 2) Existing cache project.json -> must NOT overwrite
    existing_cache = tmp_path / "existing_cache"
    existing_cache.mkdir()
    custom_proj = server.build_default_project()
    custom_proj.name = "Existing Cached Coin"
    (existing_cache / "project.json").write_text(custom_proj.model_dump_json(), encoding="utf-8")
    cached_session = server.WorkspaceSession(cache_dir=existing_cache, persist=True)
    assert server.initialize_fresh_session_from_example(cached_session, store) is False
    assert cached_session.project.name == "Existing Cached Coin"

    # 3) Existing user project in projects/ (even with empty cache) -> must NOT overwrite
    store.save_project(CoinProject(name="Existing User Project"))
    empty_cache2 = tmp_path / "empty_cache2"
    user_session = server.WorkspaceSession(cache_dir=empty_cache2, persist=True)
    assert server.initialize_fresh_session_from_example(user_session, store) is False
    assert user_session.active_project_id != "example_snowflake_sparkle"

    # 4) Missing example manifest -> falls back gracefully to default project
    empty_store = ProjectStore(projects_dir=tmp_path / "projects_empty", examples_dir=tmp_path / "no_examples")
    fallback_session = server.WorkspaceSession(cache_dir=tmp_path / "fallback_cache", persist=True)
    assert server.initialize_fresh_session_from_example(fallback_session, empty_store) is False
    assert fallback_session.project.obverse.source_type == "procedural"


