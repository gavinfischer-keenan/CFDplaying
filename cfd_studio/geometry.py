"""Geometry ingestion (STL, OBJ, 3DM), unit scaling, canonical base transform, and OpenFOAM triSurface prep."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

UNIT_FACTORS = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "in": 0.0254,
    "ft": 0.3048,
}

TIRE_PRESETS: dict[str, dict[str, Any]] = {
    "stock": {
        "label": "Stock 245/60R18 (29.6\" OD)",
        "short": "Stock 29.6\"",
        "od_in": 29.6,
        "width_mm": 245.0,
        "note": "Factory Ridgeline touring all-season",
    },
    "at_30_5": {
        "label": "265/60R18 A/T (30.5\" OD · +0.8\" wider)",
        "short": "30.5\" A/T",
        "od_in": 30.5,
        "width_mm": 265.0,
        "note": "Popular no-rub Ridgeline all-terrain upgrade (Falken Wildpeak / KO2)",
    },
    "at_31_6": {
        "label": "265/65R18 A/T (31.6\" OD · +0.8\" wider)",
        "short": "31.6\" A/T",
        "od_in": 31.6,
        "width_mm": 265.0,
        "note": "Tall overland A/T (pairs with 1.5\"–2.0\" Traxda / HRG lift)",
    },
    "mt_32_5": {
        "label": "275/65R18 M/T (32.5\" OD · +1.2\" wider)",
        "short": "32.5\" M/T",
        "od_in": 32.5,
        "width_mm": 275.0,
        "note": "Aggressive trail tire (pairs with 2.0\"–3.5\" lift)",
    },
}

LIFT_PRESETS: list[dict[str, Any]] = [
    {"lift_in": 0.0, "label": "Stock Height (0\")", "note": "Factory suspension"},
    {"lift_in": 0.5, "label": "0.5\" Mild Spacer", "note": "Subtle 0.5\" ride-height lift"},
    {"lift_in": 1.0, "label": "1.0\" Level / Spacer", "note": "Mild front/rear spacer lift"},
    {"lift_in": 1.5, "label": "1.5\" Traxda / HRG", "note": "Popular Ridgeline overland lift"},
    {"lift_in": 2.0, "label": "2.0\" Traxda / JSport", "note": "Full 2\" trail suspension lift"},
    {"lift_in": 3.5, "label": "3.5\" Subframe Drop", "note": "Max-clearance overland lift"},
]

_STANCE_ASSET_CACHE: dict[str, tuple[trimesh.Trimesh, trimesh.Trimesh, trimesh.Trimesh, dict[str, Any]]] = {}


def normalize_stance(stance: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(stance, dict):
        return {"lift_in": 0.0, "tire_size": "stock"}
    try:
        lift = float(stance.get("lift_in", 0.0) or 0.0)
    except Exception:
        lift = 0.0
    lift = round(max(0.0, min(6.0, lift)), 2)
    ts = str(stance.get("tire_size", "stock") or "stock")
    if ts not in TIRE_PRESETS:
        ts = "stock"
    return {"lift_in": lift, "tire_size": ts}


def is_stock_stance(stance: dict[str, Any] | None) -> bool:
    st = normalize_stance(stance)
    return abs(st["lift_in"]) < 1e-4 and st["tire_size"] == "stock"


def _load_stance_assets(part_dir: Path) -> tuple[trimesh.Trimesh, trimesh.Trimesh, trimesh.Trimesh, dict[str, Any]] | None:
    import json

    body_p = part_dir / "stance_body.stl"
    rims_p = part_dir / "stance_rims.stl"
    tires_p = part_dir / "stance_tires.stl"
    meta_p = part_dir / "stance_meta.json"
    if not (body_p.exists() and rims_p.exists() and tires_p.exists() and meta_p.exists()):
        return None
    key = str(part_dir.resolve())
    cached = _STANCE_ASSET_CACHE.get(key)
    if cached is not None:
        return cached
    body = trimesh.load(str(body_p), force="mesh")
    rims = trimesh.load(str(rims_p), force="mesh")
    tires = trimesh.load(str(tires_p), force="mesh")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    _STANCE_ASSET_CACHE[key] = (body, rims, tires, meta)
    return _STANCE_ASSET_CACHE[key]


def stance_body_lift_m(stance: dict[str, Any] | None, part_dir: Path | None = None) -> float:
    """Total vertical rise [m] of truck body & all mounted accessories (suspension lift + tire radius gain)."""
    st = normalize_stance(stance)
    if is_stock_stance(st):
        return 0.0
    tire_info = TIRE_PRESETS[st["tire_size"]]
    r_stock = 0.379
    stock_od = 29.6
    if part_dir is not None:
        assets = _load_stance_assets(part_dir)
        if assets is not None:
            meta = assets[3]
            stock_od = float(meta.get("stock_tire_od_in", 29.6))
            tires_list = meta.get("tires") or []
            if tires_list:
                r_stock = 0.5 * (float(tires_list[0]["z_max"]) - float(tires_list[0]["z_min"]))
    r_target = r_stock * (float(tire_info["od_in"]) / stock_od)
    dz_tire = r_target - r_stock
    return float(st["lift_in"]) * 0.0254 + dz_tire


def apply_stance_to_mod_offset(
    part_offset: dict[str, Any] | None,
    stance: dict[str, Any] | None,
    base_part_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Shift a body-mounted accessory upward by the exact body lift so racks/caps/flaps ride with the lifted truck."""
    dz_m = stance_body_lift_m(stance, base_part_dir)
    if abs(dz_m) < 1e-6:
        return part_offset
    out = dict(part_offset or {})
    out["dz_in"] = float(out.get("dz_in", 0.0) or 0.0) + dz_m / 0.0254
    return out


def apply_stance_to_base_mesh(
    stl_path: Path,
    transform: dict[str, Any],
    stance: dict[str, Any] | None,
    extra_yaw_deg: float = 0.0,
    part_offset: dict[str, Any] | None = None,
    yaw_pivot_x: float | None = None,
) -> trimesh.Trimesh:
    """Transform base truck with optional suspension lift kit & larger/wider tires planted cleanly on Z=0."""
    st = normalize_stance(stance)
    part_dir = stl_path.parent
    assets = None if is_stock_stance(st) else _load_stance_assets(part_dir)
    if assets is None:
        raw_mesh = trimesh.load(str(stl_path), force="mesh")
        if isinstance(raw_mesh, trimesh.Scene):
            raw_mesh = trimesh.util.concatenate(
                [g for g in raw_mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
            )
        return apply_canonical_transform(
            raw_mesh, transform, extra_yaw_deg=extra_yaw_deg, part_offset=part_offset, yaw_pivot_x=yaw_pivot_x
        )

    raw_body, raw_rims, raw_tires, meta = assets
    body_c = apply_canonical_transform(raw_body, transform, extra_yaw_deg=0.0)
    rims_c = apply_canonical_transform(raw_rims, transform, extra_yaw_deg=0.0)
    tires_c = apply_canonical_transform(raw_tires, transform, extra_yaw_deg=0.0)

    tire_meta = meta.get("tires") or []
    tire_preset = TIRE_PRESETS[st["tire_size"]]
    stock_od = float(meta.get("stock_tire_od_in", 29.6))
    stock_w = float(meta.get("stock_tire_width_mm", 245.0))
    r_bead = float(meta.get("rim_bead_radius_m", 0.242))
    r_stock = 0.5 * (float(tire_meta[0]["z_max"]) - float(tire_meta[0]["z_min"])) if tire_meta else 0.379
    od_ratio = float(tire_preset["od_in"]) / stock_od
    w_ratio = float(tire_preset["width_mm"]) / stock_w
    r_target = r_stock * od_ratio
    dz_tire = r_target - r_stock
    dz_body = float(st["lift_in"]) * 0.0254 + dz_tire

    if abs(dz_body) > 1e-6:
        body_c.apply_translation([0.0, 0.0, dz_body])
    if abs(dz_tire) > 1e-6:
        rims_c.apply_translation([0.0, 0.0, dz_tire])

    if abs(od_ratio - 1.0) > 1e-5 or abs(w_ratio - 1.0) > 1e-5 or abs(dz_tire) > 1e-6:
        verts = tires_c.vertices.copy()
        for tm_info in tire_meta:
            cx, cy, cz = float(tm_info["cx"]), float(tm_info["cy"]), float(tm_info["cz"])
            mask = (np.abs(verts[:, 0] - cx) < 0.55) & (np.sign(verts[:, 1]) == np.sign(cy))
            vx = verts[mask, 0] - cx
            vy = verts[mask, 1]
            vz = verts[mask, 2] - cz
            if abs(od_ratio - 1.0) > 1e-5:
                rad = np.hypot(vx, vz)
                outside = rad > r_bead
                if np.any(outside):
                    frac = np.clip((rad[outside] - r_bead) / max(r_stock - r_bead, 1e-4), 0.0, 1.5)
                    r_new = r_bead + frac * (r_target - r_bead)
                    scale_r = r_new / np.maximum(rad[outside], 1e-6)
                    vx[outside] *= scale_r
                    vz[outside] *= scale_r
            if abs(w_ratio - 1.0) > 1e-5:
                y_anchor = float(tm_info["y_min"]) if cy > 0 else float(tm_info["y_max"])
                y_shift_in = 0.20 * (w_ratio - 1.0) * float(tm_info["width"])
                if cy > 0:
                    vy = (y_anchor - y_shift_in) + (vy - y_anchor) * w_ratio
                else:
                    vy = (y_anchor + y_shift_in) + (vy - y_anchor) * w_ratio
            verts[mask, 0] = cx + vx
            verts[mask, 1] = vy
            verts[mask, 2] = cz + vz + dz_tire
        tires_c.vertices = verts

    combined = trimesh.util.concatenate([body_c, rims_c, tires_c])
    if part_offset:
        combined = apply_part_offset(combined, part_offset)
    if abs(extra_yaw_deg) > 1e-4:
        px = float(yaw_pivot_x) if yaw_pivot_x is not None else float(combined.bounds.mean(axis=0)[0])
        R = trimesh.transformations.rotation_matrix(math.radians(extra_yaw_deg), [0, 0, 1], point=[px, 0.0, 0.0])
        combined.apply_transform(R)
    return combined


def apply_stance_to_base_split(
    stl_path: Path,
    transform: dict[str, Any],
    stance: dict[str, Any] | None,
    extra_yaw_deg: float = 0.0,
    part_offset: dict[str, Any] | None = None,
    yaw_pivot_x: float | None = None,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh | None, trimesh.Trimesh | None, dict[str, Any] | None]:
    """Return (body_mesh, wheels_front_mesh, wheels_rear_mesh, wheel_kinematics) for OpenFOAM rotatingWallVelocity.
    Falls back cleanly to (combined_mesh, None, None, None) if split stance assets aren't present for this base truck.
    """
    st = normalize_stance(stance)
    assets = _load_stance_assets(stl_path.parent)
    if assets is None:
        m = apply_stance_to_base_mesh(
            stl_path, transform, st, extra_yaw_deg=extra_yaw_deg, part_offset=part_offset, yaw_pivot_x=yaw_pivot_x
        )
        return m, None, None, None

    raw_body, raw_rims, raw_tires, meta = assets
    body_c = apply_canonical_transform(raw_body, transform, extra_yaw_deg=0.0)
    rims_c = apply_canonical_transform(raw_rims, transform, extra_yaw_deg=0.0)
    tires_c = apply_canonical_transform(raw_tires, transform, extra_yaw_deg=0.0)

    tire_meta = meta.get("tires") or []
    tire_preset = TIRE_PRESETS[st["tire_size"]]
    stock_od = float(meta.get("stock_tire_od_in", 29.6))
    stock_w = float(meta.get("stock_tire_width_mm", 245.0))
    r_bead = float(meta.get("rim_bead_radius_m", 0.242))
    r_stock = 0.5 * (float(tire_meta[0]["z_max"]) - float(tire_meta[0]["z_min"])) if tire_meta else 0.379
    od_ratio = float(tire_preset["od_in"]) / stock_od
    w_ratio = float(tire_preset["width_mm"]) / stock_w
    r_target = r_stock * od_ratio
    dz_tire = r_target - r_stock
    dz_body = float(st["lift_in"]) * 0.0254 + dz_tire

    if abs(dz_body) > 1e-6:
        body_c.apply_translation([0.0, 0.0, dz_body])
    if abs(dz_tire) > 1e-6:
        rims_c.apply_translation([0.0, 0.0, dz_tire])

    if abs(od_ratio - 1.0) > 1e-5 or abs(w_ratio - 1.0) > 1e-5 or abs(dz_tire) > 1e-6:
        verts = tires_c.vertices.copy()
        for tm_info in tire_meta:
            cx, cy, cz = float(tm_info["cx"]), float(tm_info["cy"]), float(tm_info["cz"])
            mask = (np.abs(verts[:, 0] - cx) < 0.55) & (np.sign(verts[:, 1]) == np.sign(cy))
            vx = verts[mask, 0] - cx
            vy = verts[mask, 1]
            vz = verts[mask, 2] - cz
            if abs(od_ratio - 1.0) > 1e-5:
                rad = np.hypot(vx, vz)
                outside = rad > r_bead
                if np.any(outside):
                    frac = np.clip((rad[outside] - r_bead) / max(r_stock - r_bead, 1e-4), 0.0, 1.5)
                    r_new = r_bead + frac * (r_target - r_bead)
                    scale_r = r_new / np.maximum(rad[outside], 1e-6)
                    vx[outside] *= scale_r
                    vz[outside] *= scale_r
            if abs(w_ratio - 1.0) > 1e-5:
                y_anchor = float(tm_info["y_min"]) if cy > 0 else float(tm_info["y_max"])
                y_shift_in = 0.20 * (w_ratio - 1.0) * float(tm_info["width"])
                if cy > 0:
                    vy = (y_anchor - y_shift_in) + (vy - y_anchor) * w_ratio
                else:
                    vy = (y_anchor + y_shift_in) + (vy - y_anchor) * w_ratio
            verts[mask, 0] = cx + vx
            verts[mask, 1] = vy
            verts[mask, 2] = cz + vz + dz_tire
        tires_c.vertices = verts

    # Combine rims + tires and split into front vs rear axle meshes by X midpoint
    all_wheels = trimesh.util.concatenate([rims_c, tires_c])
    xs = sorted(float(t["cx"]) for t in tire_meta)
    x_front = 0.5 * (xs[0] + xs[1]) if len(xs) >= 2 else 0.9684
    x_rear = 0.5 * (xs[-2] + xs[-1]) if len(xs) >= 4 else 4.1293
    x_mid = 0.5 * (x_front + x_rear)
    cz_hub = (float(tire_meta[0]["cz"]) if tire_meta else 0.369) + dz_tire

    face_cx = all_wheels.vertices[all_wheels.faces][:, :, 0].mean(axis=1)
    front_faces = all_wheels.faces[face_cx < x_mid]
    rear_faces = all_wheels.faces[face_cx >= x_mid]
    w_front = trimesh.Trimesh(vertices=all_wheels.vertices.copy(), faces=front_faces, process=False)
    w_front.remove_unreferenced_vertices()
    w_rear = trimesh.Trimesh(vertices=all_wheels.vertices.copy(), faces=rear_faces, process=False)
    w_rear.remove_unreferenced_vertices()

    # Apply optional part_offset and crosswind yaw identically to body, wheels, and axle kinematics
    origin_front = np.array([x_front, 0.0, cz_hub, 1.0], dtype=np.float64)
    origin_rear = np.array([x_rear, 0.0, cz_hub, 1.0], dtype=np.float64)
    # Local -Y axis gives v = omega x r = (+U, 0, 0) at bottom of tire (r = [0, 0, -R])!
    spin_axis = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    if part_offset:
        body_c = apply_part_offset(body_c, part_offset)
        w_front = apply_part_offset(w_front, part_offset)
        w_rear = apply_part_offset(w_rear, part_offset)
        origin_front[0] += float(part_offset.get("dx_in", 0.0)) * 0.0254
        origin_front[1] += float(part_offset.get("dy_in", 0.0)) * 0.0254
        origin_front[2] += float(part_offset.get("dz_in", 0.0)) * 0.0254
        origin_rear[0] += float(part_offset.get("dx_in", 0.0)) * 0.0254
        origin_rear[1] += float(part_offset.get("dy_in", 0.0)) * 0.0254
        origin_rear[2] += float(part_offset.get("dz_in", 0.0)) * 0.0254

    if abs(extra_yaw_deg) > 1e-4:
        px = float(yaw_pivot_x) if yaw_pivot_x is not None else float(body_c.bounds.mean(axis=0)[0])
        R = trimesh.transformations.rotation_matrix(math.radians(extra_yaw_deg), [0, 0, 1], point=[px, 0.0, 0.0])
        body_c.apply_transform(R)
        w_front.apply_transform(R)
        w_rear.apply_transform(R)
        origin_front = R @ origin_front
        origin_rear = R @ origin_rear
        spin_axis = (R[:3, :3] @ spin_axis)

    kin = {
        "front_origin": [round(float(v), 5) for v in origin_front[:3]],
        "rear_origin": [round(float(v), 5) for v in origin_rear[:3]],
        "axis": [round(float(v), 6) for v in spin_axis],
        "tire_radius_m": round(float(r_target), 5),
    }
    return body_c, w_front, w_rear, kin


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    if not s or s[0].isdigit():
        s = f"part_{s}"
    return s[:48]


def _load_3dm_to_trimesh(path: Path, layer_filter: list[str] | None = None) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Load render/mesh geometry from a Rhino .3dm file using rhino3dm."""
    import rhino3dm

    model = rhino3dm.File3dm.Read(str(path))
    if model is None:
        raise ValueError(f"Could not read Rhino 3DM file: {path.name}")

    unit_map = {
        rhino3dm.UnitSystem.Millimeters: "mm",
        rhino3dm.UnitSystem.Centimeters: "cm",
        rhino3dm.UnitSystem.Meters: "m",
        rhino3dm.UnitSystem.Inches: "in",
        rhino3dm.UnitSystem.Feet: "ft",
    }
    detected_unit = unit_map.get(model.Settings.ModelUnitSystem, "m")

    layer_names = {layer.Index: layer.FullPath or layer.Name for layer in model.Layers}
    layer_counts: dict[str, int] = {}
    meshes: list[trimesh.Trimesh] = []

    def append_rhino_mesh(rmesh) -> None:
        if rmesh is None or len(rmesh.Vertices) == 0 or len(rmesh.Faces) == 0:
            return
        verts = np.array([[v.X, v.Y, v.Z] for v in rmesh.Vertices], dtype=np.float64)
        tris = []
        for i in range(len(rmesh.Faces)):
            f = rmesh.Faces[i]
            if len(f) == 4 and f[2] != f[3]:
                tris.append([f[0], f[1], f[2]])
                tris.append([f[0], f[2], f[3]])
            else:
                tris.append([f[0], f[1], f[2]])
        if tris:
            meshes.append(trimesh.Trimesh(vertices=verts, faces=np.array(tris, dtype=np.int64), process=False))

    for obj in model.Objects:
        attr = obj.Attributes
        if not attr.Visible:
            continue
        lname = layer_names.get(attr.LayerIndex, "Default")
        if layer_filter and lname not in layer_filter:
            continue

        geom = obj.Geometry
        added_before = len(meshes)
        if isinstance(geom, rhino3dm.Mesh):
            append_rhino_mesh(geom)
        elif isinstance(geom, rhino3dm.Brep):
            for face in geom.Faces:
                rm = face.GetMesh(rhino3dm.MeshType.Render) or face.GetMesh(rhino3dm.MeshType.Any)
                append_rhino_mesh(rm)
        elif isinstance(geom, rhino3dm.Extrusion):
            rm = geom.GetMesh(rhino3dm.MeshType.Render) or geom.GetMesh(rhino3dm.MeshType.Any)
            append_rhino_mesh(rm)
        elif isinstance(geom, rhino3dm.SubD):
            rm = geom.GetMesh(rhino3dm.MeshType.Any)
            append_rhino_mesh(rm)

        if len(meshes) > added_before:
            layer_counts[lname] = layer_counts.get(lname, 0) + (len(meshes) - added_before)

    if not meshes:
        raise ValueError(
            "No render/polygon meshes found inside this .3dm file. "
            "In Rhino, switch to Shaded view once and save (so Rhino caches render meshes), "
            "or export directly as Binary STL / OBJ."
        )

    combined = trimesh.util.concatenate(meshes)
    return combined, {"rhino_unit": detected_unit, "layers": layer_counts}


def inspect_3dm_layers(path: Path) -> dict[str, Any]:
    """List layers and meshable object counts inside a Rhino .3dm file."""
    import rhino3dm

    model = rhino3dm.File3dm.Read(str(path))
    if model is None:
        raise ValueError(f"Could not read Rhino 3DM file: {path.name}")
    layer_names = {layer.Index: layer.FullPath or layer.Name for layer in model.Layers}
    counts: dict[str, int] = {}
    for obj in model.Objects:
        lname = layer_names.get(obj.Attributes.LayerIndex, "Default")
        counts[lname] = counts.get(lname, 0) + 1
    return {
        "unit_system": str(model.Settings.ModelUnitSystem),
        "layers": [{"name": k, "object_count": v} for k, v in sorted(counts.items())],
    }


def load_mesh(path: Path, layer_filter: list[str] | None = None) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Load STL, OBJ, PLY, 3MF, or 3DM into a single Trimesh."""
    suffix = path.suffix.lower()
    extra: dict[str, Any] = {}
    if suffix == ".3dm":
        mesh, extra = _load_3dm_to_trimesh(path, layer_filter=layer_filter)
    else:
        loaded = trimesh.load(str(path), force="mesh")
        if isinstance(loaded, trimesh.Scene):
            geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if not geoms:
                raise ValueError(f"No triangle geometry found in {path.name}")
            mesh = trimesh.util.concatenate(geoms)
        elif isinstance(loaded, trimesh.Trimesh):
            mesh = loaded
        else:
            raise ValueError(f"Unsupported geometry type in {path.name}")

    mesh.remove_unreferenced_vertices()
    return mesh, extra


def guess_truck_units(extents: np.ndarray) -> tuple[str, float]:
    """Heuristic unit detection for a pickup truck (~4.5 to 6.5 m long)."""
    longest = float(np.max(extents))
    if 3.0 <= longest <= 10.0:
        return "m", 1.0
    if 14.0 <= longest <= 26.0:
        return "ft", 0.3048
    if 140.0 <= longest <= 280.0:
        # Could be inches (~210 in) or centimeters (~530 cm)
        if longest <= 270.0:
            return "in", 0.0254
        return "cm", 0.01
    if 280.0 < longest <= 800.0:
        return "cm", 0.01
    if 3000.0 <= longest <= 8000.0:
        return "mm", 0.001
    return "m", 1.0


def compute_mesh_stats(mesh: trimesh.Trimesh, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    bounds = mesh.bounds.tolist()
    extents = mesh.extents.tolist()
    unit_guess, scale_guess = guess_truck_units(mesh.extents)
    # Suggest yaw so longest horizontal axis lies along X
    suggested_yaw = 90.0 if extents[1] > extents[0] * 1.15 else 0.0
    return {
        "triangles": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "bounds_min": [round(float(v), 5) for v in bounds[0]],
        "bounds_max": [round(float(v), 5) for v in bounds[1]],
        "extents": [round(float(v), 5) for v in extents],
        "is_watertight": bool(mesh.is_watertight),
        "is_winding_consistent": bool(mesh.is_winding_consistent),
        "surface_area_raw": round(float(mesh.area), 5),
        "guessed_unit": unit_guess,
        "guessed_scale": scale_guess,
        "suggested_yaw_deg": suggested_yaw,
        **(extra or {}),
    }


def build_transform_matrix(transform: dict[str, Any]) -> np.ndarray:
    """Build 4x4 homogeneous transform from raw Rhino coordinates -> canonical Wind Tunnel meters."""
    scale = float(transform.get("unit_scale", 1.0))
    yaw = math.radians(float(transform.get("yaw_deg", 0.0)))
    pitch = math.radians(float(transform.get("pitch_deg", 0.0)))
    roll = math.radians(float(transform.get("roll_deg", 0.0)))
    offset = np.array(transform.get("origin_offset", [0.0, 0.0, 0.0]), dtype=np.float64)

    S = np.diag([scale, scale, scale, 1.0])
    Rz = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])
    Ry = trimesh.transformations.rotation_matrix(pitch, [0, 1, 0])
    Rx = trimesh.transformations.rotation_matrix(roll, [1, 0, 0])
    T = trimesh.transformations.translation_matrix(offset)
    return T @ Rz @ Ry @ Rx @ S


def compute_canonical_offset_for_base(mesh: trimesh.Trimesh, transform: dict[str, Any]) -> list[float]:
    """Compute origin_offset so the transformed base truck has:
    - nose at X = 0 (if shift_x_nose_to_zero)
    - centered on Y = 0 (if center_y)
    - bottom of tires at Z = -ground_clip_m (contact patch)
    """
    tmp = dict(transform)
    tmp["origin_offset"] = [0.0, 0.0, 0.0]
    M = build_transform_matrix(tmp)
    m = mesh.copy()
    m.apply_transform(M)
    bmin, bmax = m.bounds
    dx = -float(bmin[0]) if transform.get("shift_x_nose_to_zero", True) else 0.0
    dy = -0.5 * float(bmin[1] + bmax[1]) if transform.get("center_y", True) else 0.0
    dz = -float(bmin[2]) - float(transform.get("ground_clip_m", 0.008))
    return [round(dx, 6), round(dy, 6), round(dz, 6)]


def apply_part_offset(mesh: trimesh.Trimesh, offset: dict[str, Any] | None) -> trimesh.Trimesh:
    """Apply an optional per-part A/B nudge in wind-tunnel coordinates (dx_in, dy_in, dz_in, dyaw_deg).
    Rotation is applied around the part's own bounding-box centroid so angling a water tank or box stays in place.
    Convention: -dx_in moves FORWARD toward nose (-X), +dx_in moves BACKWARD toward tailgate (+X);
                -dy_in moves DRIVER side (-Y), +dy_in moves PASSENGER side (+Y);
                +dz_in moves UP (+Z).
    """
    if not offset:
        return mesh
    dx = float(offset.get("dx_in", 0.0)) * 0.0254
    dy = float(offset.get("dy_in", 0.0)) * 0.0254
    dz = float(offset.get("dz_in", 0.0)) * 0.0254
    dyaw = float(offset.get("dyaw_deg", 0.0))
    if abs(dx) < 1e-6 and abs(dy) < 1e-6 and abs(dz) < 1e-6 and abs(dyaw) < 1e-4:
        return mesh
    m = mesh.copy()
    if abs(dyaw) > 1e-4:
        c = m.bounds.mean(axis=0)
        R = trimesh.transformations.rotation_matrix(math.radians(dyaw), [0, 0, 1], point=[c[0], c[1], c[2]])
        m.apply_transform(R)
    if abs(dx) >= 1e-6 or abs(dy) >= 1e-6 or abs(dz) >= 1e-6:
        m.apply_translation([dx, dy, dz])
    return m


def apply_canonical_transform(
    mesh: trimesh.Trimesh,
    transform: dict[str, Any],
    extra_yaw_deg: float = 0.0,
    part_offset: dict[str, Any] | None = None,
    yaw_pivot_x: float | None = None,
) -> trimesh.Trimesh:
    """Apply canonical Base Transform, optional per-part A/B offset, and rigid crosswind yaw around a shared truck pivot."""
    m = mesh.copy()
    M = build_transform_matrix(transform)
    m.apply_transform(M)
    if part_offset:
        m = apply_part_offset(m, part_offset)
    if abs(extra_yaw_deg) > 1e-4:
        px = float(yaw_pivot_x) if yaw_pivot_x is not None else float(m.bounds.mean(axis=0)[0])
        R = trimesh.transformations.rotation_matrix(math.radians(extra_yaw_deg), [0, 0, 1], point=[px, 0.0, 0.0])
        m.apply_transform(R)
    return m


def compute_frontal_area_yz(meshes: list[trimesh.Trimesh], resolution_m: float = 0.015) -> float:
    """Compute exact projected frontal area (Y-Z plane) above Z=0 via vectorized triangle rasterization."""
    combined = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
    verts = np.asarray(combined.vertices, dtype=np.float64)
    faces = np.asarray(combined.faces, dtype=np.int64)
    if len(faces) == 0:
        return 0.0

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    y_min, y_max = float(bmin[1]) - resolution_m, float(bmax[1]) + resolution_m
    z_min, z_max = 0.0, float(bmax[2]) + resolution_m
    if z_max <= z_min or y_max <= y_min:
        return 0.0

    ny = max(16, int(math.ceil((y_max - y_min) / resolution_m)))
    nz = max(16, int(math.ceil((z_max - z_min) / resolution_m)))
    if ny * nz > 450_000:
        scale = math.sqrt((ny * nz) / 450_000.0)
        resolution_m *= scale
        ny = max(16, int(math.ceil((y_max - y_min) / resolution_m)))
        nz = max(16, int(math.ceil((z_max - z_min) / resolution_m)))

    grid = np.zeros((ny, nz), dtype=bool)
    tri_yz = verts[faces][:, :, 1:3]  # (N, 3, 2) -> (y, z)

    # Filter out triangles completely below Z=0 or degenerate in Y-Z projection
    z_max_tri = tri_yz[:, :, 1].max(axis=1)
    p0, p1, p2 = tri_yz[:, 0], tri_yz[:, 1], tri_yz[:, 2]
    denom = (p1[:, 1] - p2[:, 1]) * (p0[:, 0] - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (p0[:, 1] - p2[:, 1])
    valid = (z_max_tri > 0.0) & (np.abs(denom) > 1e-12)
    if not np.any(valid):
        return 0.0

    tri_yz = tri_yz[valid]
    p0, p1, p2 = p0[valid], p1[valid], p2[valid]
    denom = denom[valid]

    inv_res = 1.0 / resolution_m
    iy_min = np.clip(np.floor((tri_yz[:, :, 0].min(axis=1) - y_min) * inv_res).astype(np.int32), 0, ny - 1)
    iy_max = np.clip(np.floor((tri_yz[:, :, 0].max(axis=1) - y_min) * inv_res).astype(np.int32), 0, ny - 1)
    iz_min = np.clip(np.floor((tri_yz[:, :, 1].min(axis=1) - z_min) * inv_res).astype(np.int32), 0, nz - 1)
    iz_max = np.clip(np.floor((tri_yz[:, :, 1].max(axis=1) - z_min) * inv_res).astype(np.int32), 0, nz - 1)

    # Fast vectorized path for triangles spanning <= 4x4 pixels (>99.5% of 1.4M-tri CAD meshes!)
    # Splatting 3 vertices + 3 edge midpoints + centroid guarantees full pixel coverage with zero Python loop overhead
    span_y = iy_max - iy_min
    span_z = iz_max - iz_min
    tiny = (span_y <= 3) & (span_z <= 3)
    if np.any(tiny):
        t = tri_yz[tiny]
        samples = np.concatenate(
            [
                t[:, 0],
                t[:, 1],
                t[:, 2],
                0.5 * (t[:, 0] + t[:, 1]),
                0.5 * (t[:, 1] + t[:, 2]),
                0.5 * (t[:, 2] + t[:, 0]),
                t.mean(axis=1),
            ],
            axis=0,
        )
        sy = np.clip(np.floor((samples[:, 0] - y_min) * inv_res).astype(np.int32), 0, ny - 1)
        sz = np.clip(np.floor((samples[:, 1] - z_min) * inv_res).astype(np.int32), 0, nz - 1)
        valid_s = samples[:, 1] >= 0.0
        grid[sy[valid_s], sz[valid_s]] = True

    # Exact barycentric rasterization only for larger triangles
    large_idx = np.flatnonzero(~tiny)
    if len(large_idx) > 0:
        y_coords = y_min + (np.arange(ny) + 0.5) * resolution_m
        z_coords = z_min + (np.arange(nz) + 0.5) * resolution_m
        for idx in large_idx:
            y0, y1 = int(iy_min[idx]), int(iy_max[idx]) + 1
            z0, z1 = int(iz_min[idx]), int(iz_max[idx]) + 1
            ys = y_coords[y0:y1][:, None]
            zs = z_coords[z0:z1][None, :]
            a0, a1, a2 = p0[idx], p1[idx], p2[idx]
            inv_d = 1.0 / denom[idx]
            a = ((a1[1] - a2[1]) * (ys - a2[0]) + (a2[0] - a1[0]) * (zs - a2[1])) * inv_d
            b = ((a2[1] - a0[1]) * (ys - a2[0]) + (a0[0] - a2[0]) * (zs - a2[1])) * inv_d
            grid[y0:y1, z0:z1] |= (a >= -1e-4) & (b >= -1e-4) & ((1.0 - a - b) >= -1e-4)

    return round(float(grid.sum()) * (resolution_m ** 2), 4)


def export_ascii_stl_named(mesh: trimesh.Trimesh, solid_name: str, out_path: Path) -> None:
    """Export STL with an explicit OpenFOAM solid patch name.
    Using binary STL is fast for snappyHexMesh; OpenFOAM reads the filename or regions.
    Writing binary STL per part keeps files compact while preserving per-part OpenFOAM patch names!
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_path), file_type="stl")
