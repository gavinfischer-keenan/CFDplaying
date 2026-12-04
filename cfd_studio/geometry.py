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
) -> trimesh.Trimesh:
    """Apply canonical Base Transform, optional per-part A/B offset, and optional crosswind yaw."""
    m = mesh.copy()
    M = build_transform_matrix(transform)
    m.apply_transform(M)
    if part_offset:
        m = apply_part_offset(m, part_offset)
    if abs(extra_yaw_deg) > 1e-4:
        # Rotate around center of base truck in XY
        c = m.bounds.mean(axis=0)
        R = trimesh.transformations.rotation_matrix(math.radians(extra_yaw_deg), [0, 0, 1], point=[c[0], 0.0, 0.0])
        m.apply_transform(R)
    return m


def compute_frontal_area_yz(meshes: list[trimesh.Trimesh], resolution_m: float = 0.015) -> float:
    """Compute exact projected frontal area (Y-Z plane) above Z=0 via high-res triangle rasterization."""
    combined = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
    verts = combined.vertices
    faces = combined.faces

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    y_min, y_max = float(bmin[1]) - resolution_m, float(bmax[1]) + resolution_m
    z_min, z_max = 0.0, float(bmax[2]) + resolution_m

    ny = max(16, int(math.ceil((y_max - y_min) / resolution_m)))
    nz = max(16, int(math.ceil((z_max - z_min) / resolution_m)))
    # Cap grid size for speed
    if ny * nz > 450_000:
        scale = math.sqrt((ny * nz) / 450_000.0)
        resolution_m *= scale
        ny = max(16, int(math.ceil((y_max - y_min) / resolution_m)))
        nz = max(16, int(math.ceil((z_max - z_min) / resolution_m)))

    grid = np.zeros((ny, nz), dtype=bool)
    tri_yz = verts[faces][:, :, 1:3]  # (N, 3, 2) -> (y, z)

    # Bounding boxes per triangle in pixel coords
    iy_min = np.clip(np.floor((tri_yz[:, :, 0].min(axis=1) - y_min) / resolution_m).astype(int), 0, ny - 1)
    iy_max = np.clip(np.ceil((tri_yz[:, :, 0].max(axis=1) - y_min) / resolution_m).astype(int), 0, ny - 1)
    iz_min = np.clip(np.floor((tri_yz[:, :, 1].min(axis=1) - z_min) / resolution_m).astype(int), 0, nz - 1)
    iz_max = np.clip(np.ceil((tri_yz[:, :, 1].max(axis=1) - z_min) / resolution_m).astype(int), 0, nz - 1)

    y_coords = y_min + (np.arange(ny) + 0.5) * resolution_m
    z_coords = z_min + (np.arange(nz) + 0.5) * resolution_m

    for idx in range(len(faces)):
        if iz_max[idx] < 0:
            continue
        p0, p1, p2 = tri_yz[idx]
        # Degenerate check
        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-12:
            continue
        ys = y_coords[iy_min[idx] : iy_max[idx] + 1]
        zs = z_coords[iz_min[idx] : iz_max[idx] + 1]
        if len(ys) == 0 or len(zs) == 0:
            continue
        yy, zz = np.meshgrid(ys, zs, indexing="ij")
        a = ((p1[1] - p2[1]) * (yy - p2[0]) + (p2[0] - p1[0]) * (zz - p2[1])) / denom
        b = ((p2[1] - p0[1]) * (yy - p2[0]) + (p0[0] - p2[0]) * (zz - p2[1])) / denom
        c = 1.0 - a - b
        mask = (a >= -1e-4) & (b >= -1e-4) & (c >= -1e-4)
        grid[iy_min[idx] : iy_max[idx] + 1, iz_min[idx] : iz_max[idx] + 1] |= mask

    return round(float(grid.sum()) * (resolution_m ** 2), 4)


def export_ascii_stl_named(mesh: trimesh.Trimesh, solid_name: str, out_path: Path) -> None:
    """Export STL with an explicit OpenFOAM solid patch name.
    Using binary STL is fast for snappyHexMesh; OpenFOAM reads the filename or regions.
    Writing binary STL per part keeps files compact while preserving per-part OpenFOAM patch names!
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_path), file_type="stl")
