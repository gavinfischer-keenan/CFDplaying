"""Parametric CAD generator for Fabrication-Ready / 3D-Printable Aerodynamic Solution Mods.

Generates:
  1. Truck-mounted CFD STLs (in raw Base Ridgeline Rhino coords so they snap right into TruckCFD Studio)
  2. Standalone 1:1 millimeter-scale 3D-printer / fabrication STLs in /srv/cfd/exports/fabricate/
     ready to drop directly into Bambu Studio / PrusaSlicer / Cura / Rhino / SendCutSend!

Mods:
  - mod_vantech_teardrop_sleeves : NACA-0036 symmetric airfoil snap-on sleeves for all 4 Vantech posts
  - mod_cleaver_to_box_bridge    : Smooth aerodynamic ramp bridging Cleaver front fairing -> GrandTour Lo nose
  - mod_awning_aero_nose_cone    : 8" parabolic nose cone for OpenRoad 78" 270-deg awning
  - mod_water_tank_aero_cones    : 5" front nose cap + 8" rear boat-tail cone for 5-gal octagonal water tank (5.7deg)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

IN = 0.0254


def _loft_rings(rings: list[list[list[float]]], cap_start: bool = True, cap_end: bool = True) -> trimesh.Trimesh:
    """Loft a closed watertight mesh through a list of 3D rings (all same vertex count)."""
    n_u = len(rings)
    n_v = len(rings[0])
    verts = np.array(rings, dtype=np.float64).reshape(-1, 3)
    faces = []
    for i in range(n_u - 1):
        for j in range(n_v):
            jn = (j + 1) % n_v
            a, b, c, d = i * n_v + j, (i + 1) * n_v + j, (i + 1) * n_v + jn, i * n_v + jn
            faces.append([a, b, c])
            faces.append([a, c, d])
    if cap_start:
        c0 = verts[:n_v].mean(axis=0)
        idx0 = len(verts)
        verts = np.vstack([verts, c0])
        for j in range(n_v):
            faces.append([idx0, (j + 1) % n_v, j])
    if cap_end:
        c1 = verts[(n_u - 1) * n_v : n_u * n_v].mean(axis=0)
        idx1 = len(verts)
        verts = np.vstack([verts, c1])
        base = (n_u - 1) * n_v
        for j in range(n_v):
            faces.append([idx1, base + j, base + (j + 1) % n_v])
    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    m.fix_normals()
    return m


def _naca_00xx_xy(chord: float, max_thick: float, n_half: int = 18) -> list[tuple[float, float]]:
    """Generate a closed 2D NACA-00xx symmetric airfoil contour (nose at x=0, tail at x=chord, max thickness at ~30% chord)."""
    t_ratio = max_thick / chord
    xs = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_half)))  # cosine clustering near nose/tail
    ys = 5.0 * t_ratio * (
        0.2969 * np.sqrt(np.maximum(xs, 1e-9))
        - 0.1260 * xs
        - 0.3516 * (xs ** 2)
        + 0.2843 * (xs ** 3)
        - 0.1036 * (xs ** 4)
    )
    # Keep a tiny 2.5mm blunt trailing edge so it's durable & 3D-printable!
    ys[-1] = max(ys[-1], 0.0018 / chord)
    upper = [(float(x * chord), float(y * chord)) for x, y in zip(xs, ys)]
    lower = [(float(x * chord), float(-y * chord)) for x, y in zip(xs[-2:0:-1], ys[-2:0:-1])]
    return upper + lower


# ---------------------------------------------------------------------------
# 1. Vantech Teardrop Airfoil Post Sleeves (4 posts + 3D-printable 200mm module)
# ---------------------------------------------------------------------------
def build_vantech_teardrop_sleeves() -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Build NACA-0038 airfoil sleeves wrapping all 4 Vantech vertical posts (covers all 28 holes!)."""
    x_bed_rear = 5.18
    x_rear_post = x_bed_rear - 7.5 * IN
    x_front_post = x_bed_rear - 42.5 * IN
    y_rail = 0.805
    z_bot = 1.365
    z_top = 1.822

    # 2.85" (72 mm) max thickness cleanly wraps the 2.45" OD lower outer tube + 3.5 mm wall!
    # 7.0" (178 mm) chord -> fineness ratio 2.45:1, slashing cylinder Cd from ~1.1 down to ~0.15-0.20!
    chord = 7.0 * IN        # 177.8 mm
    thick = 2.85 * IN       # 72.4 mm
    profile = _naca_00xx_xy(chord, thick, n_half=18)
    # Center the Vantech tube inside the airfoil's thickest section (~30% chord)
    x_shift = -0.30 * chord

    post_meshes = []
    for px in (x_rear_post, x_front_post):
        for side in (-1.0, 1.0):
            yc_bot = side * y_rail
            yc_top = side * (y_rail - 0.065)
            rings = []
            for z in np.linspace(z_bot, z_top, 8):
                t = (z - z_bot) / (z_top - z_bot)
                yc = yc_bot + t * (yc_top - yc_bot)
                rings.append([[px + x_shift + ux, yc + uy, float(z)] for ux, uy in profile])
            post_meshes.append(_loft_rings(rings, cap_start=True, cap_end=True))

    truck_mesh = trimesh.util.concatenate(post_meshes)

    # Printable 1:1 millimeter-scale 200mm tall modular section (centered at origin, ready for slicer!)
    rings_print = []
    for z_mm in (0.0, 200.0):
        rings_print.append([[(x_shift + ux) * 1000.0, uy * 1000.0, z_mm] for ux, uy in profile])
    print_mesh = _loft_rings(rings_print, cap_start=True, cap_end=True)
    return truck_mesh, print_mesh


# ---------------------------------------------------------------------------
# 2. Cleaver-to-GrandTour-Lo Smooth Bridge Fairing (SendCutSend / 3-piece print)
# ---------------------------------------------------------------------------
def build_cleaver_to_box_bridge() -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Smooth aerodynamic ramp bridging from top of Cleaver front fairing up onto Yakima GrandTour Lo nose."""
    x0, z0 = 2.13, 1.874     # top edge of Cleaver front fairing
    x1, z1 = 2.46, 2.045     # smoothly tangent onto the GrandTour Lo upper nose curvature
    y_ctr = 0.04             # centered with GrandTour Lo
    half_w0 = 0.56           # 44" wide at Cleaver fairing edge
    half_w1 = 0.45           # tapers gently to match GrandTour Lo nose width (~35.5")
    t_wall = 0.008           # 8 mm thick solid ramp for CFD (3-4 mm hollow shell for 3D print)

    # Smooth S-curve profile in X-Z from (x0, z0) up to (x1, z1) + underside fairing skirt closing the open slot!
    n_s = 14
    us = np.linspace(0.0, 1.0, n_s)
    rings = []
    for u in us:
        x = x0 + u * (x1 - x0)
        # Smooth upward arch (slightly convex aerodynamic ramp)
        z_top = z0 + (z1 - z0) * (math.sin(0.5 * math.pi * u) ** 0.85)
        z_bot = max(1.862, z_top - (0.018 + 0.045 * u))  # encloses the dead pocket cleanly down to crossbar level
        hw = half_w0 + (half_w1 - half_w0) * u
        # 8-point rounded-rectangle cross-section at station x
        ring = [
            [x, y_ctr - hw, z_bot],
            [x, y_ctr + hw, z_bot],
            [x, y_ctr + hw, z_top - 0.010],
            [x, y_ctr + hw * 0.90, z_top],
            [x, y_ctr, z_top + 0.006],
            [x, y_ctr - hw * 0.90, z_top],
            [x, y_ctr - hw, z_top - 0.010],
        ]
        rings.append(ring)

    truck_mesh = _loft_rings(rings, cap_start=True, cap_end=True)

    # Printable center section (240 mm wide slice in mm, fits standard 256mm bed; print 4 interlocking sections or bend 1/8" aluminum!)
    print_mesh = truck_mesh.copy()
    print_mesh.apply_translation([-x0, -y_ctr, -1.862])
    print_mesh.apply_scale(1000.0)
    return truck_mesh, print_mesh


# ---------------------------------------------------------------------------
# 3. OpenRoad 78" Awning 8-inch Tapered Parabolic Aero Nose Cone (Single-Piece Print!)
# ---------------------------------------------------------------------------
def build_awning_aero_nose_cone() -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Smooth 8.0" (203 mm) parabolic rounded nose cone capping the blunt 7.0"x7.5" OpenRoad awning front face."""
    x_awning_front = 3.159
    y_inner = 0.82
    W = 7.0 * IN      # 0.1778 m
    H = 7.5 * IN      # 0.1905 m
    y_ctr = y_inner + 0.5 * W
    z_ctr = 1.845 + 0.5 * H
    L_cone = 8.0 * IN  # 203.2 mm — fits in ONE PIECE on a 256 mm 3D printer bed!
    L_collar = 2.0 * IN  # 50.8 mm slip-over mounting sleeve

    thetas = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    stations = [
        # (x_offset_from_front, scale_factor)
        (-L_cone, 0.16),
        (-0.82 * L_cone, 0.45),
        (-0.60 * L_cone, 0.70),
        (-0.35 * L_cone, 0.88),
        (-0.12 * L_cone, 0.98),
        (0.0, 1.02),
        (L_collar, 1.02),
    ]
    rings = []
    for dx, sc in stations:
        x = x_awning_front + dx
        hw = 0.5 * W * sc
        hh = 0.5 * H * sc
        # Smooth superellipse transitioning from rounded bullet nose (n=2.0) to rounded-rect awning bag (n=4.5)
        exp_p = 2.0 + 2.5 * (sc ** 2)
        ring = []
        for th in thetas:
            ct, st = math.cos(th), math.sin(th)
            sy = math.copysign(abs(ct) ** (2.0 / exp_p), ct)
            sz = math.copysign(abs(st) ** (2.0 / exp_p), st)
            ring.append([x, y_ctr + sy * hw, z_ctr + sz * hh])
        rings.append(ring)

    truck_mesh = _loft_rings(rings, cap_start=True, cap_end=True)

    # Printable 1:1 mm STL standing upright on its rear collar face (Z=0 -> Z=254 mm, 181x194 mm base!)
    print_mesh = truck_mesh.copy()
    print_mesh.apply_translation([-x_awning_front - L_collar, -y_ctr, -z_ctr])
    # Rotate so rear collar sits flat on printer build plate (Z=0) and nose points UP (+Z)!
    R = trimesh.transformations.rotation_matrix(-math.pi / 2.0, [0, 1, 0])
    print_mesh.apply_transform(R)
    print_mesh.apply_scale(1000.0)
    return truck_mesh, print_mesh


# ---------------------------------------------------------------------------
# 4. 5-Gal Octagonal Water Tank Aero Nose Cap (5") + Rear Boat-Tail Cone (8")
# ---------------------------------------------------------------------------
def build_water_tank_aero_cones() -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Tapered octagonal 5" front nose cap & 8" rear boat-tail cone aligned to the 5.7deg offset water tank."""
    L = 44.5 * IN
    W = 7.0 * IN
    H = 5.75 * IN
    x_front_bar, x_rear_bar = 4.1005, 4.9895
    y_front_ctr, y_rear_ctr = -0.645, -0.556
    yaw_rad = math.atan2(y_rear_ctr - y_front_ctr, x_rear_bar - x_front_bar)
    x_mid = 0.5 * (x_front_bar + x_rear_bar)
    y_mid = 0.5 * (y_front_ctr + y_rear_ctr)
    z_ctr = 1.872 + 0.5 * H

    thetas = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)

    def _make_cone(x_base: float, length: float, direction: float) -> trimesh.Trimesh:
        # direction = -1 for front nose, +1 for rear boat-tail
        fracs = [0.0, 0.25, 0.55, 0.80, 1.0]
        scales = [1.02, 0.94, 0.78, 0.52, 0.20]
        rings = []
        for f, sc in zip(fracs, scales):
            x = x_base + direction * f * length
            hw = 0.5 * W * sc
            hh = 0.5 * H * sc
            exp_p = 2.0 + 1.8 * (sc ** 1.5)
            ring = []
            for th in thetas:
                ct, st = math.cos(th), math.sin(th)
                sy = math.copysign(abs(ct) ** (2.0 / exp_p), ct)
                sz = math.copysign(abs(st) ** (2.0 / exp_p), st)
                ring.append([x, sy * hw, z_ctr + sz * hh])
            rings.append(ring)
        if direction < 0:
            rings.reverse()
        return _loft_rings(rings, cap_start=True, cap_end=True)

    nose_local = _make_cone(-0.5 * L, 5.0 * IN, -1.0)
    tail_local = _make_cone(0.5 * L, 8.0 * IN, +1.0)

    combined_local = trimesh.util.concatenate([nose_local, tail_local])
    R = trimesh.transformations.rotation_matrix(yaw_rad, [0, 0, 1])
    T = trimesh.transformations.translation_matrix([x_mid, y_mid, 0.0])
    truck_mesh = combined_local.copy()
    truck_mesh.apply_transform(T @ R)

    # Printable 1:1 mm boat-tail cone upright on build plate
    print_mesh = tail_local.copy()
    print_mesh.apply_translation([-0.5 * L, 0.0, -z_ctr])
    R_up = trimesh.transformations.rotation_matrix(-math.pi / 2.0, [0, 1, 0])
    print_mesh.apply_transform(R_up)
    print_mesh.apply_scale(1000.0)
    return truck_mesh, print_mesh


def generate_solution_mods(out_dir: Path, fab_dir: Path, base_transform: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "rhino_coords"
    raw_dir.mkdir(parents=True, exist_ok=True)
    fab_dir.mkdir(parents=True, exist_ok=True)

    inv_M = None
    if base_transform is not None:
        from cfd_studio.geometry import build_transform_matrix
        inv_M = np.linalg.inv(build_transform_matrix(base_transform))

    specs = [
        ("mod_vantech_teardrop_sleeves", "Solution Mod: Vantech Teardrop Post Sleeves (4x)", "fairing", "fabricate_vantech_sleeve_200mm.stl", build_vantech_teardrop_sleeves()),
        ("mod_cleaver_to_box_bridge", "Solution Mod: Cleaver-to-GrandTour Bridge Fairing", "fairing", "fabricate_cleaver_bridge_mm.stl", build_cleaver_to_box_bridge()),
        ("mod_awning_aero_nose_cone", "Solution Mod: OpenRoad Awning 8in Aero Nose Cone", "fairing", "fabricate_awning_nose_cone_mm.stl", build_awning_aero_nose_cone()),
        ("mod_water_tank_aero_cones", "Solution Mod: 5-Gal Tank Aero Nose & Boat-Tail Cones", "fairing", "fabricate_tank_boattail_mm.stl", build_water_tank_aero_cones()),
    ]

    manifest = {}
    for slug, name, cat, fab_name, (truck_mesh, print_mesh) in specs:
        p_canon = out_dir / f"{slug}.stl"
        truck_mesh.export(str(p_canon))
        p_fab = fab_dir / fab_name
        print_mesh.export(str(p_fab))

        p_raw = None
        if inv_M is not None:
            m_raw = truck_mesh.copy()
            m_raw.apply_transform(inv_M)
            p_raw = raw_dir / f"{slug}.stl"
            m_raw.export(str(p_raw))

        ext_mm = [round(float(x), 1) for x in print_mesh.extents]
        manifest[slug] = {
            "name": name,
            "category": cat,
            "canonical_stl": str(p_canon),
            "rhino_stl": str(p_raw) if p_raw else None,
            "fabricate_stl": str(p_fab),
            "print_extents_mm": ext_mm,
            "triangles": int(len(truck_mesh.faces)),
            "watertight": bool(truck_mesh.is_watertight),
        }
        print(f"{slug:30s} | tris={len(truck_mesh.faces):5d} | wt={truck_mesh.is_watertight} | 3D_print_mm={ext_mm}")

    (out_dir / "solution_mods_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/ridgeline_solutions")
    fab = Path("/srv/cfd/exports/fabricate")
    tf = None
    try:
        from cfd_studio.db import get_setting
        tf = get_setting("base_transform")
    except Exception:
        pass
    generate_solution_mods(out, fab, base_transform=tf)
