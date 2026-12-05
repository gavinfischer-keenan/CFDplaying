"""Parametric CAD generator for Gavin's Custom Aero V2 Mods + Gazelle T4 Hub Tent.

Generates watertight, dimensionally accurate STL parts in both:
  1. Raw Base Ridgeline Rhino coords (so TruckCFD Studio's canonical base_transform snaps them cleanly)
  2. Standalone 1:1 millimeter fabrication STLs in /srv/cfd/exports/fabricate/

New Parts:
  - gazelle_t4_hub_tent                  : Gazelle T4 4-person hub tent stowed (67.5" L x 8" W x 8" H) between GrandTour Lo & Awning
  - cleaver_rack_no_lip_side_half_sealed : Cleaver rack with front lip REMOVED, full side-gap seals to roof, front 50% deck sealed
  - mod_sculpted_halfcone_nose           : Flattened half-nose-cone prow sweeping back along sides to bend airflow sideways around GrandTour Lo
  - mod_vantech_foam_ovals_angled        : Streamlined foam ovals on 4 Vantech posts angled 12deg INWARD + rear top crossbar pitched 14deg DOWNWARD
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from build_ridgeline_kit import _box, _extrude_polygon_y, _roof_ditch_z
from build_solution_mods import _loft_rings, _naca_00xx_xy

IN = 0.0254


def _oval_xy(chord: float, thick: float, n_pts: int = 36) -> list[tuple[float, float]]:
    """Smooth aerodynamic oval/ellipse contour centered at origin (x along chord, y along thickness)."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    a = 0.5 * chord
    b = 0.5 * thick
    return [(float(a * math.cos(th)), float(b * math.sin(th))) for th in thetas]


# ---------------------------------------------------------------------------
# 1. Gazelle T4 4-Person Hub Tent (Stowed Duffel: 67.5" L x 8.0" W x 8.0" H)
# ---------------------------------------------------------------------------
def build_gazelle_t4_tent() -> trimesh.Trimesh:
    """Stowed Gazelle T4 hub tent (67.5" x 8" x 8") tucked cleanly between GrandTour Lo (+0.51m) & OpenRoad Awning (+0.82m)."""
    L = 67.5 * IN       # 1.7145 m
    W = 8.0 * IN        # 0.2032 m
    H = 8.0 * IN        # 0.2032 m
    y_ctr = 0.665       # centered in the 0.510..0.820 m gap (~2" clearance on both sides!)
    z_bot = 1.868       # resting flush on Cleaver & Vantech crossbars
    z_ctr = z_bot + 0.5 * H
    x_front = 3.32      # spans from rear Cleaver bar across both Vantech bed rack bars (4.10m & 4.99m)

    thetas = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    # Soft duffel bag longitudinal profile (rounded cinch ends over ~3.5" at front & rear)
    stations = [
        (0.00, 0.35),
        (0.02, 0.72),
        (0.05, 0.94),
        (0.10, 1.00),
        (0.50, 1.00),
        (0.90, 1.00),
        (0.95, 0.94),
        (0.98, 0.72),
        (1.00, 0.35),
    ]
    rings = []
    for u, sc in stations:
        x = x_front + u * L
        hw = 0.5 * W * sc
        hh = 0.5 * H * sc
        exp_p = 2.6  # rounded cylindrical-duffel cross-section
        ring = []
        for th in thetas:
            ct, st = math.cos(th), math.sin(th)
            sy = math.copysign(abs(ct) ** (2.0 / exp_p), ct)
            sz = math.copysign(abs(st) ** (2.0 / exp_p), st)
            ring.append([x, y_ctr + sy * hw, z_ctr + sz * hh])
        rings.append(ring)
    return _loft_rings(rings, cap_start=True, cap_end=True)


# ---------------------------------------------------------------------------
# 2. No-Lo Cleaver Rack (No Front Lip, Side Gaps Sealed to Roof, Front 50% Sealed)
# ---------------------------------------------------------------------------
def build_cleaver_no_lip_side_half_sealed() -> trimesh.Trimesh:
    """Cleaver roof rack with:
      - Original flat front wind fairing REMOVED (replaced by sculpted half-cone nose)
      - Full side-gap skirts sealing the 3" gap below both side rails down to the roof ditch
      - Front 50% of the rack deck & crossbars sealed solid (X = 2.14m -> 2.81m), rear 50% open
    """
    parts: list[trimesh.Trimesh] = []

    half_w = 0.5 * (51.75 * IN)  # 0.6572 m
    plate_t = 0.22 * IN          # 5.6 mm aluminum side rail
    z_top = 1.868                # top of crossbars
    bar_h = 1.0 * IN
    bar_w = 2.0 * IN
    z_bar_bot = z_top - bar_h
    x_rear = 3.48
    x_front_rail = 2.08          # starts where sculpted half-cone blends into side rails
    x_half = 2.81                # 50% back along the 56" Cleaver rack

    # Contoured aluminum side rails extending ALL THE WAY DOWN into the roof ditch (side gaps 100% sealed!)
    # Front corner slopes cleanly down to meet the sculpted half-cone fairing seamlessly!
    rail_xs = [x_front_rail, 2.32, 2.55, x_half, 3.15, x_rear]
    top_pts = [
        (x_front_rail, _roof_ditch_z(x_front_rail) + 0.025),
        (2.32, z_top + 0.008),
        (2.55, z_top + 0.008),
        (x_half, z_top + 0.008),
        (3.15, z_top + 0.008),
        (x_rear, z_top + 0.008),
    ]
    bot_pts = [(x, _roof_ditch_z(x) - 0.008) for x in reversed(rail_xs)]
    rail_poly = top_pts + bot_pts

    y_inner_l = -half_w + plate_t
    y_inner_r = half_w - plate_t

    for side in (-1.0, 1.0):
        # Slightly thicker 12mm sealed side skirt so snappyHexMesh resolves the side seal cleanly!
        skirt_t = 0.012
        y0 = side * half_w - (skirt_t if side > 0 else 0.0)
        y1 = y0 + skirt_t
        parts.append(_extrude_polygon_y(rail_poly, y0, y1))

    # Front 50% solid sealed top deck (X = 2.14m -> 2.81m, flush with crossbar top, 1" thick)
    parts.append(_box(2.14, x_half, y_inner_l, y_inner_r, z_bar_bot, z_top))

    # Rear 50% crossbars remain standard open-spaced bars (2.0", 14.0", 23.0" from rear)
    for off_in in (2.0, 14.0, 23.0):
        xc = x_rear - off_in * IN
        parts.append(_box(xc - 0.5 * bar_w, xc + 0.5 * bar_w, y_inner_l, y_inner_r, z_bar_bot, z_top))

    # Vertical bulkhead baffle at X = 2.81m closing the underside of the front-half sealed chamber down to the roof
    # so air cannot rush under the rear half and pressurize the front sealed cavity!
    z_roof_mid = _roof_ditch_z(x_half) + 0.025  # roof crown is ~25mm higher than ditch at centerline
    parts.append(_box(x_half - 0.014, x_half, y_inner_l, y_inner_r, z_roof_mid - 0.020, z_bar_bot))

    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 3. Sculpted Half-Cone Roof Nose Fairing (Flattened Upper Half-Cone w/ Side-Wash Sweep!)
# ---------------------------------------------------------------------------
def build_sculpted_halfcone_nose() -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Molded, sleek flattened upper half-cone nose fairing replacing the flat Cleaver front lip.
    - Symmetric elliptic prow centered on the Cleaver rack (Y=0.0, +/-0.657m) sweeping smoothly back from X=1.84m
      to X=2.48m to actively bend airflow SIDEWAYS around the Yakima GrandTour Lo as well as smoothly over its brow.
    - Flattened low-drag crown blends flush into the GrandTour Lo leading edge (Z=2.015m) & Cleaver side rails (Z=1.876m).
    - Sealed cleanly down to the roof contour so zero air leaks underneath.
    """
    y_ctr = 0.0           # centered symmetrically with Cleaver roof rack side rails
    half_w_max = 0.657    # flush with both Cleaver side rails (+/- 51.75"/2)
    x_tip = 1.84          # rounded prow apex right above windshield header
    x_rear = 2.50         # smoothly blends into the GrandTour Lo leading brow (nose at 2.37m)
    z_crown_rear = 2.015  # sleek flattened crown matching GrandTour Lo brow (no bulbous hump!)
    z_side_rear = 1.876   # blends flush into Cleaver side rails

    n_u = 20  # stations from front prow (u=0) to rear blend (u=1)
    n_k = 24  # points across top arch (-1 -> +1)
    s_vals = np.linspace(-1.0, 1.0, n_k)
    us = np.linspace(0.0, 1.0, n_u)

    rings = []
    for u in us:
        # Sleek swept-back elliptic planform: narrow rounded nose at front parting air sideways!
        wf = 0.10 + 0.90 * (math.sin(0.5 * math.pi * u) ** 0.65)
        hw = half_w_max * wf
        x_base = x_tip + u * (x_rear - x_tip)

        # Low-drag flattened longitudinal rise from roof header up to GrandTour Lo brow
        z_roof_here = _roof_ditch_z(x_base) + 0.014
        z_top_ctr = z_roof_here + (z_crown_rear - z_roof_here) * (math.sin(0.5 * math.pi * u) ** 0.80)

        top_pts = []
        bot_pts = []
        for s in s_vals:
            y = y_ctr + s * hw
            # Swept-back side-wash planform curvature: outer edges sweep back smoothly to guide air outward!
            x_sweep = x_base + 0.085 * (1.0 - u) * (s ** 2)
            # Flattened upper half-cone cross-section (flat smooth crown + soft rounded shoulders)
            arch = max(0.0, 1.0 - (abs(s) ** 2.6)) ** 0.50
            z_edge_roof = _roof_ditch_z(x_sweep) + 0.012
            z_edge = z_edge_roof + (z_side_rear - z_edge_roof) * (u ** 1.1)
            z_t = z_edge + (z_top_ctr - z_edge) * arch
            # Roof-conforming underside sealed right to roof/front-half deck
            z_b = max(_roof_ditch_z(x_sweep) - 0.005, min(z_t - 0.014, 1.848 if u > 0.52 else _roof_ditch_z(x_sweep) - 0.005))
            top_pts.append([x_sweep, y, z_t])
            bot_pts.append([x_sweep, y, z_b])

        ring = top_pts + list(reversed(bot_pts[1:-1]))
        rings.append(ring)

    truck_mesh = _loft_rings(rings, cap_start=True, cap_end=True)

    # 1:1 mm printable STL (centered at origin, lying flat on underside Z=0)
    print_mesh = truck_mesh.copy()
    bmin = print_mesh.bounds[0]
    print_mesh.apply_translation([-bmin[0], -y_ctr, -bmin[2]])
    print_mesh.apply_scale(1000.0)
    return truck_mesh, print_mesh


# ---------------------------------------------------------------------------
# 4. Vantech Foam Ovals: 4 Posts Angled 12deg INWARD + Rear Crossbar Pitched 14deg DOWNWARD
# ---------------------------------------------------------------------------
def build_vantech_foam_ovals_angled(inward_deg: float = 12.0, downwash_deg: float = 14.0) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Streamlined teardrop airfoil wraps for Vantech bed rack:
      - 4 vertical uprights: NACA-0038 teardrop airfoil sleeves (7.0" x 2.85") angled 12deg INWARD
        (trailing edge toward Y=0) to direct side airflow inward into the cab/bed wake!
      - Top rear crossbar: NACA airfoil wrap (6.5" x 2.25") pitched 14deg DOWNWARD (trailing edge down)
        to bend roof/box airflow down into the tailgate wake!
    """
    x_bed_rear = 5.18
    x_rear_post = x_bed_rear - 7.5 * IN    # 4.9895 m
    x_front_post = x_bed_rear - 42.5 * IN  # 4.1005 m
    y_rail = 0.805
    z_bot = 1.365
    z_top = 1.820

    # 1. Four vertical NACA teardrop sleeves angled 12deg INWARD (trailing edge toward centerline Y=0!)
    post_chord = 7.0 * IN    # 177.8 mm
    post_thick = 2.85 * IN   # 72.4 mm (wraps 2.45" OD outer tube cleanly)
    x_shift_post = -0.30 * post_chord
    profile_post = [(ux + x_shift_post, uy) for ux, uy in _naca_00xx_xy(post_chord, post_thick, n_half=18)]

    meshes: list[trimesh.Trimesh] = []
    for px in (x_rear_post, x_front_post):
        for side in (-1.0, 1.0):
            # side = -1 (Driver): trailing edge (+X) angles +Y (inward) -> +inward_deg
            # side = +1 (Pass):   trailing edge (+X) angles -Y (inward) -> -inward_deg
            yaw_rad = math.radians(-side * inward_deg)
            cy_r, sy_r = math.cos(yaw_rad), math.sin(yaw_rad)
            yc_bot = side * y_rail
            yc_top = side * (y_rail - 0.065)
            rings = []
            for z in np.linspace(z_bot, z_top, 8):
                t = (z - z_bot) / (z_top - z_bot)
                yc = yc_bot + t * (yc_top - yc_bot)
                ring = []
                for ox, oy in profile_post:
                    rx = ox * cy_r - oy * sy_r
                    ry = ox * sy_r + oy * cy_r
                    ring.append([px + rx, yc + ry, float(z)])
                rings.append(ring)
            meshes.append(_loft_rings(rings, cap_start=True, cap_end=True))

    # 2. Rear top Vantech crossbar teardrop airfoil pitched 14deg DOWNWARD (trailing edge down into tailgate wake!)
    bar_chord = 6.5 * IN     # 165.1 mm
    bar_thick = 2.25 * IN    # 57.2 mm (wraps 1.75" x 2.25" Vantech crossbar cleanly!)
    x_shift_bar = -0.32 * bar_chord
    profile_bar = [(ux + x_shift_bar, uz) for ux, uz in _naca_00xx_xy(bar_chord, bar_thick, n_half=18)]
    z_bar_ctr = 1.868 - 0.5 * (1.75 * IN)  # 1.8458 m
    y_bar_l = -0.87
    y_bar_r = 0.85

    pitch_rad = math.radians(downwash_deg)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    bar_rings = []
    for y in (y_bar_l, y_bar_r):
        ring = []
        for ox, oz in profile_bar:
            rx = ox * cp + oz * sp
            rz = -ox * sp + oz * cp
            ring.append([x_rear_post + rx, float(y), z_bar_ctr + rz])
        bar_rings.append(ring)
    bar_mesh = _loft_rings(bar_rings, cap_start=True, cap_end=True)
    meshes.append(bar_mesh)

    truck_mesh = trimesh.util.concatenate(meshes)

    # 1:1 mm printable 200mm teardrop sleeve section
    print_rings = [[[ox * 1000.0, oy * 1000.0, z_mm] for ox, oy in profile_post] for z_mm in (0.0, 200.0)]
    print_mesh = _loft_rings(print_rings, cap_start=True, cap_end=True)
    return truck_mesh, print_mesh


def generate_aero_v2_mods(out_dir: Path, fab_dir: Path, base_transform: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "rhino_coords"
    raw_dir.mkdir(parents=True, exist_ok=True)
    fab_dir.mkdir(parents=True, exist_ok=True)

    inv_M = None
    if base_transform is not None:
        from cfd_studio.geometry import build_transform_matrix
        inv_M = np.linalg.inv(build_transform_matrix(base_transform))

    tent_mesh = build_gazelle_t4_tent()
    rack_mesh = build_cleaver_no_lip_side_half_sealed()
    nose_mesh, nose_print = build_sculpted_halfcone_nose()
    ovals_mesh, ovals_print = build_vantech_foam_ovals_angled(inward_deg=12.0, downwash_deg=14.0)

    specs = [
        ("gazelle_t4_hub_tent", "Gazelle T4 4-Person Hub Tent (Stowed 67.5x8x8)", "other", None, (tent_mesh, None)),
        ("cleaver_rack_no_lip_side_half_sealed", "No-Lo Cleaver Rack (No Lip, Side & Front-Half Sealed)", "roof_rack", None, (rack_mesh, None)),
        ("mod_sculpted_halfcone_nose", "Solution Mod V2: Sculpted Half-Cone Roof Nose (Side-Wash)", "fairing", "fabricate_sculpted_halfcone_nose_mm.stl", (nose_mesh, nose_print)),
        ("mod_vantech_foam_ovals_angled", "Solution Mod V2: Vantech 12deg Inward Teardrops + Downwash Rear Bar", "fairing", "fabricate_vantech_angled_teardrop_200mm.stl", (ovals_mesh, ovals_print)),
    ]

    manifest = {}
    for slug, name, cat, fab_name, (truck_mesh, print_mesh) in specs:
        p_canon = out_dir / f"{slug}.stl"
        truck_mesh.export(str(p_canon))

        p_fab = None
        if fab_name and print_mesh is not None:
            p_fab = fab_dir / fab_name
            print_mesh.export(str(p_fab))

        p_raw = None
        if inv_M is not None:
            m_raw = truck_mesh.copy()
            m_raw.apply_transform(inv_M)
            p_raw = raw_dir / f"{slug}.stl"
            m_raw.export(str(p_raw))

        manifest[slug] = {
            "name": name,
            "category": cat,
            "canonical_stl": str(p_canon),
            "rhino_stl": str(p_raw) if p_raw else None,
            "fabricate_stl": str(p_fab) if p_fab else None,
            "bounds_min": [round(float(x), 3) for x in truck_mesh.bounds[0]],
            "bounds_max": [round(float(x), 3) for x in truck_mesh.bounds[1]],
            "triangles": int(len(truck_mesh.faces)),
            "watertight": bool(truck_mesh.is_watertight),
        }
        print(f"{slug:40s} | tris={len(truck_mesh.faces):5d} | wt={truck_mesh.is_watertight} | bmin={manifest[slug]['bounds_min']} bmax={manifest[slug]['bounds_max']}")

    (out_dir / "aero_v2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/ridgeline_aero_v2")
    fab = Path("/srv/cfd/exports/fabricate")
    tf = None
    try:
        from cfd_studio.db import get_setting
        tf = get_setting("base_transform")
    except Exception:
        pass
    generate_aero_v2_mods(out, fab, base_transform=tf)
