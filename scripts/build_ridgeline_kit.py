"""Parametric 3D CAD generator for Gavin's Mk2 Honda Ridgeline Overland Kit.

Generates watertight, dimensionally accurate STL parts in the exact canonical
wind-tunnel frame (meters, nose at X=0 pointing -X, Driver=-Y, Passenger=+Y, Z=0 ground),
and optionally inverse-transforms them into the raw Base Truck Rhino coordinate system
so they snap automatically onto Honda_Ridgeline_(Mk2)_2017_GF2026.3dm in TruckCFD Studio & Rhino.

Dimensions derived directly from manufacturer specs + tape-measure photo survey:
  - No-Lo Designs Cleaver Roof Rack (51.75" W x 56" L, 6/7 dual-channel 1"x2" T-slot bars, solid fairing)
  - Yakima GrandTour Lo Cargo Box (YAK-8007398: 91" L x 37" W x 10" H, ~15 cu ft lofted aero shell)
  - Vantech Adjustable Tubular Bed Rack (19" above bed rail, uprights at 7.5" & 42.5", 7 open holes/post)
  - 5-Gallon Octagonal Hot Water Tank (44.5" L x 7.0" W x 5.75" H, driver side of bed rack)
  - OpenRoad 78" 270-deg Awning (stowed 78" L x 7.0" W x 7.5" H, passenger side outboard)
  - Diamond-Plate Bed Toolbox (behind cab, 44"-60" from rear bed edge)
  - Ionic 3" Black Nerf Bars (IAS-251700: 3" round cab-length tubes, both sides)
  - Rear 35" Chrome Hitch Step Bar (35" W, 9.5" behind rear bumper)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

IN = 0.0254  # inches -> meters


def _box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
    ext = [abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)]
    ctr = [0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)]
    m = trimesh.creation.box(extents=ext)
    m.apply_translation(ctr)
    return m


def _extrude_polygon_y(pts_xz: list[tuple[float, float]], y0: float, y1: float) -> trimesh.Trimesh:
    """Extrude a 2D polygon in the X-Z plane along Y from y0 to y1."""
    from shapely.geometry import Polygon

    poly = Polygon(pts_xz)
    if not poly.is_valid:
        poly = poly.buffer(0)
    height = abs(y1 - y0)
    # trimesh extrude_polygon extrudes along +Z from 0 to height; map (x, y_2d, z_ext) -> (x, y0 + z_ext, y_2d)
    ext = trimesh.creation.extrude_polygon(poly, height=height)
    v = ext.vertices.copy()
    new_v = np.column_stack([v[:, 0], y0 + v[:, 2], v[:, 1]])
    # Check winding after axis swap (det = -1 flips orientation)
    faces = ext.faces[:, [0, 2, 1]]
    m = trimesh.Trimesh(vertices=new_v, faces=faces, process=True)
    m.fix_normals()
    return m


def _extrude_polygon_x(pts_yz: list[tuple[float, float]], x0: float, x1: float) -> trimesh.Trimesh:
    """Extrude a 2D polygon in the Y-Z plane along X from x0 to x1."""
    from shapely.geometry import Polygon

    poly = Polygon(pts_yz)
    if not poly.is_valid:
        poly = poly.buffer(0)
    height = abs(x1 - x0)
    ext = trimesh.creation.extrude_polygon(poly, height=height)
    v = ext.vertices.copy()
    # Map (y, z, x_ext) -> (x0 + x_ext, y, z); det = +1 preserves orientation
    new_v = np.column_stack([x0 + v[:, 2], v[:, 0], v[:, 1]])
    m = trimesh.Trimesh(vertices=new_v, faces=ext.faces, process=True)
    m.fix_normals()
    return m


def _cylinder_between(p0: np.ndarray, p1: np.ndarray, radius: float, sections: int = 24) -> trimesh.Trimesh:
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return trimesh.Trimesh()
    cyl = trimesh.creation.cylinder(radius=radius, height=length, sections=sections)
    direction = vec / length
    z_axis = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
    if dot < -0.99999:
        R = trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0])
    elif dot > 0.99999:
        R = np.eye(4)
    else:
        axis = np.cross(z_axis, direction)
        angle = math.acos(dot)
        R = trimesh.transformations.rotation_matrix(angle, axis)
    cyl.apply_transform(R)
    cyl.apply_translation(0.5 * (p0 + p1))
    return cyl


def _roof_ditch_z(x: float) -> float:
    """Measured Z profile of the Mk2 Honda Ridgeline roof ditch at |Y| ~ 0.62 m."""
    xs = np.array([1.70, 1.85, 2.00, 2.15, 2.30, 2.45, 2.60, 2.75, 2.90, 3.05, 3.20, 3.35, 3.50])
    zs = np.array([1.582, 1.680, 1.719, 1.741, 1.760, 1.773, 1.780, 1.786, 1.788, 1.788, 1.785, 1.778, 1.766])
    return float(np.interp(x, xs, zs))


# ---------------------------------------------------------------------------
# 1 & 2. No-Lo Designs Cleaver Roof Rack (Stock Open T-Slots vs Sealed)
# ---------------------------------------------------------------------------
def build_nolo_cleaver_rack(sealed: bool = False, seal_fairing: bool | None = None) -> trimesh.Trimesh:
    """No-Lo Designs Cleaver Roof Rack (51.75" W x 56" L, 6/7 dual-channel 1"x2" T-slot bars, angled fairing).
    - sealed=False: stock open T-slots & stock fairing gap
    - sealed=True, seal_fairing=False: ONLY top crossbar T-slots filled flush ("seal rungs on top")
    - sealed=True, seal_fairing=True: T-slots filled + bottom fairing skirt + front-bar bridge
    """
    if seal_fairing is None:
        seal_fairing = sealed
    parts: list[trimesh.Trimesh] = []

    half_w = 0.5 * (51.75 * IN)  # 0.6572 m
    plate_t = 0.22 * IN          # ~5.6 mm aluminum side rail
    z_top = 1.868                # top of rack crossbars (~3.0" above roof ditch)
    bar_h = 1.0 * IN             # 25.4 mm
    bar_w = 2.0 * IN             # 50.8 mm
    z_bar_bot = z_top - bar_h

    x_rear = 3.48                # rear edge of cab roof
    x_fairing_top = 2.14         # top break of angled front fairing
    x_fairing_bot = 1.87         # bottom edge of fairing resting over windshield header

    # Contoured aluminum side plates (left & right)
    rail_xs = [x_fairing_bot, 2.02, x_fairing_top, 2.45, 2.85, 3.20, x_rear]
    top_pts = [
        (x_fairing_bot, _roof_ditch_z(x_fairing_bot) + 0.012),
        (2.02, _roof_ditch_z(2.02) + 0.095),
        (x_fairing_top, z_top + 0.008),
        (2.45, z_top + 0.008),
        (2.85, z_top + 0.008),
        (3.20, z_top + 0.008),
        (x_rear, z_top + 0.008),
    ]
    bot_pts = [(x, _roof_ditch_z(x) + 0.010) for x in reversed(rail_xs)]
    rail_poly = top_pts + bot_pts

    for side in (-1.0, 1.0):
        y0 = side * half_w - (plate_t if side > 0 else 0.0)
        y1 = y0 + plate_t
        parts.append(_extrude_polygon_y(rail_poly, y0, y1))

        # 3 heavy-duty steel ditch mounting feet per side
        for fx in (2.25, 2.82, 3.36):
            zd = _roof_ditch_z(fx)
            foot_y0 = side * (half_w - 0.055) if side > 0 else side * half_w + 0.005
            foot_y1 = foot_y0 + 0.050
            parts.append(_box(fx - 0.045, fx + 0.045, foot_y0, foot_y1, zd - 0.008, z_bar_bot + 0.01))

    # Dual-channel 1" x 2" extruded aluminum crossbars (exact positions from IMG_8636 tape measure)
    bar_offsets_in = [2.0, 14.0, 23.0, 32.0, 41.5, 49.5]
    y_inner_l = -half_w + plate_t
    y_inner_r = half_w - plate_t

    for off_in in bar_offsets_in:
        xc = x_rear - off_in * IN
        if sealed:
            # Smooth sealed rectangular bar (all T-slots filled flush!)
            parts.append(_box(xc - 0.5 * bar_w, xc + 0.5 * bar_w, y_inner_l, y_inner_r, z_bar_bot, z_top))
        else:
            # Explicit dual-channel open T-slot 1020 profile (twin 8mm wide x 6.5mm deep top & bottom grooves!)
            hw = 0.5 * bar_w
            hh = 0.5 * bar_h
            zc = 0.5 * (z_bar_bot + z_top)
            # Core web + 3 top ribs + 3 bottom ribs forming two open T-slot channels along Y
            slot_d = 0.0065
            parts.append(_box(xc - hw, xc + hw, y_inner_l, y_inner_r, zc - (hh - slot_d), zc + (hh - slot_d)))
            for rib_x0, rib_x1 in [(-hw, -0.0155), (-0.0065, 0.0065), (0.0155, hw)]:
                parts.append(_box(xc + rib_x0, xc + rib_x1, y_inner_l, y_inner_r, zc + (hh - slot_d), z_top))
                parts.append(_box(xc + rib_x0, xc + rib_x1, y_inner_l, y_inner_r, z_bar_bot, zc - (hh - slot_d)))

    # Angled solid front wind fairing (sloping from windshield header up to x_fairing_top)
    z_f_bot = _roof_ditch_z(x_fairing_bot) + (0.003 if seal_fairing else 0.016)
    z_f_top = z_top + 0.008
    fairing_t = 0.006
    fairing_poly = [
        (x_fairing_bot, z_f_bot),
        (x_fairing_top, z_f_top),
        (x_fairing_top + fairing_t, z_f_top - 0.004),
        (x_fairing_bot + fairing_t, z_f_bot - 0.004),
    ]
    parts.append(_extrude_polygon_y(fairing_poly, y_inner_l, y_inner_r))

    if seal_fairing:
        # Add bottom rubber fairing skirt closing the fairing-to-roof gap + bridge plate over the fairing-to-bar slot
        parts.append(_box(x_fairing_bot, x_fairing_bot + 0.025, y_inner_l, y_inner_r, _roof_ditch_z(x_fairing_bot) - 0.005, z_f_bot + 0.005))
        x_bar6_rear = x_rear - 49.5 * IN + 0.5 * bar_w
        parts.append(_box(x_fairing_top, x_bar6_rear, y_inner_l, y_inner_r, z_top - 0.006, z_top + 0.008))

    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 3. Yakima GrandTour Lo Cargo Box (YAK-8007398: 91" L x 37" W x 10" H)
# ---------------------------------------------------------------------------
def build_yakima_grandtour_lo(
    x_nose: float = 2.37,
    y_center: float = 0.04,
    z_bottom: float = 1.868,
) -> trimesh.Trimesh:
    """Smooth aerodynamic lofted shell for Yakima GrandTour Lo (91" x 37" x 10", ~15 cu ft)."""
    L = 91.0 * IN   # 2.3114 m
    W = 37.0 * IN   # 0.9398 m
    H = 10.0 * IN   # 0.2540 m

    # Longitudinal stations u in [0, 1] from front nose (0) to rear tail (1)
    n_u = 44
    n_v = 40  # around cross-section perimeter
    u_vals = np.linspace(0.0, 1.0, n_u)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_v, endpoint=False)

    # Half-width envelope w(u): fuller rounded-bluff Yakima nose (matching IMG_8649/8623), full 37" body, gentle rear taper
    def width_factor(u: float) -> float:
        if u < 0.18:
            t = u / 0.18
            return 0.25 + 0.75 * (math.sin(0.5 * math.pi * t) ** 0.52)
        elif u > 0.80:
            t = (1.0 - u) / 0.20
            return 0.45 + 0.55 * (math.sin(0.5 * math.pi * t) ** 0.58)
        return 1.0

    # Top height envelope z_top(u) and underside chin/tail upsweep z_bot(u)
    def top_z_factor(u: float) -> float:
        if u < 0.22:
            t = u / 0.22
            return 0.50 + 0.50 * (math.sin(0.5 * math.pi * t) ** 0.55)
        elif u > 0.76:
            t = (1.0 - u) / 0.24
            return 0.58 + 0.42 * (math.sin(0.5 * math.pi * t) ** 0.65)
        return 1.0

    def bot_z_factor(u: float) -> float:
        if u < 0.12:
            t = (0.12 - u) / 0.12
            return 0.16 * (t ** 1.8)
        elif u > 0.88:
            t = (u - 0.88) / 0.12
            return 0.14 * (t ** 1.8)
        return 0.0

    rings = []
    for i, u in enumerate(u_vals):
        x = x_nose + u * L
        # Rounded blunt nose & tail caps matching IMG_8623 & IMG_8649
        if i == 0:
            wf = 0.22
            zb = z_bottom + 0.18 * H
            zt = z_bottom + 0.48 * H
        elif i == n_u - 1:
            wf = 0.40
            zb = z_bottom + 0.16 * H
            zt = z_bottom + 0.56 * H
        else:
            wf = max(0.22, width_factor(u))
            zb = z_bottom + bot_z_factor(u) * H
            zt = z_bottom + top_z_factor(u) * H

        half_w_u = 0.5 * W * wf
        zc = 0.5 * (zb + zt)
        half_h_u = max(0.008, 0.5 * (zt - zb))

        ring = []
        for th in thetas:
            ct = math.cos(th)
            st = math.sin(th)
            # Superellipse cross-section: flat bottom tray (n=4.2), sleek arched Yakima lid (n=2.6)
            exp_p = 2.65 if st >= 0 else 4.2
            sy = math.copysign(abs(ct) ** (2.0 / exp_p), ct)
            sz = math.copysign(abs(st) ** (2.0 / exp_p), st)
            # Crisp Yakima perimeter lid seam step around mid-height
            seam_bump = 0.008 if abs(st) < 0.15 else 0.0
            y = y_center + sy * (half_w_u + seam_bump)
            z = zc + sz * half_h_u
            ring.append([x, y, z])
        rings.append(ring)

    verts = np.array(rings, dtype=np.float64).reshape(-1, 3)
    faces = []
    for i in range(n_u - 1):
        for j in range(n_v):
            jn = (j + 1) % n_v
            a = i * n_v + j
            b = (i + 1) * n_v + j
            c = (i + 1) * n_v + jn
            d = i * n_v + jn
            faces.append([a, b, c])
            faces.append([a, c, d])

    # Cap front nose & rear tail cleanly for 100% watertight solid
    front_ctr_idx = len(verts)
    rear_ctr_idx = len(verts) + 1
    front_ctr = verts[:n_v].mean(axis=0)
    front_ctr[0] = x_nose - 0.004
    rear_ctr = verts[(n_u - 1) * n_v :].mean(axis=0)
    rear_ctr[0] = x_nose + L + 0.004
    verts = np.vstack([verts, front_ctr, rear_ctr])

    for j in range(n_v):
        jn = (j + 1) % n_v
        faces.append([front_ctr_idx, jn, j])
        base_r = (n_u - 1) * n_v
        faces.append([rear_ctr_idx, base_r + j, base_r + jn])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    mesh.fix_normals()
    return mesh


# ---------------------------------------------------------------------------
# 4 & 5. Vantech Adjustable Tubular Bed Rack (Open Holes vs Sealed)
# ---------------------------------------------------------------------------
def build_vantech_bed_rack(sealed: bool = False) -> trimesh.Trimesh:
    """Vantech tubular bed rack (19" above bed rail, uprights at 7.5" & 42.5", 7 open holes/post)."""
    parts: list[trimesh.Trimesh] = []

    x_bed_rear = 5.18
    x_rear_post = x_bed_rear - 7.5 * IN    # 4.9895 m
    x_front_post = x_bed_rear - 42.5 * IN  # 4.1005 m

    y_rail = 0.805          # bed-rail track center (both sides)
    z_rail = 1.320          # top of bed rail
    z_bar_top = 1.868       # level with Cleaver cab rack so GrandTour Lo bridges smoothly!
    bar_h = 1.75 * IN       # Vantech extruded crossbar height
    bar_w = 2.25 * IN       # Vantech crossbar fore/aft width
    z_bar_bot = z_bar_top - bar_h

    # Bed-rail aluminum mounting tracks (both sides)
    for side in (-1.0, 1.0):
        parts.append(_box(3.72, 5.16, side * y_rail - 0.025, side * y_rail + 0.025, z_rail, z_rail + 0.024))

    # 4 Telescoping uprights + welded gusset braces
    z_collar = z_rail + 0.30
    outer_r = 0.031         # ~2.45" OD lower outer tube
    inner_r = 0.025         # ~2.0" OD upper telescoping tube

    for px, gusset_dir in [(x_rear_post, -1.0), (x_front_post, 1.0)]:
        for side in (-1.0, 1.0):
            yc_bot = side * y_rail
            # Slight inward lean (typical Vantech H1/H2 taper ~2.5" inward at top)
            yc_top = side * (y_rail - 0.065)
            p_bot = np.array([px, yc_bot, z_rail + 0.024])
            p_mid = np.array([px, 0.5 * (yc_bot + yc_top), z_collar])
            p_top = np.array([px, yc_top, z_bar_bot])

            # Base flange plate along bed rail
            gx = px + gusset_dir * 0.165
            parts.append(_box(min(px, gx) - 0.035, max(px, gx) + 0.035, yc_bot - 0.032, yc_bot + 0.032, z_rail + 0.024, z_rail + 0.038))

            # Lower outer tube + collar ring
            parts.append(_cylinder_between(p_bot, p_mid, outer_r, sections=24))
            parts.append(_cylinder_between(p_mid - [0, 0, 0.015], p_mid + [0, 0, 0.030], outer_r + 0.005, sections=24))

            # Diagonal welded gusset brace
            p_g_bot = np.array([gx, yc_bot, z_rail + 0.036])
            p_g_top = np.array([px, yc_bot * 0.985, z_rail + 0.21])
            parts.append(_cylinder_between(p_g_bot, p_g_top, 0.016, sections=16))

            # Upper telescoping inner post — strictly collinear along the p_bot -> p_top axis (zero jog at collar!)
            def _post_y(z_val: float) -> float:
                t = (z_val - p_bot[2]) / max(p_top[2] - p_bot[2], 1e-6)
                return yc_bot + t * (yc_top - yc_bot)

            if sealed:
                parts.append(_cylinder_between(p_mid, p_top, inner_r, sections=24))
            else:
                # 7 clean cross-drilled round adjustment holes along the exact collinear post axis
                n_holes = 7
                hole_r = 0.0052
                z_start = z_collar + 0.035
                z_end = z_bar_bot - 0.025
                hole_zs = np.linspace(z_start, z_end, n_holes)
                parts.append(_cylinder_between(p_mid, np.array([px, _post_y(z_start - hole_r), z_start - hole_r]), inner_r, sections=20))
                for idx_h, hz in enumerate(hole_zs):
                    y_h = _post_y(hz)
                    # Two half-arc pillars leaving a clean through-hole cavity centered on (px, y_h, hz)
                    for dx_pillar in (-inner_r * 0.62, inner_r * 0.62):
                        parts.append(
                            _box(
                                px + dx_pillar - 0.006,
                                px + dx_pillar + 0.006,
                                y_h - inner_r * 0.85,
                                y_h + inner_r * 0.85,
                                hz - hole_r,
                                hz + hole_r,
                            )
                        )
                    next_z = (hole_zs[idx_h + 1] - hole_r) if idx_h < n_holes - 1 else z_bar_bot
                    parts.append(
                        _cylinder_between(
                            np.array([px, _post_y(hz + hole_r), hz + hole_r]),
                            np.array([px, _post_y(next_z), next_z]),
                            inner_r,
                            sections=20,
                        )
                    )

            # Upper inward diagonal crossbar brace
            p_ub_bot = np.array([px, yc_top, z_bar_bot - 0.09])
            p_ub_top = np.array([px, yc_top - side * 0.14, z_bar_bot])
            parts.append(_cylinder_between(p_ub_bot, p_ub_top, 0.010, sections=12))

    # Twin horizontal Vantech extruded crossbars (span wider than uprights: ~64" total, Y = -0.86 to +0.86)
    y_bar_l = -0.87
    y_bar_r = 0.85
    for px in (x_rear_post, x_front_post):
        if sealed:
            parts.append(_box(px - 0.5 * bar_w, px + 0.5 * bar_w, y_bar_l, y_bar_r, z_bar_bot, z_bar_top))
        else:
            # Hollow open-ended extruded crossbar (solid middle, open hollow cavity ends 8cm deep on both ends!)
            parts.append(_box(px - 0.5 * bar_w, px + 0.5 * bar_w, y_bar_l + 0.08, y_bar_r - 0.08, z_bar_bot, z_bar_top))
            wall = 0.005
            for y_seg0, y_seg1 in [(y_bar_l, y_bar_l + 0.08), (y_bar_r - 0.08, y_bar_r)]:
                parts.append(_box(px - 0.5 * bar_w, px + 0.5 * bar_w, y_seg0, y_seg1, z_bar_top - wall, z_bar_top))
                parts.append(_box(px - 0.5 * bar_w, px + 0.5 * bar_w, y_seg0, y_seg1, z_bar_bot, z_bar_bot + wall))
                parts.append(_box(px - 0.5 * bar_w, px - 0.5 * bar_w + wall, y_seg0, y_seg1, z_bar_bot, z_bar_top))
                parts.append(_box(px + 0.5 * bar_w - wall, px + 0.5 * bar_w, y_seg0, y_seg1, z_bar_bot, z_bar_top))

        # Driver-side ladder stop tab (clearly visible in IMG_8627 & IMG_8652!)
        parts.append(_box(px - 0.012, px + 0.012, y_bar_l + 0.01, y_bar_l + 0.03, z_bar_top, z_bar_top + 0.11))

    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 6. 5-Gallon Octagonal Hot Water Tank (44.5" L x 7.0" W x 5.75" H, Driver Side)
# ---------------------------------------------------------------------------
def build_hot_water_tank() -> trimesh.Trimesh:
    """5-Gallon octagonal black aluminum hot water tank mounted on driver side of Vantech bed rack.
    Photo-verified yaw offset (IMG_8629 vs IMG_8630 & IMG_8651):
      - Front Vantech bar (X=4.10m): outer edge 2.0" inboard of upright (3.5" from GrandTour Lo) -> Y_ctr = -0.645 m
      - Rear Vantech bar  (X=4.99m): outer edge 5.5" inboard of upright (~1.0" from GrandTour Lo) -> Y_ctr = -0.556 m
      -> 3.5" lateral shift over 35.0" crossbar spread = +5.71 deg toe-in toward rear!
    """
    L = 44.5 * IN    # 1.1303 m (measured on IMG_8624 & IMG_8625)
    W = 7.0 * IN     # 0.1778 m (measured on IMG_8626)
    H = 5.75 * IN    # 0.1460 m
    chamfer = 1.55 * IN

    x_front_bar = 4.1005
    x_rear_bar = 4.9895
    y_front_ctr = -0.645
    y_rear_ctr = -0.556

    yaw_rad = math.atan2(y_rear_ctr - y_front_ctr, x_rear_bar - x_front_bar)  # +5.71 deg (+0.0997 rad)
    x_mid = 0.5 * (x_front_bar + x_rear_bar)
    y_mid = 0.5 * (y_front_ctr + y_rear_ctr)
    z_bot = 1.872         # resting right on top of Vantech crossbars (1.868m)
    z_ctr = z_bot + 0.5 * H

    # Build straight tank centered at local X in [-L/2, +L/2], Y=0, Z=z_ctr, then yaw & translate to (x_mid, y_mid)
    hw = 0.5 * W
    hh = 0.5 * H
    oct_yz = [
        (-hw + chamfer, z_ctr - hh),
        (hw - chamfer, z_ctr - hh),
        (hw, z_ctr - hh + chamfer),
        (hw, z_ctr + hh - chamfer),
        (hw - chamfer, z_ctr + hh),
        (-hw + chamfer, z_ctr + hh),
        (-hw, z_ctr + hh - chamfer),
        (-hw, z_ctr - hh + chamfer),
    ]
    tank_body = _extrude_polygon_x(oct_yz, -0.5 * L, 0.5 * L)

    parts = [tank_body]
    for cap_x0, cap_x1 in [(-0.5 * L - 0.015, -0.5 * L + 0.015), (0.5 * L - 0.015, 0.5 * L + 0.015)]:
        oct_cap = [(py * 1.04, z_ctr + (pz - z_ctr) * 1.04) for py, pz in oct_yz]
        parts.append(_extrude_polygon_x(oct_cap, cap_x0, cap_x1))

    # Front red pressure/fill valve + rear chrome spigot
    parts.append(_cylinder_between(np.array([-0.5 * L + 0.07, 0.0, z_bot + H]), np.array([-0.5 * L + 0.07, 0.0, z_bot + H + 0.045]), 0.012, 16))
    parts.append(_cylinder_between(np.array([0.5 * L - 0.05, -hw, z_ctr - 0.02]), np.array([0.5 * L - 0.05, -hw - 0.06, z_ctr - 0.02]), 0.011, 16))

    tank_local = trimesh.util.concatenate(parts)
    R = trimesh.transformations.rotation_matrix(yaw_rad, [0, 0, 1])
    T = trimesh.transformations.translation_matrix([x_mid, y_mid, 0.0])
    tank_local.apply_transform(T @ R)

    # Mounting brackets aligned on the two Vantech crossbars
    brackets = [
        _box(x_front_bar - 0.03, x_front_bar + 0.03, y_front_ctr - hw - 0.018, y_front_ctr + hw + 0.018, z_bot - 0.010, z_bot + 0.008),
        _box(x_rear_bar - 0.03, x_rear_bar + 0.03, y_rear_ctr - hw - 0.018, y_rear_ctr + hw + 0.018, z_bot - 0.010, z_bot + 0.008),
    ]
    return trimesh.util.concatenate([tank_local] + brackets)


# ---------------------------------------------------------------------------
# 7. OpenRoad 78" 270-Degree Awning (Stowed, Passenger Side Outboard)
# ---------------------------------------------------------------------------
def build_openroad_270_awning() -> trimesh.Trimesh:
    """OpenRoad 78" 270-degree awning (stowed black zippered bag on passenger side L-brackets)."""
    L = 78.0 * IN     # 1.9812 m (user confirmed)
    W = 7.0 * IN      # 0.1778 m (measured on IMG_8631)
    H = 7.5 * IN      # 0.1905 m (measured on IMG_8631 & IMG_8654)
    r_c = 0.025       # rounded soft-bag corners

    # Rear end sits just past rear Vantech bar (X ~ 5.14 m), extending 78" forward to X ~ 3.16 m (over rear cab door)
    x_rear = 5.14
    x_front = x_rear - L  # 3.159 m
    y_inner = 0.82        # Passenger side (+Y), just outboard of Vantech crossbar end & Cleaver side rail
    y_ctr = y_inner + 0.5 * W
    z_bot = 1.845
    z_ctr = z_bot + 0.5 * H

    hw, hh = 0.5 * W, 0.5 * H
    bag_yz = [
        (y_ctr - hw + r_c, z_ctr - hh),
        (y_ctr + hw - r_c, z_ctr - hh),
        (y_ctr + hw, z_ctr - hh + r_c),
        (y_ctr + hw, z_ctr + hh - r_c),
        (y_ctr + hw - r_c, z_ctr + hh),
        (y_ctr - hw + r_c, z_ctr + hh),
        (y_ctr - hw, z_ctr + hh - r_c),
        (y_ctr - hw, z_ctr - hh + r_c),
    ]
    bag = _extrude_polygon_x(bag_yz, x_front, x_rear)

    # Heavy L-brackets tying awning backplate to Cleaver rear bar + both Vantech crossbars
    parts = [bag]
    for bx in (3.42, 4.10, 4.99):
        parts.append(_box(bx - 0.028, bx + 0.028, 0.65, y_inner + 0.015, 1.855, 1.872))
        parts.append(_box(bx - 0.028, bx + 0.028, y_inner - 0.010, y_inner + 0.010, z_bot, z_bot + H - 0.01))

    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 8. Black Diamond-Plate Bed Toolbox (Behind Cab)
# ---------------------------------------------------------------------------
def build_bed_toolbox() -> trimesh.Trimesh:
    """Black diamond-plate aluminum truck bed toolbox tucked behind cab (44"-60" from rear bed edge)."""
    x_front = 3.66
    x_rear = 4.07     # ~16" fore/aft depth
    y_half = 0.72     # spans inside bed walls (~56.7" wide)
    z_bot = 0.935     # bed floor
    z_top = 1.335     # flush with top of bed rails (IMG_8633 & IMG_8634)
    body = _box(x_front, x_rear, -y_half, y_half, z_bot, z_top - 0.03)
    lid = _box(x_front - 0.008, x_rear + 0.008, -y_half - 0.01, y_half + 0.01, z_top - 0.03, z_top)
    return trimesh.util.concatenate([body, lid])


# ---------------------------------------------------------------------------
# 9. Ionic 3" Black Nerf Bars (IAS-251700, Driver & Passenger Sides)
# ---------------------------------------------------------------------------
def build_ionic_nerf_bars() -> trimesh.Trimesh:
    """Ionic 3" round cab-length nerf bars with curved inward ends & rocker brackets (both sides)."""
    parts: list[trimesh.Trimesh] = []
    r_tube = 1.5 * IN       # 3.0" OD (0.0381 m radius)
    x_front = 1.50          # behind front wheel arch
    x_rear = 3.48           # ahead of rear wheel arch
    y_out = 0.965           # slightly proud of rocker panel (0.962m)
    y_in = 0.805            # tucked inward under frame pinch weld
    z_bar = 0.265           # ~1.5" below rocker bottom (0.315m)

    for side in (-1.0, 1.0):
        # Main straight 3" tube
        parts.append(_cylinder_between(
            np.array([x_front + 0.14, side * y_out, z_bar]),
            np.array([x_rear - 0.14, side * y_out, z_bar]),
            r_tube, sections=24,
        ))
        # Curved / angled inward front & rear end legs
        parts.append(_cylinder_between(
            np.array([x_front, side * y_in, z_bar + 0.015]),
            np.array([x_front + 0.14, side * y_out, z_bar]),
            r_tube, sections=20,
        ))
        parts.append(_cylinder_between(
            np.array([x_rear - 0.14, side * y_out, z_bar]),
            np.array([x_rear, side * y_in, z_bar + 0.015]),
            r_tube, sections=20,
        ))
        # Smooth corner spheres at bends
        for bx in (x_front + 0.14, x_rear - 0.14):
            sph = trimesh.creation.icosphere(subdivisions=2, radius=r_tube)
            sph.apply_translation([bx, side * y_out, z_bar])
            parts.append(sph)

        # 3 underbody mounting brackets per side
        for mx in (1.72, 2.49, 3.26):
            y0, y1 = (side * y_in, side * y_out) if side > 0 else (side * y_out, side * y_in)
            parts.append(_box(mx - 0.025, mx + 0.025, y0, y1, z_bar + 0.01, z_bar + 0.07))

    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 10. Rear 35" Chrome Hitch Step Bar (IMG_8656 - IMG_8660)
# ---------------------------------------------------------------------------
def build_rear_hitch_step() -> trimesh.Trimesh:
    """35" wide chrome tubular rear hitch step bar sliding straight out of the OEM 2" hitch receiver (Z_ctr=0.470m)."""
    parts: list[trimesh.Trimesh] = []
    half_w = 0.5 * (35.0 * IN)  # 0.4445 m
    x_bumper = 5.284
    x_bar = x_bumper + 6.5 * IN  # center of step tube (rear guard loop reaches +9.5")
    z_step = 0.504               # exact vertical center of Mk2 Ridgeline OEM 2" hitch receiver hole (Z=0.47..0.54m)

    # 2" hitch receiver shank (49mm x 49mm) sliding straight into OEM receiver mouth (X=5.243m)
    parts.append(_box(x_bumper - 0.14, x_bar, -0.0245, 0.0245, z_step - 0.0245, z_step + 0.0245))
    # Main 3" oval/round chrome step tube centered straight off the hitch shank
    parts.append(_cylinder_between(np.array([x_bar, -half_w + 0.05, z_step]), np.array([x_bar, half_w - 0.05, z_step]), 0.034, 20))
    # Curved end tips sweeping slightly forward
    for side in (-1.0, 1.0):
        parts.append(_cylinder_between(
            np.array([x_bar, side * (half_w - 0.05), z_step]),
            np.array([x_bar - 0.06, side * half_w, z_step + 0.008]),
            0.032, 16,
        ))
    # Rear drop-down protective loop + diamond-plate guard pad (extends to +9.5")
    x_loop = x_bumper + 9.3 * IN
    parts.append(_box(x_bar, x_loop, -0.14, 0.14, z_step - 0.055, z_step - 0.010))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 11. Honda OEM Splash Guards / Mud Flaps (08P00-T6Z-100, Set of 4: Front + Rear)
# ---------------------------------------------------------------------------
def build_oem_mudflaps() -> trimesh.Trimesh:
    """Contoured Honda OEM molded splash guards (front pair + rear pair) hugging Mk2 Ridgeline wheel arches."""
    parts: list[trimesh.Trimesh] = []

    def _make_flap(
        x_face: float,
        y_in: float,
        y_out: float,
        z_bot: float,
        z_rocker: float,
        z_top: float,
        side: float,
        lip_depth: float = 0.045,
        thick: float = 0.010,
    ) -> trimesh.Trimesh:
        """Build one molded OEM splash guard (main vertical paddle + outer fender-wrap return lip)."""
        # Contoured Y-Z paddle shape (rounded bottom corner, tapers cleanly into wheel arch at top)
        if side > 0:
            yz_pts = [
                (y_in + 0.020, z_bot),
                (y_out - 0.015, z_bot),
                (y_out, z_bot + 0.025),
                (y_out, z_top),
                (y_out - 0.055, z_top),
                (y_in, z_rocker + 0.025),
                (y_in, z_bot + 0.035),
            ]
        else:
            yz_pts = [
                (-y_out + 0.015, z_bot),
                (-y_in - 0.020, z_bot),
                (-y_in, z_bot + 0.035),
                (-y_in, z_rocker + 0.025),
                (-y_out + 0.055, z_top),
                (-y_out, z_top),
                (-y_out, z_bot + 0.025),
            ]
        paddle = _extrude_polygon_x(yz_pts, x_face, x_face + thick)

        # Molded outer wrap-around lip hugging the fender flare aft of the wheel arch
        lip_y0 = (y_out - 0.014) if side > 0 else (-y_out)
        lip_y1 = y_out if side > 0 else (-y_out + 0.014)
        lip_xz = [
            (x_face, z_bot + 0.025),
            (x_face + lip_depth, z_rocker),
            (x_face + lip_depth, z_top - 0.02),
            (x_face, z_top),
        ]
        lip = _extrude_polygon_y(lip_xz, lip_y0, lip_y1)
        return trimesh.util.concatenate([paddle, lip])

    for side in (-1.0, 1.0):
        # Front OEM splash guards (behind front tires X=1.35m, hugging front rocker arch at X=1.43m)
        parts.append(
            _make_flap(
                x_face=1.425,
                y_in=0.715,
                y_out=0.980,
                z_bot=0.195,
                z_rocker=0.295,
                z_top=0.510,
                side=side,
                lip_depth=0.055,
            )
        )
        # Rear OEM splash guards (behind rear tires X=4.51m, hugging rear quarter arch at X=4.59m)
        parts.append(
            _make_flap(
                x_face=4.585,
                y_in=0.715,
                y_out=0.968,
                z_bot=0.235,
                z_rocker=0.385,
                z_top=0.560,
                side=side,
                lip_depth=0.065,
            )
        )

    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 12. Honda OEM Front Hood Air Deflector / Bug Shield (08P47-T6Z-100, Optional)
# ---------------------------------------------------------------------------
def build_oem_hood_deflector() -> trimesh.Trimesh:
    """Contoured wrap-around Honda OEM hood air deflector (bug shield) following the exact Mk2 Ridgeline hood nose."""
    # Exact measured Mk2 Ridgeline hood leading-edge curve (|Y| -> x_nose, z_nose, z_aft_15cm)
    ys_ref = np.array([0.00, 0.11, 0.19, 0.27, 0.35, 0.43, 0.51, 0.59, 0.67, 0.75, 0.80])
    xn_ref = np.array([0.160, 0.165, 0.173, 0.184, 0.193, 0.207, 0.229, 0.271, 0.319, 0.376, 0.415])
    zn_ref = np.array([1.040, 1.040, 1.038, 1.044, 1.038, 1.039, 1.052, 1.053, 1.058, 1.055, 1.048])
    za_ref = np.array([1.109, 1.109, 1.108, 1.098, 1.097, 1.098, 1.107, 1.120, 1.116, 1.113, 1.110])

    # Span full hood width across grille & both headlights (Y = -0.78m -> +0.78m)
    y_stations = np.linspace(-0.78, 0.78, 37)
    t_shell = 0.006  # 6mm thick acrylic shield (resolves cleanly in snappyHexMesh!)
    rings = []

    for y in y_stations:
        ay = abs(float(y))
        xn = float(np.interp(ay, ys_ref, xn_ref))
        zn = float(np.interp(ay, ys_ref, zn_ref))
        za = float(np.interp(ay, ys_ref, za_ref))
        # Taper lip kick & chord gently near outer headlight/fender tips (|Y| > 0.60m)
        tip_fade = max(0.25, 1.0 - max(0.0, (ay - 0.56) / 0.24) ** 1.6)
        chord = 0.155 * (0.65 + 0.35 * tip_fade)
        kick_h = 0.048 * tip_fade  # ~1.9" upward bug-deflector lip at trailing edge!

        # 6-point S-curved airfoil/deflector cross-section in X-Z (wrapping front hood lip & kicking up at rear)
        prof_top = [
            (xn - 0.014, zn - 0.012),                                # front wrap-under lip
            (xn + 0.005, zn + 0.012),                                # nose curve
            (xn + 0.35 * chord, zn + 0.40 * (za - zn) + 0.014),      # mid hood standoff
            (xn + 0.72 * chord, zn + 0.75 * (za - zn) + 0.022 + 0.35 * kick_h),  # start of upward kick
            (xn + 1.00 * chord, za + 0.014 + kick_h),                # trailing kick crest
        ]
        # Offset underside down by t_shell to form a watertight solid cross-section ring
        prof_bot = [(px + 0.002, pz - t_shell) for px, pz in reversed(prof_top)]
        ring = [[px, float(y), pz] for px, pz in (prof_top + prof_bot)]
        rings.append(ring)

    # Loft rings along Y and cap both outer tips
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
    c0 = verts[:n_v].mean(axis=0)
    idx0 = len(verts)
    verts = np.vstack([verts, c0])
    for j in range(n_v):
        faces.append([idx0, (j + 1) % n_v, j])
    c1 = verts[(n_u - 1) * n_v : n_u * n_v].mean(axis=0)
    idx1 = len(verts)
    verts = np.vstack([verts, c1])
    base_i = (n_u - 1) * n_v
    for j in range(n_v):
        faces.append([idx1, base_i + j, base_i + (j + 1) % n_v])

    shield = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    shield.fix_normals()
    return shield


def generate_all(out_dir: Path, base_transform: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Build all modular parts and save STLs (in canonical meters, plus raw Rhino coords if base_transform provided)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "rhino_coords"
    raw_dir.mkdir(parents=True, exist_ok=True)

    inv_M = None
    if base_transform is not None:
        from cfd_studio.geometry import build_transform_matrix
        M = build_transform_matrix(base_transform)
        inv_M = np.linalg.inv(M)

    catalog = [
        ("nolo_cleaver_rack_stock", "No-Lo Cleaver Roof Rack (Open T-Slots)", "roof_rack", build_nolo_cleaver_rack(sealed=False, seal_fairing=False)),
        ("nolo_cleaver_rungs_sealed", "No-Lo Cleaver Roof Rack (Top Rungs T-Slots Sealed Only)", "sealing", build_nolo_cleaver_rack(sealed=True, seal_fairing=False)),
        ("nolo_cleaver_rack_sealed", "No-Lo Cleaver Roof Rack (Top Rungs + Fairing Sealed)", "sealing", build_nolo_cleaver_rack(sealed=True, seal_fairing=True)),
        ("yakima_grandtour_lo", "Yakima GrandTour Lo Cargo Box (91x37x10)", "top_box", build_yakima_grandtour_lo()),
        ("vantech_bed_rack_open", "Vantech 19in Bed Rack (Open Holes & Ends)", "roof_rack", build_vantech_bed_rack(sealed=False)),
        ("vantech_bed_rack_sealed", "Vantech 19in Bed Rack (Sealed Holes & Ends)", "sealing", build_vantech_bed_rack(sealed=True)),
        ("hot_water_tank_5gal", "5-Gal Octagonal Hot Water Tank (44.5in)", "other", build_hot_water_tank()),
        ("openroad_270_awning_78in", "OpenRoad 78in 270-Deg Awning (Stowed)", "other", build_openroad_270_awning()),
        ("bed_toolbox_diamondplate", "Bed Diamond-Plate Toolbox", "other", build_bed_toolbox()),
        ("ionic_3in_nerf_bars", "Ionic 3in Black Nerf Bars (Pair)", "other", build_ionic_nerf_bars()),
        ("rear_hitch_step_bar", "Rear 35in Chrome Hitch Step Bar", "other", build_rear_hitch_step()),
    ]

    manifest = {}
    for slug, label, category, mesh in catalog:
        p_canon = out_dir / f"{slug}.stl"
        mesh.export(str(p_canon))
        vol_cuft = round(float(abs(mesh.volume)) * 35.3147, 2) if mesh.is_watertight else None
        ext_in = [round(float(e) / IN, 2) for e in mesh.extents]

        p_raw = None
        if inv_M is not None:
            m_raw = mesh.copy()
            m_raw.apply_transform(inv_M)
            p_raw = raw_dir / f"{slug}.stl"
            m_raw.export(str(p_raw))

        manifest[slug] = {
            "name": label,
            "category": category,
            "canonical_stl": str(p_canon),
            "rhino_stl": str(p_raw) if p_raw else None,
            "triangles": int(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight),
            "extents_in": ext_in,
            "volume_cuft": vol_cuft,
        }
        print(f"{slug:28s} | tris={len(mesh.faces):6d} | wt={str(mesh.is_watertight):5s} | ext_in={ext_in} | vol_cuft={vol_cuft}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/ridgeline_kit")
    tf = None
    try:
        from cfd_studio.db import get_setting
        tf = get_setting("base_transform")
    except Exception:
        pass
    generate_all(out, base_transform=tf)
