"""Parametric Tier 3 Honda Ridgeline Nerf Bars, Roof Racks, Underbody Armor & Overland Kit.
Built in canonical wind-tunnel coordinates (nose X=0 pointing -X, wind +X, Driver -Y, Pass +Y, ground Z=0):
  1. Honda OEM Die-Cast Running Boards (5.25in Flush, 08L33-T6Z-100)
  2. Go Rhino RB20 Running Boards (7.5in Wide Raptor-Style)
  3. N-FAB Podium Hoop Drop Steps (4 Drop Hoops)
  4. Tyger Rider 3.5in Oval Nerf Bars (Pair)
  5. JSport Plateau 2.0 Roof Rack (60x50.5in Cab Platform)
  6. Thule WingBar Evo Crossbars (Aero Teardrop)
  7. Yakima LockNLoad Platform Rack (55x49in Flat Tray)
  8. Front Runner Slimline II Over-Bed Rack (62x53in)
  9. No-Lo Designs Full Underbody Skid Plate Kit (Front + Mid + Tank)
 10. Softopper Folding Canvas Truck Cap (Cab-Height)
 11. BAKFlip MX4 Flush Low-Profile Folding Tonneau Cover
 12. Thule Motion 3 XL Roof Cargo Box (84.7x35x17in)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

IN = 0.0254


def _box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
    ext = [abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)]
    center = [0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)]
    m = trimesh.creation.box(extents=ext)
    m.apply_translation(center)
    return m


def _cylinder_between(p0: np.ndarray, p1: np.ndarray, radius: float, sections: int = 16) -> trimesh.Trimesh:
    v = p1 - p0
    length = float(np.linalg.norm(v))
    if length < 1e-6:
        return trimesh.creation.icosphere(subdivisions=1, radius=radius)
    cyl = trimesh.creation.cylinder(radius=radius, height=length, sections=sections)
    z_axis = np.array([0.0, 0.0, 1.0])
    v_dir = v / length
    dot = float(np.clip(np.dot(z_axis, v_dir), -1.0, 1.0))
    if dot < -0.9999:
        R = trimesh.transformations.rotation_matrix(math.pi, [1.0, 0.0, 0.0])
    elif dot > 0.9999:
        R = np.eye(4)
    else:
        axis = np.cross(z_axis, v_dir)
        axis /= np.linalg.norm(axis)
        R = trimesh.transformations.rotation_matrix(math.acos(dot), axis)
    cyl.apply_transform(R)
    cyl.apply_translation(0.5 * (p0 + p1))
    return cyl


def _extrude_polygon_y(xz_points: list[tuple[float, float]], y0: float, y1: float) -> trimesh.Trimesh:
    pts = np.asarray(xz_points, dtype=np.float64)
    n = len(pts)
    area2 = sum(pts[i, 0] * pts[(i + 1) % n, 1] - pts[(i + 1) % n, 0] * pts[i, 1] for i in range(n))
    if area2 < 0:
        pts = pts[::-1].copy()
    v_left = np.column_stack([pts[:, 0], np.full(n, y0), pts[:, 1]])
    v_right = np.column_stack([pts[:, 0], np.full(n, y1), pts[:, 1]])
    c_left = np.array([[pts[:, 0].mean(), y0, pts[:, 1].mean()]])
    c_right = np.array([[pts[:, 0].mean(), y1, pts[:, 1].mean()]])
    verts = np.vstack([v_left, v_right, c_left, c_right])
    ic_l, ic_r = 2 * n, 2 * n + 1
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
        faces.append([ic_l, j, i])
        faces.append([ic_r, n + i, n + j])
    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    m.fix_normals()
    return m


def _extrude_polygon_z(xy_points: list[tuple[float, float]], z0: float, z1: float) -> trimesh.Trimesh:
    pts = np.asarray(xy_points, dtype=np.float64)
    n = len(pts)
    area2 = sum(pts[i, 0] * pts[(i + 1) % n, 1] - pts[(i + 1) % n, 0] * pts[i, 1] for i in range(n))
    if area2 < 0:
        pts = pts[::-1].copy()
    v_bot = np.column_stack([pts[:, 0], pts[:, 1], np.full(n, z0)])
    v_top = np.column_stack([pts[:, 0], pts[:, 1], np.full(n, z1)])
    c_bot = np.array([[pts[:, 0].mean(), pts[:, 1].mean(), z0]])
    c_top = np.array([[pts[:, 0].mean(), pts[:, 1].mean(), z1]])
    verts = np.vstack([v_bot, v_top, c_bot, c_top])
    ic_b, ic_t = 2 * n, 2 * n + 1
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
        faces.append([ic_b, j, i])
        faces.append([ic_t, n + i, n + j])
    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    m.fix_normals()
    return m


def _loft_rings(rings: list[list[list[float]]]) -> trimesh.Trimesh:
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
    i0 = len(verts)
    verts = np.vstack([verts, c0])
    for j in range(n_v):
        faces.append([i0, (j + 1) % n_v, j])
    c1 = verts[(n_u - 1) * n_v : n_u * n_v].mean(axis=0)
    i1 = len(verts)
    verts = np.vstack([verts, c1])
    b1 = (n_u - 1) * n_v
    for j in range(n_v):
        faces.append([i1, b1 + j, b1 + (j + 1) % n_v])
    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    m.fix_normals()
    return m


# ---------------------------------------------------------------------------
# 1. Honda OEM Die-Cast Running Boards (5.25in Flush, 08L33-T6Z-100)
# ---------------------------------------------------------------------------
def build_oem_running_boards() -> trimesh.Trimesh:
    """Flush factory die-cast aluminum running boards hugging the Mk2 Ridgeline rocker panel (5.25in wide)."""
    parts: list[trimesh.Trimesh] = []
    x0, x1 = 1.46, 3.52
    for side in (-1.0, 1.0):
        # Tapered aerodynamic planform hugging rocker (y_in=0.835 -> y_out=0.970, width ~5.3")
        y_in = side * 0.835
        y_out = side * 0.970
        y_tip = side * 0.895
        poly = [
            (x0, y_in),
            (x0 + 0.08, y_tip),
            (x0 + 0.16, y_out),
            (x1 - 0.16, y_out),
            (x1 - 0.08, y_tip),
            (x1, y_in),
        ]
        parts.append(_extrude_polygon_z(poly, 0.258, 0.308))
        # Subtle inner rocker weather seal skirt closing the gap to the body
        parts.append(_box(x0 + 0.04, x1 - 0.04, side * 0.815, side * 0.865, 0.285, 0.328))
        # 3 underbody pinch-weld mounting brackets per side
        for bx in (1.72, 2.48, 3.24):
            parts.append(_box(bx - 0.03, bx + 0.03, side * 0.72, side * 0.89, 0.248, 0.295))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 2. Go Rhino RB20 Running Boards (7.5in Wide Raptor-Style)
# ---------------------------------------------------------------------------
def build_gorhino_rb20_boards() -> trimesh.Trimesh:
    """Extra-wide 7.5in flat Raptor-style off-road running boards with tapered ends."""
    parts: list[trimesh.Trimesh] = []
    x0, x1 = 1.46, 3.52
    for side in (-1.0, 1.0):
        # 7.5" wide (~0.190 m) flat steel deck extending to Y=±1.035m, tapering slightly rearward
        y_in = side * 0.840
        y_out_f = side * 1.032
        y_out_r = side * 1.008
        y_tip = side * 0.925
        poly = [
            (x0, y_in),
            (x0 + 0.07, y_tip),
            (x0 + 0.14, y_out_f),
            (x1 - 0.14, y_out_r),
            (x1 - 0.07, y_tip),
            (x1, y_in),
        ]
        parts.append(_extrude_polygon_z(poly, 0.254, 0.298))
        # Folded outer lip stiffening flange
        parts.append(_box(x0 + 0.14, x1 - 0.14, side * 0.995, side * 1.028, 0.238, 0.264))
        for bx in (1.70, 2.48, 3.26):
            parts.append(_box(bx - 0.035, bx + 0.035, side * 0.72, side * 0.94, 0.238, 0.285))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 3. N-FAB Podium Hoop Drop Steps (4 Drop Hoops)
# ---------------------------------------------------------------------------
def build_nfab_podium_steps() -> trimesh.Trimesh:
    """High-tucked 3in main rail with 4 hanging 4.75in-wide lowered drop-hoop steps under cab doors."""
    parts: list[trimesh.Trimesh] = []
    x0, x1 = 1.47, 3.51
    r_main = 0.038  # 3" OD main tube tucked tight to rocker
    r_hoop = 0.020
    for side in (-1.0, 1.0):
        yc = side * 0.905
        zc = 0.305
        # High-mounted main longitudinal tube + curved end caps
        parts.append(_cylinder_between(np.array([x0 + 0.06, yc, zc]), np.array([x1 - 0.06, yc, zc]), r_main, 16))
        for ex in (x0 + 0.06, x1 - 0.06):
            parts.append(_cylinder_between(np.array([ex, yc, zc]), np.array([ex, side * 0.80, zc + 0.015]), r_main * 0.9, 14))
        # 2 drop-hoop step pockets per side (front door X~1.92, rear door X~2.96)
        for hx in (1.92, 2.96):
            hw = 0.19  # ~15" step opening width
            z_drop = 0.185  # ~4.7" lowered hoop drop below main rail!
            y_outer = side * 0.995
            # Front & rear angled hoop legs
            parts.append(_cylinder_between(np.array([hx - hw, yc, zc - 0.02]), np.array([hx - hw + 0.03, y_outer, z_drop]), r_hoop, 12))
            parts.append(_cylinder_between(np.array([hx + hw, yc, zc - 0.02]), np.array([hx + hw - 0.03, y_outer, z_drop]), r_hoop, 12))
            # Lower horizontal hoop tube + flat 4.75" wide punched step plate
            parts.append(_cylinder_between(np.array([hx - hw + 0.03, y_outer, z_drop]), np.array([hx + hw - 0.03, y_outer, z_drop]), r_hoop, 12))
            parts.append(_box(hx - hw + 0.03, hx + hw - 0.03, side * 0.875, side * 0.998, z_drop - 0.012, z_drop + 0.016))
        for bx in (1.72, 2.48, 3.24):
            parts.append(_box(bx - 0.028, bx + 0.028, side * 0.72, side * 0.90, 0.275, 0.315))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 4. Tyger Rider 3.5in Oval Nerf Bars (Pair)
# ---------------------------------------------------------------------------
def build_tyger_oval_nerf_bars() -> trimesh.Trimesh:
    """Sleek 3.5in wide x 1.8in tall elliptical oval tube nerf bars tucked high along cab."""
    parts: list[trimesh.Trimesh] = []
    x0, x1 = 1.47, 3.51
    n_seg = 16
    angles = np.linspace(0, 2 * math.pi, n_seg, endpoint=False)
    for side in (-1.0, 1.0):
        yc = side * 0.922
        zc = 0.272
        ry = 0.0445  # 3.5" wide
        rz = 0.0230  # 1.8" tall sleek oval
        rings = []
        xs = [x0, x0 + 0.09, x0 + 0.20, x1 - 0.20, x1 - 0.09, x1]
        y_shifts = [-side * 0.09, -side * 0.03, 0.0, 0.0, -side * 0.03, -side * 0.09]
        scales = [0.75, 0.95, 1.0, 1.0, 0.95, 0.75]
        for xv, ys, sc in zip(xs, y_shifts, scales):
            ring = []
            for a in angles:
                ring.append([xv, yc + ys + sc * ry * math.cos(a), zc + sc * rz * math.sin(a)])
            rings.append(ring)
        parts.append(_loft_rings(rings))
        # Dual recessed non-slip step pads on top surface
        for sx in (1.95, 2.98):
            parts.append(_box(sx - 0.22, sx + 0.22, yc - 0.036, yc + 0.036, zc + rz - 0.004, zc + rz + 0.008))
        for bx in (1.72, 2.48, 3.24):
            parts.append(_box(bx - 0.028, bx + 0.028, side * 0.72, yc, zc - 0.015, zc + 0.022))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 5. JSport Plateau 2.0 Roof Rack (60x50.5in Cab Platform)
# ---------------------------------------------------------------------------
def build_jsport_plateau_rack() -> trimesh.Trimesh:
    """JSport Plateau 2.0 modular full-cab platform rack for Mk2 Ridgeline (60in L x 50.5in W)."""
    parts: list[trimesh.Trimesh] = []
    x0, x1 = 1.86, 3.38   # 60" length over cab roof
    y_half = 0.642         # 50.5" width
    z_bot = 1.815
    z_top = 1.915          # ~5.5-6" total height above roof sheet metal
    # Left & right CNC aluminum side plates with tapered leading nose + mounting feet
    side_poly = [
        (x0, z_bot - 0.055),
        (x0 + 0.14, z_top),
        (x1, z_top),
        (x1, z_bot),
        (x0 + 0.10, z_bot - 0.035),
    ]
    for side in (-1.0, 1.0):
        yc = side * y_half
        parts.append(_extrude_polygon_y(side_poly, yc - 0.014, yc + 0.014))
        # 3 mounting feet into factory roof channels per side
        for fx in (2.06, 2.68, 3.25):
            parts.append(_box(fx - 0.045, fx + 0.045, yc - 0.022, yc + 0.022, 1.715, z_bot + 0.015))
    # Angled front aluminum wind deflector fairing (with 15mm roof clearance gap like real rack)
    fairing_poly = [
        (x0 - 0.01, z_bot - 0.052),
        (x0 + 0.02, z_bot - 0.052),
        (x0 + 0.15, z_top - 0.005),
        (x0 + 0.12, z_top - 0.005),
    ]
    parts.append(_extrude_polygon_y(fairing_poly, -y_half + 0.01, y_half - 0.01))
    # 6 transverse extruded aluminum load slats (2" x 1")
    for cx in np.linspace(x0 + 0.24, x1 - 0.08, 6):
        parts.append(_box(float(cx) - 0.026, float(cx) + 0.026, -y_half + 0.01, y_half - 0.01, z_top - 0.030, z_top - 0.004))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 6. Thule WingBar Evo Crossbars (Aero Teardrop)
# ---------------------------------------------------------------------------
def build_thule_wingbar_evo() -> trimesh.Trimesh:
    """Pair of streamlined Thule WingBar Evo teardrop airfoil crossbars (3.1in x 1.0in) on raised towers."""
    parts: list[trimesh.Trimesh] = []
    y_half = 0.655
    # NACA-inspired teardrop airfoil profile (chord 80mm, thickness 26mm)
    bar_xs = [2.16, 3.10]
    for bx in bar_xs:
        z_bar = 1.875 if bx < 2.5 else 1.868
        airfoil = [
            (bx - 0.040, z_bar),
            (bx - 0.032, z_bar + 0.011),
            (bx - 0.014, z_bar + 0.014),
            (bx + 0.015, z_bar + 0.009),
            (bx + 0.040, z_bar + 0.002),
            (bx + 0.040, z_bar - 0.004),
            (bx + 0.012, z_bar - 0.010),
            (bx - 0.016, z_bar - 0.012),
            (bx - 0.034, z_bar - 0.009),
        ]
        parts.append(_extrude_polygon_y(airfoil, -y_half, y_half))
        # Tapered Evo clamp towers anchoring to roof ditch
        for side in (-1.0, 1.0):
            yc = side * 0.585
            tower_poly = [
                (bx - 0.055, 1.720),
                (bx + 0.055, 1.720),
                (bx + 0.040, z_bar - 0.006),
                (bx - 0.040, z_bar - 0.006),
            ]
            parts.append(_extrude_polygon_y(tower_poly, yc - 0.025, yc + 0.025))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 7. Yakima LockNLoad Platform Rack (55x49in Flat Tray)
# ---------------------------------------------------------------------------
def build_yakima_locknload_platform() -> trimesh.Trimesh:
    """Yakima LockNLoad Size K (55x49in) flat aluminum perimeter-frame overland roof platform (bluff front edge)."""
    parts: list[trimesh.Trimesh] = []
    x0, x1 = 1.94, 3.34   # 55" length
    y_half = 0.622         # 49" width
    z0, z1 = 1.845, 1.895  # ~2" thick flat tray sitting ~4.5" above roof
    # Thick perimeter frame rails (front, rear, left, right — bluff front with no angled fairing!)
    parts.append(_box(x0, x0 + 0.055, -y_half, y_half, z0, z1))
    parts.append(_box(x1 - 0.055, x1, -y_half, y_half, z0, z1))
    for side in (-1.0, 1.0):
        yc = side * y_half
        parts.append(_box(x0, x1, yc - 0.045 * side if side > 0 else yc, yc if side > 0 else yc + 0.045, z0, z1))
        # 2 rugged TimberLine/LockNLoad towers per side
        for tx in (2.20, 3.08):
            parts.append(_box(tx - 0.048, tx + 0.048, side * 0.565, side * 0.615, 1.720, z0 + 0.01))
    # 7 east-west flat extruded slats
    for sx in np.linspace(x0 + 0.16, x1 - 0.16, 7):
        parts.append(_box(float(sx) - 0.032, float(sx) + 0.032, -y_half + 0.04, y_half - 0.04, z0 + 0.006, z1 - 0.006))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 8. Front Runner Slimline II Over-Bed Rack (62x53in)
# ---------------------------------------------------------------------------
def build_frontrunner_slimline_bed_rack() -> trimesh.Trimesh:
    """Front Runner Slimline II cab-height modular bed platform (62in W x 53in L) over Ridgeline bed."""
    parts: list[trimesh.Trimesh] = []
    x0, x1 = 3.60, 4.95    # 53" tray length over 5.4' bed
    y_half = 0.787          # 62" tray width
    z_rail = 1.318
    z_tray0, z_tray1 = 1.765, 1.815  # Cab-height tray top (~1.815m flush with cab roof!)
    # Perimeter tray frame
    parts.append(_box(x0, x0 + 0.050, -y_half, y_half, z_tray0, z_tray1))
    parts.append(_box(x1 - 0.050, x1, -y_half, y_half, z_tray0, z_tray1))
    for side in (-1.0, 1.0):
        yc = side * (y_half - 0.025)
        parts.append(_box(x0, x1, yc - 0.025, yc + 0.025, z_tray0, z_tray1))
        # Bed-rail track mounting channel
        parts.append(_box(x0 + 0.06, x1 - 0.06, side * 0.725, side * 0.775, z_rail - 0.015, z_rail + 0.025))
        # 2 tall heavy-duty vertical bed-rack legs per side
        for lx in (3.78, 4.77):
            parts.append(_box(lx - 0.042, lx + 0.042, side * 0.725, side * 0.775, z_rail + 0.015, z_tray0 + 0.010))
    # 7 flat modular transverse slats across tray
    for sx in np.linspace(x0 + 0.16, x1 - 0.16, 7):
        parts.append(_box(float(sx) - 0.036, float(sx) + 0.036, -y_half + 0.04, y_half - 0.04, z_tray0 + 0.008, z_tray1 - 0.006))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 9. No-Lo Designs Full Underbody Skid Plate Kit (Front + Mid + Tank)
# ---------------------------------------------------------------------------
def build_nolo_skid_plate_kit() -> trimesh.Trimesh:
    """No-Lo Designs 3/16in & 1/4in 5052 aluminum underbody armor kit (Front + Mid + Gas Tank) smoothing underbody flow."""
    parts: list[trimesh.Trimesh] = []
    # Front approach ramp + engine/oil-pan flat belly pan (X=0.22..1.38)
    front_poly = [
        (0.20, 0.300),
        (0.46, 0.218),
        (1.38, 0.218),
        (1.38, 0.242),
        (0.47, 0.242),
        (0.23, 0.318),
    ]
    parts.append(_extrude_polygon_y(front_poly, -0.44, 0.44))
    # Mid-skid driveshaft / catalytic converter flat armor pan (X=1.42..2.58)
    parts.append(_box(1.42, 2.58, -0.36, 0.36, 0.220, 0.242))
    # Gas tank skid plate on driver-center underbelly (X=2.62..3.62)
    parts.append(_box(2.62, 3.62, -0.52, 0.16, 0.222, 0.246))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 10. Softopper Folding Canvas Truck Cap (Cab-Height)
# ---------------------------------------------------------------------------
def build_softopper_canvas_cap() -> trimesh.Trimesh:
    """Classic Softopper folding canvas cab-height topper (18in above bed rails, rounded tubular bow silhouette)."""
    x_stations = [3.56, 3.64, 4.10, 4.70, 5.06, 5.14]
    z_rail = 1.318
    rings = []
    # Rounded canvas bow cross-section (14 points around perimeter)
    for xv in x_stations:
        # Slight inward taper at front & rear tailgate flap
        if xv <= 3.60:
            y_bot, y_top, z_top = 0.755, 0.625, 1.770
        elif xv >= 5.10:
            y_bot, y_top, z_top = 0.745, 0.610, 1.755
        else:
            y_bot, y_top, z_top = 0.768, 0.640, 1.792
        z_sh = z_top - 0.135
        ring = [
            [xv, -y_bot, z_rail - 0.01],
            [xv, -y_bot, z_rail + 0.14],
            [xv, -y_bot + 0.035, z_sh],
            [xv, -y_top - 0.04, z_top - 0.045],
            [xv, -y_top + 0.08, z_top - 0.008],
            [xv, 0.0, z_top],
            [xv, y_top - 0.08, z_top - 0.008],
            [xv, y_top + 0.04, z_top - 0.045],
            [xv, y_bot - 0.035, z_sh],
            [xv, y_bot, z_rail + 0.14],
            [xv, y_bot, z_rail - 0.01],
        ]
        rings.append(ring)
    return _loft_rings(rings)


# ---------------------------------------------------------------------------
# 11. BAKFlip MX4 Flush Low-Profile Folding Tonneau Cover
# ---------------------------------------------------------------------------
def build_bakflip_mx4_tonneau() -> trimesh.Trimesh:
    """BAKFlip MX4 recessed flush-in-rail matte aluminum hard folding tonneau (ultra-low 10mm profile above rails)."""
    parts: list[trimesh.Trimesh] = []
    x0, x1 = 3.558, 5.142
    y_half = 0.752   # Sits flush INSIDE the composite bed-rail outer caps
    z_rail = 1.316
    # Recessed aluminum sub-rails & continuous flush deck (only +10mm above rail lip vs +38mm on OEM cover)
    parts.append(_box(x0, x1, -y_half, y_half, z_rail - 0.022, z_rail + 0.010))
    # 4 matte-black flush panels with crisp 6mm seal seams
    plen = (x1 - x0 - 0.024) / 4.0
    for i in range(4):
        px0 = x0 + 0.004 + i * (plen + 0.006)
        parts.append(_box(px0, px0 + plen, -y_half + 0.006, y_half - 0.006, z_rail + 0.006, z_rail + 0.014))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 12. Thule Motion 3 XL Roof Cargo Box (84.7x35x17in)
# ---------------------------------------------------------------------------
def build_thule_motion3_xl() -> trimesh.Trimesh:
    """Thule Motion 3 XL sculpted tall touring roof cargo box (84.7in L x 35in W x 17in H) centered over roof."""
    # Length = 2.15m (X=2.05..4.20), Width = 0.89m (Y=±0.445), Height = 0.43m (Z=1.86..2.29)
    stations = [
        # (x, half_width, z_bot, z_top)
        (2.05, 0.14, 1.92, 1.99),
        (2.22, 0.34, 1.88, 2.14),
        (2.50, 0.435, 1.86, 2.26),
        (2.95, 0.445, 1.86, 2.29),
        (3.50, 0.440, 1.86, 2.27),
        (3.92, 0.395, 1.87, 2.19),
        (4.14, 0.27, 1.89, 2.09),
        (4.20, 0.14, 1.92, 2.01),
    ]
    rings = []
    for xv, hw, zb, zt in stations:
        zm = zb + 0.42 * (zt - zb)
        ring = [
            [xv, -hw * 0.78, zb],
            [xv, -hw, zm],
            [xv, -hw * 0.86, zt - 0.04],
            [xv, -hw * 0.42, zt],
            [xv, hw * 0.42, zt],
            [xv, hw * 0.86, zt - 0.04],
            [xv, hw, zm],
            [xv, hw * 0.78, zb],
        ]
        rings.append(ring)
    return _loft_rings(rings)


SPECS = [
    ("oem_running_boards", "Honda OEM Die-Cast Running Boards (5.25in Flush)", "other", build_oem_running_boards, "Honda OEM flush die-cast aluminum running boards (08L33-T6Z-100), 5.25in step width"),
    ("gorhino_rb20_boards", "Go Rhino RB20 Running Boards (7.5in Wide Raptor-Style)", "other", build_gorhino_rb20_boards, "Go Rhino RB20 extra-wide 7.5in flat galvanized steel Raptor-style running boards"),
    ("nfab_podium_steps", "N-FAB Podium Hoop Drop Steps (4 Drop Hoops)", "other", build_nfab_podium_steps, "N-FAB cab-length 3in tucked rail with 4 lowered 4.75in drop-hoop steps"),
    ("tyger_oval_nerf", "Tyger Rider 3.5in Oval Nerf Bars (Pair)", "other", build_tyger_oval_nerf_bars, "Tyger Rider 3.5in x 1.8in elliptical oval tube nerf bars tucked high along rocker"),
    ("jsport_plateau_rack", "JSport Plateau 2.0 Roof Rack (60x50.5in Cab Platform)", "roof_rack", build_jsport_plateau_rack, "JSport Plateau 2.0 Ridgeline full-cab modular aluminum platform roof rack w/ front fairing"),
    ("thule_wingbar_evo", "Thule WingBar Evo Crossbars (Aero Teardrop)", "roof_rack", build_thule_wingbar_evo, "Thule WingBar Evo streamlined 3.1x1.0in teardrop airfoil roof crossbars"),
    ("yakima_locknload_plat", "Yakima LockNLoad Platform Rack (55x49in Flat Tray)", "roof_rack", build_yakima_locknload_platform, "Yakima LockNLoad Size K 55x49in flat extruded aluminum roof platform (bluff front)"),
    ("frontrunner_slimline_bed", "Front Runner Slimline II Over-Bed Rack (62x53in)", "roof_rack", build_frontrunner_slimline_bed_rack, "Front Runner Slimline II cab-height 62x53in modular over-bed load platform"),
    ("nolo_skid_plate_kit", "No-Lo Designs Full Underbody Skid Plate Kit (Front+Mid+Tank)", "other", build_nolo_skid_plate_kit, "No-Lo Designs 3/16in & 1/4in aluminum full belly armor (Front + Mid + Gas Tank)"),
    ("softopper_canvas_cap", "Softopper Folding Canvas Truck Cap (Cab-Height)", "top_box", build_softopper_canvas_cap, "Softopper classic cab-height folding canvas truck topper (18in above bed rails)"),
    ("bakflip_mx4_tonneau", "BAKFlip MX4 Flush Low-Profile Folding Tonneau Cover", "other", build_bakflip_mx4_tonneau, "BAKFlip MX4 flush-in-rail matte aluminum 4-panel hard folding tonneau cover"),
    ("thule_motion3_xl", "Thule Motion 3 XL Roof Cargo Box (84.7x35x17in)", "top_box", build_thule_motion3_xl, "Thule Motion 3 XL tall sculpted touring roof cargo box (84.7x35x17in)"),
]


def generate_tier3_kit(out_dir: Path, base_transform: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "rhino_coords"
    raw_dir.mkdir(parents=True, exist_ok=True)

    inv_M = None
    if base_transform is not None:
        from cfd_studio.geometry import build_transform_matrix
        inv_M = np.linalg.inv(build_transform_matrix(base_transform))

    manifest = {}
    for slug, name, cat, fn, notes in SPECS:
        mesh = fn()
        p_canon = out_dir / f"{slug}.stl"
        mesh.export(str(p_canon))
        p_raw = None
        if inv_M is not None:
            m_raw = mesh.copy()
            m_raw.apply_transform(inv_M)
            p_raw = raw_dir / f"{slug}.stl"
            m_raw.export(str(p_raw))
        manifest[slug] = {
            "name": name,
            "category": cat,
            "notes": notes,
            "canonical_stl": str(p_canon),
            "rhino_stl": str(p_raw) if p_raw else None,
            "bounds_min": [round(float(x), 3) for x in mesh.bounds[0]],
            "bounds_max": [round(float(x), 3) for x in mesh.bounds[1]],
            "triangles": int(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight),
        }
        print(f"{slug:26s} | tris={len(mesh.faces):5d} | wt={mesh.is_watertight} | bmin={manifest[slug]['bounds_min']} bmax={manifest[slug]['bounds_max']}")
    (out_dir / "tier3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/tier3_kit")
    tf = None
    try:
        from cfd_studio.db import get_setting
        tf = get_setting("base_transform")
    except Exception:
        pass
    generate_tier3_kit(out, base_transform=tf)
