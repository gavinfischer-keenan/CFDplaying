"""Parametric Tier 1 & Tier 2 Honda Ridgeline Overland & Daily-Driver Accessories.
Built in canonical wind-tunnel coordinates (nose X=0 pointing -X, wind +X, Driver -Y, Pass +Y, ground Z=0):
  1. Honda OEM Hard Tri-Fold Tonneau Cover (08Z07-T6Z-101F)
  2. Honda OEM Roof Rails & Crossbars (08L02-T6Z-100 + 08L04-T6Z-100)
  3. Low-Profile Aluminum Wedge RTT (82x50x7in) — 3 heights: 12.5" Low, 18.5" Mid, 24.5" High Cab-Over
  4. Soft-Shell Fold-Out RTT (56x48x13in Boxy Travel Cover)
  5. Hard Fiberglass Camper Shell (ARE / Leer Cab-Height Topper)
  6. Door Window Rain Guards / Vent Visors (Set of 4)
  7. Rear Hitch Cargo Carrier (60x20in) — Empty Basket & Loaded w/ Totes + Cooler
  8. Rear Hitch 2-Bike Tray Rack (w/ 2 Mountain Bikes)
  9. A-Pillar Ditch Lights (Pair of 3in LED Pods on Hood Hinge Brackets)
 10. Front 3in Tubular Bull Bar & Skid Plate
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
# 1. Honda OEM Hard Tri-Fold Tonneau Cover (08Z07-T6Z-101F)
# ---------------------------------------------------------------------------
def build_oem_hard_tonneau() -> trimesh.Trimesh:
    """Honda OEM 3-panel hard folding tonneau cover sitting flush atop the Ridgeline 64\" bed rails (Z=1.318..1.352m)."""
    parts: list[trimesh.Trimesh] = []
    x0, x1 = 3.555, 5.145
    y_half = 0.775
    z_rail = 1.316
    # Continuous sealed perimeter gasket & under-frame bridging bed-rail tops cleanly
    parts.append(_box(x0 + 0.008, x1 - 0.008, -y_half + 0.010, y_half - 0.010, z_rail - 0.020, z_rail + 0.014))
    # 3 raised OEM hard-fold textured panels with subtle 10mm hinge grooves & clean flush outer edges
    panel_len = (x1 - x0 - 0.036) / 3.0
    for idx in range(3):
        px0 = x0 + 0.008 + idx * (panel_len + 0.010)
        px1 = px0 + panel_len
        parts.append(_box(px0, px1, -y_half, y_half, z_rail + 0.010, z_rail + 0.038))
    # Front cab bulkhead seal & rear tailgate lip seal (flush with tailgate top cap)
    parts.append(_box(x0, x0 + 0.028, -y_half, y_half, z_rail, z_rail + 0.030))
    parts.append(_box(x1 - 0.028, x1, -y_half, y_half, z_rail, z_rail + 0.030))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 2. Honda OEM Roof Rails & Crossbars (08L02-T6Z-100 + 08L04-T6Z-100)
# ---------------------------------------------------------------------------
def build_oem_roof_rails_crossbars() -> trimesh.Trimesh:
    """Factory Mk2 Ridgeline longitudinal flush roof rails + 2 aerodynamic teardrop crossbars."""
    parts: list[trimesh.Trimesh] = []
    # Exact probed roof crown Z(x) at |Y|=0.605m
    rail_pts = [
        (1.94, 0.618, 1.700),
        (2.15, 0.612, 1.745),
        (2.45, 0.605, 1.778),
        (2.85, 0.602, 1.792),
        (3.15, 0.600, 1.789),
        (3.38, 0.598, 1.778),
    ]
    rail_h = 0.042
    rail_w = 0.036
    for side in (-1.0, 1.0):
        rings = []
        for idx, (x, y_abs, z_base) in enumerate(rail_pts):
            # Taper front & rear end caps smoothly into roof ditch
            h_loc = 0.012 if idx in (0, len(rail_pts) - 1) else rail_h
            yc = side * y_abs
            rings.append([
                [x, yc - 0.5 * rail_w, z_base - 0.008],
                [x, yc + 0.5 * rail_w, z_base - 0.008],
                [x, yc + 0.36 * rail_w, z_base + h_loc],
                [x, yc - 0.36 * rail_w, z_base + h_loc],
            ])
        parts.append(_loft_rings(rings))

    # 2 OEM sculpted aero wing crossbars spanning between the rails (front X=2.32, rear X=3.08)
    for cx, z_bar in [(2.32, 1.838), (3.08, 1.855)]:
        # Aero teardrop airfoil profile: 72mm chord x 26mm thick
        wing = [
            (cx - 0.036, z_bar - 0.004),
            (cx - 0.024, z_bar + 0.012),
            (cx + 0.006, z_bar + 0.013),
            (cx + 0.036, z_bar + 0.002),
            (cx + 0.036, z_bar - 0.006),
            (cx - 0.012, z_bar - 0.013),
        ]
        parts.append(_extrude_polygon_y(wing, -0.602, 0.602))
        # Clamp towers tying crossbar into longitudinal rails
        for side in (-1.0, 1.0):
            parts.append(_box(cx - 0.042, cx + 0.042, side * 0.605 - 0.025, side * 0.605 + 0.025, z_bar - 0.060, z_bar + 0.015))

    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 3. Low-Profile Aluminum Wedge RTT (iKamper BDV / Roofnest Falcon, 82x50x7in)
# ---------------------------------------------------------------------------
def build_wedge_rtt(mount_mode: str = "low") -> trimesh.Trimesh:
    """Low-profile clamshell aluminum wedge RTT (50\" W x 7.0\" H closed).
    mount_mode:
      - 'low'  (12.5\" TRUKD): 70\" compact mid-size RTT, Z_bot=1.560m -> Z_top=1.738m (tucked cleanly BELOW 1.85m cab roof!)
      - 'mid'  (18.5\" TRUKD): 70\" compact mid-size RTT, Z_bot=1.712m -> Z_top=1.890m (near cab-roof flush!)
      - 'high' (24.5\" TRUKD): 82\" full-length RTT, Z_bot=1.875m -> Z_top=2.053m (cab-over mounting flush with tailgate!)
    """
    half_w = 0.5 * 50.0 * IN  # 0.635 m
    H = 7.0 * IN      # 0.178 m

    if mount_mode == "low":
        L = 70.0 * IN   # 1.778 m (compact mid-size truck bed fit!)
        z_bot = 1.560
        x_front = 3.58
    elif mount_mode == "mid":
        L = 70.0 * IN   # 1.778 m
        z_bot = 1.712
        x_front = 3.58
    else:  # 'high' cab-over on 24.5\" rack
        L = 82.0 * IN   # 2.083 m
        z_bot = 1.875
        x_front = 3.10  # shifts forward ~19\" over rear cab roof so rear stays flush with tailgate!
    x_rear = x_front + L

    # Sleek beveled aluminum clamshell wedge profile
    poly = [
        (x_front,        z_bot + 0.025),
        (x_front + 0.18, z_bot),
        (x_rear,         z_bot),
        (x_rear,         z_bot + H - 0.020),
        (x_rear - 0.06,  z_bot + H),
        (x_front + 0.30, z_bot + H - 0.010),
        (x_front + 0.04, z_bot + 0.075),
    ]
    shell = _extrude_polygon_y(poly, -half_w, half_w)
    # Add 2 bottom aluminum extrusion mounting rails
    parts = [shell]
    for side in (-1.0, 1.0):
        parts.append(_box(x_front + 0.22, x_rear - 0.12, side * 0.44 - 0.022, side * 0.44 + 0.022, z_bot - 0.025, z_bot + 0.005))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 4. Soft-Shell Fold-Out RTT (Boxy Travel Cover, 56x48x13in)
# ---------------------------------------------------------------------------
def build_softshell_rtt() -> trimesh.Trimesh:
    """Classic boxy PVC-wrapped fold-out soft-shell rooftop tent (56\" L x 48\" W x 13\" H) on 24.5\" cab-height rack."""
    L = 56.0 * IN     # 1.422 m
    half_w = 0.5 * 48.0 * IN  # 0.610 m
    H = 13.0 * IN     # 0.330 m
    z_bot = 1.868
    x0 = 3.64
    x1 = x0 + L
    r = 0.055  # Soft PVC cover rounded edges

    poly = [
        (x0,     z_bot + r),
        (x0 + r, z_bot),
        (x1 - r, z_bot),
        (x1,     z_bot + r),
        (x1,     z_bot + H - r),
        (x1 - r, z_bot + H),
        (x0 + r, z_bot + H),
        (x0,     z_bot + H - r),
    ]
    parts = [_extrude_polygon_y(poly, -half_w, half_w)]
    # Folded aluminum telescoping ladder strapped on top (classic drag feature!)
    parts.append(_box(x0 + 0.14, x1 - 0.14, -0.22, 0.22, z_bot + H - 0.01, z_bot + H + 0.055))
    # Lower mounting channels
    for side in (-1.0, 1.0):
        parts.append(_box(x0 + 0.10, x1 - 0.10, side * 0.42 - 0.02, side * 0.42 + 0.02, z_bot - 0.022, z_bot + 0.006))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 5. Hard Fiberglass Camper Shell (ARE / Leer Cab-Height Topper)
# ---------------------------------------------------------------------------
def build_hard_fiberglass_cap() -> trimesh.Trimesh:
    """OEM-contour fiberglass cab-height truck cap (ARE V-Series / Leer 100R style) for Mk2 Ridgeline."""
    z_rail = 1.242
    z_top = 1.852   # Smoothly matches Mk2 Ridgeline rear cab crown
    x0 = 3.550      # Tight cab gap
    x1 = 5.170      # Flush to rear tailgate outer lip
    y_bot = 0.812   # Wraps cleanly over bed rail lip
    y_top = 0.648   # Smooth OEM-style inward side glass tumblehome

    def ring(x: float, yb: float, yt: float, zb: float, zt: float, r_c: float = 0.060) -> list[list[float]]:
        crown = 0.016
        return [
            [x, -yb, zb],
            [x,  yb, zb],
            [x,  yb - 0.020, zb + 0.12],
            [x,  yt + r_c,   zt - r_c - 0.01],
            [x,  yt + 0.35 * r_c, zt - 0.20 * r_c],
            [x,  yt * 0.55,  zt + crown * 0.75],
            [x,  0.0,        zt + crown],
            [x, -yt * 0.55,  zt + crown * 0.75],
            [x, -yt - 0.35 * r_c, zt - 0.20 * r_c],
            [x, -yt - r_c,   zt - r_c - 0.01],
            [x, -yb + 0.020, zb + 0.12],
        ]

    # Clean fiberglass silhouette with subtle rear raked glass hatch & tiny rear spoiler brow
    stations = [
        (x0,        y_bot - 0.010, y_top - 0.008, z_rail, z_top - 0.005, 0.055),
        (x0 + 0.12, y_bot,         y_top,         z_rail, z_top,         0.060),
        (x0 + 0.90, y_bot,         y_top,         z_rail, z_top + 0.004, 0.060),
        (x1 - 0.18, y_bot - 0.005, y_top - 0.008, z_rail, z_top - 0.004, 0.058),
        (x1 - 0.05, y_bot - 0.012, y_top - 0.028, z_rail, z_top - 0.025, 0.050),
        (x1,        y_bot - 0.020, y_top - 0.045, z_rail, z_top - 0.075, 0.042),
    ]
    return _loft_rings([ring(*s) for s in stations])


# ---------------------------------------------------------------------------
# 6. Door Window Rain Guards / Vent Visors (Honda OEM / WeatherTech, Set of 4)
# ---------------------------------------------------------------------------
def build_door_rain_guards() -> trimesh.Trimesh:
    """Contoured low-profile acrylic window vent visors hugging all 4 Ridgeline upper door frames."""
    parts: list[trimesh.Trimesh] = []
    # Exact probed side door upper window edge (x, y_surface, z_top)
    front_path = [
        (1.66, 0.770, 1.495),
        (1.85, 0.742, 1.595),
        (2.04, 0.706, 1.698),
        (2.28, 0.710, 1.716),
        (2.56, 0.715, 1.718),
    ]
    rear_path = [
        (2.63, 0.715, 1.718),
        (2.88, 0.714, 1.718),
        (3.14, 0.714, 1.716),
        (3.33, 0.708, 1.705),
    ]
    flare = 0.032   # 32mm outward aero visor flare
    drop = 0.058    # 58mm vertical coverage over upper glass
    thick = 0.006   # 6mm CFD-resolvable shell thickness

    for side in (-1.0, 1.0):
        for path in (front_path, rear_path):
            rings = []
            for idx, (x, y_s, z_t) in enumerate(path):
                f_loc = 0.010 if idx == 0 else flare
                d_loc = 0.028 if idx == 0 else drop
                y_in = side * (y_s - 0.006)
                y_out = side * (y_s + f_loc)
                y_out_in = side * (y_s + max(0.002, f_loc - thick))
                # Curved downward-flared visor cross-section
                pts = [
                    [x, y_in,     z_t + 0.004],
                    [x, y_out,    z_t - 0.012],
                    [x, y_out,    z_t - d_loc],
                    [x, y_out_in, z_t - d_loc],
                    [x, y_out_in, z_t - 0.018],
                    [x, y_in,     z_t - 0.004],
                ]
                if side < 0:
                    pts = pts[::-1]
                rings.append(pts)
            parts.append(_loft_rings(rings))

    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 7. Rear Hitch Cargo Carrier (60x20in Steel Basket — Empty vs Loaded)
# ---------------------------------------------------------------------------
def build_hitch_cargo_carrier(loaded: bool = False) -> trimesh.Trimesh:
    """60\" W x 20\" D steel hitch cargo basket plugged into OEM 2\" receiver at Z=0.504m."""
    parts: list[trimesh.Trimesh] = []
    z_shank = 0.504
    # 2\" receiver shank & rise elbow clearing rear bumper (bumper outer X=5.278m)
    parts.append(_box(5.12, 5.44, -0.028, 0.028, z_shank - 0.028, z_shank + 0.028))
    parts.append(_box(5.38, 5.46, -0.028, 0.028, z_shank - 0.025, z_shank + 0.085))
    # Main steel center spine under basket
    x0, x1 = 5.38, 5.38 + 20.0 * IN   # 5.38..5.888m
    y_half = 0.5 * 60.0 * IN          # 0.762m
    z_floor = z_shank + 0.055         # 0.559m (good departure angle!)
    z_rail = z_floor + 5.5 * IN       # 5.5\" perimeter rail -> Z=0.699m

    parts.append(_box(x0, x1, -0.032, 0.032, z_floor - 0.032, z_floor))
    # Basket perforated floor pan + 4 perimeter side walls
    parts.append(_box(x0, x1, -y_half, y_half, z_floor, z_floor + 0.022))
    # Perimeter tubular top rail & corner posts
    r_rail = 0.014
    corners = [
        (x0, -y_half), (x1, -y_half), (x1, y_half), (x0, y_half)
    ]
    for i in range(4):
        ax, ay = corners[i]
        bx, by = corners[(i + 1) % 4]
        parts.append(_cylinder_between(np.array([ax, ay, z_rail]), np.array([bx, by, z_rail]), r_rail, 12))
        parts.append(_cylinder_between(np.array([ax, ay, z_floor + 0.01]), np.array([ax, ay, z_rail]), r_rail, 12))
    # Mid-span vertical balusters
    for vy in (-0.42, 0.0, 0.42):
        for vx in (x0, x1):
            parts.append(_cylinder_between(np.array([vx, vy, z_floor + 0.01]), np.array([vx, vy, z_rail]), 0.010, 10))

    if loaded:
        # 2 rugged 27-gal camp storage totes (left + center) + 45-qt rotomolded cooler (right)
        parts.append(_box(x0 + 0.03, x1 - 0.03, -y_half + 0.04, -0.26, z_floor + 0.022, z_floor + 0.385))
        parts.append(_box(x0 + 0.03, x1 - 0.03, -0.22, 0.22, z_floor + 0.022, z_floor + 0.385))
        parts.append(_box(x0 + 0.04, x1 - 0.04, 0.26, y_half - 0.04, z_floor + 0.022, z_floor + 0.440))

    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 8. Rear Hitch 2-Bike Tray Rack (1UP / Kuat Style w/ 2 Mountain Bikes)
# ---------------------------------------------------------------------------
def build_hitch_2bike_rack() -> trimesh.Trimesh:
    """Platform 2-bike hitch rack carrying 2 full-size 29\" mountain bikes behind the Ridgeline tailgate."""
    parts: list[trimesh.Trimesh] = []
    z_shank = 0.504
    # Receiver hitch stinger & angled spine
    parts.append(_box(5.12, 5.42, -0.028, 0.028, z_shank - 0.028, z_shank + 0.028))
    parts.append(_cylinder_between(np.array([5.38, 0.0, z_shank]), np.array([6.02, 0.0, z_shank + 0.12]), 0.030, 12))

    # 2 aluminum wheel trays + 2 realistic mountain bikes (staggered slightly in Y so handlebars clear)
    bike_specs = [
        (5.56, z_shank + 0.08, -0.06, 1.0),   # Inner bike
        (5.92, z_shank + 0.14, +0.06, -1.0),  # Outer bike (reversed orientation)
    ]
    for bx, z_tray, y_shift, facing in bike_specs:
        # Wheel tray channel
        parts.append(_box(bx - 0.045, bx + 0.045, -0.74 + y_shift, 0.74 + y_shift, z_tray - 0.025, z_tray + 0.020))
        # Tire radius ~0.35m (27.5\"/29\" MTB tire), wheelbase ~1.14m along Y!
        r_whl = 0.345
        y_w1 = -0.57 + y_shift
        y_w2 = +0.57 + y_shift
        z_hub = z_tray + r_whl + 0.015

        # Front & Rear MTB Tires (torus-like segmented rings + central disc hub)
        for wy in (y_w1, y_w2):
            n_seg = 20
            r_tube = 0.028  # 2.2\" MTB knobby tire
            for k in range(n_seg):
                a0 = 2.0 * math.pi * k / n_seg
                a1 = 2.0 * math.pi * (k + 1) / n_seg
                p0 = np.array([bx, wy + (r_whl - r_tube) * math.cos(a0), z_hub + (r_whl - r_tube) * math.sin(a0)])
                p1 = np.array([bx, wy + (r_whl - r_tube) * math.cos(a1), z_hub + (r_whl - r_tube) * math.sin(a1)])
                parts.append(_cylinder_between(p0, p1, r_tube, 8))
            # Hub & 4 structural spoke-blade crossbars (solid enough for CFD wake)
            for ang in (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0):
                p0 = np.array([bx, wy - (r_whl - 0.03) * math.cos(ang), z_hub - (r_whl - 0.03) * math.sin(ang)])
                p1 = np.array([bx, wy + (r_whl - 0.03) * math.cos(ang), z_hub + (r_whl - 0.03) * math.sin(ang)])
                parts.append(_cylinder_between(p0, p1, 0.008, 6))

        # Bike diamond frame, fork, saddle, and wide MTB handlebars (760mm wide!)
        y_front = y_w2 if facing > 0 else y_w1
        y_rear = y_w1 if facing > 0 else y_w2
        p_bb = np.array([bx, y_shift - 0.08 * facing, z_hub - 0.04])
        p_seat = np.array([bx, y_shift - 0.22 * facing, z_hub + 0.42])
        p_head = np.array([bx, y_front - 0.14 * facing, z_hub + 0.46])
        p_stem = np.array([bx, y_front - 0.12 * facing, z_hub + 0.56])
        p_wh_f = np.array([bx, y_front, z_hub])
        p_wh_r = np.array([bx, y_rear, z_hub])

        for a, b, rad in [
            (p_bb, p_seat, 0.020),
            (p_bb, p_head, 0.024),
            (p_seat, p_head, 0.019),
            (p_bb, p_wh_r, 0.015),
            (p_seat, p_wh_r, 0.014),
            (p_head, p_wh_f, 0.020),
            (p_head, p_stem, 0.018),
        ]:
            parts.append(_cylinder_between(a, b, rad, 10))
        # Wide MTB handlebars (protruding in X by ±0.36m — major aero wake contributor!)
        parts.append(_cylinder_between(p_stem + np.array([-0.16, 0.0, 0.02]), p_stem + np.array([0.16, 0.0, 0.02]), 0.016, 10))
        # Saddle
        parts.append(_box(bx - 0.065, bx + 0.065, p_seat[1] - 0.12, p_seat[1] + 0.12, p_seat[2] + 0.06, p_seat[2] + 0.11))

    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 9. A-Pillar Ditch Lights (Pair of 3in LED Cube Pods on Hood-Hinge Brackets)
# ---------------------------------------------------------------------------
def build_apillar_ditch_lights() -> trimesh.Trimesh:
    """Pair of 3.2\" square overland LED ditch light pods mounted at the hood-cowl/A-pillar base."""
    parts: list[trimesh.Trimesh] = []
    # Positioned cleanly on hood-hinge cowl bracket at X=1.42m, |Y|=0.78m, Z=1.29..1.38m
    for side in (-1.0, 1.0):
        yc = side * 0.79
        # Steel L-bracket coming out of hood-cowl gap
        parts.append(_box(1.37, 1.46, yc - 0.022, yc + 0.022, 1.245, 1.298))
        # U-yoke mount
        parts.append(_box(1.38, 1.44, yc - 0.044, yc + 0.044, 1.294, 1.312))
        # 3.2\" x 3.2\" x 2.8\" LED pod housing (angled slightly outward ~12 deg like real ditch lights)
        pod = trimesh.creation.box(extents=[0.072, 0.084, 0.082])
        R = trimesh.transformations.rotation_matrix(math.radians(side * 12.0), [0, 0, 1])
        pod.apply_transform(R)
        pod.apply_translation([1.41, yc, 1.350])
        parts.append(pod)
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 10. Front 3in Tubular Bull Bar & Angled Skid Plate
# ---------------------------------------------------------------------------
def build_front_bull_bar() -> trimesh.Trimesh:
    """3\" OD tubular overland front bull bar with integrated lower skid plate for Mk2 Ridgeline."""
    parts: list[trimesh.Trimesh] = []
    r_tube = 0.038  # 3\" OD heavy-duty steel tubing
    # Lower mounting brackets tying cleanly into front bumper subframe (X=0.05..0.28, Z=0.27)
    for side in (-1.0, 1.0):
        parts.append(_box(0.02, 0.28, side * 0.34 - 0.025, side * 0.34 + 0.025, 0.245, 0.305))
        # Side uprights sweeping forward & up ahead of nose (nose X=0.002 at Z=0.55)
        p_bot = np.array([-0.06, side * 0.42, 0.29])
        p_mid = np.array([-0.14, side * 0.44, 0.56])
        p_top = np.array([-0.11, side * 0.37, 0.78])
        parts.append(_cylinder_between(np.array([0.04, side * 0.34, 0.275]), p_bot, r_tube * 0.85, 14))
        parts.append(_cylinder_between(p_bot, p_mid, r_tube, 16))
        parts.append(_cylinder_between(p_mid, p_top, r_tube, 16))
        # Rounded corner spheres to keep tube elbows watertight & smooth
        for pt in (p_bot, p_mid, p_top):
            sph = trimesh.creation.icosphere(subdivisions=2, radius=r_tube)
            sph.apply_translation(pt)
            parts.append(sph)

    # Top crossbar & lower crossbar connecting left and right uprights
    parts.append(_cylinder_between(np.array([-0.11, -0.37, 0.78]), np.array([-0.11, 0.37, 0.78]), r_tube, 16))
    parts.append(_cylinder_between(np.array([-0.06, -0.42, 0.29]), np.array([-0.06, 0.42, 0.29]), r_tube * 0.88, 16))
    # Angled brushed aluminum lower skid plate (between lower bar and mid-bumper height)
    skid_poly = [
        (-0.08, 0.29),
        (-0.03, 0.28),
        (-0.10, 0.53),
        (-0.14, 0.53),
    ]
    parts.append(_extrude_polygon_y(skid_poly, -0.36, 0.36))
    return trimesh.util.concatenate(parts)


SPECS = [
    ("oem_hard_tonneau", "Honda OEM Hard Tri-Fold Tonneau Cover", "other", build_oem_hard_tonneau, "Honda OEM 3-panel hard folding tonneau cover (08Z07-T6Z-101F) flush on Mk2 Ridgeline bed"),
    ("oem_roof_rails_crossbars", "Honda OEM Roof Rails & Crossbars (Pair)", "roof_rack", build_oem_roof_rails_crossbars, "Factory Mk2 Ridgeline longitudinal roof rails + 2 aero crossbars"),
    ("wedge_rtt_low", "Aluminum Wedge RTT (82x50x7in — 12.5in Low Rack)", "top_box", lambda: build_wedge_rtt("low"), "Low-profile aluminum wedge rooftop tent mounted low behind cab on 12.5in TRUKD rack"),
    ("wedge_rtt_mid", "Aluminum Wedge RTT (82x50x7in — 18.5in Mid Rack)", "top_box", lambda: build_wedge_rtt("mid"), "Low-profile aluminum wedge rooftop tent mounted at mid cab-flush height on 18.5in TRUKD rack"),
    ("wedge_rtt_high", "Aluminum Wedge RTT (82x50x7in — 24.5in High Cab-Over)", "top_box", lambda: build_wedge_rtt("high"), "Low-profile aluminum wedge rooftop tent mounted cab-over on 24.5in TRUKD rack"),
    ("softshell_rtt_high", "Soft-Shell Fold-Out RTT (56x48x13in Boxy Cover)", "top_box", build_softshell_rtt, "Boxy PVC-wrapped fold-out soft-shell rooftop tent mounted at cab-height over bed"),
    ("hard_fiberglass_cap", "Hard Fiberglass Camper Shell (ARE / Leer Cab-Height)", "top_box", build_hard_fiberglass_cap, "Flush OEM-contour fiberglass cab-height truck topper for Mk2 Ridgeline 5ft4in bed"),
    ("door_rain_guards", "Door Window Rain Guards / Vent Visors (Set of 4)", "fairing", build_door_rain_guards, "Set of 4 contoured acrylic door window deflectors along upper door frames"),
    ("hitch_cargo_empty", "Rear Hitch Cargo Carrier (60x20in — Empty Basket)", "other", lambda: build_hitch_cargo_carrier(False), "60x20in steel hitch cargo basket mounted in OEM 2in hitch receiver"),
    ("hitch_cargo_loaded", "Rear Hitch Cargo Carrier (60x20in — Loaded Totes & Cooler)", "other", lambda: build_hitch_cargo_carrier(True), "60x20in hitch cargo carrier loaded with 2 storage totes & 45-qt cooler"),
    ("hitch_bike_rack_2bikes", "Rear Hitch 2-Bike Tray Rack (w/ 2 Mountain Bikes)", "other", build_hitch_2bike_rack, "Platform 2-bike hitch tray rack carrying 2 mountain bikes behind tailgate"),
    ("apillar_ditch_lights", "A-Pillar Ditch Lights (Pair of 3in LED Pods)", "other", build_apillar_ditch_lights, "Pair of 3in square overland LED ditch light pods on hood-hinge cowl brackets"),
    ("front_bull_bar_skid", "Front 3in Bull Bar & Skid Plate", "other", build_front_bull_bar, "3in tubular steel front overland bull bar with angled lower skid plate"),
]


def generate_tier2_kit(out_dir: Path, base_transform: dict[str, Any] | None = None) -> dict[str, Any]:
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
    (out_dir / "tier2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/tier2_kit")
    tf = None
    try:
        from cfd_studio.db import get_setting
        tf = get_setting("base_transform")
    except Exception:
        pass
    generate_tier2_kit(out, base_transform=tf)
