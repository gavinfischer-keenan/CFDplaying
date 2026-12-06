"""Parametric CAD generator for CampingRandy / Honda OEM / TRUKD Mk2 Ridgeline Accessories.

Generates watertight, dimensionally accurate STL parts in canonical wind-tunnel meters
and raw Base Ridgeline Rhino coordinates:
  1. Honda OEM Moonroof / Sunroof Wind Deflector Visor (08R01-TG7-102)
  2. Honda OEM Roof Basket (08L20-E09-101C: 38.5" L x 31.0" W x 9.0" H overall w/ front fairing)
  3. Honda OEM Ridgeline Bed Extender (08L26-T6Z-100): Stowed Inside Bed & Flipped Out (+16")
  4. TRUKD V2 Bed Rack for Honda Ridgeline (works w/ OEM tonneau cover):
     - 12.5" Low
     - 18.5" Mid
     - 24.5" High
     - Double-Decker V2 (12.5" lower + 24.5" upper dual-tier)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from build_ridgeline_kit import _box, _cylinder_between, _extrude_polygon_y

IN = 0.0254


def _roof_crown_z(x: float, y: float) -> float:
    """Measured Mk2 Honda Ridgeline cab roof crown surface Z(x, y) across the sunroof zone."""
    xs = np.array([1.90, 1.98, 2.06, 2.14, 2.22, 2.30, 2.38, 2.46])
    zc = np.array([1.7123, 1.7344, 1.7520, 1.7600, 1.7662, 1.7795, 1.7853, 1.7942])
    z_center = float(np.interp(x, xs, zc))
    # Gentle lateral crown drop (~11mm at |y|=0.45m)
    drop = 0.055 * (abs(y) ** 2)
    return z_center - drop


# ---------------------------------------------------------------------------
# 1. Honda OEM Sunroof / Moonroof Wind Deflector Visor (08R01-TG7-102)
# ---------------------------------------------------------------------------
def build_oem_sunroof_visor() -> trimesh.Trimesh:
    """Molded smoked acrylic Honda OEM moonroof wind deflector hugging the exact Mk2 Ridgeline roof crown."""
    y_half = 0.475         # ~37.4" wide spanning the factory moonroof opening
    x_front_ctr = 2.02     # leading rubber seal edge ahead of sunroof glass
    chord_ctr = 0.215      # ~8.5" fore/aft swept profile
    h_peak = 0.052         # ~2.05" aerodynamic visor rise over roof crown
    t_shell = 0.006        # 6 mm solid shell for crisp CFD resolution

    y_vals = np.linspace(-y_half, y_half, 33)
    rings = []
    for y in y_vals:
        ay = abs(float(y))
        u_side = ay / y_half  # 0 at center -> 1 at outer side cheek
        # Sweeps cleanly backward along outer cheeks (wrap-around OEM visor shape)
        x0 = x_front_ctr + 0.075 * (u_side ** 2.1)
        chord = chord_ctr * (1.0 - 0.30 * (u_side ** 2.0))
        # Height tapers smoothly down to the roof skin at the outer cheeks
        rise = h_peak * max(0.12, (1.0 - (u_side ** 2.4)) ** 0.55)

        prof_top = [
            (x0, _roof_crown_z(x0, y) - 0.003),
            (x0 + 0.25 * chord, _roof_crown_z(x0 + 0.25 * chord, y) + 0.45 * rise),
            (x0 + 0.62 * chord, _roof_crown_z(x0 + 0.62 * chord, y) + 0.90 * rise),
            (x0 + 1.00 * chord, _roof_crown_z(x0 + 1.00 * chord, y) + 1.00 * rise),
        ]
        prof_bot = [(px + 0.002, pz - t_shell) for px, pz in reversed(prof_top)]
        rings.append([[px, float(y), pz] for px, pz in (prof_top + prof_bot)])

    n_u, n_v = len(rings), len(rings[0])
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

    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    m.fix_normals()
    return m


# ---------------------------------------------------------------------------
# 2. Honda OEM Roof Basket (08L20-E09-101C: 38.5" L x 31.0" W x 9.0" H overall)
# ---------------------------------------------------------------------------
def build_oem_roof_basket() -> trimesh.Trimesh:
    """Genuine Honda OEM tubular steel roof basket (38.5" L x 31.0" W, ~6.5" basket wall + clamps & front fairing)."""
    parts: list[trimesh.Trimesh] = []
    L = 38.5 * IN       # 0.9779 m
    W = 31.0 * IN       # 0.7874 m
    H_wall = 6.2 * IN   # 0.1575 m basket tube-to-tube height (~9" overall incl. crossbar clamps)
    x_ctr = 2.84        # centered over Mk2 Ridgeline cab roof crossbars
    x0, x1 = x_ctr - 0.5 * L, x_ctr + 0.5 * L
    y0, y1 = -0.5 * W, 0.5 * W
    z_bot = 1.878       # sits cleanly on roof rack crossbars (1.868m + 10mm clamp)
    z_top = z_bot + H_wall
    r_tube = 0.013      # ~1.0" OD steel perimeter tubing

    # Lower & upper perimeter rectangular tube loops (with slight front taper on upper loop)
    x0_top = x0 + 0.045
    for z_loop, xf in [(z_bot, x0), (z_top, x0_top)]:
        corners = [
            np.array([xf, y0, z_loop]),
            np.array([x1, y0, z_loop]),
            np.array([x1, y1, z_loop]),
            np.array([xf, y1, z_loop]),
        ]
        for i in range(4):
            p_a, p_b = corners[i], corners[(i + 1) % 4]
            parts.append(_cylinder_between(p_a, p_b, r_tube, sections=16))
            sph = trimesh.creation.icosphere(subdivisions=2, radius=r_tube)
            sph.apply_translation(p_a)
            parts.append(sph)

    # Vertical / angled corner & side perimeter struts connecting bottom and top loops
    for side_y in (y0, y1):
        parts.append(_cylinder_between(np.array([x0, side_y, z_bot]), np.array([x0_top, side_y, z_top]), r_tube, 14))
        for xm in (x0 + 0.35 * L, x0 + 0.70 * L, x1):
            parts.append(_cylinder_between(np.array([xm, side_y, z_bot]), np.array([xm, side_y, z_top]), r_tube * 0.9, 14))
    # Rear center vertical struts
    for yr in (-0.18, 0.18):
        parts.append(_cylinder_between(np.array([x1, yr, z_bot]), np.array([x1, yr, z_top]), r_tube * 0.85, 12))

    # Longitudinal cargo floor bars (7 bars) + 3 transverse support bars
    for yf in np.linspace(y0 + 0.07, y1 - 0.07, 7):
        parts.append(_cylinder_between(np.array([x0 + 0.02, yf, z_bot]), np.array([x1 - 0.02, yf, z_bot]), 0.008, 10))
    for xf in np.linspace(x0 + 0.22 * L, x1 - 0.22 * L, 3):
        parts.append(_cylinder_between(np.array([xf, y0, z_bot - 0.006]), np.array([xf, y1, z_bot - 0.006]), 0.009, 10))

    # Solid angled Honda OEM front wind fairing plate on nose of basket
    fairing_poly = [
        (x0 - 0.015, z_bot - 0.008),
        (x0_top + 0.005, z_top + 0.006),
        (x0_top + 0.013, z_top + 0.002),
        (x0 - 0.007, z_bot - 0.012),
    ]
    parts.append(_extrude_polygon_y(fairing_poly, y0 + 0.02, y1 - 0.02))

    # 4 Crossbar mounting clamp feet
    for cx in (x0 + 0.22 * L, x1 - 0.22 * L):
        for cy in (y0 + 0.05, y1 - 0.05):
            parts.append(_box(cx - 0.032, cx + 0.032, cy - 0.024, cy + 0.024, 1.855, z_bot + 0.006))

    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 3. Honda OEM Ridgeline Bed Extender (08L26-T6Z-100: Stowed Inside vs Flipped Out +16")
# ---------------------------------------------------------------------------
def build_oem_bed_extender(flipped_out: bool = False) -> trimesh.Trimesh:
    """Honda OEM tubular aluminum U-frame bed extender:
      - flipped_out=False: stowed inward inside rear of truck bed (tailgate closed)
      - flipped_out=True:  flipped outward +16" over lowered tailgate (76" max cargo length)
    """
    parts: list[trimesh.Trimesh] = []
    half_w = 0.645          # ~50.8" outer width fitting cleanly inside Ridgeline bed walls
    z_bot = 0.960           # rests just above bed floor (0.935m)
    z_top = 1.385           # ~16.7" tall (rises ~2.5" above 1.32m bed rail lip)
    x_pivot = 5.13          # rear bed-wall snap-in pivot brackets just inside tailgate
    depth = 16.5 * IN       # 0.419 m (+16" extension)
    x_end = (x_pivot + depth) if flipped_out else (x_pivot - depth)
    r_main = 0.016          # 1.25" OD aluminum perimeter tube
    r_rib = 0.011           # 7/8" OD vertical & mid-rail tubes

    # Horizontal U-bars at bottom, mid, and top heights
    x_bend = x_pivot + (0.65 * depth if flipped_out else -0.65 * depth)
    for z_h in (z_bot, 0.5 * (z_bot + z_top), z_top):
        r = r_main if z_h in (z_bot, z_top) else r_rib
        pts = [
            np.array([x_pivot, -half_w, z_h]),
            np.array([x_bend, -half_w, z_h]),
            np.array([x_end, -half_w + 0.14, z_h]),
            np.array([x_end, half_w - 0.14, z_h]),
            np.array([x_bend, half_w, z_h]),
            np.array([x_pivot, half_w, z_h]),
        ]
        for i in range(len(pts) - 1):
            parts.append(_cylinder_between(pts[i], pts[i + 1], r, 16))
        for pt in pts[1:-1]:
            sph = trimesh.creation.icosphere(subdivisions=1, radius=r)
            sph.apply_translation(pt)
            parts.append(sph)

    # Vertical upright posts along sides and rear face
    for vx, vy in [
        (x_pivot, -half_w),
        (x_bend, -half_w),
        (x_end, -half_w + 0.14),
        (x_end, -0.22),
        (x_end, 0.22),
        (x_end, half_w - 0.14),
        (x_bend, half_w),
        (x_pivot, half_w),
    ]:
        parts.append(_cylinder_between(np.array([vx, vy, z_bot]), np.array([vx, vy, z_top]), r_rib, 14))

    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 4. TRUKD V2 Bed Rack for Honda Ridgeline (12.5", 18.5", 24.5", Double-Decker)
# ---------------------------------------------------------------------------
def build_trukd_v2_bed_rack(height_in: float = 18.5, double_decker: bool = False) -> trimesh.Trimesh:
    """TRUKD V2 modular bed rack for Mk2 Honda Ridgeline (works with OEM tri-fold tonneau cover!).
    Features:
      - Outer bed-rail clamp brackets clearing OEM bed cover (|Y|=0.805m, Z_rail=1.320m)
      - 4 angled gusseted steel upright legs (4.5" wide x 0.6" thick flanged plate profile)
      - Twin 3.0" W x 1.5" H 8020 extruded aluminum crossbars (64" wide)
      - Longitudinal side accessory/molle rail plates tying front & rear uprights together
      - Double-Decker adds a full second lower crossbar tier at 12.5" + upper tier at 24.5"!
    """
    parts: list[trimesh.Trimesh] = []
    if double_decker:
        height_in = 24.5

    z_rail = 1.320
    z_top = z_rail + height_in * IN
    bar_h = 1.5 * IN       # 38.1 mm (1.5" x 3.0" 8020 TRUKD crossbar)
    bar_w = 3.0 * IN       # 76.2 mm wide extruded aluminum bar
    y_rail = 0.805
    # TRUKD uprights angle gently inward (~2.5" on 12.5", ~3.5" on 18.5", ~4.5" on 24.5")
    inward_lean = 0.045 + 0.0025 * height_in
    y_top_leg = y_rail - inward_lean

    # Front & rear upright X positions on the 5'4" Mk2 Ridgeline bed (works w/ OEM tonneau folding clearance)
    x_front = 4.02
    x_rear = 4.96

    # Bed-rail tonneau-compatible clamp rails (both sides)
    for side in (-1.0, 1.0):
        parts.append(_box(3.84, 5.10, side * y_rail - 0.026, side * y_rail + 0.026, z_rail, z_rail + 0.026))

    # 4 Flanged gusseted TRUKD V2 upright legs (sloped inward from bed rail up to top crossbar)
    leg_w_bot = 0.125      # ~5.0" wide structural base
    leg_w_top = 0.095      # ~3.75" wide top bracket
    leg_t = 0.022          # ~0.85" flanged U-channel effective thickness

    for px in (x_front, x_rear):
        for side in (-1.0, 1.0):
            # Build sloped leg out of clean lofted quad rings from z_rail+0.024 -> z_top - bar_h
            z0 = z_rail + 0.024
            z1 = z_top - bar_h
            n_seg = 6
            rings = []
            for i in range(n_seg):
                t = i / (n_seg - 1)
                z = z0 + t * (z1 - z0)
                yc = side * (y_rail - t * inward_lean)
                hw = 0.5 * (leg_w_bot + t * (leg_w_top - leg_w_bot))
                ht = 0.5 * leg_t
                rings.append([
                    [px - hw, yc - ht, z],
                    [px + hw, yc - ht, z],
                    [px + hw, yc + ht, z],
                    [px - hw, yc + ht, z],
                ])
            n_u, n_v = len(rings), 4
            verts = np.array(rings, dtype=np.float64).reshape(-1, 3)
            faces = []
            for i in range(n_u - 1):
                for j in range(n_v):
                    jn = (j + 1) % n_v
                    a, b, c, d = i * n_v + j, (i + 1) * n_v + j, (i + 1) * n_v + jn, i * n_v + jn
                    faces.append([a, b, c])
                    faces.append([a, c, d])
            # Cap bottom & top
            faces.extend([[0, 2, 1], [0, 3, 2]])
            b_top = (n_u - 1) * n_v
            faces.extend([[b_top, b_top + 1, b_top + 2], [b_top, b_top + 2, b_top + 3]])
            leg_m = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
            leg_m.fix_normals()
            parts.append(leg_m)

    # Top crossbar tier (twin 3.0" x 1.5" 8020 bars spanning ~64" wide)
    y_bar_half = max(y_top_leg + 0.09, 0.80)
    for px in (x_front, x_rear):
        parts.append(_box(px - 0.5 * bar_w, px + 0.5 * bar_w, -y_bar_half, y_bar_half, z_top - bar_h, z_top))

    # Side longitudinal accessory / molle tie-bars connecting front & rear legs on both sides
    side_bar_zs = [z_top - bar_h - 0.055]
    if height_in >= 18.0:
        side_bar_zs.append(z_rail + 0.48 * (z_top - z_rail))
    for sz in side_bar_zs:
        frac = (sz - z_rail) / max(z_top - bar_h - z_rail, 1e-6)
        for side in (-1.0, 1.0):
            yc = side * (y_rail - frac * inward_lean)
            parts.append(_box(x_front, x_rear, yc - 0.012, yc + 0.012, sz - 0.032, sz + 0.032))

    # Double-Decker V2: add the full second lower crossbar tier at 12.5" above bed rail!
    if double_decker:
        z_low_top = z_rail + 12.5 * IN
        frac_low = (z_low_top - z_rail) / max(z_top - bar_h - z_rail, 1e-6)
        y_low_half = y_rail - frac_low * inward_lean + 0.02
        for px in (x_front, x_rear):
            parts.append(_box(px - 0.5 * bar_w, px + 0.5 * bar_w, -y_low_half, y_low_half, z_low_top - bar_h, z_low_top))

    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# 5. WildTop Soft Truck Cap w/ Integrated Load Rack (Closed vs Safari Rolled-Up)
# ---------------------------------------------------------------------------
def build_wildtop_soft_cap(safari_open: bool = False) -> trimesh.Trimesh:
    """WildTop 64" soft camper shell w/ integrated structural T-slot top rack for Mk2 Honda Ridgeline.
      - safari_open=False: canvas side panels & rear flap fully closed (aerodynamic camper shell)
      - safari_open=True:  side canvas panels rolled up into bolsters along the top rails (open safari mode)
    """
    parts: list[trimesh.Trimesh] = []
    x0 = 3.63          # just aft of cab back wall (clean 3" cab-to-bed gap)
    x1 = 5.18          # flush with rear tailgate top edge
    z_rail = 1.320     # top of Ridgeline bed rail
    z_cap_top = 1.815  # cab-height flush canopy roof
    y_bot = 0.815      # outer bed rail width
    y_top = 0.690      # cab-matching inward sidewall taper (~5" per side)
    r_corner = 0.055   # soft rounded canvas upper corners

    if not safari_open:
        # Solid watertight tapered canvas topper body (front face slightly angled, rear slightly sloped)
        stations = [
            (x0, y_bot, y_top, z_rail, z_cap_top - 0.015),
            (x0 + 0.08, y_bot, y_top, z_rail, z_cap_top),
            (x1 - 0.10, y_bot, y_top, z_rail, z_cap_top),
            (x1, y_bot, y_top - 0.02, z_rail, z_cap_top - 0.025),
        ]
        rings = []
        for x, yb, yt, zb, zt in stations:
            rings.append([
                [x, -yb, zb],
                [x, yb, zb],
                [x, yt + r_corner, zt - r_corner],
                [x, yt, zt],
                [x, -yt, zt],
                [x, -yt - r_corner, zt - r_corner],
            ])
        n_u, n_v = len(rings), 6
        verts = np.array(rings, dtype=np.float64).reshape(-1, 3)
        faces = []
        for i in range(n_u - 1):
            for j in range(n_v):
                jn = (j + 1) % n_v
                a, b, c, d = i * n_v + j, (i + 1) * n_v + j, (i + 1) * n_v + jn, i * n_v + jn
                faces.append([a, b, c])
                faces.append([a, c, d])
        # Cap front & rear faces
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
        shell = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
        shell.fix_normals()
        parts.append(shell)
    else:
        # Safari Mode: roof canvas canopy + rolled-up side canvas bolsters + exposed internal structural aluminum frame!
        parts.append(_box(x0 + 0.02, x1 - 0.04, -y_top, y_top, z_cap_top - 0.045, z_cap_top))
        # Rolled canvas side bolsters along upper left & right edges
        for side in (-1.0, 1.0):
            parts.append(_cylinder_between(
                np.array([x0 + 0.05, side * (y_top + 0.03), z_cap_top - 0.04]),
                np.array([x1 - 0.06, side * (y_top + 0.03), z_cap_top - 0.04]),
                0.052, sections=16,
            ))
            # Lower bed-rail aluminum tracks
            parts.append(_box(x0, x1, side * y_bot - 0.025, side * y_bot + 0.025, z_rail, z_rail + 0.025))
            # 3 Structural aluminum bow uprights per side
            for px in (x0 + 0.06, 0.5 * (x0 + x1), x1 - 0.08):
                parts.append(_cylinder_between(
                    np.array([px, side * y_bot, z_rail + 0.02]),
                    np.array([px, side * y_top, z_cap_top - 0.03]),
                    0.022, sections=14,
                ))
        # Front bulkhead canvas panel behind cab window
        parts.append(_box(x0, x0 + 0.025, -y_top, y_top, z_rail, z_cap_top - 0.02))

    # Integrated WildTop Structural T-Slot Overhead Rack (3 crossbars + twin longitudinal rails at Z=1.868m)
    z_rack_top = 1.868
    z_rack_bot = z_rack_top - 0.035
    y_rack = y_top - 0.04
    for side in (-1.0, 1.0):
        parts.append(_box(x0 + 0.06, x1 - 0.08, side * y_rack - 0.022, side * y_rack + 0.022, z_rack_bot, z_rack_top))
        # Standoff feet tying rack into topper structural bows
        for fx in (x0 + 0.14, 0.5 * (x0 + x1), x1 - 0.16):
            parts.append(_box(fx - 0.03, fx + 0.03, side * y_rack - 0.02, side * y_rack + 0.02, z_cap_top - 0.015, z_rack_bot + 0.005))
    for bx in (x0 + 0.14, 0.5 * (x0 + x1), x1 - 0.16):
        parts.append(_box(bx - 0.032, bx + 0.032, -y_rack, y_rack, z_rack_bot, z_rack_top))

    return trimesh.util.concatenate(parts)


def build_milesrunner_inflatable_topper() -> trimesh.Trimesh:
    """MilesRunner V2 Inflatable Drop-Stitch Bed Topper / Camper Shell for 2017-2026 Honda Ridgeline 5'4\" Bed.
    Cab-height aerodynamic profile (flush with rear cab roof at Z=1.845m), thick pillowed drop-stitch rounded
    shoulders (R~95mm), clamp-on flush bed rail base, and gently raked rear tailgate hatch — no external rack bars.
    """
    z_rail = 1.242
    z_top = 1.845   # Flush cab-height profile matching Mk2 Ridgeline roof
    x0 = 3.555      # Close behind cab rear window
    x1 = 5.155      # Tailgate top edge
    y_bot = 0.808   # Flush on Ridgeline composite bed rails
    y_top = 0.680   # Rounded drop-stitch roof shoulder half-width

    # Cross-section with smooth multi-segment rounded inflatable shoulders (12 points per station)
    def make_ring(x: float, yb: float, yt: float, zb: float, zt: float, r_sh: float = 0.095) -> list[list[float]]:
        # Trace counter-clockwise from bottom-left (-yb, zb) around bottom, right side, rounded right shoulder,
        # slight domed inflatable roof crown (+12mm), rounded left shoulder, back down left side
        crown = 0.012
        pts = [
            [x, -yb, zb],
            [x, yb, zb],
            [x, yb - 0.025, zb + 0.14],
            [x, yt + r_sh, zt - r_sh - 0.03],
        ]
        # Right rounded drop-stitch shoulder arc (4 segments)
        for ang in (0.20, 0.50, 0.80, 1.00):
            th = ang * (math.pi / 2.0)
            pts.append([
                x,
                yt + r_sh * math.cos(th),
                (zt - r_sh) + r_sh * math.sin(th) + crown * (1.0 - abs(math.cos(th))),
            ])
        # Roof centerline slight air-chamber crown
        pts.append([x, 0.0, zt + crown])
        # Left rounded drop-stitch shoulder arc (4 segments)
        for ang in (0.00, 0.20, 0.50, 0.80):
            th = (math.pi / 2.0) + ang * (math.pi / 2.0)
            pts.append([
                x,
                -yt + r_sh * math.cos(th),
                (zt - r_sh) + r_sh * math.sin(th) + crown * (1.0 - abs(math.cos(th))),
            ])
        pts.append([x, -yt - r_sh, zt - r_sh - 0.03])
        pts.append([x, -yb + 0.025, zb + 0.14])
        return pts

    # Longitudinal stations with gently rounded front nose transition & raked rear hatch
    stations = [
        (x0 + 0.00, y_bot - 0.030, y_top - 0.045, z_rail, z_top - 0.055, 0.085),
        (x0 + 0.07, y_bot - 0.004, y_top - 0.008, z_rail, z_top - 0.008, 0.095),
        (x0 + 0.24, y_bot,         y_top,         z_rail, z_top,         0.095),
        (x0 + 0.85, y_bot,         y_top,         z_rail, z_top,         0.095),
        (x1 - 0.22, y_bot - 0.004, y_top - 0.010, z_rail, z_top - 0.008, 0.095),
        (x1 - 0.07, y_bot - 0.012, y_top - 0.035, z_rail, z_top - 0.035, 0.085),
        (x1 - 0.01, y_bot - 0.025, y_top - 0.065, z_rail, z_top - 0.075, 0.070),
    ]
    rings = [make_ring(*s) for s in stations]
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
    # Cap front bulkhead & rear tailgate window panel cleanly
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

    shell = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    shell.fix_normals()
    return shell


def build_flated_mr53_topper() -> trimesh.Trimesh:
    """FLATED Air-Topper Mid-Short HR MR53 (Honda Ridgeline 5'3\" Bed — Mid-Rise Inflatable Topper).
    4-chamber drop-stitch inflatable shell with FLATED's signature sloped aerodynamic Mid-Rise roofline
    rising ~4.7\" (+0.12 m) above the Ridgeline cab roof (Z=1.965 m) for extra headroom, rounded inflatable
    shoulders, and custom flush fit on the Mk2 Ridgeline composite bed rails.
    """
    z_rail = 1.242
    z_cab = 1.845
    z_mr = 1.965    # Mid-Rise roofline (+4.7" above cab roof, ~28.5" above bed rail)
    x0 = 3.555      # Behind cab rear glass
    x1 = 5.150      # Tailgate top edge
    y_bot = 0.808
    y_top = 0.670

    def make_ring(x: float, yb: float, yt: float, zb: float, zt: float, r_sh: float = 0.085) -> list[list[float]]:
        crown = 0.010
        pts = [
            [x, -yb, zb],
            [x, yb, zb],
            [x, yb - 0.025, zb + 0.16],
            [x, yt + r_sh, zt - r_sh - 0.03],
        ]
        for ang in (0.20, 0.50, 0.80, 1.00):
            th = ang * (math.pi / 2.0)
            pts.append([
                x,
                yt + r_sh * math.cos(th),
                (zt - r_sh) + r_sh * math.sin(th) + crown * (1.0 - abs(math.cos(th))),
            ])
        pts.append([x, 0.0, zt + crown])
        for ang in (0.00, 0.20, 0.50, 0.80):
            th = (math.pi / 2.0) + ang * (math.pi / 2.0)
            pts.append([
                x,
                -yt + r_sh * math.cos(th),
                (zt - r_sh) + r_sh * math.sin(th) + crown * (1.0 - abs(math.cos(th))),
            ])
        pts.append([x, -yt - r_sh, zt - r_sh - 0.03])
        pts.append([x, -yb + 0.025, zb + 0.16])
        return pts

    # Signature FLATED Mid-Rise ramp: starts at cab height behind rear window, slopes cleanly up over 0.42m to MR height
    stations = [
        (x0 + 0.00, y_bot - 0.025, y_top - 0.030, z_rail, z_cab - 0.020, 0.080),
        (x0 + 0.08, y_bot - 0.004, y_top - 0.006, z_rail, z_cab + 0.015, 0.085),
        (x0 + 0.26, y_bot,         y_top,         z_rail, z_cab + 0.075, 0.085),
        (x0 + 0.46, y_bot,         y_top,         z_rail, z_mr,          0.085),
        (x1 - 0.22, y_bot - 0.004, y_top - 0.006, z_rail, z_mr,          0.085),
        (x1 - 0.08, y_bot - 0.014, y_top - 0.028, z_rail, z_mr - 0.025,  0.075),
        (x1 - 0.01, y_bot - 0.028, y_top - 0.055, z_rail, z_mr - 0.065,  0.065),
    ]
    rings = [make_ring(*s) for s in stations]
    n_u, n_v = len(rings), len(rings[0])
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

    shell = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    shell.fix_normals()
    return shell


def build_gaia_ridgeline_camper() -> trimesh.Trimesh:
    """GAIA Campers Pop-Up Overland Camper for 2017+ Honda Ridgeline (Closed Driving Configuration).
    - Lower custom-molded stainless/aluminum/GRP cap tracking the 64\" Ridgeline bed (Z=1.242..1.845 m)
    - Upper 90.5\" x 50.5\" closed pop-up wedge rooftop tent shell extending ~28\" over the cab roof
      with a sleek aerodynamic beveled front nose fairing and integrated T-slot roof tracks.
    """
    parts: list[trimesh.Trimesh] = []

    # 1. Lower bed cap (flush on Ridgeline composite rails, crisp chamfered aluminum/GRP overland panels)
    z_rail = 1.242
    z_cap = 1.850
    x0 = 3.550
    x1 = 5.155
    y_bot = 0.808
    y_top = 0.675

    cap_stations = [
        (x0,        y_bot - 0.010, y_top - 0.010, z_rail, z_cap),
        (x0 + 0.10, y_bot,         y_top,         z_rail, z_cap),
        (x1 - 0.14, y_bot,         y_top,         z_rail, z_cap),
        (x1,        y_bot - 0.015, y_top - 0.030, z_rail, z_cap - 0.015),
    ]
    rings = []
    for x, yb, yt, zb, zt in cap_stations:
        rings.append([
            [x, -yb, zb],
            [x, yb, zb],
            [x, yb - 0.025, zb + 0.18],
            [x, yt + 0.035, zt - 0.04],
            [x, yt, zt],
            [x, -yt, zt],
            [x, -yt - 0.035, zt - 0.04],
            [x, -yb + 0.025, zb + 0.18],
        ])
    n_u, n_v = len(rings), 8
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
    lower_cap = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    lower_cap.fix_normals()
    parts.append(lower_cap)

    # 2. Upper closed pop-up tent shell (90.5" = 2.299 m long, 50.5" = 1.283 m wide, ~7.5" = 0.19 m thick)
    #    Sits cleanly above cab roof (Z_bot = 1.885 m clearing shark-fin/roof crown) -> Z_top = 2.065 m
    #    Beveled aerodynamic nose fairing sweeps from X=2.84 m (above mid-cab) to X=5.14 m (tailgate flush)
    tent_L = 90.5 * IN  # 2.299 m
    x_rear = 5.145
    x_nose = x_rear - tent_L  # ~2.846 m (extends ~28" over rear/mid cab roof!)
    half_w_tent = 0.5 * 50.5 * IN  # 0.641 m
    z_t_bot = 1.875  # Clears Ridgeline roof crown cleanly (~25mm gap over cab) and locks into lower cap
    z_t_top = 2.065  # ~7.5" closed aluminum tent clamshell profile

    tent_poly = [
        (x_nose,        z_t_bot + 0.035),
        (x_nose + 0.24, z_t_bot),
        (x_rear,        z_t_bot),
        (x_rear,        z_t_top - 0.025),
        (x_rear - 0.06, z_t_top),
        (x_nose + 0.34, z_t_top),
        (x_nose + 0.04, z_t_bot + 0.095),
    ]
    parts.append(_extrude_polygon_y(tent_poly, -half_w_tent, half_w_tent))

    # Transition neck sealing lower cap top (Z=1.845m) into tent underside (Z=1.880m) over the bed
    parts.append(_box(x0 + 0.02, x_rear - 0.02, -half_w_tent + 0.02, half_w_tent - 0.02, z_cap - 0.015, z_t_bot + 0.015))

    # Integrated twin aluminum T-slot roof tracks on top of GAIA tent shell
    for side in (-1.0, 1.0):
        parts.append(_box(x_nose + 0.38, x_rear - 0.10, side * (half_w_tent - 0.08) - 0.022, side * (half_w_tent - 0.08) + 0.022, z_t_top - 0.005, z_t_top + 0.022))

    return trimesh.util.concatenate(parts)


def generate_campingrandy_kit(out_dir: Path, base_transform: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "rhino_coords"
    raw_dir.mkdir(parents=True, exist_ok=True)

    inv_M = None
    if base_transform is not None:
        from cfd_studio.geometry import build_transform_matrix
        inv_M = np.linalg.inv(build_transform_matrix(base_transform))

    specs = [
        ("oem_sunroof_visor", "Honda OEM Sunroof Wind Deflector Visor", "fairing", build_oem_sunroof_visor()),
        ("oem_roof_basket", "Honda OEM Roof Basket (38.5x31x9 in)", "top_box", build_oem_roof_basket()),
        ("oem_bed_extender_in", "Honda OEM Bed Extender (Stowed Inside Bed)", "other", build_oem_bed_extender(flipped_out=False)),
        ("oem_bed_extender_out", "Honda OEM Bed Extender (Flipped Out +16in)", "other", build_oem_bed_extender(flipped_out=True)),
        ("trukd_v2_12_5", "TRUKD V2 Bed Rack (12.5in Low)", "roof_rack", build_trukd_v2_bed_rack(12.5, False)),
        ("trukd_v2_18_5", "TRUKD V2 Bed Rack (18.5in Mid)", "roof_rack", build_trukd_v2_bed_rack(18.5, False)),
        ("trukd_v2_24_5", "TRUKD V2 Bed Rack (24.5in High)", "roof_rack", build_trukd_v2_bed_rack(24.5, False)),
        ("trukd_v2_double_decker", "TRUKD V2 Bed Rack (Double-Decker 12.5+24.5in)", "roof_rack", build_trukd_v2_bed_rack(24.5, True)),
        ("wildtop_cap_closed", "WildTop Soft Truck Cap (Closed w/ Top Rack)", "top_box", build_wildtop_soft_cap(safari_open=False)),
        ("wildtop_cap_safari", "WildTop Soft Truck Cap (Safari Mode — Sides Rolled Up)", "top_box", build_wildtop_soft_cap(safari_open=True)),
        ("milesrunner_v2_topper", "MilesRunner V2 Inflatable Camper Shell", "top_box", build_milesrunner_inflatable_topper()),
        ("flated_mr53_topper", "FLATED Air-Topper Mid-Short HR MR53 (Mid-Rise)", "top_box", build_flated_mr53_topper()),
        ("gaia_ridgeline_camper", "GAIA Campers Ridgeline Pop-Up Camper (Closed)", "top_box", build_gaia_ridgeline_camper()),
    ]

    manifest = {}
    for slug, name, cat, mesh in specs:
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
            "canonical_stl": str(p_canon),
            "rhino_stl": str(p_raw) if p_raw else None,
            "bounds_min": [round(float(x), 3) for x in mesh.bounds[0]],
            "bounds_max": [round(float(x), 3) for x in mesh.bounds[1]],
            "triangles": int(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight),
        }
        print(f"{slug:26s} | tris={len(mesh.faces):5d} | wt={mesh.is_watertight} | bmin={manifest[slug]['bounds_min']} bmax={manifest[slug]['bounds_max']}")

    (out_dir / "campingrandy_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/campingrandy_kit")
    tf = None
    try:
        from cfd_studio.db import get_setting
        tf = get_setting("base_transform")
    except Exception:
        pass
    generate_campingrandy_kit(out, base_transform=tf)
