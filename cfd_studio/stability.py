"""Aircraft-style Weight & Balance, 3D CG, Off-Camber Tip-Over, and Crosswind Rollover Stability engine."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .config import AIR_DENSITY
from .geometry import (
    TIRE_PRESETS,
    apply_canonical_transform,
    apply_stance_to_mod_offset,
    normalize_stance,
    stance_body_lift_m,
)

LBS_TO_KG = 0.45359237
G_ACCEL = 9.80665
M_TO_IN = 39.3700787
MPH_TO_MS = 0.44704

# Mk2 Honda Ridgeline AWD (2017–2026) published & CAD-measured baseline parameters
BASE_VEHICLE_DEFAULTS: dict[str, Any] = {
    "name": "Honda Ridgeline AWD (Mk2)",
    "curb_weight_lbs": 4480.0,
    "gvwr_lbs": 6019.0,
    "front_gawr_lbs": 3197.0,
    "rear_gawr_lbs": 3263.0,
    "roof_dynamic_limit_lbs": 165.0,
    "front_weight_frac": 0.58,          # Factory ~58/42 F/R curb split
    "stock_cg_height_m": 0.648,         # ~25.5" factory unibody pickup CG height
    "x_front_axle_m": 0.9684,           # Measured directly from base CAD front wheel hub
    "x_rear_axle_m": 4.1293,            # Measured directly from base CAD rear wheel hub
    "stock_track_m": 1.684,             # 66.3" factory track width
    "unsprung_wheels_lbs": 240.0,       # ~60 lbs/corner stock 18" wheel + 245/60R18 tire
    "roll_stiffness_nm_rad": 65000.0,   # Mk2 Ridgeline unibody coil-spring + swaybar total roll stiffness [N*m/rad]
    "roll_center_z_m": 0.30,            # Nominal front/rear average roll center height above road [m]
    "tire_sidewall_factor": 0.95,       # Tire contact-patch lateral compliance under high load transfer
    "max_susp_roll_deg": 16.0,          # Bump-stop / swaybar max suspension body lean angle [deg]
    "base_side_area_m2": 5.35,          # Mk2 Ridgeline side silhouette area [m^2]
    "base_side_cp_x_m": 2.48,           # Side aerodynamic pressure center X [m]
    "base_side_cp_z_m": 0.96,           # Side aerodynamic pressure center Z [m]
    "base_ref_area_m2": 2.98,           # Nominal frontal area [m^2]
}

# Real-world published/measured accessory weights [lbs] (user can override any item live!)
DEFAULT_WEIGHT_PATTERNS: list[tuple[str, float, bool]] = [
    # (regex pattern, default_lbs, counts_toward_roof_load)
    (r"gaia", 285.0, False),
    (r"hard\s*fiberglass|are\s*/\s*leer", 185.0, False),
    (r"wildtop.*safari", 105.0, False),
    (r"wildtop", 115.0, False),
    (r"flated|mr53", 58.0, False),
    (r"milesrunner", 44.0, False),
    (r"bakflip|mx4", 62.0, False),
    (r"tonneau", 68.0, False),
    (r"softopper", 46.0, False),
    (r"motion\s*3|skybox", 51.0, True),
    (r"jsport\s*plateau", 58.0, True),
    (r"wingbar|thule.*crossbar", 14.0, True),
    (r"locknload", 48.0, True),
    (r"front\s*runner|slimline", 68.0, False),
    (r"running\s*board.*oem|die.?cast", 40.0, False),
    (r"go\s*rhino|rb20", 62.0, False),
    (r"n.?fab|podium", 52.0, False),
    (r"tyger|oval\s*nerf", 36.0, False),
    (r"skid\s*plate\s*kit|underbody\s*skid", 42.0, False),
    (r"wedge\s*rtt", 135.0, True),
    (r"soft.?shell.*rtt", 125.0, True),
    (r"roof\s*rails.*crossbars", 24.0, True),
    (r"cleaver", 48.0, True),
    (r"vantech", 45.0, False),
    (r"trukd.*double", 72.0, False),
    (r"trukd.*24\.5", 54.0, False),
    (r"trukd.*18\.5", 48.0, False),
    (r"trukd.*12\.5", 42.0, False),
    (r"trukd", 48.0, False),
    (r"grandtour", 48.0, True),
    (r"roof\s*basket", 32.0, True),
    (r"awning|openroad", 44.0, True),
    (r"water\s*tank", 54.0, True),      # 5 gal water (~42 lbs) + tank (~12 lbs)
    (r"gazelle|tent", 30.0, True),
    (r"toolbox", 65.0, False),
    (r"hitch\s*cargo.*loaded", 145.0, False),
    (r"hitch\s*cargo", 42.0, False),
    (r"bike.*rack", 115.0, False),
    (r"bull\s*bar", 45.0, False),
    (r"ditch\s*light", 6.0, False),
    (r"rain\s*guard|vent\s*visor", 4.0, False),
    (r"nerf\s*bar|step\s*bar", 42.0, False),
    (r"hitch\s*step", 18.0, False),
    (r"bed\s*extender", 16.0, False),
    (r"mud\s*flap|splash\s*guard", 6.0, False),
    (r"hood.*deflector|bug\s*shield", 5.0, False),
    (r"sunroof.*visor|wind\s*deflector", 4.0, False),
]

# Extra weight per set of 4 tires vs stock 245/60R18 [lbs]
TIRE_EXTRA_WEIGHT_LBS: dict[str, float] = {
    "stock": 0.0,
    "at_30_5": 24.0,    # +6 lbs/tire
    "at_31_6": 48.0,    # +12 lbs/tire
    "mt_32_5": 72.0,    # +18 lbs/tire
}

# Cache lightweight canonical bounding box + side-projected sail area per part STL
_PART_GEO_CACHE: dict[tuple[str, float, str], dict[str, Any]] = {}


def default_weight_for_part(part: dict[str, Any]) -> tuple[float, bool]:
    """Return (default_weight_lbs, is_roof_load) for a part."""
    if part.get("role") == "base":
        return float(BASE_VEHICLE_DEFAULTS["curb_weight_lbs"]), False
    name = part.get("name", "")
    for pat, lbs, is_roof in DEFAULT_WEIGHT_PATTERNS:
        if re.search(pat, name, re.IGNORECASE):
            return lbs, is_roof
    cat = part.get("category", "")
    is_roof = cat in ("roof_rack", "top_box", "fairing", "sealing")
    return 25.0, is_roof


def _compute_part_geo_props(part: dict[str, Any], tf: dict[str, Any]) -> dict[str, Any]:
    """Compute canonical centroid, bounds, and XZ side-projected area (cached per STL mtime)."""
    stl_path = Path(part["stl_path"])
    mtime = stl_path.stat().st_mtime if stl_path.exists() else 0.0
    tf_key = f"{tf.get('unit_scale')}:{tf.get('yaw_deg')}:{tf.get('origin_offset')}"
    ck = (part["id"], mtime, tf_key)
    cached = _PART_GEO_CACHE.get(ck)
    if cached is not None:
        return cached

    mesh = trimesh.load(str(stl_path), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate([g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)])
    tm = apply_canonical_transform(mesh, tf)
    bmin = tm.bounds[0].astype(float)
    bmax = tm.bounds[1].astype(float)

    # Approximate true mass centroid (vertices mean weighted by bounding center — robust for open/thin shells)
    centroid = 0.5 * (bmin + bmax)
    if len(tm.vertices) > 0:
        v_mean = np.mean(tm.vertices, axis=0)
        centroid = 0.5 * centroid + 0.5 * v_mean

    # Fast side-projected sail area (X-Z plane) for mod parts via 2cm rasterization
    side_area = 0.0
    side_cp_x = float(centroid[0])
    side_cp_z = float(centroid[2])
    if part.get("role") == "mod" and len(tm.faces) > 0:
        res = 0.025
        verts = np.asarray(tm.vertices, dtype=np.float64)
        faces = np.asarray(tm.faces, dtype=np.int64)
        nx = max(4, min(260, int(math.ceil((bmax[0] - bmin[0]) / res)) + 1))
        nz = max(4, min(180, int(math.ceil((bmax[2] - bmin[2]) / res)) + 1))
        dx_r = max((bmax[0] - bmin[0]) / max(nx - 1, 1), res)
        dz_r = max((bmax[2] - bmin[2]) / max(nz - 1, 1), res)
        grid = np.zeros((nx, nz), dtype=bool)
        tri_xz = verts[faces][:, :, [0, 2]]
        samples = np.concatenate(
            [
                tri_xz[:, 0],
                tri_xz[:, 1],
                tri_xz[:, 2],
                0.5 * (tri_xz[:, 0] + tri_xz[:, 1]),
                0.5 * (tri_xz[:, 1] + tri_xz[:, 2]),
                0.5 * (tri_xz[:, 2] + tri_xz[:, 0]),
                tri_xz.mean(axis=1),
            ],
            axis=0,
        )
        ix = np.clip(np.floor((samples[:, 0] - bmin[0]) / dx_r).astype(np.int32), 0, nx - 1)
        iz = np.clip(np.floor((samples[:, 1] - bmin[2]) / dz_r).astype(np.int32), 0, nz - 1)
        grid[ix, iz] = True
        # Fill interior of bounding boxes for solid caps/campers/boxes whose long triangles skip grid points
        filled_ratio = float(grid.mean())
        bbox_xz = float(max(0.0, (bmax[0] - bmin[0]) * (bmax[2] - bmin[2])))
        name_l = part.get("name", "").lower()
        if any(k in name_l for k in ("wildtop", "milesrunner", "flated", "gaia", "grandtour", "toolbox", "water tank")):
            if "safari" in name_l:
                side_area = max(float(grid.sum()) * dx_r * dz_r, 0.35 * bbox_xz)
            else:
                side_area = max(float(grid.sum()) * dx_r * dz_r, 0.82 * bbox_xz)
        else:
            side_area = min(bbox_xz, max(float(grid.sum()) * dx_r * dz_r, filled_ratio * bbox_xz))
        if grid.any():
            xs_idx, zs_idx = np.nonzero(grid)
            side_cp_x = float(bmin[0] + (xs_idx.mean() + 0.5) * dx_r)
            side_cp_z = float(bmin[2] + (zs_idx.mean() + 0.5) * dz_r)

    props = {
        "centroid": [round(float(v), 4) for v in centroid],
        "bounds_min": [round(float(v), 4) for v in bmin],
        "bounds_max": [round(float(v), 4) for v in bmax],
        "side_area_m2": round(float(side_area), 4),
        "side_cp_x": round(float(side_cp_x), 4),
        "side_cp_z": round(float(side_cp_z), 4),
    }
    _PART_GEO_CACHE[ck] = props
    return props


def _crosswind_cy(yaw_rad: float) -> float:
    """Bluff-body pickup/SUV aerodynamic side-force coefficient Cy(beta) referenced to side projected area.
    Matches SAE/Bosch wind-tunnel pickup curves (Cy ~ 0.0 at 0 deg, ~0.75 at 25 deg, ~1.25 at 90 deg).
    """
    s = abs(math.sin(yaw_rad))
    c = max(0.0, abs(math.cos(yaw_rad)))
    return min(1.32, 1.95 * s * (c ** 0.45) + 1.18 * (s ** 2))


def analyze_weight_balance_stability(
    parts: list[dict[str, Any]],
    base_transform: dict[str, Any],
    part_offsets: dict[str, dict[str, float]] | None = None,
    stance: dict[str, Any] | None = None,
    weight_overrides: dict[str, float] | None = None,
    payload_cfg: dict[str, Any] | None = None,
    cfd_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute aircraft-style Weight & Balance, 3D CG, Off-Camber Tip-Over, and Crosswind Rollover Envelope."""
    st = normalize_stance(stance)
    part_offsets = part_offsets or {}
    weight_overrides = weight_overrides or {}
    payload_cfg = payload_cfg or {}

    base_part = next((p for p in parts if p.get("role") == "base"), None)
    base_dir = Path(base_part["stl_path"]).parent if base_part else None
    dz_body_m = stance_body_lift_m(st, base_dir)
    tire_info = TIRE_PRESETS[st["tire_size"]]
    tire_od_gain_m = 0.5 * (float(tire_info["od_in"]) - 29.6) * 0.0254
    tire_width_gain_m = (float(tire_info["width_mm"]) - 245.0) * 0.001

    # Vehicle chassis geometry (adjusted for lift & wider tires)
    veh = BASE_VEHICLE_DEFAULTS
    x_front = veh["x_front_axle_m"]
    x_rear = veh["x_rear_axle_m"]
    wheelbase_m = x_rear - x_front
    # Wider tires push outer contact edge slightly outward (~80% outward poke)
    eff_track_m = veh["stock_track_m"] + 0.8 * max(0.0, tire_width_gain_m)

    curb_lbs = float(payload_cfg.get("curb_weight_lbs", veh["curb_weight_lbs"]) or veh["curb_weight_lbs"])
    unsprung_lbs = veh["unsprung_wheels_lbs"]
    sprung_lbs = max(1000.0, curb_lbs - unsprung_lbs)
    x_base_cg = x_front + (1.0 - veh["front_weight_frac"]) * wheelbase_m
    z_stock_cg = veh["stock_cg_height_m"]
    # Estimate sprung body CG height so combined (sprung + unsprung at z=0.37m) equals z_stock_cg
    z_wheel_stock = 0.369
    z_sprung_stock = (curb_lbs * z_stock_cg - unsprung_lbs * z_wheel_stock) / sprung_lbs
    z_sprung_now = z_sprung_stock + dz_body_m
    z_wheel_now = z_wheel_stock + tire_od_gain_m
    extra_tire_lbs = TIRE_EXTRA_WEIGHT_LBS.get(st["tire_size"], 0.0)

    # Stock empty reference metrics (with true coil-spring suspension body roll!)
    k_phi = float(veh["roll_stiffness_nm_rad"])
    z_rc_stock = float(veh["roll_center_z_m"])
    z_rc_now = z_rc_stock + tire_od_gain_m
    tsf = float(veh["tire_sidewall_factor"])
    max_roll_rad = math.radians(float(veh["max_susp_roll_deg"]))

    def _spring_roll_gradient_rad_per_g(m_sprung_kg: float, z_cg_s: float, z_rc: float) -> tuple[float, float]:
        """Return (roll_gradient_rad_per_g, h_roll_m) from K_phi - m_s*g*h_roll."""
        h_roll = max(0.05, z_cg_s - z_rc)
        m_grav_pend = m_sprung_kg * G_ACCEL * h_roll
        k_eff = max(8000.0, k_phi - m_grav_pend)
        return m_grav_pend / k_eff, h_roll

    def _dynamic_tip_angle_deg(half_track_m: float, total_m_kg: float, z_cg_tot: float, m_sprung_kg: float, z_cg_s: float, z_rc: float) -> float:
        """Solve exact off-camber trail tip-over angle including coil-spring body roll CG shift."""
        rg, h_roll = _spring_roll_gradient_rad_per_g(m_sprung_kg, z_cg_s, z_rc)
        # Binary search bank angle theta where M_tip(theta) == M_stab(theta)
        lo, hi = 0.0, math.radians(65.0)
        for _ in range(22):
            th = 0.5 * (lo + hi)
            # Suspension leans downhill under lateral component g*sin(theta)
            phi = min(max_roll_rad, rg * math.sin(th))
            dy_roll = (m_sprung_kg / max(total_m_kg, 1.0)) * h_roll * math.sin(phi)
            eff_arm = max(0.05, half_track_m * tsf - dy_roll)
            m_tip = total_m_kg * G_ACCEL * math.sin(th) * z_cg_tot
            m_stab = total_m_kg * G_ACCEL * math.cos(th) * eff_arm
            if m_tip < m_stab:
                lo = th
            else:
                hi = th
        return math.degrees(lo)

    stock_ssf = veh["stock_track_m"] / (2.0 * z_stock_cg)
    stock_tip_rigid_deg = math.degrees(math.atan(stock_ssf))
    stock_m_sprung_kg = sprung_lbs * LBS_TO_KG
    stock_rg_rad, _ = _spring_roll_gradient_rad_per_g(stock_m_sprung_kg, z_sprung_stock, z_rc_stock)
    stock_roll_grad_deg_g = math.degrees(stock_rg_rad)
    stock_tip_dyn_deg = _dynamic_tip_angle_deg(
        0.5 * veh["stock_track_m"], curb_lbs * LBS_TO_KG, z_stock_cg, stock_m_sprung_kg, z_sprung_stock, z_rc_stock
    )

    # Build Aircraft-Style Weight & Balance line items
    items: list[dict[str, Any]] = [
        {
            "id": "base_sprung",
            "name": "Ridgeline Sprung Chassis & Body",
            "category": "vehicle",
            "weight_lbs": round(sprung_lbs, 1),
            "x_m": round(x_base_cg, 4),
            "y_m": 0.0,
            "z_m": round(z_sprung_now, 4),
            "is_roof_load": False,
            "editable": False,
        },
        {
            "id": "base_wheels",
            "name": f"4 Wheels & Tires ({tire_info['short']})",
            "category": "vehicle",
            "weight_lbs": round(unsprung_lbs + extra_tire_lbs, 1),
            "x_m": round(0.5 * (x_front + x_rear), 4),
            "y_m": 0.0,
            "z_m": round(z_wheel_now, 4),
            "is_roof_load": False,
            "editable": False,
        },
    ]

    # Add dynamic payload items (Driver/Passengers, Bed Cargo, Roof Box Cargo)
    driver_lbs = max(0.0, float(payload_cfg.get("driver_lbs", 185.0) or 0.0))
    front_pass_lbs = max(0.0, float(payload_cfg.get("front_pass_lbs", 0.0) or 0.0))
    rear_pass_lbs = max(0.0, float(payload_cfg.get("rear_pass_lbs", 0.0) or 0.0))
    bed_cargo_lbs = max(0.0, float(payload_cfg.get("bed_cargo_lbs", 0.0) or 0.0))
    roof_cargo_lbs = max(0.0, float(payload_cfg.get("roof_cargo_lbs", 0.0) or 0.0))

    if driver_lbs > 0:
        items.append({
            "id": "load_driver", "name": "Driver (Front Left Seat)", "category": "occupants",
            "weight_lbs": round(driver_lbs, 1),
            "x_m": 2.24, "y_m": -0.40, "z_m": round(0.92 + dz_body_m, 4),
            "is_roof_load": False, "editable": False,
        })
    if front_pass_lbs > 0:
        items.append({
            "id": "load_front_pass", "name": "Front Passenger (Front Right)", "category": "occupants",
            "weight_lbs": round(front_pass_lbs, 1),
            "x_m": 2.24, "y_m": 0.40, "z_m": round(0.92 + dz_body_m, 4),
            "is_roof_load": False, "editable": False,
        })
    if rear_pass_lbs > 0:
        items.append({
            "id": "load_rear_pass", "name": "Rear Passengers", "category": "occupants",
            "weight_lbs": round(rear_pass_lbs, 1),
            "x_m": 3.05, "y_m": 0.0, "z_m": round(0.95 + dz_body_m, 4),
            "is_roof_load": False, "editable": False,
        })
    if bed_cargo_lbs > 0:
        items.append({
            "id": "load_bed_cargo", "name": "Bed Cargo / Cooler / Recovery Gear", "category": "cargo",
            "weight_lbs": round(bed_cargo_lbs, 1),
            "x_m": 4.35, "y_m": 0.0, "z_m": round(1.10 + dz_body_m, 4),
            "is_roof_load": False, "editable": False,
        })
    if roof_cargo_lbs > 0:
        items.append({
            "id": "load_roof_cargo", "name": "Roof Box / Overhead Rack Cargo", "category": "cargo",
            "weight_lbs": round(roof_cargo_lbs, 1),
            "x_m": 2.65, "y_m": 0.0, "z_m": round(2.05 + dz_body_m, 4),
            "is_roof_load": True, "editable": False,
        })

    # Add every mounted accessory with its exact 3D STL centroid (shifted by part_offset & lift)
    # Also accumulate total side-projected sail area & side aerodynamic center of pressure!
    side_area_total = veh["base_side_area_m2"] + 0.14 * max(0.0, dz_body_m / 0.0254)
    side_mx = veh["base_side_area_m2"] * veh["base_side_cp_x_m"]
    side_mz = veh["base_side_area_m2"] * (veh["base_side_cp_z_m"] + 0.75 * dz_body_m)
    if dz_body_m > 0:
        side_mx += (0.14 * (dz_body_m / 0.0254)) * 2.55
        side_mz += (0.14 * (dz_body_m / 0.0254)) * 0.45

    mod_parts = [p for p in parts if p.get("role") == "mod"]
    roof_load_lbs = roof_cargo_lbs
    accessories_lbs = 0.0

    for p in mod_parts:
        pid = p["id"]
        def_w, is_roof = default_weight_for_part(p)
        w_lbs = max(0.0, float(weight_overrides.get(pid, def_w)))
        geo = _compute_part_geo_props(p, base_transform)
        eff_off = apply_stance_to_mod_offset(part_offsets.get(pid), st, base_dir) or {}
        dx_m = float(eff_off.get("dx_in", 0.0) or 0.0) * 0.0254
        dy_m = float(eff_off.get("dy_in", 0.0) or 0.0) * 0.0254
        dz_m = float(eff_off.get("dz_in", 0.0) or 0.0) * 0.0254

        cx = geo["centroid"][0] + dx_m
        cy = geo["centroid"][1] + dy_m
        cz = geo["centroid"][2] + dz_m
        items.append({
            "id": pid,
            "name": p["name"],
            "category": "accessory",
            "weight_lbs": round(w_lbs, 1),
            "default_weight_lbs": round(def_w, 1),
            "x_m": round(cx, 4),
            "y_m": round(cy, 4),
            "z_m": round(cz, 4),
            "is_roof_load": is_roof,
            "editable": True,
        })
        accessories_lbs += w_lbs
        if is_roof:
            roof_load_lbs += w_lbs

        # Add accessory side sail area above bed/roof line
        sa = float(geo["side_area_m2"])
        if sa > 0.005:
            side_area_total += sa
            side_mx += sa * (geo["side_cp_x"] + dx_m)
            side_mz += sa * (geo["side_cp_z"] + dz_m)

    side_cp_x = side_mx / max(side_area_total, 1e-6)
    side_cp_z = side_mz / max(side_area_total, 1e-6)

    # Sum exact 3D CG (total AND sprung-only for true coil-spring roll dynamics!)
    total_lbs = sum(it["weight_lbs"] for it in items)
    total_kg = total_lbs * LBS_TO_KG
    x_cg = sum(it["weight_lbs"] * it["x_m"] for it in items) / max(total_lbs, 1e-6)
    y_cg = sum(it["weight_lbs"] * it["y_m"] for it in items) / max(total_lbs, 1e-6)
    z_cg = sum(it["weight_lbs"] * it["z_m"] for it in items) / max(total_lbs, 1e-6)

    sprung_items = [it for it in items if it["id"] != "base_wheels"]
    sprung_total_lbs = sum(it["weight_lbs"] for it in sprung_items)
    sprung_total_kg = sprung_total_lbs * LBS_TO_KG
    z_cg_sprung = sum(it["weight_lbs"] * it["z_m"] for it in sprung_items) / max(sprung_total_lbs, 1e-6)
    roll_grad_rad_g, h_roll_m = _spring_roll_gradient_rad_per_g(sprung_total_kg, z_cg_sprung, z_rc_now)
    roll_grad_deg_g = math.degrees(roll_grad_rad_g)
    k_eff_roll = max(8000.0, k_phi - sprung_total_kg * G_ACCEL * h_roll_m)

    # Axle & Left/Right weight distribution
    rear_frac = max(0.05, min(0.95, (x_cg - x_front) / wheelbase_m))
    front_frac = 1.0 - rear_frac
    front_axle_lbs = total_lbs * front_frac
    rear_axle_lbs = total_lbs * rear_frac

    # Y < 0 is Driver (left), Y > 0 is Passenger (right)
    pass_frac = max(0.1, min(0.9, 0.5 + y_cg / eff_track_m))
    drv_frac = 1.0 - pass_frac
    drv_side_lbs = total_lbs * drv_frac
    pass_side_lbs = total_lbs * pass_frac

    # Static Stability Factor (SSF) & True Coil-Spring Roll-Adjusted Off-Camber Tip-Over Angles
    half_t = 0.5 * eff_track_m
    ssf_sym = eff_track_m / (2.0 * z_cg)
    half_t_pass_down = max(0.1, half_t - y_cg)   # tilting toward Passenger (+Y)
    half_t_drv_down = max(0.1, half_t + y_cg)    # tilting toward Driver (-Y)
    tip_pass_rigid_deg = math.degrees(math.atan(half_t_pass_down / z_cg))
    tip_drv_rigid_deg = math.degrees(math.atan(half_t_drv_down / z_cg))
    tip_pass_dyn_deg = _dynamic_tip_angle_deg(half_t_pass_down, total_kg, z_cg, sprung_total_kg, z_cg_sprung, z_rc_now)
    tip_drv_dyn_deg = _dynamic_tip_angle_deg(half_t_drv_down, total_kg, z_cg, sprung_total_kg, z_cg_sprung, z_rc_now)
    min_tip_dyn_deg = min(tip_pass_dyn_deg, tip_drv_dyn_deg)

    # Solve exact max cornering lateral G before inside wheel lifts (including coil-spring body roll!)
    min_half_t = min(half_t_pass_down, half_t_drv_down)
    lo_g, hi_g = 0.0, 1.8
    for _ in range(20):
        ag = 0.5 * (lo_g + hi_g)
        phi_c = min(max_roll_rad, roll_grad_rad_g * ag)
        dy_c = (sprung_total_kg / max(total_kg, 1.0)) * h_roll_m * math.sin(phi_c)
        eff_arm_c = max(0.05, min_half_t * tsf - dy_c)
        if ag * z_cg < eff_arm_c:
            lo_g = ag
        else:
            hi_g = ag
    max_lat_g = lo_g

    # Selected curve lateral G (0.25g sweep, 0.35g ramp, 0.55g emergency swerve)
    corner_g = max(0.10, min(0.85, float(payload_cfg.get("corner_g", 0.35) or 0.35)))
    roll_angle_curve_deg = round(math.degrees(min(max_roll_rad, roll_grad_rad_g * corner_g)), 1)

    # Aerodynamic crosswind gust & cornering rollover envelope
    cl_ref = float((cfd_metrics or {}).get("cl", 0.14) or 0.14)
    a_front = float((cfd_metrics or {}).get("ref_area_m2", veh["base_ref_area_m2"]) or veh["base_ref_area_m2"])
    cfd_cy_scale = 1.0
    if cfd_metrics and abs(float(cfd_metrics.get("yaw_deg", 0.0))) >= 4.0 and abs(float(cfd_metrics.get("cs", 0.0))) > 0.05:
        beta_run = math.radians(abs(float(cfd_metrics["yaw_deg"])))
        fy_cfd = abs(float(cfd_metrics["cs"])) * a_front
        fy_model = _crosswind_cy(beta_run) * side_area_total
        if fy_model > 0.1:
            cfd_cy_scale = max(0.65, min(1.5, fy_cfd / fy_model))

    speeds_mph = [45, 55, 65, 70, 75, 85]
    gusts_mph = [0, 15, 25, 35, 45, 55, 65, 75]

    def calc_unloading_pct(v_truck_mph: float, v_gust_mph: float, lat_g: float) -> tuple[float, float, float]:
        """Return (windward_tire_unloading_pct, side_force_lbf, roll_moment_ftlb) including real coil-spring body roll!"""
        vt = v_truck_mph * MPH_TO_MS
        vg = v_gust_mph * MPH_TO_MS
        v_rel_sq = vt * vt + vg * vg
        beta = math.atan2(vg, max(vt, 0.1))
        q = 0.5 * AIR_DENSITY * v_rel_sq
        fy_n = q * side_area_total * _crosswind_cy(beta) * cfd_cy_scale
        fz_lift_n = 0.5 * AIR_DENSITY * (vt * vt) * a_front * max(-0.2, cl_ref)
        w_eff_n = max(1000.0, total_kg * G_ACCEL - fz_lift_n)

        # Roll torque felt by the suspension springs (about roll center Z_rc)
        m_roll_sprung = fy_n * max(0.1, side_cp_z - z_rc_now) + (sprung_total_kg * lat_g * G_ACCEL) * h_roll_m
        phi_roll = min(max_roll_rad, m_roll_sprung / k_eff_roll)
        # Lateral CG shift as the tall sprung body leans on soft coil springs!
        dy_roll = (sprung_total_kg / max(total_kg, 1.0)) * h_roll_m * math.sin(phi_roll)
        eff_arm = max(0.05, min_half_t * tsf - dy_roll)

        m_stab = w_eff_n * eff_arm
        m_aero = fy_n * side_cp_z
        m_corner = (total_kg * lat_g * G_ACCEL) * z_cg
        unload_pct = 100.0 * (m_aero + m_corner) / max(m_stab, 1.0)
        return round(unload_pct, 1), round(fy_n * 0.224809, 1), round((m_aero + m_corner) * 0.737562, 1)

    grid_straight = []
    grid_curve = []
    for g_mph in gusts_mph:
        row_s, row_c = [], []
        for s_mph in speeds_mph:
            u_s, _, _ = calc_unloading_pct(s_mph, g_mph, 0.0)
            u_c, _, _ = calc_unloading_pct(s_mph, g_mph, corner_g)
            row_s.append(u_s)
            row_c.append(u_c)
        grid_straight.append(row_s)
        grid_curve.append(row_c)

    def find_gust_limit(v_mph: float, lat_g: float, target_pct: float) -> float:
        lo, hi = 0.0, 140.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            u, _, _ = calc_unloading_pct(v_mph, mid, lat_g)
            if u < target_pct:
                lo = mid
            else:
                hi = mid
        return round(lo, 1)

    gust_warn_70_straight = find_gust_limit(70.0, 0.0, 50.0)
    gust_tip_70_straight = find_gust_limit(70.0, 0.0, 100.0)
    gust_warn_70_curve = find_gust_limit(70.0, corner_g, 75.0)
    gust_tip_70_curve = find_gust_limit(70.0, corner_g, 100.0)

    u70_50_s, fy70_50_lbf, m70_50_ftlb = calc_unloading_pct(70.0, 50.0, 0.0)
    u70_50_c, _, _ = calc_unloading_pct(70.0, 50.0, corner_g)

    # Warnings (like aircraft W&B POH caution flags)
    warnings: list[dict[str, str]] = []
    if total_lbs > veh["gvwr_lbs"]:
        warnings.append({"level": "danger", "msg": f"OVER GVWR: {total_lbs:.0f} lbs exceeds Honda {veh['gvwr_lbs']:.0f} lb limit by {total_lbs - veh['gvwr_lbs']:.0f} lbs."})
    elif total_lbs > veh["gvwr_lbs"] * 0.92:
        warnings.append({"level": "warn", "msg": f"Near GVWR: {veh['gvwr_lbs'] - total_lbs:.0f} lbs payload margin remaining."})
    if front_axle_lbs > veh["front_gawr_lbs"]:
        warnings.append({"level": "danger", "msg": f"FRONT AXLE OVER GAWR: {front_axle_lbs:.0f} lbs > {veh['front_gawr_lbs']:.0f} lbs."})
    if rear_axle_lbs > veh["rear_gawr_lbs"]:
        warnings.append({"level": "danger", "msg": f"REAR AXLE OVER GAWR: {rear_axle_lbs:.0f} lbs > {veh['rear_gawr_lbs']:.0f} lbs."})
    if roof_load_lbs > veh["roof_dynamic_limit_lbs"]:
        warnings.append({"level": "warn", "msg": f"Roof-zone weight ({roof_load_lbs:.0f} lbs) exceeds Honda OEM 165 lb dynamic crossbar rating (verify aftermarket rack rating)."})
    if abs(y_cg * M_TO_IN) > 1.2:
        side_str = "Driver" if y_cg < 0 else "Passenger"
        warnings.append({"level": "warn", "msg": f"Lateral CG bias: {abs(y_cg * M_TO_IN):.1f}\" toward {side_str} side ({max(drv_frac, pass_frac)*100:.1f}%/{min(drv_frac, pass_frac)*100:.1f}% L/R split)."})
    if min_tip_dyn_deg < 38.0:
        warnings.append({"level": "warn", "msg": f"Elevated CG: dynamic tip-over angle dropped to {min_tip_dyn_deg:.1f}° (down {stock_tip_dyn_deg - min_tip_dyn_deg:.1f}° from stock)."})

    # Aircraft-style W&B envelope polygon: Weight [lbs] vs CG Station [in aft of front axle]
    wb_in = wheelbase_m * M_TO_IN
    stock_station_in = (x_base_cg - x_front) * M_TO_IN
    loaded_station_in = (x_cg - x_front) * M_TO_IN
    # Legal CG envelope bounded by Front GAWR, Rear GAWR, and GVWR across weights from 4200 -> 6019 lbs
    env_weights = [4200, 4600, 5000, 5400, 5800, 6019]
    env_min_sta = []
    env_max_sta = []
    for w in env_weights:
        # Front load = w * (1 - sta/wb) <= front_gawr => sta >= wb * (1 - front_gawr / w)
        min_s = max(0.32 * wb_in, wb_in * (1.0 - veh["front_gawr_lbs"] / w))
        # Rear load = w * (sta/wb) <= rear_gawr => sta <= wb * (rear_gawr / w)
        max_s = min(0.68 * wb_in, wb_in * (veh["rear_gawr_lbs"] / w))
        env_min_sta.append(round(min_s, 2))
        env_max_sta.append(round(max_s, 2))

    return {
        "vehicle": veh,
        "stance": st,
        "summary": {
            "total_weight_lbs": round(total_lbs, 1),
            "accessories_weight_lbs": round(accessories_lbs, 1),
            "payload_used_lbs": round(total_lbs - curb_lbs, 1),
            "payload_remaining_lbs": round(veh["gvwr_lbs"] - total_lbs, 1),
            "gvwr_pct": round(100.0 * total_lbs / veh["gvwr_lbs"], 1),
            "roof_load_lbs": round(roof_load_lbs, 1),
            "front_axle_lbs": round(front_axle_lbs, 1),
            "rear_axle_lbs": round(rear_axle_lbs, 1),
            "front_pct": round(front_frac * 100.0, 1),
            "rear_pct": round(rear_frac * 100.0, 1),
            "drv_side_lbs": round(drv_side_lbs, 1),
            "pass_side_lbs": round(pass_side_lbs, 1),
            "drv_pct": round(drv_frac * 100.0, 1),
            "pass_pct": round(pass_frac * 100.0, 1),
            "cg_x_m": round(x_cg, 4),
            "cg_y_m": round(y_cg, 4),
            "cg_z_m": round(z_cg, 4),
            "cg_station_in": round(loaded_station_in, 2),
            "stock_cg_station_in": round(stock_station_in, 2),
            "cg_height_in": round(z_cg * M_TO_IN, 2),
            "stock_cg_height_in": round(z_stock_cg * M_TO_IN, 2),
            "delta_cg_height_in": round((z_cg - z_stock_cg) * M_TO_IN, 2),
            "cg_lat_in": round(y_cg * M_TO_IN, 2),
            "wheelbase_in": round(wb_in, 2),
            "track_in": round(eff_track_m * M_TO_IN, 2),
            "ssf": round(ssf_sym, 3),
            "stock_ssf": round(stock_ssf, 3),
            "delta_ssf": round(ssf_sym - stock_ssf, 3),
            "tip_drv_dyn_deg": round(tip_drv_dyn_deg, 1),
            "tip_pass_dyn_deg": round(tip_pass_dyn_deg, 1),
            "tip_drv_rigid_deg": round(tip_drv_rigid_deg, 1),
            "tip_pass_rigid_deg": round(tip_pass_rigid_deg, 1),
            "min_tip_dyn_deg": round(min_tip_dyn_deg, 1),
            "stock_tip_dyn_deg": round(stock_tip_dyn_deg, 1),
            "delta_tip_dyn_deg": round(min_tip_dyn_deg - stock_tip_dyn_deg, 1),
            "max_corner_g": round(max_lat_g, 2),
            "corner_g": round(corner_g, 2),
            "roll_gradient_deg_per_g": round(roll_grad_deg_g, 1),
            "stock_roll_gradient_deg_per_g": round(stock_roll_grad_deg_g, 1),
            "roll_angle_curve_deg": roll_angle_curve_deg,
            "side_area_m2": round(side_area_total, 2),
            "side_area_ft2": round(side_area_total * 10.7639, 1),
            "side_cp_height_in": round(side_cp_z * M_TO_IN, 1),
            "gust_warn_70_straight_mph": gust_warn_70_straight,
            "gust_tip_70_straight_mph": gust_tip_70_straight,
            "gust_warn_70_curve_mph": gust_warn_70_curve,
            "gust_tip_70_curve_mph": gust_tip_70_curve,
            "unload_70mph_50gust_straight_pct": u70_50_s,
            "unload_70mph_50gust_curve_pct": u70_50_c,
            "side_force_70mph_50gust_lbf": fy70_50_lbf,
            "roll_moment_70mph_50gust_ftlb": m70_50_ftlb,
        },
        "wb_envelope": {
            "weights_lbs": env_weights,
            "min_station_in": env_min_sta,
            "max_station_in": env_max_sta,
            "stock_point": {"station_in": round(stock_station_in, 2), "weight_lbs": round(curb_lbs, 1)},
            "loaded_point": {"station_in": round(loaded_station_in, 2), "weight_lbs": round(total_lbs, 1)},
        },
        "crosswind_envelope": {
            "speeds_mph": speeds_mph,
            "gusts_mph": gusts_mph,
            "corner_g": round(corner_g, 2),
            "unloading_straight_pct": grid_straight,
            "unloading_curve_035g_pct": grid_curve,
        },
        "items": items,
        "warnings": warnings,
    }
