"""OpenFOAM ESI case generator for external truck aerodynamics and aeroacoustics."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .config import AIR_DENSITY, AIR_NU
from .geometry import (
    apply_canonical_transform,
    apply_stance_to_base_mesh,
    apply_stance_to_base_split,
    apply_stance_to_mod_offset,
    compute_frontal_area_yz,
    export_ascii_stl_named,
    normalize_stance,
)

FOAM_HEADER = """/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Version:  v2406+ (TruckCFD Studio)              |
|   \\\\  /    A nd           | Website:  www.openfoam.com                      |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    location    "{location}";
    object      {obj};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
"""

PRESETS: dict[str, dict[str, Any]] = {
    "quick_aero": {
        "label": "Quick Aero (Fast Screen — 450 iters)",
        "description": "Steady k-omega SST RANS (~1.6-3.2M cells, 450 iters, ~6-20 min). Fast A/B mod screening with settled Cd & 9-slice/13-rake visuals.",
        "transient": False,
        "roof_zoom": False,
        "base_cell_m": 0.30,
        "base_surf_level": (3, 4),
        "mod_surf_level": (4, 5),
        "near_box_level": 2,
        "wake_box_level": 1,
        "roof_box_level": 3,
        "add_layers": False,
        "rans_iters": 450,
    },
    "eng_aero": {
        "label": "Detailed Aero (2x Resolution + Boundary Layers — 650 iters)",
        "description": "2x finer mesh + 2x finer wake box + 3 prism boundary layers hugging truck & mods (~3.5-6.5M cells, 650 iters, ~15-40 min). Sharper slices, gaps & fully converged Cd.",
        "transient": False,
        "roof_zoom": False,
        "base_cell_m": 0.25,
        "base_surf_level": (3, 4),
        "mod_surf_level": (4, 5),
        "near_box_level": 2,
        "wake_box_level": 2,
        "roof_box_level": 3,
        "add_layers": True,
        "rans_iters": 650,
    },
    "fine_aero": {
        "label": "Ultra-Fine Validation (~9-11M Cells + Boundary Layers — 800 iters)",
        "description": "Maximum-detail steady validation (~9-11M cells, ultra-fine roof/rack & wake boxes, 3 prism layers, 800 iters, ~45-75 min). Gold-standard check for final winning builds.",
        "transient": False,
        "roof_zoom": False,
        "base_cell_m": 0.21,
        "base_surf_level": (3, 4),
        "mod_surf_level": (4, 5),
        "near_box_level": 2,
        "wake_box_level": 2,
        "roof_box_level": 4,
        "add_layers": True,
        "rans_iters": 800,
    },
    "whistle_hunter": {
        "label": "Whistle Hunter (Full-Truck Transient IDDES + Audio)",
        "description": "Scale-resolving transient k-omega SST IDDES (~2-4M cells) with virtual mic probes, FFT/dBA spectra, whistle detector, and .wav audio (~1-3 hrs).",
        "transient": True,
        "roof_zoom": False,
        "base_cell_m": 0.34,
        "base_surf_level": (3, 4),
        "mod_surf_level": (4, 5),
        "near_box_level": 2,
        "wake_box_level": 1,
        "roof_box_level": 3,
        "add_layers": False,
        "rans_iters": 200,
        "delta_t": 2.0e-4,
        "end_time": 0.25,
        "write_interval": 0.05,
    },
    "roof_zoom_whistle": {
        "label": "Roof & Rack Zoom Whistle Hunter (Fast High-Freq Acoustics)",
        "description": "Focused high-res wind tunnel around windshield, roof, rack holes & top box (~0.8-1.8M cells, resolves up to 3-4 kHz whistles in ~10-25 min).",
        "transient": True,
        "roof_zoom": True,
        "base_cell_m": 0.18,
        "base_surf_level": (2, 3),
        "mod_surf_level": (3, 4),
        "near_box_level": 1,
        "wake_box_level": 1,
        "roof_box_level": 2,
        "add_layers": False,
        "rans_iters": 150,
        "delta_t": 1.5e-4,
        "end_time": 0.15,
        "write_interval": 0.05,
    },
    "ultimate": {
        "label": "ULTIMATE (Ultra-Fine + Spinning Wheels + Full-Truck IDDES Acoustics + 6-DOF)",
        "description": "Everything in one OEM wind-tunnel run: ~9-11M cells, level-4 roof/rack box, 3 prism boundary layers, moving road & spinning wheels, 600-iter RANS + full-truck transient IDDES (to 3.3 kHz), virtual mic FFT/audio, 6-DOF moments & window buffeting RMS (~3-6 hrs).",
        "transient": True,
        "roof_zoom": False,
        "rotating_wheels": True,
        "field_average": True,
        "base_cell_m": 0.21,
        "base_surf_level": (3, 4),
        "mod_surf_level": (4, 5),
        "near_box_level": 2,
        "wake_box_level": 2,
        "roof_box_level": 4,
        "add_layers": True,
        "rans_iters": 600,
        "delta_t": 1.5e-4,
        "end_time": 0.25,
        "write_interval": 0.05,
    },
}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def compute_default_probes(
    truck_bounds: tuple[np.ndarray, np.ndarray],
    mod_bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Place virtual acoustic microphones at real-world driver & roof-rack listening points."""
    bmin, bmax = truck_bounds
    L = float(bmax[0] - bmin[0])
    W = float(bmax[1] - bmin[1])
    H = float(bmax[2] - bmin[2])

    x0 = float(bmin[0])
    z0 = max(0.0, float(bmin[2]))

    # Standard pickup/SUV proportions (nose at x0, tail at x0+L, centered on Y=0)
    probes = [
        {
            "name": "driver_window",
            "label": "Driver Side Window (A-Pillar Wake)",
            "pos": [round(x0 + 0.36 * L, 3), round(-0.5 * W - 0.09, 3), round(z0 + 0.72 * H, 3)],
        },
        {
            "name": "roof_front_cabin",
            "label": "Roof Leading Edge (Above Driver)",
            "pos": [round(x0 + 0.34 * L, 3), 0.0, round(z0 + H + 0.06, 3)],
        },
        {
            "name": "roof_mid_rack",
            "label": "Roof Rack / Crossbar Zone",
            "pos": [round(x0 + 0.48 * L, 3), round(-0.18 * W, 3), round(z0 + H + 0.10, 3)],
        },
        {
            "name": "roof_rear_cabin",
            "label": "Rear Cabin Roof / Top Box Wake",
            "pos": [round(x0 + 0.65 * L, 3), 0.0, round(z0 + H + 0.10, 3)],
        },
        {
            "name": "bed_wake",
            "label": "Cab-to-Bed Recirculation Wake",
            "pos": [round(x0 + 0.80 * L, 3), 0.0, round(z0 + 0.78 * H, 3)],
        },
    ]

    if mod_bounds is not None:
        mmin, mmax = mod_bounds
        mc = 0.5 * (mmin + mmax)
        # Put a dedicated mic right behind the mod (rack/holes/box) where vortex shedding peaks
        probes[2] = {
            "name": "roof_mid_rack",
            "label": "Roof Rack / Mod Trailing Wake",
            "pos": [
                round(float(mmax[0]) + 0.08, 3),
                round(float(mc[1]), 3),
                round(float(mmax[2]) + 0.04, 3),
            ],
        }
        probes.append(
            {
                "name": "mod_side_near",
                "label": "Mod Side Shear Layer (Hole Whistle Probe)",
                "pos": [
                    round(float(mc[0]), 3),
                    round(float(mmin[1]) - 0.06, 3),
                    round(float(mc[2]) + 0.03, 3),
                ],
            }
        )

    return probes


def build_openfoam_case(
    case_dir: Path,
    parts: list[dict[str, Any]],
    base_transform: dict[str, Any],
    run_config: dict[str, Any],
) -> dict[str, Any]:
    """Build a complete, runnable OpenFOAM ESI case directory for the selected truck + mods."""
    preset_key = run_config.get("preset", "quick_aero")
    preset = dict(PRESETS[preset_key])

    speed_mph = float(run_config.get("speed_mph", 70.0))
    speed_ms = round(speed_mph * 0.44704, 4)
    yaw_deg = float(run_config.get("yaw_deg", 0.0))
    n_cores = int(run_config.get("n_cores", 16))
    is_transient = bool(preset["transient"])
    is_roof_zoom = bool(preset["roof_zoom"])

    # Allow user overrides on iteration / acoustic duration
    rans_iters = int(run_config.get("rans_iters", preset["rans_iters"]))
    delta_t = float(run_config.get("delta_t", preset.get("delta_t", 2.0e-4)))
    end_time = float(run_config.get("end_time", preset.get("end_time", 0.20)))
    write_interval = min(end_time, float(run_config.get("write_interval", preset.get("write_interval", 0.05))))

    tri_dir = case_dir / "constant" / "triSurface"
    tri_dir.mkdir(parents=True, exist_ok=True)

    transformed_meshes: list[trimesh.Trimesh] = []
    base_meshes: list[trimesh.Trimesh] = []
    mod_meshes: list[trimesh.Trimesh] = []
    part_entries: list[dict[str, Any]] = []

    part_offsets = run_config.get("part_offsets") or {}
    stance = normalize_stance(run_config.get("stance"))
    want_rotating_wheels = bool(run_config.get("rotating_wheels", preset.get("rotating_wheels", False))) and not is_roof_zoom
    want_field_average = bool(preset.get("field_average", False))
    rotating_wheel_bcs: dict[str, dict[str, Any]] = {}

    # Load & transform base parts first so crosswind yaw rotates ALL mods rigidly around the base truck's X center
    ordered_parts = sorted(parts, key=lambda p: 0 if p["role"] == "base" else 1)
    base_part_dir = next((Path(p["stl_path"]).parent for p in ordered_parts if p["role"] == "base"), None)
    shared_yaw_pivot_x: float | None = None
    for part in ordered_parts:
        p_off = part_offsets.get(part["id"])
        slug = part["slug"]
        if part["role"] == "base" and want_rotating_wheels:
            if shared_yaw_pivot_x is None:
                m0 = apply_stance_to_base_mesh(Path(part["stl_path"]), base_transform, stance, extra_yaw_deg=0.0, part_offset=p_off)
                shared_yaw_pivot_x = float(m0.bounds.mean(axis=0)[0])
            body_m, wf_m, wr_m, wkin = apply_stance_to_base_split(
                Path(part["stl_path"]), base_transform, stance, extra_yaw_deg=yaw_deg, part_offset=p_off, yaw_pivot_x=shared_yaw_pivot_x
            )
            if wf_m is not None and wr_m is not None and wkin is not None:
                # Export Body + Front Wheels + Rear Wheels as dedicated OpenFOAM patches!
                omega_rad_s = round(speed_ms / max(float(wkin["tire_radius_m"]), 0.15), 4)
                for sub_slug, sub_name, sub_mesh, origin_key in [
                    (slug, f"{part['name']} (Body)", body_m, None),
                    (f"{slug}_wheels_front", "Front Wheels & Tires (Spinning)", wf_m, "front_origin"),
                    (f"{slug}_wheels_rear", "Rear Wheels & Tires (Spinning)", wr_m, "rear_origin"),
                ]:
                    export_ascii_stl_named(sub_mesh, sub_slug, tri_dir / f"{sub_slug}.stl")
                    transformed_meshes.append(sub_mesh)
                    base_meshes.append(sub_mesh)
                    part_entries.append(
                        {
                            "id": part["id"] if origin_key is None else f"{part['id']}_{origin_key}",
                            "name": sub_name,
                            "slug": sub_slug,
                            "role": "base",
                            "category": "wheels" if origin_key else part["category"],
                            "bounds_min": [round(float(v), 4) for v in sub_mesh.bounds[0]],
                            "bounds_max": [round(float(v), 4) for v in sub_mesh.bounds[1]],
                        }
                    )
                    if origin_key is not None:
                        rotating_wheel_bcs[sub_slug] = {
                            "origin": wkin[origin_key],
                            "axis": wkin["axis"],
                            "omega": omega_rad_s,
                            "tire_radius_m": wkin["tire_radius_m"],
                        }
                continue
            # Fallback if split assets don't exist
            tmesh = body_m
        elif part["role"] == "base":
            if shared_yaw_pivot_x is None:
                m_no_yaw = apply_stance_to_base_mesh(Path(part["stl_path"]), base_transform, stance, extra_yaw_deg=0.0, part_offset=p_off)
                shared_yaw_pivot_x = float(m_no_yaw.bounds.mean(axis=0)[0])
                tmesh = m_no_yaw if abs(yaw_deg) <= 1e-4 else apply_stance_to_base_mesh(
                    Path(part["stl_path"]), base_transform, stance, extra_yaw_deg=yaw_deg, part_offset=p_off, yaw_pivot_x=shared_yaw_pivot_x
                )
            else:
                tmesh = apply_stance_to_base_mesh(
                    Path(part["stl_path"]), base_transform, stance, extra_yaw_deg=yaw_deg, part_offset=p_off, yaw_pivot_x=shared_yaw_pivot_x
                )
        else:
            raw_mesh = trimesh.load(part["stl_path"], force="mesh")
            if isinstance(raw_mesh, trimesh.Scene):
                raw_mesh = trimesh.util.concatenate(
                    [g for g in raw_mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
                )
            eff_off = apply_stance_to_mod_offset(p_off, stance, base_part_dir)
            if shared_yaw_pivot_x is None:
                m_no_yaw = apply_canonical_transform(raw_mesh, base_transform, extra_yaw_deg=0.0, part_offset=eff_off)
                shared_yaw_pivot_x = float(m_no_yaw.bounds.mean(axis=0)[0])
            tmesh = apply_canonical_transform(
                raw_mesh, base_transform, extra_yaw_deg=yaw_deg, part_offset=eff_off, yaw_pivot_x=shared_yaw_pivot_x
            )
        out_stl = tri_dir / f"{slug}.stl"
        export_ascii_stl_named(tmesh, slug, out_stl)

        transformed_meshes.append(tmesh)
        if part["role"] == "base":
            base_meshes.append(tmesh)
        else:
            mod_meshes.append(tmesh)

        part_entries.append(
            {
                "id": part["id"],
                "name": part["name"],
                "slug": slug,
                "role": part["role"],
                "category": part["category"],
                "bounds_min": [round(float(v), 4) for v in tmesh.bounds[0]],
                "bounds_max": [round(float(v), 4) for v in tmesh.bounds[1]],
            }
        )

    all_bounds_min = np.min([m.bounds[0] for m in transformed_meshes], axis=0)
    all_bounds_max = np.max([m.bounds[1] for m in transformed_meshes], axis=0)
    truck_L = float(all_bounds_max[0] - all_bounds_min[0])
    truck_W = float(all_bounds_max[1] - all_bounds_min[1])
    truck_H = float(max(0.5, all_bounds_max[2] - max(0.0, all_bounds_min[2])))

    ref_area = compute_frontal_area_yz(transformed_meshes)
    if ref_area <= 0.05:
        ref_area = round(truck_W * truck_H * 0.82, 4)

    mod_bounds = None
    # Only use upper/roof-mounted mods (above 70% of base truck height) for roofRackBox, roof_z slice, and roof probes
    base_h = float(np.max([m.bounds[1][2] for m in base_meshes])) if base_meshes else truck_H
    roof_mod_meshes = [m for m in mod_meshes if float(m.bounds[1][2]) > 0.78 * base_h]
    if roof_mod_meshes:
        mod_min = np.min([m.bounds[0] for m in roof_mod_meshes], axis=0)
        mod_max = np.max([m.bounds[1] for m in roof_mod_meshes], axis=0)
        mod_bounds = (mod_min, mod_max)
    elif mod_meshes:
        mod_min = np.min([m.bounds[0] for m in mod_meshes], axis=0)
        mod_max = np.max([m.bounds[1] for m in mod_meshes], axis=0)
        mod_bounds = (mod_min, mod_max)

    # Virtual microphone probes
    custom_probes = run_config.get("probes")
    probes = custom_probes if custom_probes else compute_default_probes((all_bounds_min, all_bounds_max), mod_bounds)

    # Domain dimensions
    base_cell = float(preset["base_cell_m"])
    if is_roof_zoom:
        # Focused virtual wind tunnel around upper cab, windshield, roof rack & top box
        z_floor = round(max(0.15, float(all_bounds_max[2]) - min(1.05, 0.55 * truck_H)), 3)
        if mod_bounds is not None:
            z_floor = round(min(z_floor, max(0.15, float(mod_bounds[0][2]) - 0.35)), 3)
        dom_xmin = round(float(all_bounds_min[0]) - 1.2 * truck_L, 3)
        dom_xmax = round(float(all_bounds_max[0]) + 2.0 * truck_L, 3)
        dom_ymin = round(float(all_bounds_min[1]) - 1.4 * truck_W, 3)
        dom_ymax = round(float(all_bounds_max[1]) + 1.4 * truck_W, 3)
        dom_zmin = z_floor
        dom_zmax = round(float(all_bounds_max[2]) + 1.8 * truck_H, 3)
        # Filter probes above z_floor
        probes = [p for p in probes if p["pos"][2] > dom_zmin + 0.05]
    else:
        dom_xmin = round(float(all_bounds_min[0]) - 2.2 * truck_L, 3)
        dom_xmax = round(float(all_bounds_max[0]) + 4.2 * truck_L, 3)
        dom_ymin = round(float(all_bounds_min[1]) - 2.4 * truck_W, 3)
        dom_ymax = round(float(all_bounds_max[1]) + 2.4 * truck_W, 3)
        dom_zmin = 0.0
        dom_zmax = round(max(float(all_bounds_max[2]) * 3.8, 6.5), 3)

    nx = max(16, int(round((dom_xmax - dom_xmin) / base_cell)))
    ny = max(12, int(round((dom_ymax - dom_ymin) / base_cell)))
    nz = max(10, int(round((dom_zmax - dom_zmin) / base_cell)))

    # Turbulence boundary values (I = 1.5% highway free-stream turbulence)
    turb_I = 0.015
    k_inlet = round(1.5 * (speed_ms * turb_I) ** 2, 6)
    l_turb = max(0.05, 0.07 * truck_H)
    omega_inlet = round(math.sqrt(k_inlet) / (0.09 ** 0.25 * l_turb), 4)
    nut_inlet = round(k_inlet / max(omega_inlet, 1e-3), 6)

    # 1. blockMeshDict
    block_mesh = FOAM_HEADER.format(cls="dictionary", location="system", obj="blockMeshDict") + f"""
scale 1;

vertices
(
    ({dom_xmin} {dom_ymin} {dom_zmin})
    ({dom_xmax} {dom_ymin} {dom_zmin})
    ({dom_xmax} {dom_ymax} {dom_zmin})
    ({dom_xmin} {dom_ymax} {dom_zmin})
    ({dom_xmin} {dom_ymin} {dom_zmax})
    ({dom_xmax} {dom_ymin} {dom_zmax})
    ({dom_xmax} {dom_ymax} {dom_zmax})
    ({dom_xmin} {dom_ymax} {dom_zmax})
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1)
);

edges ();

boundary
(
    inlet
    {{
        type patch;
        faces ( (0 4 7 3) );
    }}
    outlet
    {{
        type patch;
        faces ( (1 2 6 5) );
    }}
    ground
    {{
        type wall;
        faces ( (0 3 2 1) );
    }}
    top
    {{
        type patch;
        faces ( (4 5 6 7) );
    }}
    sides
    {{
        type patch;
        faces
        (
            (0 1 5 4)
            (3 7 6 2)
        );
    }}
);
"""
    _write(case_dir / "system" / "blockMeshDict", block_mesh)

    # 2. surfaceFeatureExtractDict
    sfe_entries = []
    for p in part_entries:
        sfe_entries.append(
            f"""{p['slug']}.stl
{{
    extractionMethod    extractFromSurface;
    extractFromSurfaceCoeffs
    {{
        includedAngle   150;
    }}
    writeObj            no;
}}"""
        )
    sfe_dict = FOAM_HEADER.format(cls="dictionary", location="system", obj="surfaceFeatureExtractDict") + "\n".join(sfe_entries) + "\n"
    _write(case_dir / "system" / "surfaceFeatureExtractDict", sfe_dict)

    # 3. snappyHexMeshDict
    geom_blocks = []
    feat_blocks = []
    ref_surf_blocks = []
    layer_blocks = []

    for p in part_entries:
        slug = p["slug"]
        lvl = preset["mod_surf_level"] if p["role"] == "mod" else preset["base_surf_level"]
        feat_lvl = lvl[0]
        geom_blocks.append(
            f"""    {slug}.stl
    {{
        type triSurfaceMesh;
        name {slug};
    }}"""
        )
        feat_blocks.append(
            f"""        {{
            file "{slug}.eMesh";
            level {feat_lvl};
        }}"""
        )
        ref_surf_blocks.append(
            f"""        {slug}
        {{
            level ({lvl[0]} {lvl[1]});
            patchInfo {{ type wall; }}
        }}"""
        )
        layer_blocks.append(
            f"""        "{slug}.*"
        {{
            nSurfaceLayers 3;
        }}"""
        )

    # Refinement boxes
    wake_min = (round(float(all_bounds_min[0]) - 0.6 * truck_L, 3), round(float(all_bounds_min[1]) - 0.65 * truck_W, 3), dom_zmin)
    wake_max = (round(float(all_bounds_max[0]) + 2.2 * truck_L, 3), round(float(all_bounds_max[1]) + 0.65 * truck_W, 3), round(float(all_bounds_max[2]) + 0.8 * truck_H, 3))

    near_min = (round(float(all_bounds_min[0]) - 0.25 * truck_L, 3), round(float(all_bounds_min[1]) - 0.30 * truck_W, 3), dom_zmin)
    near_max = (round(float(all_bounds_max[0]) + 0.65 * truck_L, 3), round(float(all_bounds_max[1]) + 0.30 * truck_W, 3), round(float(all_bounds_max[2]) + 0.35 * truck_H, 3))

    # Dedicated high-res roof / windshield / rack box
    if mod_bounds is not None:
        rmin_x = min(float(all_bounds_min[0]) + 0.15 * truck_L, float(mod_bounds[0][0]) - 0.35)
        rmax_x = max(float(all_bounds_max[0]) - 0.10 * truck_L, float(mod_bounds[1][0]) + 0.85)
        rmin_y = min(float(all_bounds_min[1]) - 0.10, float(mod_bounds[0][1]) - 0.25)
        rmax_y = max(float(all_bounds_max[1]) + 0.10, float(mod_bounds[1][1]) + 0.25)
        rmin_z = max(dom_zmin, min(float(all_bounds_max[2]) - 0.45 * truck_H, float(mod_bounds[0][2]) - 0.20))
        rmax_z = max(float(all_bounds_max[2]), float(mod_bounds[1][2])) + 0.35
    else:
        rmin_x = float(all_bounds_min[0]) + 0.15 * truck_L
        rmax_x = float(all_bounds_max[0]) + 0.25 * truck_L
        rmin_y = float(all_bounds_min[1]) - 0.15
        rmax_y = float(all_bounds_max[1]) + 0.15
        rmin_z = max(dom_zmin, float(all_bounds_max[2]) - 0.45 * truck_H)
        rmax_z = float(all_bounds_max[2]) + 0.35

    roof_min = (round(rmin_x, 3), round(rmin_y, 3), round(rmin_z, 3))
    roof_max = (round(rmax_x, 3), round(rmax_y, 3), round(rmax_z, 3))

    extra_geom = f"""    wakeBox
    {{
        type searchableBox;
        min ({wake_min[0]} {wake_min[1]} {wake_min[2]});
        max ({wake_max[0]} {wake_max[1]} {wake_max[2]});
    }}
    nearTruckBox
    {{
        type searchableBox;
        min ({near_min[0]} {near_min[1]} {near_min[2]});
        max ({near_max[0]} {near_max[1]} {near_max[2]});
    }}
    roofRackBox
    {{
        type searchableBox;
        min ({roof_min[0]} {roof_min[1]} {roof_min[2]});
        max ({roof_max[0]} {roof_max[1]} {roof_max[2]});
    }}"""

    extra_ref_regions = f"""        wakeBox
        {{
            mode inside;
            levels ((1E15 {preset['wake_box_level']}));
        }}
        nearTruckBox
        {{
            mode inside;
            levels ((1E15 {preset['near_box_level']}));
        }}
        roofRackBox
        {{
            mode inside;
            levels ((1E15 {preset['roof_box_level']}));
        }}"""

    # Extra tight refinement box around each mod part (for roof rack holes / crossbars!)
    for p in part_entries:
        if p["role"] == "mod":
            b0 = p["bounds_min"]
            b1 = p["bounds_max"]
            pad = 0.12
            box_name = f"modBox_{p['slug']}"
            extra_geom += f"""
    {box_name}
    {{
        type searchableBox;
        min ({round(b0[0]-pad,3)} {round(b0[1]-pad,3)} {round(max(dom_zmin, b0[2]-pad),3)});
        max ({round(b1[0]+pad*2.5,3)} {round(b1[1]+pad,3)} {round(b1[2]+pad,3)});
    }}"""
            extra_ref_regions += f"""
        {box_name}
        {{
            mode inside;
            levels ((1E15 {preset['mod_surf_level'][0]}));
        }}"""

    loc_in_mesh = (
        round(dom_xmin + 0.15 * (dom_xmax - dom_xmin), 3),
        round(0.5 * (dom_ymin + dom_ymax), 3),
        round(dom_zmax - 0.15 * (dom_zmax - dom_zmin), 3),
    )

    snappy_dict = FOAM_HEADER.format(cls="dictionary", location="system", obj="snappyHexMeshDict") + f"""
castellatedMesh true;
snap            true;
addLayers       {'true' if preset['add_layers'] else 'false'};

geometry
{{
{chr(10).join(geom_blocks)}
{extra_geom}
}};

castellatedMeshControls
{{
    maxLocalCells 2500000;
    maxGlobalCells 18000000;
    minRefinementCells 10;
    maxLoadUnbalance 0.15;
    nCellsBetweenLevels 3;

    features
    (
{chr(10).join(feat_blocks)}
    );

    refinementSurfaces
    {{
{chr(10).join(ref_surf_blocks)}
    }}

    resolveFeatureAngle 30;

    refinementRegions
    {{
{extra_ref_regions}
    }}

    locationInMesh ({loc_in_mesh[0]} {loc_in_mesh[1]} {loc_in_mesh[2]});
    allowFreeStandingZoneFaces true;
}}

snapControls
{{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 40;
    nRelaxIter 5;
    nFeatureSnapIter 10;
    implicitFeatureSnap false;
    explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}}

addLayersControls
{{
    relativeSizes true;
    layers
    {{
{chr(10).join(layer_blocks)}
    }}
    expansionRatio 1.25;
    finalLayerThickness 0.45;
    minThickness 0.1;
    nGrow 0;
    featureAngle 60;
    slipFeatureAngle 30;
    nRelaxIter 5;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 30;
}}

meshQualityControls
{{
    maxNonOrtho 65;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave 80;
    minVol 1e-13;
    minTetQuality -1e30;
    minArea -1;
    minTwist 0.02;
    minDeterminant 0.001;
    minFaceWeight 0.02;
    minVolRatio 0.01;
    minTriangleTwist -1;
    nSmoothScale 4;
    errorReduction 0.75;
}}

writeFlags ( scalarLevels layerSets layerFields );
mergeTolerance 1e-6;
"""
    _write(case_dir / "system" / "snappyHexMeshDict", snappy_dict)

    # 4. decomposeParDict
    decomp_dict = FOAM_HEADER.format(cls="dictionary", location="system", obj="decomposeParDict") + f"""
numberOfSubdomains {n_cores};
method          scotch;
"""
    _write(case_dir / "system" / "decomposeParDict", decomp_dict)

    # 5. transportProperties & turbulenceProperties (RANS initial)
    _write(
        case_dir / "constant" / "transportProperties",
        FOAM_HEADER.format(cls="dictionary", location="constant", obj="transportProperties")
        + f"transportModel  Newtonian;\nnu              [0 2 -1 0 0 0 0] {AIR_NU};\n",
    )
    _write(
        case_dir / "constant" / "turbulenceProperties",
        FOAM_HEADER.format(cls="dictionary", location="constant", obj="turbulenceProperties")
        + """simulationType  RAS;
RAS
{
    RASModel        kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}
""",
    )
    # Also write transient IDDES turbulenceProperties template for phase 2
    _write(
        case_dir / "constant" / "turbulenceProperties.iddes",
        FOAM_HEADER.format(cls="dictionary", location="constant", obj="turbulenceProperties")
        + """simulationType  LES;
LES
{
    LESModel        kOmegaSSTIDDES;
    turbulence      on;
    printCoeffs     on;
    delta           IDDESDelta;
    IDDESDeltaCoeffs
    {
        hmax        maxDeltaxyz;
        hmaxCoeffs  {};
    }
}
""",
    )

    # 6. Initial & Boundary Conditions in 0.orig/
    patch_regex = "(" + "|".join(p["slug"] for p in part_entries) + ")"
    static_slugs = [p["slug"] for p in part_entries if p["slug"] not in rotating_wheel_bcs]
    static_patch_regex = "(" + "|".join(static_slugs) + ")" if static_slugs else patch_regex
    ground_u = f"type fixedValue; value uniform ({speed_ms} 0 0);" if not is_roof_zoom else "type slip;"

    wheel_u_blocks = []
    for w_slug, w_bc in rotating_wheel_bcs.items():
        ox, oy, oz = w_bc["origin"]
        ax, ay, az = w_bc["axis"]
        wheel_u_blocks.append(
            f"""    {w_slug}
    {{
        type            rotatingWallVelocity;
        origin          ({ox} {oy} {oz});
        axis            ({ax} {ay} {az});
        omega           {w_bc['omega']};
    }}"""
        )
    wheel_u_text = ("\n" + "\n".join(wheel_u_blocks)) if wheel_u_blocks else ""

    _write(
        case_dir / "0.orig" / "U",
        FOAM_HEADER.format(cls="volVectorField", location="0", obj="U")
        + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform ({speed_ms} 0 0);

boundaryField
{{
    inlet
    {{
        type            fixedValue;
        value           uniform ({speed_ms} 0 0);
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform (0 0 0);
        value           uniform ({speed_ms} 0 0);
    }}
    ground
    {{
        {ground_u}
    }}
    top
    {{
        type            slip;
    }}
    sides
    {{
        type            slip;
    }}
    "{static_patch_regex}"
    {{
        type            noSlip;
    }}{wheel_u_text}
}}
""",
    )

    _write(
        case_dir / "0.orig" / "p",
        FOAM_HEADER.format(cls="volScalarField", location="0", obj="p")
        + f"""
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;

boundaryField
{{
    inlet
    {{
        type            zeroGradient;
    }}
    outlet
    {{
        type            fixedValue;
        value           uniform 0;
    }}
    ground
    {{
        type            zeroGradient;
    }}
    top
    {{
        type            slip;
    }}
    sides
    {{
        type            slip;
    }}
    "{patch_regex}"
    {{
        type            zeroGradient;
    }}
}}
""",
    )

    _write(
        case_dir / "0.orig" / "k",
        FOAM_HEADER.format(cls="volScalarField", location="0", obj="k")
        + f"""
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {k_inlet};

boundaryField
{{
    inlet           {{ type fixedValue; value uniform {k_inlet}; }}
    outlet          {{ type inletOutlet; inletValue uniform {k_inlet}; value uniform {k_inlet}; }}
    ground          {{ type {'kqRWallFunction; value uniform ' + str(k_inlet) if not is_roof_zoom else 'slip'}; }}
    top             {{ type slip; }}
    sides           {{ type slip; }}
    "{patch_regex}" {{ type kqRWallFunction; value uniform {k_inlet}; }}
}}
""",
    )

    _write(
        case_dir / "0.orig" / "omega",
        FOAM_HEADER.format(cls="volScalarField", location="0", obj="omega")
        + f"""
dimensions      [0 0 -1 0 0 0 0];
internalField   uniform {omega_inlet};

boundaryField
{{
    inlet           {{ type fixedValue; value uniform {omega_inlet}; }}
    outlet          {{ type inletOutlet; inletValue uniform {omega_inlet}; value uniform {omega_inlet}; }}
    ground          {{ type {'omegaWallFunction; value uniform ' + str(omega_inlet) if not is_roof_zoom else 'slip'}; }}
    top             {{ type slip; }}
    sides           {{ type slip; }}
    "{patch_regex}" {{ type omegaWallFunction; value uniform {omega_inlet}; }}
}}
""",
    )

    _write(
        case_dir / "0.orig" / "nut",
        FOAM_HEADER.format(cls="volScalarField", location="0", obj="nut")
        + f"""
dimensions      [0 2 -1 0 0 0 0];
internalField   uniform {nut_inlet};

boundaryField
{{
    inlet           {{ type calculated; value uniform {nut_inlet}; }}
    outlet          {{ type calculated; value uniform {nut_inlet}; }}
    ground          {{ type {'nutkWallFunction; value uniform 0' if not is_roof_zoom else 'slip'}; }}
    top             {{ type slip; }}
    sides           {{ type slip; }}
    "{patch_regex}" {{ type nutkWallFunction; value uniform 0; }}
}}
""",
    )

    # 7. Function objects: total forceCoeffs + per-part forces + cutting planes + probes
    all_patch_list = " ".join(p["slug"] for p in part_entries)
    cof_x = round(float(0.5 * (all_bounds_min[0] + all_bounds_max[0])), 3)
    cof_z = round(float(0.5 * (max(0.0, all_bounds_min[2]) + all_bounds_max[2])), 3)

    per_part_forces = []
    for p in part_entries:
        slug = p["slug"]
        per_part_forces.append(
            f"""
    forces_{slug}
    {{
        type            forces;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        patches         ({slug});
        rho             rhoInf;
        rhoInf          {AIR_DENSITY};
        CofR            ({cof_x} 0 {cof_z});
    }}"""
        )

    probe_locs = "\n            ".join(f"({pr['pos'][0]} {pr['pos'][1]} {pr['pos'][2]})" for pr in probes)
    probes_fo = f"""
    acousticProbes
    {{
        type            probes;
        libs            (sampling);
        writeControl    timeStep;
        writeInterval   1;
        fields          (p U);
        probeLocations
        (
            {probe_locs}
        );
    }}"""

    y_mid = round(0.5 * (float(all_bounds_min[1]) + float(all_bounds_max[1])), 3)
    z_roof_slice = round(float(all_bounds_max[2]) - 0.14, 3)
    if roof_mod_meshes:
        # Slice straight through the roof rack / cargo box / water tank / awning plane above the cab roof
        z_rack_lo = max(base_h + 0.02, float(np.min([m.bounds[0][2] for m in roof_mod_meshes])))
        z_rack_hi = float(np.max([m.bounds[1][2] for m in roof_mod_meshes]))
        z_roof_slice = round(max(base_h + 0.06, 0.5 * (z_rack_lo + z_rack_hi)), 3)

    surfaces_fo = f"""
    cuttingPlanes
    {{
        type            surfaces;
        libs            (sampling);
        writeControl    writeTime;
        surfaceFormat   vtk;
        fields          (p U k omega);
        interpolationScheme cellPoint;
        surfaces
        (
            centerline_y0
            {{
                type        cuttingPlane;
                planeType   pointAndNormal;
                pointAndNormalDict
                {{
                    point   ({cof_x} {y_mid} {cof_z});
                    normal  (0 1 0);
                }}
                interpolate true;
            }}
            roof_z
            {{
                type        cuttingPlane;
                planeType   pointAndNormal;
                pointAndNormalDict
                {{
                    point   ({cof_x} {y_mid} {z_roof_slice});
                    normal  (0 0 1);
                }}
                interpolate true;
            }}
            truck_surface
            {{
                type        patch;
                patches     ({all_patch_list});
                interpolate true;
            }}
        );
    }}"""

    force_coeffs_fo = f"""
    forceCoeffs_total
    {{
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        patches         ({all_patch_list});
        rho             rhoInf;
        rhoInf          {AIR_DENSITY};
        liftDir         (0 0 1);
        dragDir         (1 0 0);
        CofR            ({cof_x} 0 {cof_z});
        pitchAxis       (0 1 0);
        magUInf         {speed_ms};
        lRef            {round(truck_L, 4)};
        Aref            {round(ref_area, 4)};
    }}"""

    # Steady controlDict, fvSchemes, fvSolution
    steady_write_int = max(50, rans_iters)
    control_steady = FOAM_HEADER.format(cls="dictionary", location="system", obj="controlDict") + f"""
application     simpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {rans_iters};
deltaT          1;
writeControl    timeStep;
writeInterval   {steady_write_int};
purgeWrite      2;
writeFormat     binary;
writePrecision  6;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{{
{force_coeffs_fo}
{"".join(per_part_forces)}
{surfaces_fo}
}}
"""
    _write(case_dir / "system" / "controlDict", control_steady)
    _write(case_dir / "system" / "controlDict.steady", control_steady)

    # Optional transient fieldAverage (time-averaged + RMS pressure buffeting on ULTIMATE runs)
    field_avg_fo = ""
    if want_field_average:
        field_avg_fo = f"""
    fieldAverage1
    {{
        type            fieldAverage;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        timeStart       {round(min(0.05, 0.25 * end_time), 4)};
        fields
        (
            p
            {{
                mean        on;
                prime2Mean  on;
                base        time;
            }}
            U
            {{
                mean        on;
                prime2Mean  off;
                base        time;
            }}
        );
    }}"""

    # Transient IDDES controlDict template
    control_transient = FOAM_HEADER.format(cls="dictionary", location="system", obj="controlDict") + f"""
application     pimpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {end_time};
deltaT          {delta_t};
writeControl    adjustableRunTime;
writeInterval   {write_interval};
purgeWrite      2;
writeFormat     binary;
writePrecision  6;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
adjustTimeStep  no;

functions
{{
{force_coeffs_fo}
{"".join(per_part_forces)}
{probes_fo}
{surfaces_fo}{field_avg_fo}
}}
"""
    _write(case_dir / "system" / "controlDict.transient", control_transient)

    # fvSchemes (steady & transient)
    fv_schemes_steady = FOAM_HEADER.format(cls="dictionary", location="system", obj="fvSchemes") + """
ddtSchemes
{
    default         steadyState;
}
gradSchemes
{
    default         cellLimited Gauss linear 1;
    grad(U)         cellLimited Gauss linear 1;
}
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwindV grad(U);
    div(phi,k)      bounded Gauss upwind;
    div(phi,omega)  bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes
{
    default         Gauss linear limited 0.5;
}
interpolationSchemes
{
    default         linear;
}
snGradSchemes
{
    default         limited 0.5;
}
wallDist
{
    method          meshWave;
}
"""
    _write(case_dir / "system" / "fvSchemes", fv_schemes_steady)
    _write(case_dir / "system" / "fvSchemes.steady", fv_schemes_steady)

    fv_schemes_transient = FOAM_HEADER.format(cls="dictionary", location="system", obj="fvSchemes") + """
ddtSchemes
{
    default         Euler;
}
gradSchemes
{
    default         cellLimited Gauss linear 1;
    grad(U)         cellLimited Gauss linear 1;
}
divSchemes
{
    default         none;
    div(phi,U)      Gauss linearUpwindV grad(U);
    div(phi,k)      Gauss limitedLinear 1;
    div(phi,omega)  Gauss limitedLinear 1;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes
{
    default         Gauss linear limited 0.5;
}
interpolationSchemes
{
    default         linear;
}
snGradSchemes
{
    default         limited 0.5;
}
wallDist
{
    method          meshWave;
}
"""
    _write(case_dir / "system" / "fvSchemes.transient", fv_schemes_transient)

    # fvSolution (steady & transient)
    fv_solution_steady = FOAM_HEADER.format(cls="dictionary", location="system", obj="fvSolution") + """
solvers
{
    p
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-6;
        relTol          0.05;
    }
    Phi
    {
        $p;
    }
    "(U|k|omega)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-7;
        relTol          0.1;
    }
}

SIMPLE
{
    nNonOrthogonalCorrectors 1;
    consistent      yes;
    residualControl
    {
        p               1e-4;
        U               1e-4;
        "(k|omega)"     1e-4;
    }
}

potentialFlow
{
    nNonOrthogonalCorrectors 6;
}

relaxationFactors
{
    fields
    {
        p               0.3;
    }
    equations
    {
        U               0.7;
        k               0.5;
        omega           0.5;
    }
}
"""
    _write(case_dir / "system" / "fvSolution", fv_solution_steady)
    _write(case_dir / "system" / "fvSolution.steady", fv_solution_steady)

    fv_solution_transient = FOAM_HEADER.format(cls="dictionary", location="system", obj="fvSolution") + """
solvers
{
    p
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-6;
        relTol          0.02;
    }
    pFinal
    {
        $p;
        relTol          0;
    }
    "(U|k|omega)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-7;
        relTol          0.1;
    }
    "(U|k|omega)Final"
    {
        $U;
        relTol          0;
    }
}

PIMPLE
{
    nOuterCorrectors 2;
    nCorrectors      2;
    nNonOrthogonalCorrectors 2;
    pRefCell         0;
    pRefValue        0;
}

relaxationFactors
{
    equations
    {
        "(U|k|omega)"   0.7;
        "(U|k|omega)Final" 1.0;
    }
}
"""
    _write(case_dir / "system" / "fvSolution.transient", fv_solution_transient)

    # Create empty .foam file for direct ParaView opening
    (case_dir / "case.foam").touch()

    meta = {
        "preset": preset_key,
        "transient": is_transient,
        "roof_zoom": is_roof_zoom,
        "speed_mph": speed_mph,
        "speed_ms": speed_ms,
        "yaw_deg": yaw_deg,
        "stance": stance,
        "rotating_wheels": bool(rotating_wheel_bcs),
        "wheel_bcs": rotating_wheel_bcs,
        "field_average": want_field_average,
        "n_cores": n_cores,
        "rans_iters": rans_iters,
        "delta_t": delta_t,
        "end_time": end_time,
        "ref_area_m2": ref_area,
        "truck_length_m": round(truck_L, 4),
        "truck_width_m": round(truck_W, 4),
        "truck_height_m": round(truck_H, 4),
        "truck_bounds_min": [round(float(v), 4) for v in all_bounds_min],
        "truck_bounds_max": [round(float(v), 4) for v in all_bounds_max],
        "domain_bounds": {
            "min": [dom_xmin, dom_ymin, dom_zmin],
            "max": [dom_xmax, dom_ymax, dom_zmax],
            "cells": [nx, ny, nz],
        },
        "parts": part_entries,
        "probes": probes,
    }
    _write(case_dir / "case_meta.json", json.dumps(meta, indent=2))
    return meta
