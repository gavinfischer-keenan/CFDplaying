"""Post-processing for OpenFOAM runs: force breakdown, engineering KPIs, headless renders, and acoustics."""
from __future__ import annotations

import json
import math
import os
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

from .acoustics import analyze_transient_acoustics, compute_proudman_acoustic_power_db
from .config import AIR_DENSITY


def _find_latest_dat(root: Path, filename: str) -> Path | None:
    if not root.exists():
        return None
    candidates = []
    for d in root.iterdir():
        if d.is_dir():
            p = d / filename
            if p.exists():
                try:
                    candidates.append((float(d.name), p))
                except ValueError:
                    candidates.append((0.0, p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def parse_force_coeffs(case_dir: Path) -> dict[str, Any]:
    """Parse postProcessing/forceCoeffs_total/<time>/coefficient.dat."""
    root = case_dir / "postProcessing" / "forceCoeffs_total"
    dat = _find_latest_dat(root, "coefficient.dat") or _find_latest_dat(root, "forceCoeffs.dat")
    if not dat:
        return {"available": False}

    header_cols: list[str] = []
    times, cds, cls, css = [], [], [], []
    cm_rolls, cm_pitches, cm_yaws = [], [], []

    with dat.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if "Cd" in s and "Cl" in s:
                    header_cols = re.sub(r"[#()]", " ", s).split()
                continue
            vals = s.replace("(", " ").replace(")", " ").split()
            try:
                nums = [float(v) for v in vals]
            except ValueError:
                continue
            if len(nums) < 4:
                continue

            # Map columns dynamically if header present
            if header_cols and "Cd" in header_cols:
                idx_cd = header_cols.index("Cd")
                idx_cl = header_cols.index("Cl") if "Cl" in header_cols else 3
                idx_cs = header_cols.index("Cs") if "Cs" in header_cols else None
                idx_cmr = header_cols.index("CmRoll") if "CmRoll" in header_cols else None
                idx_cmp = header_cols.index("CmPitch") if "CmPitch" in header_cols else None
                idx_cmy = header_cols.index("CmYaw") if "CmYaw" in header_cols else None
                if idx_cd < len(nums) and idx_cl < len(nums):
                    if not math.isfinite(nums[idx_cd]) or abs(nums[idx_cd]) > 20.0:
                        continue
                    times.append(nums[0])
                    cds.append(nums[idx_cd])
                    cls.append(nums[idx_cl])
                    css.append(nums[idx_cs] if (idx_cs is not None and idx_cs < len(nums)) else 0.0)
                    cm_rolls.append(nums[idx_cmr] if (idx_cmr is not None and idx_cmr < len(nums)) else 0.0)
                    cm_pitches.append(nums[idx_cmp] if (idx_cmp is not None and idx_cmp < len(nums)) else 0.0)
                    cm_yaws.append(nums[idx_cmy] if (idx_cmy is not None and idx_cmy < len(nums)) else 0.0)
            else:
                # Standard OpenFOAM ESI order: Time Cd Cs Cl CmRoll CmPitch CmYaw
                if not math.isfinite(nums[1]) or abs(nums[1]) > 20.0:
                    continue
                times.append(nums[0])
                cds.append(nums[1])
                css.append(nums[2])
                cls.append(nums[3])
                cm_rolls.append(nums[4] if len(nums) > 4 else 0.0)
                cm_pitches.append(nums[5] if len(nums) > 5 else 0.0)
                cm_yaws.append(nums[6] if len(nums) > 6 else 0.0)

    if not cds:
        return {"available": False}

    n = len(cds)
    tail_n = max(1, min(60, n // 5))
    cd_mean = float(np.mean(cds[-tail_n:]))
    cl_mean = float(np.mean(cls[-tail_n:]))
    cs_mean = float(np.mean(css[-tail_n:]))
    cm_roll_mean = float(np.mean(cm_rolls[-tail_n:]))
    cm_pitch_mean = float(np.mean(cm_pitches[-tail_n:]))
    cm_yaw_mean = float(np.mean(cm_yaws[-tail_n:]))
    cd_std = float(np.std(cds[-tail_n:]))

    step = max(1, n // 200)
    return {
        "available": True,
        "cd": round(cd_mean, 4),
        "cl": round(cl_mean, 4),
        "cs": round(cs_mean, 4),
        "cm_roll": round(cm_roll_mean, 4),
        "cm_pitch": round(cm_pitch_mean, 4),
        "cm_yaw": round(cm_yaw_mean, 4),
        "cd_std": round(cd_std, 5),
        "history": {
            "time": [round(float(t), 5) for t in times[::step]],
            "cd": [round(float(v), 4) for v in cds[::step]],
            "cl": [round(float(v), 4) for v in cls[::step]],
        },
    }


def parse_part_forces(case_dir: Path, parts_meta: list[dict[str, Any]], q_dyn: float, ref_area: float) -> list[dict[str, Any]]:
    """Parse postProcessing/forces_<slug>/<time>/force.dat for each component."""
    breakdown = []
    for p in parts_meta:
        slug = p["slug"]
        root = case_dir / "postProcessing" / f"forces_{slug}"
        dat = _find_latest_dat(root, "force.dat") or _find_latest_dat(root, "forces.dat")
        if not dat:
            continue

        fx_tot, fz_tot, fx_pres, fx_visc = [], [], [], []
        with dat.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                cleaned = s.replace("(", " ").replace(")", " ").split()
                try:
                    nums = [float(v) for v in cleaned]
                except ValueError:
                    continue
                # OpenFOAM ESI force.dat: Time | total(x y z) | pressure(x y z) | viscous(x y z)
                if len(nums) >= 10:
                    fx_tot.append(nums[1])
                    fz_tot.append(nums[3])
                    fx_pres.append(nums[4])
                    fx_visc.append(nums[7])
                elif len(nums) >= 7:
                    # Older forces.dat: Time | pressure(x y z) | viscous(x y z)
                    fx_pres.append(nums[1])
                    fx_visc.append(nums[4])
                    fx_tot.append(nums[1] + nums[4])
                    fz_tot.append(nums[3] + nums[6])

        if not fx_tot:
            continue
        tail_n = max(1, min(60, len(fx_tot) // 5))
        drag_n = float(np.mean(fx_tot[-tail_n:]))
        lift_n = float(np.mean(fz_tot[-tail_n:]))
        pres_n = float(np.mean(fx_pres[-tail_n:]))
        visc_n = float(np.mean(fx_visc[-tail_n:]))
        delta_cd = drag_n / max(q_dyn * ref_area, 1e-6)
        breakdown.append(
            {
                "id": p["id"],
                "name": p["name"],
                "slug": slug,
                "role": p["role"],
                "category": p["category"],
                "drag_n": round(drag_n, 2),
                "drag_lbf": round(drag_n * 0.224809, 2),
                "pressure_drag_n": round(pres_n, 2),
                "viscous_drag_n": round(visc_n, 2),
                "lift_n": round(lift_n, 2),
                "cd_contribution": round(delta_cd, 4),
            }
        )

    total_drag = sum(b["drag_n"] for b in breakdown)
    if abs(total_drag) > 1e-6:
        for b in breakdown:
            b["drag_pct"] = round(100.0 * b["drag_n"] / total_drag, 1)
    else:
        for b in breakdown:
            b["drag_pct"] = 0.0
    return breakdown


def _find_surface_file(cp_dir: Path, stem: str) -> Path | None:
    for ext in (".vtp", ".vtk"):
        p = cp_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _find_latest_cutting_planes(case_dir: Path) -> Path | None:
    root = case_dir / "postProcessing" / "cuttingPlanes"
    if not root.exists():
        return None
    dirs = []
    for d in root.iterdir():
        if d.is_dir():
            try:
                dirs.append((float(d.name), d))
            except ValueError:
                pass
    if not dirs:
        return None
    dirs.sort(key=lambda x: x[0])
    return dirs[-1][1]


def _render_2d_slice(
    vtk_path: Path,
    axis_h: int,
    axis_v: int,
    scalar_values: np.ndarray,
    title: str,
    cbar_label: str,
    cmap: str,
    vmin: float,
    vmax: float,
    out_png: Path,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    probes: list[dict[str, Any]] | None = None,
    xlabel: str = "X [m]",
    ylabel: str = "Z [m]",
    outline_vtk: Path | None = None,
    outline_slice_axis: int | None = None,
    outline_slice_val: float | None = None,
    preloaded_mesh=None,
    preloaded_tri=None,
    precomputed_outline_pts: np.ndarray | None = None,
) -> bool:
    """Render a VTK cutting plane to a clean dark-mode high-DPI PNG via PyVista + Matplotlib."""
    import pyvista as pv

    mesh = preloaded_mesh if preloaded_mesh is not None else pv.read(str(vtk_path))
    if mesh.n_points < 3 or mesh.n_cells < 1:
        return False
    tri_mesh = preloaded_tri if preloaded_tri is not None else mesh.triangulate()
    pts = tri_mesh.points
    faces = tri_mesh.faces.reshape(-1, 4)[:, 1:4]

    # Map scalar to point data if cell data
    if len(scalar_values) == mesh.n_cells and len(scalar_values) != mesh.n_points:
        mesh.cell_data["_val"] = scalar_values
        tri_mesh = mesh.cell_data_to_point_data().triangulate()
        vals = np.asarray(tri_mesh.point_data["_val"], dtype=np.float64)
    else:
        vals = np.asarray(scalar_values, dtype=np.float64)
        if len(vals) != len(pts):
            return False

    x = pts[:, axis_h]
    y = pts[:, axis_v]
    triang = mtri.Triangulation(x, y, faces)

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=160)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    levels = np.linspace(vmin, vmax, 36)
    vals_clipped = np.clip(vals, vmin, vmax)
    tcf = ax.tricontourf(triang, vals_clipped, levels=levels, cmap=cmap, extend="both")

    # Crisp truck & accessory silhouette outline so geometry stands out unmistakably on Cp, Velocity & Noise slices
    if precomputed_outline_pts is not None and len(precomputed_outline_pts) > 0:
        ax.scatter(
            precomputed_outline_pts[:, 0], precomputed_outline_pts[:, 1],
            c="#ffffff", s=1.4, alpha=0.85, linewidths=0, zorder=8,
        )
    elif outline_vtk is not None and outline_vtk.exists():
        try:
            sm = pv.read(str(outline_vtk))
            if outline_slice_axis is not None and outline_slice_val is not None:
                normal = [0.0, 0.0, 0.0]
                origin = [0.0, 0.0, 0.0]
                normal[outline_slice_axis] = 1.0
                origin[outline_slice_axis] = float(outline_slice_val)
                sl = sm.slice(normal=normal, origin=origin)
                if sl.n_points > 0:
                    spts = sl.points
                    ax.scatter(
                        spts[:, axis_h], spts[:, axis_v],
                        c="#ffffff", s=1.4, alpha=0.85, linewidths=0, zorder=8,
                    )
        except Exception:
            pass

    if probes:
        for idx_p, pr in enumerate(probes):
            px, py = pr["pos"][axis_h], pr["pos"][axis_v]
            ax.scatter([px], [py], c="#ff4d6d", edgecolors="white", s=45, zorder=10, linewidths=1.0)
            y_off = 6 + (idx_p % 3) * 11
            ax.annotate(
                pr["name"],
                (px, py),
                xytext=(4, y_off),
                textcoords="offset points",
                color="#f8fafc",
                fontsize=7.5,
                fontweight="bold",
                zorder=11,
            )

    cbar = fig.colorbar(tcf, ax=ax, pad=0.02, shrink=0.9)
    cbar.set_label(cbar_label, color="#cbd5e1", fontsize=9.5)
    cbar.ax.yaxis.set_tick_params(color="#94a3b8", labelcolor="#cbd5e1", labelsize=8.5)

    ax.set_title(title, color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color="#94a3b8", fontsize=9.5)
    ax.set_ylabel(ylabel, color="#94a3b8", fontsize=9.5)
    ax.tick_params(colors="#94a3b8", labelsize=8.5)
    ax.set_aspect("equal", adjustable="box")
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    for sp in ax.spines.values():
        sp.set_color("#30363d")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_png), dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return True


def _render_surface_cp_3d(
    vtk_path: Path,
    speed_ms: float,
    out_png: Path,
    title: str,
) -> bool:
    """Render 3D isometric surface Cp map of the truck using headless PyVista (with safe OSMesa/Xvfb fallback)."""
    import pyvista as pv

    mesh = pv.read(str(vtk_path))
    if mesh.n_points < 3 or "p" not in mesh.array_names:
        return False

    q_kin = 0.5 * (speed_ms ** 2)
    p_arr = np.asarray(mesh["p"], dtype=np.float64)
    cp = p_arr / max(q_kin, 1e-6)
    mesh["Cp"] = np.clip(cp, -1.5, 1.0)

    try:
        os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
        pv.OFF_SCREEN = True
        if not os.environ.get("DISPLAY"):
            try:
                pv.start_xvfb()
            except Exception:
                pass
        plotter = pv.Plotter(off_screen=True, window_size=(1280, 760))
        plotter.set_background("#0d1117")
        plotter.add_mesh(
            mesh,
            scalars="Cp",
            cmap="RdBu_r",
            clim=[-0.85, 0.85],
            smooth_shading=True,
            scalar_bar_args={
                "title": "Surface Cp",
                "color": "#e2e8f0",
                "vertical": True,
            },
        )
        plotter.add_text(title, position="upper_left", color="#f8fafc", font_size=12)
        b = mesh.bounds
        cx, cy, cz = 0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5])
        L = max(1.0, b[1] - b[0])
        plotter.camera_position = [
            (cx - 1.15 * L, cy - 0.95 * L, cz + 0.55 * L),
            (cx, cy, cz),
            (0, 0, 1),
        ]
        out_png.parent.mkdir(parents=True, exist_ok=True)
        plotter.screenshot(str(out_png))
        plotter.close()
        return True
    except Exception:
        # Pure Matplotlib 2D side-projection fallback if headless OpenGL fails
        pts = mesh.points
        fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#0d1117")
        sc = ax.scatter(pts[:, 0], pts[:, 2], c=mesh["Cp"], cmap="coolwarm", vmin=-1.2, vmax=1.0, s=1.2)
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("Surface Cp", color="#cbd5e1")
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, color="#f8fafc")
        ax.tick_params(colors="#94a3b8")
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(str(out_png), dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        return True


def postprocess_case(case_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Run complete post-processing: forces, KPIs, renders, broadband & transient acoustics."""
    speed_ms = float(meta["speed_ms"])
    speed_mph = float(meta["speed_mph"])
    ref_area = float(meta["ref_area_m2"])
    q_dyn = 0.5 * AIR_DENSITY * (speed_ms ** 2)

    fc = parse_force_coeffs(case_dir)
    part_forces = parse_part_forces(case_dir, meta.get("parts", []), q_dyn, ref_area)

    cd = fc.get("cd", 0.0)
    cl = fc.get("cl", 0.0)
    cs = fc.get("cs", 0.0)
    cm_roll = fc.get("cm_roll", 0.0)
    cm_pitch = fc.get("cm_pitch", 0.0)
    cm_yaw = fc.get("cm_yaw", 0.0)
    l_ref = float(meta.get("truck_length_m", 5.33))
    cda_m2 = round(cd * ref_area, 4)
    drag_n = round(q_dyn * cda_m2, 2)
    drag_lbf = round(drag_n * 0.224809, 2)
    lift_n = round(q_dyn * cl * ref_area, 2)
    side_force_n = round(q_dyn * cs * ref_area, 2)
    roll_moment_nm = round(q_dyn * cm_roll * ref_area * l_ref, 2)
    pitch_moment_nm = round(q_dyn * cm_pitch * ref_area * l_ref, 2)
    yaw_moment_nm = round(q_dyn * cm_yaw * ref_area * l_ref, 2)
    aero_power_kw = round((drag_n * speed_ms) / 1000.0, 2)
    aero_power_hp = round(aero_power_kw * 1.34102, 2)

    # Estimate highway gasoline consumption attributable to aero drag alone:
    # ~26% drivetrain+engine efficiency, 33.7 kWh/gal gasoline
    fuel_gal_per_hr_aero = (aero_power_kw / 0.26) / 33.7 if aero_power_kw > 0 else 0.0
    aero_gal_per_100mi = round((fuel_gal_per_hr_aero / max(speed_mph, 1.0)) * 100.0, 3)

    # Render cutting planes & surface Cp
    renders: dict[str, str] = {}
    broadband_peak_db = None
    broadband_mean_roof_db = None

    cp_dir = _find_latest_cutting_planes(case_dir)
    renders_dir = case_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    bmin = meta["truck_bounds_min"]
    bmax = meta["truck_bounds_max"]
    L = float(meta["truck_length_m"])
    W = float(meta["truck_width_m"])
    H = float(meta["truck_height_m"])
    dom_zmin = float(meta["domain_bounds"]["min"][2])

    xlim_side = (bmin[0] - 0.55 * L, bmax[0] + 1.15 * L)
    ylim_side = (dom_zmin, bmax[2] + 0.85 * H)

    if cp_dir:
        import pyvista as pv

        y0_vtk = _find_surface_file(cp_dir, "centerline_y0")
        surf_vtk_ref = _find_surface_file(cp_dir, "truck_surface")
        surf_mesh_ref = pv.read(str(surf_vtk_ref)) if surf_vtk_ref else None
        if y0_vtk:
            m = pv.read(str(y0_vtk))
            m_tri = m.triangulate()
            y_slice_val = float(0.5 * (m.bounds[2] + m.bounds[3]))
            y0_outline = None
            if surf_mesh_ref is not None:
                try:
                    sl = surf_mesh_ref.slice(normal=[0.0, 1.0, 0.0], origin=[0.0, y_slice_val, 0.0])
                    if sl.n_points > 0:
                        y0_outline = sl.points[:, [0, 2]]
                except Exception:
                    pass
            if "U" in m.array_names:
                u_mag = np.linalg.norm(np.asarray(m["U"], dtype=np.float64), axis=1)
                if _render_2d_slice(
                    y0_vtk, 0, 2, u_mag,
                    f"Centerline Velocity Magnitude ({speed_mph:.0f} mph)",
                    "Velocity |U| [m/s]", "turbo", 0.0, speed_ms * 1.45,
                    renders_dir / "centerline_velocity.png",
                    xlim=xlim_side, ylim=ylim_side,
                    probes=None,
                    preloaded_mesh=m, preloaded_tri=m_tri, precomputed_outline_pts=y0_outline,
                ):
                    renders["centerline_velocity"] = "centerline_velocity.png"

            if "p" in m.array_names:
                cp_vals = np.asarray(m["p"], dtype=np.float64) / max(0.5 * speed_ms ** 2, 1e-6)
                if _render_2d_slice(
                    y0_vtk, 0, 2, cp_vals,
                    f"Centerline Pressure Coefficient Cp ({speed_mph:.0f} mph)",
                    "Pressure Coeff Cp [-]", "RdBu_r", -0.75, 0.75,
                    renders_dir / "centerline_cp.png",
                    xlim=xlim_side, ylim=ylim_side,
                    probes=None,
                    preloaded_mesh=m, preloaded_tri=m_tri, precomputed_outline_pts=y0_outline,
                ):
                    renders["centerline_cp"] = "centerline_cp.png"

            if "k" in m.array_names and "omega" in m.array_names:
                k_arr = np.asarray(m["k"], dtype=np.float64)
                om_arr = np.asarray(m["omega"], dtype=np.float64)
                lw_db = compute_proudman_acoustic_power_db(k_arr, om_arr)
                # Compute broadband index specifically in the roof / windshield / rack box
                pts = m.points if len(lw_db) == m.n_points else m.cell_centers().points
                roof_mask = (
                    (pts[:, 0] >= bmin[0] + 0.1 * L)
                    & (pts[:, 0] <= bmax[0] + 0.3 * L)
                    & (pts[:, 2] >= max(dom_zmin, bmax[2] - 0.4 * H))
                    & (pts[:, 2] <= bmax[2] + 0.45 * H)
                )
                if np.any(roof_mask):
                    broadband_peak_db = round(float(np.percentile(lw_db[roof_mask], 99)), 1)
                    broadband_mean_roof_db = round(float(np.mean(lw_db[roof_mask])), 1)

                vmax_db = max(65.0, float(np.percentile(lw_db, 99.5)))
                vmin_db = max(0.0, vmax_db - 45.0)
                if _render_2d_slice(
                    y0_vtk, 0, 2, lw_db,
                    f"Broadband Wind Noise Source Map — Proudman Acoustic Power ({speed_mph:.0f} mph)",
                    "Acoustic Power Level Lw [dB]", "inferno", vmin_db, vmax_db,
                    renders_dir / "centerline_noise.png",
                    xlim=xlim_side, ylim=ylim_side,
                    probes=None,
                    preloaded_mesh=m, preloaded_tri=m_tri, precomputed_outline_pts=y0_outline,
                ):
                    renders["centerline_noise"] = "centerline_noise.png"

        roof_vtk = _find_surface_file(cp_dir, "roof_z")
        if roof_vtk:
            mr = pv.read(str(roof_vtk))
            mr_tri = mr.triangulate()
            z_slice_val = float(0.5 * (mr.bounds[4] + mr.bounds[5]))
            rz_outline = None
            if surf_mesh_ref is not None:
                try:
                    sl = surf_mesh_ref.slice(normal=[0.0, 0.0, 1.0], origin=[0.0, 0.0, z_slice_val])
                    if sl.n_points > 0:
                        rz_outline = sl.points[:, [0, 1]]
                except Exception:
                    pass
            if "U" in mr.array_names:
                u_mag_r = np.linalg.norm(np.asarray(mr["U"], dtype=np.float64), axis=1)
                if _render_2d_slice(
                    roof_vtk, 0, 1, u_mag_r,
                    f"Top-Down Roof / Rack Slice Velocity at Z={z_slice_val:.2f}m ({speed_mph:.0f} mph)",
                    "Velocity |U| [m/s]", "turbo", 0.0, speed_ms * 1.4,
                    renders_dir / "roof_plan_velocity.png",
                    xlim=(bmin[0] - 0.35 * L, bmax[0] + 0.85 * L),
                    ylim=(bmin[1] - 0.6 * W, bmax[1] + 0.6 * W),
                    xlabel="X [m]", ylabel="Y [m]",
                    preloaded_mesh=mr, preloaded_tri=mr_tri, precomputed_outline_pts=rz_outline,
                ):
                    renders["roof_plan_velocity"] = "roof_plan_velocity.png"

        surf_vtk = _find_surface_file(cp_dir, "truck_surface")
        if surf_vtk:
            if _render_surface_cp_3d(
                surf_vtk, speed_ms,
                renders_dir / "surface_cp.png",
                f"3D Surface Pressure Cp ({speed_mph:.0f} mph)",
            ):
                renders["surface_cp"] = "surface_cp.png"

    # Transient aeroacoustics (virtual mic FFT / SPL / whistle detection / WAV synthesis)
    acoustics = analyze_transient_acoustics(case_dir, meta.get("probes", []), speed_ms)
    acoustics["broadband_roof_peak_db"] = broadband_peak_db
    acoustics["broadband_roof_mean_db"] = broadband_mean_roof_db

    # Parse cell count from checkMesh log if available
    cell_count = None
    cm_log = case_dir / "log.checkMesh"
    if cm_log.exists():
        txt = cm_log.read_text(encoding="utf-8", errors="ignore")
        m_cells = re.search(r"cells:\s+(\d+)", txt)
        if m_cells:
            cell_count = int(m_cells.group(1))

    metrics = {
        "cd": cd,
        "cl": cl,
        "cs": cs,
        "cm_roll": cm_roll,
        "cm_pitch": cm_pitch,
        "cm_yaw": cm_yaw,
        "cd_std": fc.get("cd_std", 0.0),
        "ref_area_m2": ref_area,
        "cda_m2": cda_m2,
        "cda_ft2": round(cda_m2 * 10.7639, 3),
        "drag_n": drag_n,
        "drag_lbf": drag_lbf,
        "lift_n": lift_n,
        "side_force_n": side_force_n,
        "roll_moment_nm": roll_moment_nm,
        "pitch_moment_nm": pitch_moment_nm,
        "yaw_moment_nm": yaw_moment_nm,
        "rotating_wheels": bool(meta.get("rotating_wheels", False)),
        "aero_power_kw": aero_power_kw,
        "aero_power_hp": aero_power_hp,
        "aero_gal_per_100mi": aero_gal_per_100mi,
        "speed_mph": speed_mph,
        "speed_ms": speed_ms,
        "yaw_deg": float(meta["yaw_deg"]),
        "cell_count": cell_count,
        "force_history": fc.get("history", {}),
        "part_breakdown": part_forces,
        "renders": renders,
        "acoustics": acoustics,
    }

    (case_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


MULTISLICE_NAMES = (
    "z1_roof", "z2_windows", "z3_doors", "z4_wheels",
    "y1_driver_outer", "y2_driver_quarter", "y3_centerline", "y4_pass_quarter", "y5_pass_outer",
)


def list_available_3d_surfaces(case_dir: Path) -> list[str]:
    """Return available 3D VTK/VTP cuttingPlane/patch/multiSlice surface names for interactive viewing."""
    from .diagnostics import find_multislice_vtp, find_wake_balloon_vtp

    cp_dir = _find_latest_cutting_planes(case_dir)
    out = []
    if cp_dir:
        for name in ("truck_surface", "centerline_y0", "roof_z"):
            if _find_surface_file(cp_dir, name) is not None:
                out.append(name)
    for sname in MULTISLICE_NAMES:
        if find_multislice_vtp(case_dir, sname) is not None:
            out.append(sname)
    if find_wake_balloon_vtp(case_dir) is not None:
        out.append("wake_balloon")
    return out


_SURFACE_TRI_CACHE: OrderedDict[tuple[str, float, bool], tuple[Any, str, str]] = OrderedDict()
_SURFACE_CACHE_MAX = 12


def _get_prepared_3d_surface(surf_path: Path, surface_name: str, meta: dict[str, Any], clip_slices: bool):
    """Read, clip, triangulate, and cache base64 positions/indices once per surface file (speeds up field switches 20x)."""
    import base64
    import pyvista as pv

    cache_key = (str(surf_path), surf_path.stat().st_mtime, bool(clip_slices))
    cached = _SURFACE_TRI_CACHE.get(cache_key)
    if cached is not None:
        _SURFACE_TRI_CACHE.move_to_end(cache_key)
        return cached

    mesh = pv.read(str(surf_path))
    if mesh.n_points < 3 or mesh.n_cells < 1:
        raise ValueError(f"Surface '{surface_name}' is empty")

    if clip_slices and surface_name != "truck_surface":
        bmin = meta["truck_bounds_min"]
        bmax = meta["truck_bounds_max"]
        L = float(meta["truck_length_m"])
        W = float(meta["truck_width_m"])
        H = float(meta["truck_height_m"])
        dom_zmin = float(meta["domain_bounds"]["min"][2])
        clip_box = (
            bmin[0] - 0.65 * L,
            bmax[0] + 1.35 * L,
            bmin[1] - 0.85 * W,
            bmax[1] + 0.85 * W,
            dom_zmin - 0.05,
            bmax[2] + 0.95 * H,
        )
        clipped = mesh.clip_box(clip_box, invert=False)
        if clipped.n_cells > 0:
            mesh = clipped

    if len(mesh.point_data.keys()) == 0 and len(mesh.cell_data.keys()) > 0:
        mesh = mesh.cell_data_to_point_data()
    tri = mesh.extract_surface().triangulate() if not isinstance(mesh, pv.PolyData) else mesh.triangulate()

    if tri.n_cells > 350_000:
        reduction = min(0.8, 1.0 - (300_000.0 / tri.n_cells))
        try:
            tri = tri.decimate_pro(reduction, preserve_topology=True, boundary_vertex_deletion=False)
        except Exception:
            pass

    pts = np.asarray(tri.points, dtype=np.float32)
    faces_raw = np.asarray(tri.faces, dtype=np.int64).reshape(-1, 4)
    indices = faces_raw[:, 1:4].astype(np.uint32).ravel()
    pos_b64 = base64.b64encode(pts.tobytes()).decode("ascii")
    idx_b64 = base64.b64encode(indices.tobytes()).decode("ascii")

    val = (tri, pos_b64, idx_b64)
    _SURFACE_TRI_CACHE[cache_key] = val
    while len(_SURFACE_TRI_CACHE) > _SURFACE_CACHE_MAX:
        _SURFACE_TRI_CACHE.popitem(last=False)
    return val


def extract_surface_3d_payload(
    case_dir: Path,
    surface_name: str,
    field: str,
    meta: dict[str, Any],
    clip_slices: bool = True,
) -> dict[str, Any]:
    """Extract a compact triangulated, vertex-colored 3D mesh payload for Three.js WebGL viewing."""
    import base64
    from .diagnostics import compute_surface_drag_density_pa, find_multislice_vtp

    allowed = ("truck_surface", "centerline_y0", "roof_z") + MULTISLICE_NAMES
    if surface_name not in allowed:
        raise ValueError(f"Unknown surface '{surface_name}'")

    surf_path: Path | None = None
    if surface_name in MULTISLICE_NAMES:
        surf_path = find_multislice_vtp(case_dir, surface_name)
    else:
        cp_dir = _find_latest_cutting_planes(case_dir)
        if cp_dir:
            surf_path = _find_surface_file(cp_dir, surface_name)
    if not surf_path:
        raise FileNotFoundError(f"Surface '{surface_name}' not available for this run")

    tri, pos_b64, idx_b64 = _get_prepared_3d_surface(surf_path, surface_name, meta, clip_slices)
    n_pts = int(tri.n_points)
    n_tris = int(tri.n_cells)

    speed_ms = float(meta.get("speed_ms", 31.29))
    cmap_name = "coolwarm"
    unit = "Cp [-]"
    label = "Pressure Coefficient Cp"
    vmin, vmax = -1.2, 1.0

    if field == "solid":
        rgb = np.full((n_pts, 3), [120, 134, 154], dtype=np.uint8)
        cmap_stops = ["#78869a", "#78869a"]
        unit = ""
        label = "Solid Truck Geometry"
        vmin, vmax = 0.0, 1.0
    else:
        if field == "drag_density" and surface_name == "truck_surface" and "p" in tri.point_data:
            vals = compute_surface_drag_density_pa(tri)
            cmap_name = "RdBu_r"
            q_pa = 0.5 * AIR_DENSITY * (speed_ms ** 2)
            vmax = round(q_pa * 0.50, 1)
            vmin = -vmax
            unit = "N/m²"
            label = "Local Surface Drag Density (+Red = Drag)"
        elif field == "u_mag" and ("U" in tri.point_data or "p" in tri.point_data):
            if surface_name == "truck_surface" and "p" in tri.point_data:
                # On a noSlip wall U=0; compute outer boundary-layer edge speed U_edge = U_inf * sqrt(max(0, 1 - Cp))
                cp_arr = np.asarray(tri.point_data["p"], dtype=np.float64) / max(0.5 * speed_ms ** 2, 1e-6)
                vals = speed_ms * np.sqrt(np.clip(1.0 - cp_arr, 0.0, 2.5))
                label = "Near-Surface Flow Speed |U_edge|"
            else:
                vals = np.linalg.norm(np.asarray(tri.point_data["U"], dtype=np.float64), axis=1)
                label = "Velocity Magnitude |U|"
            cmap_name = "turbo"
            vmin, vmax = 0.0, round(speed_ms * 1.38, 2)
            unit = "m/s"
        elif field == "noise_db" and "k" in tri.point_data and "omega" in tri.point_data:
            vals = compute_proudman_acoustic_power_db(
                np.asarray(tri.point_data["k"], dtype=np.float64),
                np.asarray(tri.point_data["omega"], dtype=np.float64),
            )
            cmap_name = "inferno"
            vmax = round(max(65.0, float(np.percentile(vals, 99.5))), 1)
            vmin = round(max(0.0, vmax - 36.0), 1)
            unit = "dB"
            label = "Broadband Wind Noise Lw"
        elif "p" in tri.point_data:
            vals = np.asarray(tri.point_data["p"], dtype=np.float64) / max(0.5 * speed_ms ** 2, 1e-6)
            cmap_name = "RdBu_r"
            vmin, vmax = -0.85, 0.85
            unit = "Cp"
            label = "Surface Pressure Coefficient Cp"
        else:
            vals = np.zeros(n_pts, dtype=np.float64)

        cmap = plt.get_cmap(cmap_name)
        norm = np.clip((vals - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
        if cmap_name == "RdBu_r":
            # Mild symmetric contrast curve around 0.5 so subtle blue/red aerodynamic shading pops clearly
            s = (norm - 0.5) * 2.0
            norm = 0.5 + 0.5 * np.sign(s) * (np.abs(s) ** 0.78)
        rgba = cmap(norm)
        rgb = np.clip(rgba[:, :3] * 255.0, 0, 255).astype(np.uint8)
        # 9 hex color stops for CSS legend bar
        stops_rgba = cmap(np.linspace(0.0, 1.0, 9))
        cmap_stops = [
            "#{:02x}{:02x}{:02x}".format(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
            for c in stops_rgba
        ]

    b = tri.bounds
    return {
        "surface": surface_name,
        "field": field,
        "label": label,
        "unit": unit,
        "vmin": vmin,
        "vmax": vmax,
        "cmap_stops": cmap_stops,
        "n_vertices": n_pts,
        "n_triangles": n_tris,
        "bounds": [round(float(x), 4) for x in b],
        "probes": meta.get("probes", []),
        "positions_b64": pos_b64,
        "indices_b64": idx_b64,
        "colors_b64": base64.b64encode(rgb.tobytes()).decode("ascii"),
    }

