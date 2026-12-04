"""Post-processing for OpenFOAM runs: force breakdown, engineering KPIs, headless renders, and acoustics."""
from __future__ import annotations

import json
import math
import os
import re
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
                if idx_cd < len(nums) and idx_cl < len(nums):
                    times.append(nums[0])
                    cds.append(nums[idx_cd])
                    cls.append(nums[idx_cl])
                    css.append(nums[idx_cs] if (idx_cs is not None and idx_cs < len(nums)) else 0.0)
            else:
                # Standard OpenFOAM ESI order: Time Cd Cs Cl CmRoll CmPitch CmYaw
                times.append(nums[0])
                cds.append(nums[1])
                css.append(nums[2])
                cls.append(nums[3])

    if not cds:
        return {"available": False}

    n = len(cds)
    tail_n = max(1, min(60, n // 5))
    cd_mean = float(np.mean(cds[-tail_n:]))
    cl_mean = float(np.mean(cls[-tail_n:]))
    cs_mean = float(np.mean(css[-tail_n:]))
    cd_std = float(np.std(cds[-tail_n:]))

    step = max(1, n // 200)
    return {
        "available": True,
        "cd": round(cd_mean, 4),
        "cl": round(cl_mean, 4),
        "cs": round(cs_mean, 4),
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
) -> bool:
    """Render a VTK cutting plane to a clean dark-mode high-DPI PNG via PyVista + Matplotlib."""
    import pyvista as pv

    mesh = pv.read(str(vtk_path))
    if mesh.n_points < 3 or mesh.n_cells < 1:
        return False
    tri_mesh = mesh.triangulate()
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

    if probes:
        for pr in probes:
            px, py = pr["pos"][axis_h], pr["pos"][axis_v]
            ax.scatter([px], [py], c="#ff4d6d", edgecolors="white", s=45, zorder=10, linewidths=1.0)
            ax.annotate(
                pr["name"],
                (px, py),
                xytext=(4, 5),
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
            cmap="coolwarm",
            clim=[-1.2, 1.0],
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
    cda_m2 = round(cd * ref_area, 4)
    drag_n = round(q_dyn * cda_m2, 2)
    drag_lbf = round(drag_n * 0.224809, 2)
    lift_n = round(q_dyn * cl * ref_area, 2)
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
        if y0_vtk:
            m = pv.read(str(y0_vtk))
            if "U" in m.array_names:
                u_mag = np.linalg.norm(np.asarray(m["U"], dtype=np.float64), axis=1)
                if _render_2d_slice(
                    y0_vtk, 0, 2, u_mag,
                    f"Centerline Velocity Magnitude ({speed_mph:.0f} mph)",
                    "Velocity |U| [m/s]", "turbo", 0.0, speed_ms * 1.45,
                    renders_dir / "centerline_velocity.png",
                    xlim=xlim_side, ylim=ylim_side,
                    probes=meta.get("probes"),
                ):
                    renders["centerline_velocity"] = "centerline_velocity.png"

            if "p" in m.array_names:
                cp_vals = np.asarray(m["p"], dtype=np.float64) / max(0.5 * speed_ms ** 2, 1e-6)
                if _render_2d_slice(
                    y0_vtk, 0, 2, cp_vals,
                    f"Centerline Pressure Coefficient Cp ({speed_mph:.0f} mph)",
                    "Pressure Coeff Cp [-]", "coolwarm", -1.2, 1.0,
                    renders_dir / "centerline_cp.png",
                    xlim=xlim_side, ylim=ylim_side,
                    probes=meta.get("probes"),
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
                    probes=meta.get("probes"),
                ):
                    renders["centerline_noise"] = "centerline_noise.png"

        roof_vtk = _find_surface_file(cp_dir, "roof_z")
        if roof_vtk:
            mr = pv.read(str(roof_vtk))
            if "U" in mr.array_names:
                u_mag_r = np.linalg.norm(np.asarray(mr["U"], dtype=np.float64), axis=1)
                if _render_2d_slice(
                    roof_vtk, 0, 1, u_mag_r,
                    f"Top-Down Roof / Rack Slice Velocity ({speed_mph:.0f} mph)",
                    "Velocity |U| [m/s]", "turbo", 0.0, speed_ms * 1.4,
                    renders_dir / "roof_plan_velocity.png",
                    xlim=(bmin[0] - 0.35 * L, bmax[0] + 0.85 * L),
                    ylim=(bmin[1] - 0.6 * W, bmax[1] + 0.6 * W),
                    xlabel="X [m]", ylabel="Y [m]",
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
        "cd_std": fc.get("cd_std", 0.0),
        "ref_area_m2": ref_area,
        "cda_m2": cda_m2,
        "cda_ft2": round(cda_m2 * 10.7639, 3),
        "drag_n": drag_n,
        "drag_lbf": drag_lbf,
        "lift_n": lift_n,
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
