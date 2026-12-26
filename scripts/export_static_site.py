#!/usr/bin/env python3
"""Export all completed TruckCFD Studio runs into a self-contained, zero-compute static website.

Runs on cfd-compute (where /srv/cfd/cases & /srv/cfd/library live) and outputs a complete
static bundle ready for Tripofisch.com (/srv/tripofisch/current/windtunnel-app/):
  - Full Faceted 6-Column Configurator + Pin-to-Multi-Compare
  - All 27 MRI Flow Slices per run (WebP) + Lightbox
  - Full Interactive 3D Viewer: truck_surface (Cp, Drag Density, U_edge, Solid),
    Y & Z flow slices (|U|, Cp, Noise), 3D Wake Balloon, and all 13 Smoke-Wand Streamer Rakes
  - Solution Hunter Hotspots & Aeroacoustics FFT + Virtual Mic WAV audio
  - 100% Client-Side Aircraft-Style Weight & Balance / Crosswind Tip-Over Physics

Usage (on cfd-compute):
    /opt/cfd-studio/.venv/bin/python /opt/cfd-studio/scripts/export_static_site.py \
        --frontend /opt/cfd-studio/static_app \
        --out /srv/cfd/static_export
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfd_studio.config import AIR_DENSITY
from cfd_studio.db import get_setting, list_parts, list_runs
from cfd_studio.diagnostics import (
    compute_surface_drag_density_pa,
    find_multislice_vtp,
    find_wake_balloon_vtp,
)
from cfd_studio.postprocess import (
    _find_latest_cutting_planes,
    _find_surface_file,
    compute_proudman_acoustic_power_db,
)
from cfd_studio.stability import (
    BASE_VEHICLE_DEFAULTS,
    _compute_part_geo_props,
    default_weight_for_part,
)


def _cmap_rgb_and_stops(vals: np.ndarray, cmap_name: str, vmin: float, vmax: float) -> tuple[np.ndarray, list[str]]:
    cmap = plt.get_cmap(cmap_name)
    norm = np.clip((vals - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    if cmap_name == "RdBu_r":
        s = (norm - 0.5) * 2.0
        norm = 0.5 + 0.5 * np.sign(s) * (np.abs(s) ** 0.78)
    rgba = cmap(norm)
    rgb = np.clip(rgba[:, :3] * 255.0, 0, 255).astype(np.uint8)
    stops_rgba = cmap(np.linspace(0.0, 1.0, 9))
    stops = [
        "#{:02x}{:02x}{:02x}".format(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
        for c in stops_rgba
    ]
    return rgb, stops


def _decimate_polydata(mesh, target_tris: int):
    import pyvista as pv

    if len(mesh.point_data.keys()) == 0 and len(mesh.cell_data.keys()) > 0:
        mesh = mesh.cell_data_to_point_data()
    tri = mesh.extract_surface().triangulate() if not isinstance(mesh, pv.PolyData) else mesh.triangulate()
    if tri.n_cells > target_tris:
        reduction = min(0.92, max(0.05, 1.0 - (float(target_tris) / float(tri.n_cells))))
        try:
            dec = tri.decimate_pro(
                reduction,
                preserve_topology=False,
                boundary_vertex_deletion=True,
                splitting=True,
            )
            if dec.n_cells >= 100 and dec.n_points >= 50:
                tri = dec.triangulate()
        except Exception:
            try:
                dec = tri.decimate(reduction)
                if dec.n_cells >= 100:
                    tri = dec.triangulate()
            except Exception:
                pass
    return tri


def _clip_slice_mesh(mesh, meta: dict[str, Any]):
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
    return clipped if clipped.n_cells > 0 else mesh


def _append_aligned(buf: bytearray, data: bytes, align: int = 4) -> tuple[int, int]:
    rem = len(buf) % align
    if rem:
        buf.extend(b"\x00" * (align - rem))
    offset = len(buf)
    buf.extend(data)
    return offset, len(data)


def _export_single_run(task: dict[str, Any]) -> dict[str, Any]:
    """Export one completed run's WebP slices, audio, compact streamlines, and packed 3D binary."""
    import pyvista as pv

    run_id = task["id"]
    case_dir = Path(task["case_dir"])
    run_out = Path(task["out_dir"]) / "data" / "runs" / run_id
    force = bool(task["force"])

    slices_out = run_out / "slices"
    slices_out.mkdir(parents=True, exist_ok=True)

    # 1. Convert all 2D slices + surface_cp PNGs -> WebP
    renders_dir = case_dir / "renders"
    available_slices: dict[str, str] = {}
    if renders_dir.exists():
        png_jobs: list[tuple[Path, str]] = []
        sl_dir = renders_dir / "slices"
        if sl_dir.exists():
            for p in sorted(sl_dir.glob("*.png")):
                png_jobs.append((p, p.stem))
        for extra in ("surface_cp", "centerline_velocity", "centerline_cp", "centerline_noise", "roof_plan_velocity"):
            ep = renders_dir / f"{extra}.png"
            if ep.exists():
                png_jobs.append((ep, extra))

        for src_png, stem in png_jobs:
            dst_webp = slices_out / f"{stem}.webp"
            if force or not dst_webp.exists() or dst_webp.stat().st_mtime < src_png.stat().st_mtime:
                with Image.open(src_png) as im:
                    if im.mode not in ("RGB", "RGBA"):
                        im = im.convert("RGB")
                    im.save(dst_webp, format="WEBP", quality=84, method=4)
            available_slices[stem] = f"data/runs/{run_id}/slices/{stem}.webp"

    # 2. Copy Virtual Microphone WAV audio files (ULTIMATE / Whistle Hunter runs)
    audio_files: dict[str, str] = {}
    audio_src = renders_dir / "audio"
    if audio_src.exists():
        audio_out = run_out / "audio"
        audio_out.mkdir(parents=True, exist_ok=True)
        for wav in sorted(audio_src.glob("*.wav")):
            dst = audio_out / wav.name
            if force or not dst.exists():
                shutil.copy2(wav, dst)
            audio_files[wav.stem] = f"data/runs/{run_id}/audio/{wav.name}"

    # 3. Compact 3D Streamlines JSON (round coordinates to 3 decimals to shrink ~45%)
    stream_src = case_dir / "streamlines_3d.json"
    stream_dst = run_out / "streamlines.json"
    has_streamlines = False
    if stream_src.exists():
        has_streamlines = True
        if force or not stream_dst.exists() or stream_dst.stat().st_mtime < stream_src.stat().st_mtime:
            raw_s = json.loads(stream_src.read_text(encoding="utf-8"))
            slim_rakes = {}
            for rkey, rval in (raw_s.get("rakes") or {}).items():
                slim_lines = []
                for ln in (rval.get("lines") or []):
                    pts = [round(float(x), 3) for x in (ln.get("pts") or [])]
                    rgb = [int(c) for c in (ln.get("rgb") or [])]
                    slim_lines.append({"pts": pts, "rgb": rgb})
                slim_rakes[rkey] = {"label": rval.get("label", rkey), "lines": slim_lines}
            out_s = {
                "unit": raw_s.get("unit", "m/s"),
                "vmin": raw_s.get("vmin", 0.0),
                "vmax": raw_s.get("vmax", 43.0),
                "cmap_stops": raw_s.get("cmap_stops", []),
                "rakes": slim_rakes,
            }
            stream_dst.write_text(json.dumps(out_s, separators=(",", ":")), encoding="utf-8")

    # 4. Packed 3D Binary Mesh (truck_surface + y3_centerline + z1_roof + wake_balloon)
    mesh_json_path = run_out / "mesh3d.json"
    mesh_bin_path = run_out / "mesh3d.bin"
    meta_path = case_dir / "case_meta.json"
    has_3d = False
    if meta_path.exists():
        if not force and mesh_json_path.exists() and mesh_bin_path.exists():
            has_3d = True
        else:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            speed_ms = float(meta.get("speed_ms", 31.29))
            cp_dir = _find_latest_cutting_planes(case_dir)
            bin_buf = bytearray()
            surfaces_hdr: dict[str, Any] = {}

            def pack_surface(surf_key: str, vtp_path: Path | None, target_tris: int, clip: bool, fields_to_pack: list[str]):
                if vtp_path is None or not vtp_path.exists():
                    return
                mesh = pv.read(str(vtp_path))
                if mesh.n_points < 3 or mesh.n_cells < 1:
                    return
                if clip:
                    mesh = _clip_slice_mesh(mesh, meta)
                tri = _decimate_polydata(mesh, target_tris)
                pts = np.asarray(tri.points, dtype=np.float32)
                faces_raw = np.asarray(tri.faces, dtype=np.int64).reshape(-1, 4)
                indices = faces_raw[:, 1:4].astype(np.uint32).ravel()
                pos_off, pos_len = _append_aligned(bin_buf, pts.tobytes(), 4)
                idx_off, idx_len = _append_aligned(bin_buf, indices.tobytes(), 4)

                f_meta: dict[str, Any] = {}
                for f in fields_to_pack:
                    if f == "cp" and "p" in tri.point_data:
                        vals = np.asarray(tri.point_data["p"], dtype=np.float64) / max(0.5 * speed_ms ** 2, 1e-6)
                        rgb, stops = _cmap_rgb_and_stops(vals, "RdBu_r", -0.85, 0.85)
                        c_off, c_len = _append_aligned(bin_buf, rgb.tobytes(), 4)
                        f_meta["cp"] = {
                            "label": "Pressure Coefficient Cp", "unit": "Cp",
                            "vmin": -0.85, "vmax": 0.85, "cmap_stops": stops,
                            "offset": c_off, "length": c_len,
                        }
                    elif f == "drag_density" and surf_key == "truck_surface" and "p" in tri.point_data:
                        vals = compute_surface_drag_density_pa(tri)
                        q_pa = 0.5 * AIR_DENSITY * (speed_ms ** 2)
                        vmax = round(q_pa * 0.50, 1)
                        rgb, stops = _cmap_rgb_and_stops(vals, "RdBu_r", -vmax, vmax)
                        c_off, c_len = _append_aligned(bin_buf, rgb.tobytes(), 4)
                        f_meta["drag_density"] = {
                            "label": "Local Surface Drag Density (+Red = Drag)", "unit": "N/m²",
                            "vmin": -vmax, "vmax": vmax, "cmap_stops": stops,
                            "offset": c_off, "length": c_len,
                        }
                    elif f == "u_mag" and ("U" in tri.point_data or "p" in tri.point_data):
                        if surf_key == "truck_surface" and "p" in tri.point_data:
                            cp_arr = np.asarray(tri.point_data["p"], dtype=np.float64) / max(0.5 * speed_ms ** 2, 1e-6)
                            vals = speed_ms * np.sqrt(np.clip(1.0 - cp_arr, 0.0, 2.5))
                            lbl = "Near-Surface Flow Speed |U_edge|"
                        else:
                            vals = np.linalg.norm(np.asarray(tri.point_data["U"], dtype=np.float64), axis=1)
                            lbl = "Velocity Magnitude |U|"
                        vmax = round(speed_ms * 1.38, 2)
                        rgb, stops = _cmap_rgb_and_stops(vals, "turbo", 0.0, vmax)
                        c_off, c_len = _append_aligned(bin_buf, rgb.tobytes(), 4)
                        f_meta["u_mag"] = {
                            "label": lbl, "unit": "m/s",
                            "vmin": 0.0, "vmax": vmax, "cmap_stops": stops,
                            "offset": c_off, "length": c_len,
                        }
                    elif f == "noise_db" and "k" in tri.point_data and "omega" in tri.point_data:
                        vals = compute_proudman_acoustic_power_db(
                            np.asarray(tri.point_data["k"], dtype=np.float64),
                            np.asarray(tri.point_data["omega"], dtype=np.float64),
                        )
                        vmax = round(max(65.0, float(np.percentile(vals, 99.5))), 1)
                        vmin = round(max(0.0, vmax - 36.0), 1)
                        rgb, stops = _cmap_rgb_and_stops(vals, "inferno", vmin, vmax)
                        c_off, c_len = _append_aligned(bin_buf, rgb.tobytes(), 4)
                        f_meta["noise_db"] = {
                            "label": "Broadband Wind Noise Lw", "unit": "dB",
                            "vmin": vmin, "vmax": vmax, "cmap_stops": stops,
                            "offset": c_off, "length": c_len,
                        }

                b = tri.bounds
                surfaces_hdr[surf_key] = {
                    "n_vertices": int(tri.n_points),
                    "n_triangles": int(tri.n_cells),
                    "bounds": [round(float(x), 4) for x in b],
                    "pos_offset": pos_off, "pos_length": pos_len,
                    "idx_offset": idx_off, "idx_length": idx_len,
                    "fields": f_meta,
                }

            truck_vtp = _find_surface_file(cp_dir, "truck_surface") if cp_dir else None
            y_vtp = find_multislice_vtp(case_dir, "y3_centerline") or (_find_surface_file(cp_dir, "centerline_y0") if cp_dir else None)
            z_vtp = find_multislice_vtp(case_dir, "z1_roof") or (_find_surface_file(cp_dir, "roof_z") if cp_dir else None)
            wake_vtp = find_wake_balloon_vtp(case_dir)

            pack_surface("truck_surface", truck_vtp, target_tris=36_000, clip=False, fields_to_pack=["cp", "drag_density", "u_mag"])
            pack_surface("y3_centerline", y_vtp, target_tris=14_000, clip=True, fields_to_pack=["u_mag", "cp", "noise_db"])
            pack_surface("z1_roof", z_vtp, target_tris=14_000, clip=True, fields_to_pack=["u_mag", "cp", "noise_db"])
            pack_surface("wake_balloon", wake_vtp, target_tris=12_000, clip=False, fields_to_pack=[])

            if surfaces_hdr:
                mesh_bin_path.write_bytes(bytes(bin_buf))
                hdr = {
                    "run_id": run_id,
                    "bin_file": f"data/runs/{run_id}/mesh3d.bin",
                    "bin_bytes": len(bin_buf),
                    "probes": meta.get("probes", []),
                    "surfaces": surfaces_hdr,
                }
                mesh_json_path.write_text(json.dumps(hdr, separators=(",", ":")), encoding="utf-8")
                has_3d = True

    # 5. Load Solution Hunter & Diagnostics metadata
    sh_data = None
    sh_path = case_dir / "solution_hunter.json"
    if sh_path.exists():
        try:
            sh_data = json.loads(sh_path.read_text(encoding="utf-8"))
        except Exception:
            sh_data = None

    diag_meta = None
    dm_path = case_dir / "diagnostics_meta.json"
    if dm_path.exists():
        try:
            diag_meta = json.loads(dm_path.read_text(encoding="utf-8"))
        except Exception:
            diag_meta = None

    return {
        "id": run_id,
        "available_slices": available_slices,
        "audio_files": audio_files,
        "has_3d": has_3d,
        "has_streamlines": has_streamlines,
        "solution_hunter": sh_data,
        "diagnostics_meta": diag_meta,
    }


def slim_metrics_for_static(m: dict[str, Any], run_id: str, audio_files: dict[str, str]) -> dict[str, Any]:
    out = dict(m or {})
    out.pop("renders", None)
    ac = out.get("acoustics")
    if isinstance(ac, dict):
        ac_copy = dict(ac)
        # Keep downsampled FFT spectra & 1/3-octave bands for charts, remap audio URLs to static paths
        if isinstance(ac_copy.get("probes"), list):
            slim_probes = []
            for pr in ac_copy["probes"]:
                p2 = dict(pr)
                pname = p2.get("name", "")
                if pname in audio_files:
                    p2["audio_url"] = audio_files[pname]
                else:
                    p2.pop("audio_url", None)
                # Downsample dense FFT curve to ~220 points max for lightweight manifest
                freqs = p2.get("freqs_hz") or []
                spl = p2.get("spl_dba") or []
                if len(freqs) > 220:
                    idxs = np.linspace(0, len(freqs) - 1, 220, dtype=int)
                    p2["freqs_hz"] = [round(float(freqs[i]), 1) for i in idxs]
                    p2["spl_dba"] = [round(float(spl[i]), 2) for i in idxs]
                else:
                    p2["freqs_hz"] = [round(float(x), 1) for x in freqs]
                    p2["spl_dba"] = [round(float(x), 2) for x in spl]
                slim_probes.append(p2)
            ac_copy["probes"] = slim_probes
        out["acoustics"] = ac_copy
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TruckCFD Studio dataset into a zero-compute static website.")
    parser.add_argument("--frontend", type=Path, default=REPO_ROOT / "static_app", help="Static frontend source directory")
    parser.add_argument("--out", type=Path, default=Path("/srv/cfd/static_export"), help="Output directory")
    parser.add_argument("--workers", type=int, default=8, help="Parallel export workers")
    parser.add_argument("--force", action="store_true", help="Force re-export of existing WebP/3D assets")
    args = parser.parse_args()

    t0 = time.time()
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy static frontend shell + shared faceted.js + vendor libs
    if args.frontend.exists():
        for src in args.frontend.rglob("*"):
            if src.is_file():
                rel = src.relative_to(args.frontend)
                dst = out_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    faceted_src = REPO_ROOT / "web" / "faceted.js"
    if faceted_src.exists():
        shutil.copy2(faceted_src, out_dir / "faceted.js")

    # 2. Compute exact 3D STL centroids & side sail areas for every part (for 100% client-side W&B!)
    parts = list_parts()
    base_tf = get_setting("base_transform") or {}
    manifest_parts = []
    for p in parts:
        def_w, is_roof = default_weight_for_part(p)
        geo = None
        if p.get("role") == "mod" and Path(p["stl_path"]).exists():
            try:
                geo = _compute_part_geo_props(p, base_tf)
            except Exception as exc:
                print(f"[warn] geo failed for {p['id']} ({p['name']}): {exc}")
        manifest_parts.append({
            "id": p["id"],
            "name": p["name"],
            "role": p["role"],
            "category": p["category"],
            "default_weight_lbs": round(float(def_w), 1),
            "is_roof_load": bool(is_roof),
            "geo": geo,
        })

    # 3. Export all completed runs in parallel
    runs = [r for r in list_runs() if r.get("status") == "completed" and (r.get("metrics") or {}).get("cd") is not None]
    print(f"Exporting {len(runs)} completed runs using {args.workers} workers -> {out_dir}")

    tasks = [
        {"id": r["id"], "case_dir": r["case_dir"], "out_dir": str(out_dir), "force": args.force}
        for r in runs
    ]
    results_by_id: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for i, res in enumerate(pool.map(_export_single_run, tasks), 1):
            results_by_id[res["id"]] = res
            print(f"  [{i:2d}/{len(runs)}] {res['id']} — {len(res['available_slices'])} slices, 3D={res['has_3d']}, streamers={res['has_streamlines']}, audio={len(res['audio_files'])}")

    index_runs = []
    for r in runs:
        ex = results_by_id[r["id"]]
        rid = r["id"]
        slim_m = slim_metrics_for_static(r.get("metrics") or {}, rid, ex["audio_files"])
        ac = slim_m.get("acoustics") or {}
        # Per-run lazy detail.json (fetched on demand only when inspecting a build or comparing components/acoustics)
        detail_payload = {
            "id": rid,
            "part_breakdown": slim_m.get("part_breakdown") or [],
            "slices": ex["available_slices"],
            "audio": ex["audio_files"],
            "acoustics": ac,
        }
        detail_path = out_dir / "data" / "runs" / rid / "detail.json"
        detail_path.parent.mkdir(parents=True, exist_ok=True)
        detail_path.write_text(json.dumps(detail_payload, separators=(",", ":")), encoding="utf-8")

        # Ultra-compact index record (~150 bytes/run -> scales cleanly to 3,000–10,000+ builds!)
        core_m = {
            k: slim_m[k]
            for k in (
                "cd", "cda_m2", "cda_ft2", "drag_n", "drag_lbf", "lift_n", "cl", "cs",
                "side_force_n", "cm_roll", "cm_pitch", "cm_yaw",
                "ref_area_m2", "aero_power_hp", "aero_power_kw", "aero_gal_per_100mi",
                "cell_count", "rotating_wheels", "yaw_deg",
            )
            if k in slim_m and slim_m[k] is not None
        }
        core_m["acoustics"] = {
            "available": bool(ac.get("available")),
            "max_oaspl_dba": ac.get("max_oaspl_dba"),
            "broadband_roof_peak_db": ac.get("broadband_roof_peak_db"),
            "top_whistle": ac.get("top_whistle"),
        }
        preview_img = (
            ex["available_slices"].get("surface_cp")
            or ex["available_slices"].get("y3_centerline_u_mag")
            or ""
        )
        index_runs.append({
            "id": rid,
            "preset": r["preset"],
            "status": "completed",
            "part_ids": r.get("part_ids") or [],
            "config": r.get("config") or {},
            "metrics": core_m,
            "preview_img": preview_img,
            "has_3d": ex["has_3d"],
            "has_streamlines": ex["has_streamlines"],
            "created_at": r.get("created_at"),
        })

    index_doc = {
        "schema_version": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "vehicle_defaults": BASE_VEHICLE_DEFAULTS,
        "parts": manifest_parts,
        "runs": index_runs,
    }
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    index_path = data_dir / "index.json"
    index_path.write_text(json.dumps(index_doc, separators=(",", ":")), encoding="utf-8")

    # Compute total bundle size
    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    print(f"\nExport complete in {time.time() - t0:.1f}s!")
    print(f"  Lightweight index.json: {index_path.stat().st_size / 1024:.1f} KB ({len(index_runs)} runs, {len(manifest_parts)} parts)")
    print(f"  Total static bundle size: {total_bytes / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()
