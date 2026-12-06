"""FastAPI web application & REST API for TruckCFD Studio."""
from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import trimesh
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import (
    CASES_DIR,
    DATA_ROOT,
    DEFAULT_CORES,
    EXPORTS_DIR,
    LIBRARY_DIR,
    MAX_CORES,
    WEB_DIR,
    ensure_dirs,
    find_openfoam_bashrc,
)
from .db import (
    delete_part,
    delete_run,
    get_part,
    get_run,
    get_setting,
    init_db,
    insert_part,
    insert_run,
    list_parts,
    list_runs,
    set_setting,
    utc_now,
)
from .geometry import (
    LIFT_PRESETS,
    TIRE_PRESETS,
    UNIT_FACTORS,
    apply_canonical_transform,
    apply_stance_to_base_mesh,
    apply_stance_to_mod_offset,
    compute_canonical_offset_for_base,
    compute_frontal_area_yz,
    compute_mesh_stats,
    inspect_3dm_layers,
    is_stock_stance,
    load_mesh,
    normalize_stance,
    slugify,
)
from .diagnostics import extract_wake_balloon_payload, run_zero_recompute_diagnostics
from .openfoam_builder import PRESETS, compute_default_probes
from .postprocess import extract_surface_3d_payload, list_available_3d_surfaces
from .runner import RUNNER
from .stability import analyze_weight_balance_stability

app = FastAPI(title="TruckCFD Studio", version="0.1.0")
app.add_middleware(GZipMiddleware, minimum_size=50_000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    ensure_dirs()
    init_db()
    RUNNER.start()


class BaseTransformUpdate(BaseModel):
    unit_label: str = "in"
    unit_scale: float | None = None
    target_length_m: float | None = None
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    ground_clip_m: float = 0.008
    center_y: bool = True
    shift_x_nose_to_zero: bool = True
    base_part_id: str | None = None


class CreateRunRequest(BaseModel):
    name: str
    description: str = ""
    preset: str = "quick_aero"
    part_ids: list[str]
    part_offsets: dict[str, dict[str, float]] = Field(default_factory=dict)
    stance: dict[str, Any] = Field(default_factory=lambda: {"lift_in": 0.0, "tire_size": "stock"})
    speed_mph: float = Field(default=70.0, ge=10.0, le=160.0)
    yaw_deg: float = Field(default=0.0, ge=-20.0, le=20.0)
    n_cores: int = Field(default=DEFAULT_CORES, ge=1, le=MAX_CORES)
    rotating_wheels: bool | None = None
    rans_iters: int | None = None
    end_time: float | None = None
    delta_t: float | None = None
    probes: list[dict[str, Any]] | None = None


class StabilityAnalyzeRequest(BaseModel):
    part_ids: list[str]
    part_offsets: dict[str, dict[str, float]] = Field(default_factory=dict)
    stance: dict[str, Any] = Field(default_factory=lambda: {"lift_in": 0.0, "tire_size": "stock"})
    weight_overrides: dict[str, float] = Field(default_factory=dict)
    payload_cfg: dict[str, Any] = Field(default_factory=dict)
    run_id: str | None = None


class ProbePreviewRequest(BaseModel):
    part_ids: list[str]
    part_offsets: dict[str, dict[str, float]] = Field(default_factory=dict)
    stance: dict[str, Any] = Field(default_factory=lambda: {"lift_in": 0.0, "tire_size": "stock"})
    yaw_deg: float = 0.0


class SavedSetupPayload(BaseModel):
    name: str
    description: str = ""
    part_ids: list[str]
    part_offsets: dict[str, dict[str, float]] = Field(default_factory=dict)
    stance: dict[str, Any] = Field(default_factory=lambda: {"lift_in": 0.0, "tire_size": "stock"})


@app.get("/api/setups")
def api_list_setups() -> list[dict[str, Any]]:
    return get_setting("saved_setups", []) or []


@app.post("/api/setups")
def api_save_setup(payload: SavedSetupPayload) -> dict[str, Any]:
    setups = get_setting("saved_setups", []) or []
    setup_id = uuid.uuid4().hex[:8]
    entry = {
        "id": setup_id,
        "name": payload.name.strip(),
        "description": payload.description.strip(),
        "part_ids": payload.part_ids,
        "part_offsets": payload.part_offsets,
        "stance": normalize_stance(payload.stance),
        "created_at": utc_now(),
    }
    setups.append(entry)
    set_setting("saved_setups", setups)
    return entry


@app.delete("/api/setups/{setup_id}")
def api_delete_setup(setup_id: str) -> dict[str, Any]:
    setups = get_setting("saved_setups", []) or []
    new_setups = [s for s in setups if s.get("id") != setup_id]
    if len(new_setups) == len(setups):
        raise HTTPException(status_code=404, detail="Saved setup not found")
    set_setting("saved_setups", new_setups)
    return {"deleted": True, "id": setup_id}


class BatchQueueRequest(BaseModel):
    setup_ids: list[str]
    preset: str = "quick_aero"
    speed_mph: float = Field(default=70.0, ge=10.0, le=160.0)
    yaw_deg: float = Field(default=0.0, ge=-20.0, le=20.0)
    n_cores: int = Field(default=DEFAULT_CORES, ge=1, le=MAX_CORES)
    rotating_wheels: bool | None = None
    tag_prefix: str = ""


@app.post("/api/runs/batch")
def api_queue_batch(req: BatchQueueRequest) -> dict[str, Any]:
    """Queue multiple Saved Setups back-to-back for unattended multi-setup CFD & acoustics runs."""
    if req.preset not in PRESETS:
        raise HTTPException(status_code=400, detail=f"Unknown preset '{req.preset}'")
    if not req.setup_ids:
        raise HTTPException(status_code=400, detail="Select at least one setup to queue.")

    setups = {s["id"]: s for s in (get_setting("saved_setups", []) or [])}
    queued = []
    prefix = f"{req.tag_prefix.strip()} — " if req.tag_prefix.strip() else ""
    for sid in req.setup_ids:
        s = setups.get(sid)
        if not s:
            continue
        valid_pids = [pid for pid in s.get("part_ids", []) if get_part(pid) is not None]
        if not valid_pids:
            continue
        run_name = f"{prefix}{s['name']} ({req.speed_mph:g} mph)"
        run_req = CreateRunRequest(
            name=run_name,
            description=s.get("description", ""),
            preset=req.preset,
            part_ids=valid_pids,
            part_offsets=s.get("part_offsets", {}),
            stance=normalize_stance(s.get("stance")),
            speed_mph=req.speed_mph,
            yaw_deg=req.yaw_deg,
            n_cores=req.n_cores,
            rotating_wheels=req.rotating_wheels,
        )
        queued.append(api_create_run(run_req))
    return {"queued_count": len(queued), "runs": queued}


_STL_CACHE: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
_STL_CACHE_MAX = 16


@app.get("/api/system/status")
def system_status() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(DATA_ROOT)
    bashrc = find_openfoam_bashrc()
    of_version = Path(bashrc).parent.parent.name if bashrc else None
    runs = list_runs()
    active = [r for r in runs if r["status"] in ("queued", "meshing", "solving", "postprocessing")]
    return {
        "cpu_count": psutil.cpu_count(logical=True),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_total_gb": round(vm.total / (1024 ** 3), 1),
        "ram_used_gb": round(vm.used / (1024 ** 3), 1),
        "ram_percent": vm.percent,
        "disk_total_gb": round(disk.total / (1024 ** 3), 1),
        "disk_free_gb": round(disk.free / (1024 ** 3), 1),
        "openfoam_version": of_version,
        "openfoam_ready": bashrc is not None,
        "default_cores": DEFAULT_CORES,
        "max_cores": MAX_CORES,
        "active_runs": len(active),
        "total_runs": len(runs),
        "presets": PRESETS,
        "tire_presets": TIRE_PRESETS,
        "lift_presets": LIFT_PRESETS,
        "stance_ready": True,
    }


@app.get("/api/base-transform")
def api_get_base_transform() -> dict[str, Any]:
    return get_setting("base_transform")


@app.put("/api/base-transform")
def api_update_base_transform(payload: BaseTransformUpdate) -> dict[str, Any]:
    current = get_setting("base_transform")
    scale = payload.unit_scale
    if scale is None:
        scale = UNIT_FACTORS.get(payload.unit_label, 1.0)

    # Locate base part for computing canonical origin offset & optional target length calibration
    base_part = None
    if payload.base_part_id:
        base_part = get_part(payload.base_part_id)
    if base_part is None:
        bases = [p for p in list_parts() if p["role"] == "base"]
        if bases:
            base_part = bases[0]

    new_tf = {
        "unit_label": payload.unit_label,
        "unit_scale": float(scale),
        "yaw_deg": float(payload.yaw_deg),
        "pitch_deg": float(payload.pitch_deg),
        "roll_deg": float(payload.roll_deg),
        "ground_clip_m": float(payload.ground_clip_m),
        "center_y": bool(payload.center_y),
        "shift_x_nose_to_zero": bool(payload.shift_x_nose_to_zero),
        "origin_offset": current.get("origin_offset", [0.0, 0.0, 0.0]),
        "auto_computed": True,
        "base_part_id": base_part["id"] if base_part else None,
    }

    if base_part is not None:
        mesh = trimesh.load(base_part["stl_path"], force="mesh")
        if payload.target_length_m and payload.target_length_m > 0.5:
            # Compute scale so transformed X extent matches target_length_m exactly
            tmp = dict(new_tf)
            tmp["unit_scale"] = 1.0
            tmp["origin_offset"] = [0.0, 0.0, 0.0]
            m_rot = apply_canonical_transform(mesh, tmp)
            raw_len_x = float(m_rot.extents[0])
            if raw_len_x > 1e-6:
                new_tf["unit_scale"] = round(float(payload.target_length_m) / raw_len_x, 8)
                new_tf["unit_label"] = "custom"
        new_tf["origin_offset"] = compute_canonical_offset_for_base(mesh, new_tf)

    set_setting("base_transform", new_tf)
    return new_tf


@app.post("/api/parts/inspect-3dm")
async def api_inspect_3dm(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".3dm"):
        raise HTTPException(status_code=400, detail="Please upload a Rhino .3dm file.")
    with tempfile.NamedTemporaryFile(suffix=".3dm", delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)
    try:
        return inspect_3dm_layers(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/api/parts")
def api_list_parts() -> list[dict[str, Any]]:
    parts = list_parts()
    tf = get_setting("base_transform")
    out = []
    for p in parts:
        # Include approximate transformed extents in meters for quick UI display
        raw_ext = p["stats"].get("extents", [0, 0, 0])
        s = float(tf.get("unit_scale", 1.0))
        yaw = abs(float(tf.get("yaw_deg", 0.0))) % 180
        if 45 <= yaw <= 135:
            ext_m = [round(raw_ext[1] * s, 3), round(raw_ext[0] * s, 3), round(raw_ext[2] * s, 3)]
        else:
            ext_m = [round(raw_ext[0] * s, 3), round(raw_ext[1] * s, 3), round(raw_ext[2] * s, 3)]
        p["transformed_extents_m"] = ext_m
        out.append(p)
    return out


@app.post("/api/parts")
async def api_upload_part(
    file: UploadFile = File(...),
    name: str = Form(...),
    role: str = Form("mod"),
    category: str = Form("other"),
    notes: str = Form(""),
    layers_json: str = Form(""),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    ext = Path(file.filename).suffix.lower()
    if ext not in (".stl", ".obj", ".ply", ".3mf", ".3dm"):
        raise HTTPException(status_code=400, detail=f"Unsupported file format '{ext}'. Use STL, OBJ, 3MF, PLY, or 3DM.")

    part_id = uuid.uuid4().hex[:10]
    existing_slugs = {p["slug"] for p in list_parts()}
    base_slug = slugify(name)
    slug = base_slug
    idx = 2
    while slug in existing_slugs:
        slug = f"{base_slug}_{idx}"
        idx += 1

    part_dir = LIBRARY_DIR / part_id
    part_dir.mkdir(parents=True, exist_ok=True)
    raw_path = part_dir / f"raw{ext}"
    with raw_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    layer_filter = None
    if layers_json.strip():
        try:
            parsed = json.loads(layers_json)
            if isinstance(parsed, list) and parsed:
                layer_filter = [str(x) for x in parsed]
        except Exception as exc:
            shutil.rmtree(part_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"Invalid layers_json: {exc}")

    try:
        mesh, extra = load_mesh(raw_path, layer_filter=layer_filter)
    except Exception as exc:
        shutil.rmtree(part_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Failed to parse 3D geometry: {exc}")

    stl_path = part_dir / f"{slug}.stl"
    mesh.export(str(stl_path), file_type="stl")
    stats = compute_mesh_stats(mesh, extra)

    part_record = {
        "id": part_id,
        "name": name.strip(),
        "slug": slug,
        "role": "base" if role == "base" else "mod",
        "category": category.strip() or ("body" if role == "base" else "other"),
        "original_filename": file.filename,
        "raw_path": str(raw_path),
        "stl_path": str(stl_path),
        "notes": notes.strip(),
        "stats": stats,
        "created_at": utc_now(),
    }
    insert_part(part_record)

    # Auto-calibrate canonical base transform on first Base Truck upload!
    tf = get_setting("base_transform")
    if part_record["role"] == "base" and not tf.get("auto_computed"):
        unit_label = extra.get("rhino_unit") or stats["guessed_unit"]
        unit_scale = UNIT_FACTORS.get(unit_label, stats["guessed_scale"])
        tf["unit_label"] = unit_label
        tf["unit_scale"] = float(unit_scale)
        tf["yaw_deg"] = float(stats["suggested_yaw_deg"])
        tf["base_part_id"] = part_id
        tf["origin_offset"] = compute_canonical_offset_for_base(mesh, tf)
        tf["auto_computed"] = True
        set_setting("base_transform", tf)

    return {"part": part_record, "base_transform": get_setting("base_transform")}


@app.get("/api/parts/{part_id}/stl")
def api_get_part_stl(
    part_id: str,
    transformed: bool = Query(True),
    yaw_deg: float = Query(0.0),
    dx_in: float = Query(0.0),
    dy_in: float = Query(0.0),
    dz_in: float = Query(0.0),
    dyaw_deg: float = Query(0.0),
    lift_in: float = Query(0.0),
    tire_size: str = Query("stock"),
) -> Response:
    part = get_part(part_id)
    if not part:
        raise HTTPException(status_code=404, detail="Part not found")
    stl_path = Path(part["stl_path"])
    if not stl_path.exists():
        raise HTTPException(status_code=404, detail="STL file missing on disk")
    if not transformed:
        return FileResponse(str(stl_path), media_type="application/octet-stream", filename=f"{part['slug']}.stl")

    # Serve full-fidelity transformed STL with bounded LRU cache (avoids re-parsing 1.4M-tri base truck on every Garage reload)
    tf = get_setting("base_transform")
    stance = normalize_stance({"lift_in": lift_in, "tire_size": tire_size})
    p_off = {"dx_in": dx_in, "dy_in": dy_in, "dz_in": dz_in, "dyaw_deg": dyaw_deg}
    cache_key = (
        part_id,
        stl_path.stat().st_mtime,
        json.dumps(tf, sort_keys=True),
        round(yaw_deg, 3),
        round(dx_in, 3),
        round(dy_in, 3),
        round(dz_in, 3),
        round(dyaw_deg, 3),
        stance["lift_in"],
        stance["tire_size"],
    )
    data = _STL_CACHE.get(cache_key)
    if data is not None:
        _STL_CACHE.move_to_end(cache_key)
    else:
        if part["role"] == "base" and not is_stock_stance(stance):
            tmesh = apply_stance_to_base_mesh(stl_path, tf, stance, extra_yaw_deg=yaw_deg, part_offset=p_off)
        else:
            mesh = trimesh.load(str(stl_path), force="mesh")
            base_dir = None
            if part["role"] == "mod" and not is_stock_stance(stance):
                bases = [p for p in list_parts() if p["role"] == "base"]
                if bases:
                    base_dir = Path(bases[0]["stl_path"]).parent
                p_off = apply_stance_to_mod_offset(p_off, stance, base_dir) or p_off
            tmesh = apply_canonical_transform(mesh, tf, extra_yaw_deg=yaw_deg, part_offset=p_off)
        data = tmesh.export(file_type="stl")
        _STL_CACHE[cache_key] = data
        while len(_STL_CACHE) > _STL_CACHE_MAX:
            _STL_CACHE.popitem(last=False)
    return Response(content=data, media_type="application/octet-stream")


@app.delete("/api/parts/{part_id}")
def api_delete_part(part_id: str) -> dict[str, Any]:
    part = get_part(part_id)
    if not part:
        raise HTTPException(status_code=404, detail="Part not found")
    delete_part(part_id)
    pdir = Path(part["stl_path"]).parent
    if pdir.exists() and str(pdir).startswith(str(LIBRARY_DIR)):
        shutil.rmtree(pdir, ignore_errors=True)
    # Remove any Saved Setups that depended on this deleted part so ghost setups never linger
    setups = get_setting("saved_setups", []) or []
    kept = [s for s in setups if part_id not in (s.get("part_ids") or [])]
    removed_setups = len(setups) - len(kept)
    if removed_setups:
        set_setting("saved_setups", kept)
    return {"deleted": True, "id": part_id, "removed_dependent_setups": removed_setups}


@app.post("/api/probes/preview")
def api_preview_probes(req: ProbePreviewRequest) -> dict[str, Any]:
    tf = get_setting("base_transform")
    stance = normalize_stance(req.stance)
    parts_loaded = [p for pid in req.part_ids if (p := get_part(pid)) is not None]
    base_dir = next((Path(p["stl_path"]).parent for p in parts_loaded if p["role"] == "base"), None)
    all_meshes, mod_meshes = [], []
    for p in parts_loaded:
        pid = p["id"]
        if p["role"] == "base" and not is_stock_stance(stance):
            tm = apply_stance_to_base_mesh(Path(p["stl_path"]), tf, stance, extra_yaw_deg=req.yaw_deg, part_offset=req.part_offsets.get(pid))
        else:
            m = trimesh.load(p["stl_path"], force="mesh")
            p_off = req.part_offsets.get(pid)
            if p["role"] == "mod" and not is_stock_stance(stance):
                p_off = apply_stance_to_mod_offset(p_off, stance, base_dir)
            tm = apply_canonical_transform(m, tf, extra_yaw_deg=req.yaw_deg, part_offset=p_off)
        all_meshes.append(tm)
        if p["role"] == "mod":
            mod_meshes.append(tm)
    if not all_meshes:
        return {"probes": [], "bounds": None, "frontal_area_m2": 0.0}
    bmin = np.min([m.bounds[0] for m in all_meshes], axis=0)
    bmax = np.max([m.bounds[1] for m in all_meshes], axis=0)
    mod_bounds = None
    if mod_meshes:
        mod_bounds = (
            np.min([m.bounds[0] for m in mod_meshes], axis=0),
            np.max([m.bounds[1] for m in mod_meshes], axis=0),
        )
    probes = compute_default_probes((bmin, bmax), mod_bounds)
    area = compute_frontal_area_yz(all_meshes)
    return {
        "probes": probes,
        "bounds_min": [round(float(v), 3) for v in bmin],
        "bounds_max": [round(float(v), 3) for v in bmax],
        "extents_m": [round(float(v), 3) for v in (bmax - bmin)],
        "frontal_area_m2": area,
    }


@app.post("/api/stability/analyze")
def api_analyze_stability(req: StabilityAnalyzeRequest) -> dict[str, Any]:
    """Compute aircraft-style Weight & Balance, 3D CG, Off-Camber Tip-Over, and Crosswind Rollover Envelope."""
    tf = get_setting("base_transform")
    parts_loaded = [p for pid in req.part_ids if (p := get_part(pid)) is not None]
    saved_weights = get_setting("part_weights", {}) or {}
    merged_weights = {**saved_weights, **{k: float(v) for k, v in (req.weight_overrides or {}).items()}}
    cfd_metrics = None
    if req.run_id:
        run = get_run(req.run_id)
        if run and isinstance(run.get("metrics"), dict) and run["metrics"]:
            cfd_metrics = run["metrics"]
    return analyze_weight_balance_stability(
        parts=parts_loaded,
        base_transform=tf,
        part_offsets=req.part_offsets,
        stance=req.stance,
        weight_overrides=merged_weights,
        payload_cfg=req.payload_cfg,
        cfd_metrics=cfd_metrics,
    )


@app.get("/api/stability/weights")
def api_get_part_weights() -> dict[str, float]:
    return get_setting("part_weights", {}) or {}


@app.put("/api/stability/weights")
def api_save_part_weights(weights: dict[str, float]) -> dict[str, float]:
    clean = {str(k): max(0.0, float(v)) for k, v in weights.items()}
    set_setting("part_weights", clean)
    return clean


def _summarize_run_for_list(run: dict[str, Any]) -> dict[str, Any]:
    """Strip heavy per-timestep / FFT spectrum arrays from /api/runs list polls (>90% smaller payloads)."""
    m = run.get("metrics")
    if not isinstance(m, dict) or not m:
        return run
    slim_m = {k: v for k, v in m.items() if k != "force_history"}
    ac = slim_m.get("acoustics")
    if isinstance(ac, dict) and ac.get("probes"):
        slim_m["acoustics"] = {
            **ac,
            "probes": [
                {k: v for k, v in pr.items() if k not in ("freqs_hz", "spl_db", "spl_dba", "third_octave")}
                for pr in ac["probes"]
            ],
        }
    return {**run, "metrics": slim_m}


@app.get("/api/runs")
def api_list_runs() -> list[dict[str, Any]]:
    return [_summarize_run_for_list(r) for r in list_runs()]


@app.post("/api/runs")
def api_create_run(req: CreateRunRequest) -> dict[str, Any]:
    if req.preset not in PRESETS:
        raise HTTPException(status_code=400, detail=f"Unknown preset '{req.preset}'")
    if not req.part_ids:
        raise HTTPException(status_code=400, detail="Select at least one truck/mod part.")
    for pid in req.part_ids:
        if get_part(pid) is None:
            raise HTTPException(status_code=404, detail=f"Part '{pid}' not found")

    run_id = uuid.uuid4().hex[:10]
    case_dir = CASES_DIR / f"{run_id}_{slugify(req.name)}"
    case_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "preset": req.preset,
        "speed_mph": req.speed_mph,
        "yaw_deg": req.yaw_deg,
        "n_cores": min(req.n_cores, MAX_CORES),
        "part_offsets": req.part_offsets,
        "stance": normalize_stance(req.stance),
    }
    if req.rotating_wheels is not None:
        cfg["rotating_wheels"] = bool(req.rotating_wheels)
    if req.rans_iters is not None:
        cfg["rans_iters"] = int(req.rans_iters)
    if req.end_time is not None:
        cfg["end_time"] = float(req.end_time)
    if req.delta_t is not None:
        cfg["delta_t"] = float(req.delta_t)
    if req.probes is not None:
        cfg["probes"] = req.probes

    run_rec = {
        "id": run_id,
        "name": req.name.strip(),
        "description": req.description.strip(),
        "preset": req.preset,
        "status": "queued",
        "progress_pct": 0.0,
        "stage_message": "Queued",
        "part_ids": req.part_ids,
        "config": cfg,
        "metrics": {},
        "case_dir": str(case_dir),
        "created_at": utc_now(),
    }
    insert_run(run_rec)
    RUNNER.enqueue(run_id)
    return get_run(run_id)  # type: ignore[return-value]


@app.get("/api/runs/{run_id}")
def api_get_run(run_id: str) -> dict[str, Any]:
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    case_dir = Path(run["case_dir"])
    telemetry_path = case_dir / "telemetry.json"
    if telemetry_path.exists():
        try:
            run["telemetry"] = json.loads(telemetry_path.read_text(encoding="utf-8"))
        except Exception:
            run["telemetry"] = {}
    else:
        run["telemetry"] = {}
    meta_path = case_dir / "case_meta.json"
    if meta_path.exists():
        try:
            run["case_meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            run["case_meta"] = {}
    return run


@app.get("/api/runs/{run_id}/log")
def api_get_run_log(run_id: str, tail: int = Query(150, ge=10, le=2000)) -> dict[str, Any]:
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    log_path = Path(run["case_dir"]) / "run.log"
    if not log_path.exists():
        return {"lines": []}
    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return {"lines": lines[-tail:], "total_lines": len(lines)}


@app.post("/api/runs/{run_id}/cancel")
def api_cancel_run(run_id: str) -> dict[str, Any]:
    ok = RUNNER.cancel(run_id)
    return {"cancelled": ok, "id": run_id}


@app.delete("/api/runs/{run_id}")
def api_delete_run(run_id: str) -> dict[str, Any]:
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if run["status"] in ("meshing", "solving", "postprocessing"):
        RUNNER.cancel(run_id)
    delete_run(run_id)
    cdir = Path(run["case_dir"])
    if cdir.exists() and str(cdir).startswith(str(CASES_DIR)):
        shutil.rmtree(cdir, ignore_errors=True)
    return {"deleted": True, "id": run_id}


@app.get("/api/runs/{run_id}/files/{subpath:path}")
def api_get_run_file(run_id: str, subpath: str) -> FileResponse:
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    base = (Path(run["case_dir"]) / "renders").resolve()
    target = (base / subpath).resolve()
    if not str(target).startswith(str(base)) or not target.exists():
        raise HTTPException(status_code=404, detail="Render or audio file not found")
    return FileResponse(str(target))


@app.get("/api/runs/{run_id}/field3d/surfaces")
def api_list_3d_surfaces(run_id: str) -> dict[str, Any]:
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"surfaces": list_available_3d_surfaces(Path(run["case_dir"]))}


@app.get("/api/runs/{run_id}/field3d/{surface_name}")
def api_get_3d_field(
    run_id: str,
    surface_name: str,
    field: str = Query("cp"),
    clip: bool = Query(True),
) -> dict[str, Any]:
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    case_dir = Path(run["case_dir"])
    meta_path = case_dir / "case_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    try:
        return extract_surface_3d_payload(case_dir, surface_name, field, meta, clip_slices=clip)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/runs/{run_id}/diagnostics")
def api_get_diagnostics(run_id: str) -> dict[str, Any]:
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    dpath = Path(run["case_dir"]) / "diagnostics_meta.json"
    if not dpath.exists():
        return {"available": False}
    return json.loads(dpath.read_text(encoding="utf-8"))


@app.post("/api/runs/{run_id}/diagnostics/generate")
def api_generate_diagnostics(run_id: str) -> dict[str, Any]:
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if run["status"] != "completed":
        raise HTTPException(status_code=400, detail="Run must be completed first")
    case_dir = Path(run["case_dir"])
    meta = json.loads((case_dir / "case_meta.json").read_text(encoding="utf-8"))
    return run_zero_recompute_diagnostics(case_dir, meta)


@app.get("/api/runs/{run_id}/streamlines3d")
def api_get_streamlines3d(run_id: str) -> dict[str, Any]:
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    spath = Path(run["case_dir"]) / "streamlines_3d.json"
    if not spath.exists():
        raise HTTPException(status_code=404, detail="3D streamlines not generated yet for this run")
    return json.loads(spath.read_text(encoding="utf-8"))


@app.get("/api/runs/{run_id}/wake3d")
def api_get_wake3d(run_id: str) -> dict[str, Any]:
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    try:
        return extract_wake_balloon_payload(Path(run["case_dir"]))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/compare")
def api_compare_runs(
    baseline_id: str = Query(...),
    mod_id: str = Query(...),
    baseline_mpg: float = Query(21.0, ge=5.0, le=100.0),
) -> dict[str, Any]:
    r_base = get_run(baseline_id)
    r_mod = get_run(mod_id)
    if not r_base or not r_mod:
        raise HTTPException(status_code=404, detail="One or both runs not found")

    mb = r_base.get("metrics") or {}
    mm = r_mod.get("metrics") or {}
    if not mb or not mm:
        raise HTTPException(status_code=400, detail="Both runs must be completed before comparing.")

    delta_cd = round(mm["cd"] - mb["cd"], 4)
    delta_cda = round(mm["cda_m2"] - mb["cda_m2"], 4)
    delta_drag_n = round(mm["drag_n"] - mb["drag_n"], 2)
    delta_drag_pct = round(100.0 * delta_drag_n / max(abs(mb["drag_n"]), 1e-6), 2)
    delta_power_kw = round(mm["aero_power_kw"] - mb["aero_power_kw"], 2)
    delta_gal_100mi = round(mm["aero_gal_per_100mi"] - mb["aero_gal_per_100mi"], 3)

    # Estimate modified highway MPG starting from user's baseline highway MPG
    base_gal_100 = 100.0 / baseline_mpg
    mod_gal_100 = max(0.5, base_gal_100 + delta_gal_100mi)
    est_mod_mpg = round(100.0 / mod_gal_100, 2)
    delta_mpg = round(est_mod_mpg - baseline_mpg, 2)

    # Acoustic delta
    ab = mb.get("acoustics") or {}
    am = mm.get("acoustics") or {}
    delta_oaspl_dba = None
    if ab.get("available") and am.get("available"):
        delta_oaspl_dba = round(am["max_oaspl_dba"] - ab["max_oaspl_dba"], 1)
    delta_broadband_db = None
    if ab.get("broadband_roof_peak_db") is not None and am.get("broadband_roof_peak_db") is not None:
        delta_broadband_db = round(am["broadband_roof_peak_db"] - ab["broadband_roof_peak_db"], 1)

    return {
        "baseline": {"id": r_base["id"], "name": r_base["name"], "metrics": mb},
        "mod": {"id": r_mod["id"], "name": r_mod["name"], "metrics": mm},
        "deltas": {
            "cd": delta_cd,
            "cda_m2": delta_cda,
            "drag_n": delta_drag_n,
            "drag_lbf": round(delta_drag_n * 0.224809, 2),
            "drag_pct": delta_drag_pct,
            "aero_power_kw": delta_power_kw,
            "aero_power_hp": round(delta_power_kw * 1.34102, 2),
            "aero_gal_per_100mi": delta_gal_100mi,
            "baseline_mpg": baseline_mpg,
            "est_mod_mpg": est_mod_mpg,
            "delta_mpg": delta_mpg,
            "oaspl_dba": delta_oaspl_dba,
            "broadband_roof_peak_db": delta_broadband_db,
        },
    }


@app.get("/api/fabricate")
def api_list_fabricate_stls() -> dict[str, Any]:
    fab_dir = EXPORTS_DIR / "fabricate"
    if not fab_dir.exists():
        return {"files": []}
    out = []
    for p in sorted(fab_dir.glob("*.stl")):
        out.append(
            {
                "filename": p.name,
                "size_kb": round(p.stat().st_size / 1024.0, 1),
                "url": f"/api/fabricate/{p.name}",
            }
        )
    return {"files": out}


@app.get("/api/fabricate/{filename}")
def api_download_fabricate_stl(filename: str) -> FileResponse:
    fab_dir = (EXPORTS_DIR / "fabricate").resolve()
    target = (fab_dir / filename).resolve()
    if not str(target).startswith(str(fab_dir)) or not target.exists() or target.suffix.lower() != ".stl":
        raise HTTPException(status_code=404, detail="Fabrication STL not found")
    return FileResponse(str(target), media_type="application/octet-stream", filename=target.name)


# Serve Web Studio static frontend
if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
