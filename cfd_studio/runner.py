"""Asynchronous OpenFOAM MPI job queue and live telemetry tracker."""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from .config import find_openfoam_bashrc
from .db import get_part, get_run, get_setting, list_runs, update_run, utc_now
from .diagnostics import run_zero_recompute_diagnostics
from .openfoam_builder import build_openfoam_case
from .postprocess import postprocess_case

RESIDUAL_RE = re.compile(
    r"Solving for (Ux|Uy|Uz|p|k|omega), Initial residual = ([0-9.eE+-]+)"
)
TIME_RE = re.compile(r"^Time = ([0-9.eE+-]+)")
COURANT_MAX_RE = re.compile(r"Courant Number.*max:\s*([0-9.eE+-]+|nan|inf)", re.IGNORECASE)


class CFDJobRunner:
    """Sequential background runner for OpenFOAM cases with live log & residual parsing."""

    def __init__(self) -> None:
        self._queue: queue.Queue[str] = queue.Queue()
        self._cancel_flags: set[str] = set()
        self._active_proc: subprocess.Popen | None = None
        self._active_run_id: str | None = None
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        # Re-queue in FIFO order (list_runs returns newest-first); mark interrupted running jobs failed
        for r in reversed(list_runs()):
            if r["status"] == "queued":
                self._queue.put(r["id"])
            elif r["status"] in ("meshing", "solving", "postprocessing"):
                update_run(
                    r["id"],
                    status="failed",
                    error_message="Server restarted while run was in progress.",
                    finished_at=utc_now(),
                )
        self._thread.start()

    def enqueue(self, run_id: str) -> None:
        self._queue.put(run_id)

    def cancel(self, run_id: str) -> bool:
        with self._lock:
            self._cancel_flags.add(run_id)
            if self._active_run_id == run_id and self._active_proc is not None:
                try:
                    os.killpg(os.getpgid(self._active_proc.pid), signal.SIGTERM)
                except Exception:
                    try:
                        self._active_proc.terminate()
                    except Exception:
                        pass
                return True
        run = get_run(run_id)
        if run and run["status"] == "queued":
            update_run(run_id, status="cancelled", stage_message="Cancelled before start", finished_at=utc_now())
            return True
        return False

    def _is_cancelled(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._cancel_flags

    def _run_foam_cmd(
        self,
        run_id: str,
        case_dir: Path,
        cmd: str,
        bashrc: str,
        log_name: str,
        progress_range: tuple[float, float],
        stage_label: str,
        total_steps: float | None = None,
        parse_telemetry: bool = False,
    ) -> None:
        if self._is_cancelled(run_id):
            raise RuntimeError("Run cancelled by user")

        update_run(run_id, progress_pct=round(progress_range[0], 1), stage_message=stage_label)
        full_cmd = f'source "{bashrc}" && cd "{case_dir}" && {cmd}'
        log_path = case_dir / log_name
        master_log = case_dir / "run.log"
        telemetry_path = case_dir / "telemetry.json"

        telemetry: dict[str, list[Any]] = {
            "time": [],
            "Ux": [],
            "Uy": [],
            "Uz": [],
            "p": [],
            "k": [],
            "omega": [],
        }
        if telemetry_path.exists():
            try:
                telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        current_time = 0.0
        step_res: dict[str, float] = {}
        last_ui_push = time.monotonic()

        with log_path.open("w", encoding="utf-8") as lf, master_log.open("a", encoding="utf-8") as mf:
            header = f"\n===== [{stage_label}] {cmd} =====\n"
            lf.write(header)
            mf.write(header)
            lf.flush()
            mf.flush()

            proc = subprocess.Popen(
                ["bash", "-lc", full_cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            with self._lock:
                self._active_proc = proc
            update_run(run_id, pid=proc.pid)

            assert proc.stdout is not None
            blown_up_msg = ""
            for line in proc.stdout:
                lf.write(line)
                mf.write(line)

                if parse_telemetry:
                    m_co = COURANT_MAX_RE.search(line)
                    if m_co:
                        try:
                            co_val = float(m_co.group(1))
                            if not (co_val == co_val) or co_val > 1e4:
                                blown_up_msg = f"Transient solver diverged (max Courant = {m_co.group(1)} at t={current_time:g})."
                                try:
                                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                                except Exception:
                                    proc.terminate()
                                break
                        except ValueError:
                            blown_up_msg = f"Transient solver diverged (max Courant = {m_co.group(1)} at t={current_time:g})."
                            try:
                                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                            except Exception:
                                proc.terminate()
                            break
                    m_t = TIME_RE.match(line.strip())
                    if m_t:
                        if step_res and current_time > 0:
                            telemetry["time"].append(current_time)
                            for fld in ("Ux", "Uy", "Uz", "p", "k", "omega"):
                                telemetry[fld].append(step_res.get(fld))
                            step_res = {}
                        current_time = float(m_t.group(1))
                    else:
                        m_r = RESIDUAL_RE.search(line)
                        if m_r:
                            fld, val = m_r.group(1), float(m_r.group(2))
                            if fld not in step_res:
                                step_res[fld] = val

                now = time.monotonic()
                if now - last_ui_push >= 2.0:
                    lf.flush()
                    mf.flush()
                    if parse_telemetry and total_steps and total_steps > 0:
                        frac = min(1.0, max(0.0, current_time / total_steps))
                        pct = progress_range[0] + frac * (progress_range[1] - progress_range[0])
                        update_run(
                            run_id,
                            progress_pct=round(pct, 1),
                            stage_message=f"{stage_label} (t={current_time:g}/{total_steps:g})",
                        )
                        telemetry_path.write_text(json.dumps(telemetry), encoding="utf-8")
                    last_ui_push = now

                if self._is_cancelled(run_id):
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except Exception:
                        proc.terminate()
                    break

            ret = proc.wait()
            if parse_telemetry:
                if step_res and current_time > 0:
                    telemetry["time"].append(current_time)
                    for fld in ("Ux", "Uy", "Uz", "p", "k", "omega"):
                        telemetry[fld].append(step_res.get(fld))
                telemetry_path.write_text(json.dumps(telemetry), encoding="utf-8")

        with self._lock:
            self._active_proc = None

        if self._is_cancelled(run_id):
            raise RuntimeError("Run cancelled by user")
        if blown_up_msg:
            raise RuntimeError(blown_up_msg)
        if ret != 0:
            tail = ""
            try:
                lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                tail = "\n".join(lines[-25:])
            except Exception:
                pass
            raise RuntimeError(f"Step '{stage_label}' failed (exit {ret}):\n{tail}")

        update_run(run_id, progress_pct=round(progress_range[1], 1))

    def _prepare_transient_from_steady(self, case_dir: Path, n_cores: int) -> None:
        """Promote the converged steady-state RANS solution in processor*/<latest> to processor*/0 for IDDES."""
        for p in range(n_cores):
            pdir = case_dir / f"processor{p}"
            if not pdir.exists():
                continue
            time_dirs = []
            for d in pdir.iterdir():
                if d.is_dir():
                    try:
                        val = float(d.name)
                        if val > 0:
                            time_dirs.append((val, d))
                    except ValueError:
                        pass
            if not time_dirs:
                continue
            time_dirs.sort(key=lambda x: x[0])
            latest = time_dirs[-1][1]
            zero_dir = pdir / "0"
            if zero_dir.exists():
                shutil.rmtree(zero_dir)
            shutil.copytree(latest, zero_dir)
            # Remove old RANS time directories so transient starts cleanly at t=0
            for _, td in time_dirs:
                shutil.rmtree(td, ignore_errors=True)

        # Preserve steady postProcessing separately before starting transient
        pp = case_dir / "postProcessing"
        if pp.exists():
            shutil.move(str(pp), str(case_dir / "postProcessing_steady"))

        # Swap in transient IDDES dictionaries
        shutil.copyfile(case_dir / "constant" / "turbulenceProperties.iddes", case_dir / "constant" / "turbulenceProperties")
        shutil.copyfile(case_dir / "system" / "controlDict.transient", case_dir / "system" / "controlDict")
        shutil.copyfile(case_dir / "system" / "fvSchemes.transient", case_dir / "system" / "fvSchemes")
        shutil.copyfile(case_dir / "system" / "fvSolution.transient", case_dir / "system" / "fvSolution")

    def _execute_run(self, run_id: str) -> None:
        run = get_run(run_id)
        if not run or run["status"] == "cancelled":
            return

        bashrc = find_openfoam_bashrc()
        if not bashrc:
            update_run(
                run_id,
                status="failed",
                error_message="OpenFOAM installation not found on this server.",
                finished_at=utc_now(),
            )
            return

        case_dir = Path(run["case_dir"])
        try:
            update_run(run_id, status="meshing", started_at=utc_now(), progress_pct=2.0, stage_message="Building OpenFOAM case & geometry")
            parts = []
            for pid in run["part_ids"]:
                part = get_part(pid)
                if part is None:
                    raise RuntimeError(f"Part {pid} no longer exists in library")
                parts.append(part)
            if not parts:
                raise RuntimeError("No parts selected for run")

            base_transform = get_setting("base_transform")
            meta = build_openfoam_case(case_dir, parts, base_transform, run["config"])
            n_cores = int(meta["n_cores"])
            is_transient = bool(meta["transient"])
            mpi = f"mpirun --allow-run-as-root --use-hwthread-cpus --oversubscribe -np {n_cores}"

            # 1. Background blockMesh + feature edges
            self._run_foam_cmd(run_id, case_dir, "blockMesh", bashrc, "log.blockMesh", (3, 7), "Generating background wind tunnel mesh")
            self._run_foam_cmd(run_id, case_dir, "surfaceFeatureExtract", bashrc, "log.surfaceFeatureExtract", (7, 10), "Extracting sharp edges & roof rack features")

            # 2. Parallel snappyHexMesh
            self._run_foam_cmd(run_id, case_dir, "decomposePar -force", bashrc, "log.decomposePar_mesh", (10, 12), "Decomposing background grid")
            self._run_foam_cmd(
                run_id, case_dir, f"{mpi} snappyHexMesh -parallel -overwrite", bashrc,
                "log.snappyHexMesh", (12, 34), f"Meshing truck & mods ({n_cores} cores)",
            )
            self._run_foam_cmd(
                run_id, case_dir, "reconstructParMesh -constant -mergeTol 1e-6", bashrc,
                "log.reconstructParMesh", (34, 38), "Assembling final computational mesh",
            )
            # Clean processor dirs, copy 0.orig -> 0, run checkMesh, re-decompose cleanly with BCs
            for pdir in case_dir.glob("processor*"):
                shutil.rmtree(pdir, ignore_errors=True)
            if (case_dir / "0").exists():
                shutil.rmtree(case_dir / "0")
            shutil.copytree(case_dir / "0.orig", case_dir / "0")

            self._run_foam_cmd(run_id, case_dir, "checkMesh -constant", bashrc, "log.checkMesh", (38, 40), "Validating mesh quality & cell count")
            self._run_foam_cmd(run_id, case_dir, "decomposePar -force", bashrc, "log.decomposePar_solve", (40, 43), "Decomposing mesh for solver")

            # 3. Potential flow init + steady RANS
            update_run(run_id, status="solving")
            self._run_foam_cmd(
                run_id, case_dir, f"{mpi} potentialFoam -parallel -writephi", bashrc,
                "log.potentialFoam", (43, 47), "Initializing potential flow field",
            )
            rans_end = 62 if is_transient else 88
            self._run_foam_cmd(
                run_id, case_dir, f"{mpi} simpleFoam -parallel", bashrc,
                "log.simpleFoam", (47, rans_end),
                "Warming up flow (RANS)" if is_transient else "Solving steady aerodynamics (simpleFoam)",
                total_steps=float(meta["rans_iters"]),
                parse_telemetry=True,
            )

            # 4. Optional Transient IDDES Aeroacoustics
            if is_transient:
                update_run(run_id, stage_message="Switching from RANS warm-up to transient IDDES aeroacoustics")
                self._prepare_transient_from_steady(case_dir, n_cores)
                self._run_foam_cmd(
                    run_id, case_dir, f"{mpi} pimpleFoam -parallel", bashrc,
                    "log.pimpleFoam", (62, 90),
                    "Solving transient IDDES aeroacoustics (pimpleFoam)",
                    total_steps=float(meta["end_time"]),
                    parse_telemetry=True,
                )

            # 5. Post-processing, 9-slice MRI stack, 3D streamlines & Solution Hunter
            update_run(run_id, status="postprocessing", progress_pct=92.0, stage_message="Computing drag breakdown, renders & acoustic spectra")
            metrics = postprocess_case(case_dir, meta)
            try:
                update_run(run_id, progress_pct=96.0, stage_message="Extracting 9-slice MRI stack, 3D streamers & Solution Hunter")
                run_zero_recompute_diagnostics(case_dir, meta)
            except Exception as diag_exc:
                with (case_dir / "run.log").open("a", encoding="utf-8") as mf:
                    mf.write(f"\n[diagnostics warning] {diag_exc}\n")

            update_run(
                run_id,
                status="completed",
                progress_pct=100.0,
                stage_message="Completed",
                metrics=metrics,
                finished_at=utc_now(),
                pid=None,
            )
        except Exception as exc:
            cancelled = self._is_cancelled(run_id)
            update_run(
                run_id,
                status="cancelled" if cancelled else "failed",
                stage_message="Cancelled" if cancelled else "Failed",
                error_message="" if cancelled else str(exc)[:4000],
                finished_at=utc_now(),
                pid=None,
            )
        finally:
            with self._lock:
                self._cancel_flags.discard(run_id)
                self._active_run_id = None
                self._active_proc = None

    def _worker_loop(self) -> None:
        while True:
            run_id = self._queue.get()
            try:
                with self._lock:
                    self._active_run_id = run_id
                self._execute_run(run_id)
            finally:
                self._queue.task_done()


RUNNER = CFDJobRunner()
