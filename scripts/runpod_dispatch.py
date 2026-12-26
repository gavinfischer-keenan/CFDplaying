#!/usr/bin/env python3
"""RunPod CPU Worker Orchestrator for TruckCFD Studio.

Spins up N high-vCPU CPU pods on RunPod (pure CPU — zero GPU waste!), pulls queued
OpenFOAM jobs off cfd-compute (192.168.5.12), meshes/solves/postprocesses in parallel,
streams results back into cfd-compute's SQLite DB & /srv/cfd/cases, and AUTOMATICALLY
TERMINATES every pod as soon as the queue empties (or on Ctrl-C).

Usage:
    set RUNPOD_API_KEY=rpa_...
    python scripts/runpod_dispatch.py --list-types           # Check available RunPod CPU instance types & $/hr
    python scripts/runpod_dispatch.py --pods 2               # Spin up 2 CPU pods & drain queued eng_aero backlog
    python scripts/runpod_dispatch.py --pods 2 --include-ultimate
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
GRAPHQL_URL = "https://api.runpod.io/graphql"
REST_URL = "https://rest.runpod.io/v1"
DEFAULT_IMAGE = "opencfd/openfoam-default:2606"

# Preferred pure-CPU RunPod instance IDs (32-64 vCPUs, 64-128 GB RAM)
PREFERRED_CPU_FLAVORS = [
    "cpu5c-32-64",
    "cpu3c-32-64",
    "cpu5g-32-128",
    "cpu3g-32-128",
    "cpu5c-16-32",
    "cpu3c-16-32",
]


def _get_api_key(cli_key: str | None) -> str:
    key = (cli_key or os.environ.get("RUNPOD_API_KEY") or "").strip()
    if not key:
        raise SystemExit("ERROR: Set RUNPOD_API_KEY environment variable or pass --api-key.")
    return key


def rp_graphql(api_key: str, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
    body = json.dumps({"query": query, "variables": variables or {}}).encode("utf-8")
    req = urllib.request.Request(
        f"{GRAPHQL_URL}?api_key={api_key}",
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "TruckCFD-RunPod/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("errors"):
        raise RuntimeError(f"RunPod GraphQL error: {data['errors']}")
    return data["data"]


def rp_rest(api_key: str, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{REST_URL}{path}",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "TruckCFD-RunPod/1.0",
        },
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        err_txt = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"RunPod REST {method} {path} failed ({exc.code}): {err_txt}") from exc


def list_cpu_flavors(api_key: str) -> list[dict[str, Any]]:
    q = """
    query {
      cpuFlavors {
        id
        groupId
        groupName
        displayName
        minVcpu
        maxVcpu
        ramMultiplier
        diskLimitPerVcpu
      }
    }
    """
    try:
        data = rp_graphql(api_key, q)
        return data.get("cpuFlavors") or []
    except Exception:
        return []


def read_local_ssh_pubkey() -> str:
    for p in (Path.home() / ".ssh" / "id_ed25519.pub", Path.home() / ".ssh" / "id_rsa.pub"):
        if p.is_file():
            return p.read_text(encoding="utf-8").strip()
    raise SystemExit("No local SSH public key found in ~/.ssh/id_ed25519.pub or id_rsa.pub")


def create_cpu_pod(api_key: str, name: str, pubkey: str, instance_id: str | None = None) -> dict[str, Any]:
    """Create a pure-CPU RunPod pod running OpenFOAM v2606 with SSH enabled."""
    candidates = [instance_id] if instance_id else PREFERRED_CPU_FLAVORS
    last_err = None
    # Start sshd on port 22 inside container after injecting our authorized_keys
    docker_cmd = (
        "bash -lc '"
        "mkdir -p /root/.ssh && chmod 700 /root/.ssh && "
        "echo \"$PUBLIC_KEY\" > /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys && "
        "apt-get update -qq && apt-get install -y -qq openssh-server python3 python3-venv python3-pip xvfb libgl1 libosmesa6 rsync >/dev/null 2>&1 && "
        "mkdir -p /run/sshd && /usr/sbin/sshd && sleep infinity'"
    )
    for flavor in candidates:
        payload = {
            "name": name,
            "computeType": "CPU",
            "cpuFlavorIds": [flavor.split("-")[0]],
            "vcpuCount": int(flavor.split("-")[1]) if "-" in flavor else 32,
            "imageName": DEFAULT_IMAGE,
            "containerDiskInGb": 80,
            "ports": ["22/tcp"],
            "supportPublicIp": True,
            "env": {"PUBLIC_KEY": pubkey},
            "dockerStartCmd": ["bash", "-lc", docker_cmd],
        }
        try:
            pod = rp_rest(api_key, "POST", "/pods", payload)
            print(f"[runpod] Created CPU pod {pod.get('id')} ({name}, flavor={flavor})")
            return pod
        except Exception as exc:
            last_err = exc
            print(f"[runpod] Flavor {flavor} unavailable ({exc}), trying next...")
    raise RuntimeError(f"Could not provision any RunPod CPU pod: {last_err}")


def wait_for_pod_ssh(api_key: str, pod_id: str, timeout_s: int = 360) -> tuple[str, int]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        info = rp_rest(api_key, "GET", f"/pods/{pod_id}")
        ip = info.get("publicIp")
        port_map = info.get("portMappings") or {}
        ssh_port = port_map.get("22") or port_map.get(22)
        if ip and ssh_port:
            # Test live SSH handshake
            proc = subprocess.run(
                [
                    "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
                    "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=5",
                    "-p", str(ssh_port), f"root@{ip}", "echo READY_OF && nproc",
                ],
                capture_output=True, text=True,
            )
            if proc.returncode == 0 and "READY_OF" in proc.stdout:
                print(f"[runpod] Pod {pod_id} SSH ready at {ip}:{ssh_port} ({proc.stdout.strip().splitlines()[-1]} vCPUs)")
                return str(ip), int(ssh_port)
        time.sleep(8)
    raise TimeoutError(f"Pod {pod_id} SSH did not become ready within {timeout_s}s")


def terminate_pod(api_key: str, pod_id: str) -> None:
    try:
        rp_rest(api_key, "DELETE", f"/pods/{pod_id}")
        print(f"[runpod] Terminated pod {pod_id}")
    except Exception as exc:
        print(f"[runpod] Warning terminating pod {pod_id}: {exc}")


def ssh_pod(ip: str, port: int, cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-p", str(port), f"root@{ip}", cmd,
        ],
        check=check,
    )


def bootstrap_pod_worker(ip: str, port: int) -> None:
    """Upload cfd_studio code + STL library from local/cfd-compute and build worker venv on pod."""
    print(f"[worker {ip}] Installing Python CFD stack & syncing code + STL library...")
    ssh_pod(
        ip, port,
        "mkdir -p /opt/cfd-studio /srv/cfd/library /srv/cfd/cases /srv/cfd/db && "
        "python3 -m venv /opt/cfd-studio/.venv && "
        "/opt/cfd-studio/.venv/bin/pip install -q --upgrade pip && "
        "/opt/cfd-studio/.venv/bin/pip install -q numpy scipy matplotlib pyvista trimesh pillow vtk",
    )
    # Sync cfd_studio package from local repo
    subprocess.run(
        [
            "scp", "-r", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-P", str(port), str(REPO_ROOT / "cfd_studio"), f"root@{ip}:/opt/cfd-studio/",
        ],
        check=True,
    )
    # Stream /srv/cfd/library (base truck + all 52 mod STLs) from cfd-compute -> pod
    p_src = subprocess.Popen(["ssh", "cfd-compute", "tar -C /srv/cfd -czf - library"], stdout=subprocess.PIPE)
    p_dst = subprocess.Popen(
        [
            "ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-p", str(port), f"root@{ip}", "tar -C /srv/cfd -xzf -",
        ],
        stdin=p_src.stdout,
    )
    assert p_src.stdout is not None
    p_src.stdout.close()
    rc_dst = p_dst.wait()
    rc_src = p_src.wait()
    if rc_src != 0 or rc_dst != 0:
        raise RuntimeError(f"Failed syncing library to pod {ip} (src={rc_src}, dst={rc_dst})")
    print(f"[worker {ip}] Bootstrap complete!")


_CLAIM_LOCK = threading.Lock()


def claim_next_queued_run(include_ultimate: bool = False) -> dict[str, Any] | None:
    """Atomically claim the next queued run from cfd-compute SQLite so local worker won't duplicate it."""
    with _CLAIM_LOCK:
        py = f"""
import json, sqlite3
conn = sqlite3.connect('/srv/cfd/db/studio.sqlite', timeout=30)
conn.row_factory = sqlite3.Row
cur = conn.cursor()
cur.execute('BEGIN IMMEDIATE')
presets = ('eng_aero', 'quick_aero', 'fine_aero', 'ultimate') if {include_ultimate!r} else ('eng_aero', 'quick_aero', 'fine_aero')
placeholders = ','.join('?' for _ in presets)
# Claim from the BACK or NEXT-UP queued slot (skip the oldest if local worker is about to grab it, or grab oldest queued safely under BEGIN IMMEDIATE!)
row = cur.execute(
    f"SELECT * FROM runs WHERE status='queued' AND preset IN ({{placeholders}}) ORDER BY created_at ASC LIMIT 1",
    presets,
).fetchone()
if not row:
    conn.rollback()
    print('NONE')
else:
    r = dict(row)
    cur.execute(
        "UPDATE runs SET status='meshing', progress_pct=2.0, stage_message='Claimed by RunPod CPU worker' WHERE id=?",
        (r['id'],),
    )
    tf = cur.execute("SELECT value FROM settings WHERE key='base_transform'").fetchone()
    parts = [dict(p) for p in cur.execute("SELECT * FROM parts").fetchall()]
    conn.commit()
    print(json.dumps({{"run": r, "base_transform": json.loads(tf['value']) if tf else {{}}, "parts": parts}}))
"""
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "cfd-compute", "/opt/cfd-studio/.venv/bin/python -"],
            input=py, text=True, capture_output=True, check=True,
        )
        out = proc.stdout.strip()
        if not out or out == "NONE":
            return None
        return json.loads(out)


def release_run_on_error(run_id: str, err: str) -> None:
    py = f"""
import sqlite3
conn = sqlite3.connect('/srv/cfd/db/studio.sqlite', timeout=30)
conn.execute("UPDATE runs SET status='queued', progress_pct=0.0, stage_message='Re-queued after RunPod interruption', error_message=? WHERE id=? AND status!='completed'", ({err[:240]!r}, {run_id!r}))
conn.commit()
"""
    subprocess.run(["ssh", "cfd-compute", "/opt/cfd-studio/.venv/bin/python -"], input=py, text=True)


def run_job_on_pod(ip: str, port: int, job: dict[str, Any], n_cores: int) -> None:
    run = job["run"]
    rid = run["id"]
    case_dir = run["case_dir"]
    print(f"[worker {ip}] Starting {rid}: {run['name']} ({n_cores} cores)")

    # Write job descriptor on pod and execute our exact TruckCFD Studio pipeline (build -> mesh -> solve -> postprocess -> diagnostics)
    remote_runner = f"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, '/opt/cfd-studio')

from cfd_studio.openfoam_builder import build_openfoam_case
from cfd_studio.runner import run_openfoam_case_blocking
from cfd_studio.postprocess import postprocess_run
from cfd_studio.diagnostics import run_zero_recompute_diagnostics

job = json.loads(Path('/tmp/job_{rid}.json').read_text())
run = job['run']
cfg = json.loads(run['config']) if isinstance(run['config'], str) else run['config']
cfg['n_cores'] = {n_cores}
part_ids = json.loads(run['part_ids']) if isinstance(run['part_ids'], str) else run['part_ids']
parts_by_id = {{p['id']: p for p in job['parts']}}
sel_parts = [parts_by_id[pid] for pid in part_ids if pid in parts_by_id]
case_dir = Path(run['case_dir'])
case_dir.mkdir(parents=True, exist_ok=True)

meta = build_openfoam_case(
    case_dir=case_dir,
    parts=sel_parts,
    base_transform=job['base_transform'],
    preset=run['preset'],
    speed_mph=float(cfg.get('speed_mph', 70.0)),
    yaw_deg=float(cfg.get('yaw_deg', 0.0)),
    n_cores={n_cores},
    part_offsets=cfg.get('part_offsets') or {{}},
    stance=cfg.get('stance'),
    rotating_wheels=bool(cfg.get('rotating_wheels', False)),
)
run_openfoam_case_blocking(case_dir, meta, run['preset'])
metrics = postprocess_run(case_dir, meta, run['preset'])
run_zero_recompute_diagnostics(case_dir, meta)
(case_dir / 'metrics.json').write_text(json.dumps(metrics), encoding='utf-8')
print('JOB_COMPLETE_OK', run['id'], metrics.get('cd'), metrics.get('drag_n'))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as jf:
        json.dump(job, jf)
        jpath = jf.name
    try:
        subprocess.run(
            ["scp", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-P", str(port), jpath, f"root@{ip}:/tmp/job_{rid}.json"],
            check=True,
        )
    finally:
        os.unlink(jpath)

    # Execute under xvfb-run on the pod
    b64 = base64.b64encode(remote_runner.encode("utf-8")).decode("ascii")
    ssh_pod(ip, port, f"xvfb-run -a /opt/cfd-studio/.venv/bin/python -c \"import base64; exec(base64.b64decode('{b64}').decode())\"")

    # Stream compact finished artifacts back from pod -> cfd-compute (skip giant processor* & polyMesh!)
    print(f"[worker {ip}] Syncing finished artifacts for {rid} -> cfd-compute:{case_dir}...")
    tar_cmd = (
        f"tar -C {case_dir} -czf - "
        "case_meta.json metrics.json diagnostics_meta.json solution_hunter.json streamlines_3d.json telemetry.json "
        "renders postProcessing/cuttingPlanes postProcessing/multiSlices postProcessing/wakeBalloon 2>/dev/null || true"
    )
    p_src = subprocess.Popen(
        ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-p", str(port), f"root@{ip}", tar_cmd],
        stdout=subprocess.PIPE,
    )
    p_dst = subprocess.Popen(["ssh", "cfd-compute", f"mkdir -p {case_dir} && tar -C {case_dir} -xzf -"], stdin=p_src.stdout)
    assert p_src.stdout is not None
    p_src.stdout.close()
    p_dst.wait()
    p_src.wait()

    # Mark completed in cfd-compute SQLite!
    mark_py = f"""
import json, sqlite3
from pathlib import Path
from datetime import datetime, timezone
case_dir = Path({case_dir!r})
metrics = json.loads((case_dir / 'metrics.json').read_text(encoding='utf-8'))
conn = sqlite3.connect('/srv/cfd/db/studio.sqlite', timeout=30)
conn.execute(
    "UPDATE runs SET status='completed', progress_pct=100.0, stage_message='Completed on RunPod CPU worker', metrics=?, completed_at=? WHERE id=?",
    (json.dumps(metrics), datetime.now(timezone.utc).isoformat(), {rid!r}),
)
conn.commit()
print('IMPORTED_TO_DB:', {rid!r}, 'Cd=', metrics.get('cd'), 'Fd=', metrics.get('drag_n'))
"""
    subprocess.run(["ssh", "cfd-compute", "/opt/cfd-studio/.venv/bin/python -"], input=mark_py, text=True, check=True)
    # Clean up pod disk for next run
    ssh_pod(ip, port, f"rm -rf {case_dir} /tmp/job_{rid}.json", check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="RunPod CPU worker fleet for TruckCFD Studio")
    parser.add_argument("--api-key", help="RunPod API key (or set RUNPOD_API_KEY env var)")
    parser.add_argument("--list-types", action="store_true", help="List available RunPod CPU flavors and exit")
    parser.add_argument("--pods", type=int, default=2, help="Number of CPU pods to run in parallel")
    parser.add_argument("--flavor", help="Specific RunPod CPU flavor (e.g. cpu5c-32-64)")
    parser.add_argument("--include-ultimate", action="store_true", help="Also let RunPod pods claim ULTIMATE jobs")
    args = parser.parse_args()

    api_key = _get_api_key(args.api_key)
    if args.list_types:
        flavors = list_cpu_flavors(api_key)
        print(json.dumps(flavors, indent=2))
        return

    pubkey = read_local_ssh_pubkey()
    pod_ids: list[str] = []
    try:
        pods = []
        for i in range(args.pods):
            pod = create_cpu_pod(api_key, f"truckcfd-cpu-{i+1}", pubkey, instance_id=args.flavor)
            pod_ids.append(pod["id"])
            pods.append(pod["id"])

        def worker_loop(pid: str) -> None:
            ip, port = wait_for_pod_ssh(api_key, pid)
            bootstrap_pod_worker(ip, port)
            # Detect vCPU count on pod
            proc = subprocess.run(
                ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-p", str(port), f"root@{ip}", "nproc"],
                capture_output=True, text=True, check=True,
            )
            n_cores = max(4, int(proc.stdout.strip()) - 2)
            while True:
                job = claim_next_queued_run(include_ultimate=args.include_ultimate)
                if not job:
                    print(f"[worker {ip}] No more queued jobs — exiting cleanly.")
                    return
                rid = job["run"]["id"]
                try:
                    run_job_on_pod(ip, port, job, n_cores=n_cores)
                except Exception as exc:
                    print(f"[worker {ip}] ERROR on {rid}: {exc} — returning to queue")
                    release_run_on_error(rid, str(exc))
                    return

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pods)) as ex:
            futs = [ex.submit(worker_loop, pid) for pid in pods]
            for f in futs:
                f.result()
    finally:
        for pid in pod_ids:
            terminate_pod(api_key, pid)


if __name__ == "__main__":
    main()
