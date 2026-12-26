#!/usr/bin/env python3
"""RunPod CPU Worker Orchestrator for TruckCFD Studio.

Spins up N pure-CPU RunPod pods (zero GPU waste — AMD EPYC 32 vCPU / 64 GB RAM),
atomically claims queued jobs from the BACK of cfd-compute's queue (zero race with
cfd-compute's local FIFO worker!), runs our exact OpenFOAM + PyVista postprocessing
pipeline on each pod, streams compact results back into cfd-compute's SQLite DB &
/srv/cfd/cases, and AUTOMATICALLY TERMINATES every pod once the queue empties.

Usage:
    python scripts/runpod_dispatch.py --api-key-file "C:\\Users\\gavin\\OneDrive\\Documents\\runpodapikey.txt" --pods 2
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
DEFAULT_IMAGE = "opencfd/openfoam-default:latest"
DB_PATH = "/srv/cfd/cfd_studio.db"

# Preferred pure-CPU RunPod flavors: (flavor_id, vcpu_count)
PREFERRED_CPU_FLAVORS: list[tuple[str, int]] = [
    ("cpu5c", 32),
    ("cpu3c", 32),
    ("cpu5g", 32),
    ("cpu3g", 32),
    ("cpu5c", 16),
    ("cpu3c", 16),
]

_CLAIM_LOCK = threading.Lock()


def _get_api_key(cli_key: str | None, key_file: str | None) -> str:
    if key_file:
        p = Path(key_file)
        if p.is_file():
            key = p.read_text(encoding="utf-8").strip()
            if key:
                return key
    key = (cli_key or os.environ.get("RUNPOD_API_KEY") or "").strip()
    if not key:
        raise SystemExit("ERROR: Provide --api-key-file, --api-key, or RUNPOD_API_KEY env var.")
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
        id groupId groupName displayName minVcpu maxVcpu ramMultiplier diskLimitPerVcpu
      }
    }
    """
    return rp_graphql(api_key, q).get("cpuFlavors") or []


def read_local_ssh_pubkey() -> str:
    for p in (Path.home() / ".ssh" / "id_ed25519.pub", Path.home() / ".ssh" / "id_rsa.pub"):
        if p.is_file():
            return p.read_text(encoding="utf-8").strip()
    raise SystemExit("No local SSH public key found in ~/.ssh/id_ed25519.pub or id_rsa.pub")


def create_cpu_pod(api_key: str, name: str, pubkey: str, flavor_override: str | None = None, vcpus_override: int | None = None) -> dict[str, Any]:
    candidates = (
        [(flavor_override, vcpus_override or 32)]
        if flavor_override
        else [(f, vcpus_override or v) for f, v in PREFERRED_CPU_FLAVORS]
    )
    startup_sh = (
        "mkdir -p /root/.ssh /run/sshd && chmod 700 /root/.ssh && "
        "printf '%s\\n' \"$PUBLIC_KEY\" > /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys && "
        "export DEBIAN_FRONTEND=noninteractive && "
        "apt-get update -qq && "
        "apt-get install -y -qq openssh-server python3 python3-venv python3-pip xvfb libgl1 libosmesa6 libxrender1 libxt6 rsync >/dev/null 2>&1 && "
        "sed -i 's/#PermitRootLogin.*/PermitRootLogin yes/' /etc/ssh/sshd_config && "
        "/usr/sbin/sshd && echo SSHD_STARTED && sleep infinity"
    )
    last_err = None
    for flavor, vcpus in candidates:
        payload = {
            "name": name,
            "computeType": "CPU",
            "cpuFlavorIds": [flavor],
            "vcpuCount": int(vcpus),
            "imageName": DEFAULT_IMAGE,
            "containerDiskInGb": 80,
            "ports": ["22/tcp"],
            "supportPublicIp": True,
            "env": {"PUBLIC_KEY": pubkey},
            "dockerStartCmd": ["bash", "-lc", startup_sh],
        }
        try:
            pod = rp_rest(api_key, "POST", "/pods", payload)
            print(f"[runpod] Created CPU pod {pod.get('id')} ({name}, flavor={flavor}, vcpu={vcpus}, $/hr={pod.get('costPerHr')})", flush=True)
            return pod
        except Exception as exc:
            last_err = exc
            print(f"[runpod] Flavor {flavor}-{vcpus} unavailable ({exc}), trying next...", flush=True)
    raise RuntimeError(f"Could not provision any RunPod CPU pod: {last_err}")


def wait_for_pod_ssh(api_key: str, pod_id: str, timeout_s: int = 420) -> tuple[str, int, int]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        info = rp_rest(api_key, "GET", f"/pods/{pod_id}")
        ip = info.get("publicIp")
        port_map = info.get("portMappings") or {}
        ssh_port = port_map.get("22") or port_map.get(22)
        if ip and ssh_port:
            proc = subprocess.run(
                [
                    "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
                    "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=5",
                    "-p", str(ssh_port), f"root@{ip}", "echo READY_OF && nproc",
                ],
                capture_output=True, text=True,
            )
            if proc.returncode == 0 and "READY_OF" in proc.stdout:
                vcpus = int(proc.stdout.strip().splitlines()[-1])
                print(f"[runpod] Pod {pod_id} SSH ready at {ip}:{ssh_port} ({vcpus} vCPUs)", flush=True)
                return str(ip), int(ssh_port), vcpus
        time.sleep(8)
    raise TimeoutError(f"Pod {pod_id} SSH did not become ready within {timeout_s}s")


def terminate_pod(api_key: str, pod_id: str) -> None:
    try:
        rp_rest(api_key, "DELETE", f"/pods/{pod_id}")
        print(f"[runpod] Terminated pod {pod_id}", flush=True)
    except Exception as exc:
        print(f"[runpod] Warning terminating pod {pod_id}: {exc}", flush=True)


def ssh_pod(ip: str, port: int, cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-p", str(port), f"root@{ip}", cmd,
        ],
        check=check,
    )


def bootstrap_pod_worker(ip: str, port: int) -> None:
    print(f"[worker {ip}] Bootstrapping Python CFD stack & syncing code + STL library...", flush=True)
    ssh_pod(
        ip, port,
        "mkdir -p /opt/cfd-studio /srv/cfd/library /srv/cfd/cases && "
        "python3 -m venv /opt/cfd-studio/.venv && "
        "/opt/cfd-studio/.venv/bin/pip install -q --upgrade pip && "
        "/opt/cfd-studio/.venv/bin/pip install -q numpy scipy matplotlib pyvista trimesh pillow vtk",
    )
    subprocess.run(
        [
            "scp", "-r", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-P", str(port), str(REPO_ROOT / "cfd_studio"), f"root@{ip}:/opt/cfd-studio/",
        ],
        check=True,
    )
    p_src = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "cfd-compute", "tar -C /srv/cfd -czf - library"], stdout=subprocess.PIPE)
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
        raise RuntimeError(f"Library sync to {ip} failed (src={rc_src}, dst={rc_dst})")
    print(f"[worker {ip}] Bootstrap complete — ready to solve!", flush=True)


def claim_next_queued_run(worker_label: str, include_ultimate: bool = False) -> dict[str, Any] | None:
    """Zero-race claim from BACK of cfd-compute's queue: cancels original queued row and creates a fresh RunPod row."""
    with _CLAIM_LOCK:
        py = f"""
import json, sqlite3, urllib.request, uuid
from datetime import datetime, timezone

conn = sqlite3.connect({DB_PATH!r}, timeout=30)
conn.row_factory = sqlite3.Row
cur = conn.cursor()
presets = ('eng_aero', 'quick_aero', 'fine_aero', 'ultimate') if {include_ultimate!r} else ('eng_aero', 'quick_aero', 'fine_aero')
ph = ','.join('?' for _ in presets)
# Claim from BACK (newest first) while cfd-compute drains FRONT (oldest first)
row = cur.execute(
    f"SELECT * FROM runs WHERE status='queued' AND preset IN ({{ph}}) ORDER BY created_at DESC LIMIT 1",
    presets,
).fetchone()
if not row:
    print('NONE')
else:
    r = dict(row)
    old_id = r['id']
    # Cancel old_id via HTTP API so cfd-compute's in-memory FIFO worker 100% skips it
    req = urllib.request.Request(f"http://127.0.0.1:8080/api/runs/{{old_id}}/cancel", method='POST')
    try:
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass
    # Delete the cancelled placeholder so the queue stays clean, and insert a clean RunPod run record
    new_id = 'rp' + uuid.uuid4().hex[:8]
    new_case_dir = r['case_dir'].replace('/' + old_id + '_', '/' + new_id + '_')
    now = datetime.now(timezone.utc).isoformat()
    cur.execute("DELETE FROM runs WHERE id=?", (old_id,))
    cur.execute(
        '''INSERT INTO runs (id, name, description, preset, status, progress_pct, stage_message,
           part_ids_json, config_json, metrics_json, case_dir, error_message, pid, created_at, started_at, finished_at)
           VALUES (?, ?, ?, ?, 'meshing', 2.0, ?, ?, ?, '{{}}', ?, '', NULL, ?, ?, NULL)''',
        (new_id, r['name'], r['description'], r['preset'], f"Running on {worker_label}",
         r['part_ids_json'], r['config_json'], new_case_dir, r['created_at'], now),
    )
    tf = cur.execute("SELECT value FROM settings WHERE key='base_transform'").fetchone()
    parts = [dict(p) for p in cur.execute("SELECT * FROM parts").fetchall()]
    conn.commit()
    r['id'] = new_id
    r['case_dir'] = new_case_dir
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


def requeue_on_error(job: dict[str, Any], err: str) -> None:
    """If a RunPod pod fails mid-job, delete the failed rp* record and cleanly re-enqueue it via cfd-compute API."""
    run = job["run"]
    rid = run["id"]
    cfg = json.loads(run["config_json"])
    part_ids = json.loads(run["part_ids_json"])
    py = f"""
import json, sqlite3, urllib.request
conn = sqlite3.connect({DB_PATH!r}, timeout=30)
conn.execute("DELETE FROM runs WHERE id=? AND status!='completed'", ({rid!r},))
conn.commit()
payload = json.dumps({{
    "name": {run['name']!r},
    "description": {run['description']!r},
    "preset": {run['preset']!r},
    "part_ids": {part_ids!r},
    "part_offsets": {cfg.get('part_offsets', {})!r},
    "stance": {cfg.get('stance', {'lift_in': 0.0, 'tire_size': 'stock'})!r},
    "speed_mph": {float(cfg.get('speed_mph', 70.0))},
    "yaw_deg": {float(cfg.get('yaw_deg', 0.0))},
    "n_cores": 20,
    "rotating_wheels": {bool(cfg.get('rotating_wheels', False))!r},
}}).encode('utf-8')
req = urllib.request.Request("http://127.0.0.1:8080/api/runs", data=payload, headers={{"Content-Type": "application/json"}}, method="POST")
urllib.request.urlopen(req, timeout=15).read()
print("REQUEUED_CLEANLY:", {run['name']!r})
"""
    subprocess.run(["ssh", "-o", "BatchMode=yes", "cfd-compute", "/opt/cfd-studio/.venv/bin/python -"], input=py, text=True)


def run_job_on_pod(ip: str, port: int, worker_label: str, job: dict[str, Any], n_cores: int) -> None:
    run = job["run"]
    rid = run["id"]
    case_dir = run["case_dir"]
    t0 = time.time()
    print(f"[{worker_label} {ip}] Starting {rid}: {run['name']} ({n_cores} cores)", flush=True)

    remote_runner = f"""
import json, os, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, '/opt/cfd-studio')

from cfd_studio.config import find_openfoam_bashrc
from cfd_studio.openfoam_builder import build_openfoam_case
from cfd_studio.postprocess import postprocess_case
from cfd_studio.diagnostics import run_zero_recompute_diagnostics

bashrc = find_openfoam_bashrc()
assert bashrc, "OpenFOAM bashrc not found in container!"

job = json.loads(Path('/tmp/job_{rid}.json').read_text(encoding='utf-8'))
run = job['run']
cfg = json.loads(run['config_json'])
cfg['n_cores'] = {n_cores}
part_ids = json.loads(run['part_ids_json'])
parts_by_id = {{p['id']: p for p in job['parts']}}
sel_parts = [parts_by_id[pid] for pid in part_ids if pid in parts_by_id]
case_dir = Path(run['case_dir'])
if case_dir.exists():
    shutil.rmtree(case_dir)
case_dir.mkdir(parents=True, exist_ok=True)

meta = build_openfoam_case(case_dir, sel_parts, job['base_transform'], cfg)
n_cores = int(meta['n_cores'])
is_transient = bool(meta['transient'])
mpi = f"mpirun --allow-run-as-root --use-hwthread-cpus --oversubscribe -np {{n_cores}}"

def run_step(cmd: str, log_name: str) -> None:
    full = f'source "{{bashrc}}" && cd "{{case_dir}}" && {{cmd}}'
    with (case_dir / log_name).open('w', encoding='utf-8') as lf:
        p = subprocess.run(['bash', '-lc', full], stdout=lf, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        tail = (case_dir / log_name).read_text(encoding='utf-8', errors='ignore').splitlines()[-25:]
        raise RuntimeError(f"Step '{{cmd}}' failed (rc={{p.returncode}}):\\n" + "\\n".join(tail))

run_step("blockMesh", "log.blockMesh")
run_step("surfaceFeatureExtract", "log.surfaceFeatureExtract")
run_step("decomposePar -force", "log.decomposePar_mesh")
run_step(f"{{mpi}} snappyHexMesh -parallel -overwrite", "log.snappyHexMesh")
run_step("reconstructParMesh -constant -mergeTol 1e-6", "log.reconstructParMesh")
for pdir in case_dir.glob("processor*"):
    shutil.rmtree(pdir, ignore_errors=True)
if (case_dir / "0").exists():
    shutil.rmtree(case_dir / "0")
shutil.copytree(case_dir / "0.orig", case_dir / "0")
run_step("checkMesh -constant", "log.checkMesh")
run_step("decomposePar -force", "log.decomposePar_solve")
run_step(f"{{mpi}} potentialFoam -parallel -writephi", "log.potentialFoam")
run_step(f"{{mpi}} simpleFoam -parallel", "log.simpleFoam")

if is_transient:
    for p in range(n_cores):
        pdir = case_dir / f"processor{{p}}"
        if not pdir.exists(): continue
        tdirs = []
        for d in pdir.iterdir():
            if d.is_dir():
                try:
                    val = float(d.name)
                    if val > 0: tdirs.append((val, d))
                except ValueError:
                    pass
        if not tdirs: continue
        tdirs.sort(key=lambda x: x[0])
        latest = tdirs[-1][1]
        zdir = pdir / "0"
        if zdir.exists(): shutil.rmtree(zdir)
        shutil.copytree(latest, zdir)
        for _, td in tdirs: shutil.rmtree(td, ignore_errors=True)
    pp = case_dir / "postProcessing"
    if pp.exists():
        shutil.move(str(pp), str(case_dir / "postProcessing_steady"))
    shutil.copyfile(case_dir / "constant" / "turbulenceProperties.iddes", case_dir / "constant" / "turbulenceProperties")
    shutil.copyfile(case_dir / "system" / "controlDict.transient", case_dir / "system" / "controlDict")
    shutil.copyfile(case_dir / "system" / "fvSchemes.transient", case_dir / "system" / "fvSchemes")
    shutil.copyfile(case_dir / "system" / "fvSolution.transient", case_dir / "system" / "fvSolution")
    run_step(f"{{mpi}} pimpleFoam -parallel", "log.pimpleFoam")

metrics = postprocess_case(case_dir, meta)
try:
    run_zero_recompute_diagnostics(case_dir, meta)
except Exception as exc:
    print("DIAG_WARN:", exc)
(case_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
print("JOB_COMPLETE_OK", rid, "Cd=", metrics.get("cd"), "Fd=", metrics.get("drag_n"))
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

    b64 = base64.b64encode(remote_runner.encode("utf-8")).decode("ascii")
    ssh_pod(ip, port, f"xvfb-run -a /opt/cfd-studio/.venv/bin/python -c \"import base64; exec(base64.b64decode('{b64}').decode())\"")

    # Stream compact finished results back to cfd-compute (exclude giant processor* and polyMesh!)
    print(f"[{worker_label} {ip}] Streaming finished artifacts for {rid} -> cfd-compute:{case_dir}...", flush=True)
    tar_cmd = (
        f"cd {case_dir} && tar -czf - "
        "$(ls -d case_meta.json metrics.json diagnostics_meta.json solution_hunter.json streamlines_3d.json telemetry.json "
        "renders postProcessing/cuttingPlanes postProcessing/multiSlices postProcessing/wakeBalloon 2>/dev/null)"
    )
    p_src = subprocess.Popen(
        ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-p", str(port), f"root@{ip}", tar_cmd],
        stdout=subprocess.PIPE,
    )
    p_dst = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "cfd-compute", f"mkdir -p {case_dir} && tar -C {case_dir} -xzf -"], stdin=p_src.stdout)
    assert p_src.stdout is not None
    p_src.stdout.close()
    rc_dst = p_dst.wait()
    rc_src = p_src.wait()
    if rc_src != 0 or rc_dst != 0:
        raise RuntimeError(f"Artifact sync back to cfd-compute failed (src={rc_src}, dst={rc_dst})")

    # Mark completed in cfd-compute SQLite!
    mark_py = f"""
import json, sqlite3
from pathlib import Path
from datetime import datetime, timezone
case_dir = Path({case_dir!r})
metrics = json.loads((case_dir / 'metrics.json').read_text(encoding='utf-8'))
conn = sqlite3.connect({DB_PATH!r}, timeout=30)
conn.execute(
    "UPDATE runs SET status='completed', progress_pct=100.0, stage_message='Completed on {worker_label}', metrics_json=?, finished_at=? WHERE id=?",
    (json.dumps(metrics), datetime.now(timezone.utc).isoformat(), {rid!r}),
)
conn.commit()
print('IMPORTED_TO_DB:', {rid!r}, 'Cd=', metrics.get('cd'), 'Fd=', metrics.get('drag_n'))
"""
    subprocess.run(["ssh", "-o", "BatchMode=yes", "cfd-compute", "/opt/cfd-studio/.venv/bin/python -"], input=mark_py, text=True, check=True)
    ssh_pod(ip, port, f"rm -rf {case_dir} /tmp/job_{rid}.json", check=False)
    print(f"[{worker_label} {ip}] Finished & imported {rid} in {(time.time() - t0)/60:.1f} min!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="RunPod CPU worker fleet for TruckCFD Studio")
    parser.add_argument("--api-key", help="RunPod API key")
    parser.add_argument("--api-key-file", help="Path to text file containing RunPod API key")
    parser.add_argument("--list-types", action="store_true", help="List available RunPod CPU flavors and exit")
    parser.add_argument("--pods", type=int, default=2, help="Number of CPU pods to run in parallel")
    parser.add_argument("--flavor", help="Specific RunPod CPU flavor ID (e.g. cpu5c, cpu3c)")
    parser.add_argument("--vcpus", type=int, default=32, help="vCPUs per CPU pod (default 32)")
    parser.add_argument("--include-ultimate", action="store_true", help="Also let RunPod pods claim ULTIMATE jobs")
    args = parser.parse_args()

    api_key = _get_api_key(args.api_key, args.api_key_file)
    if args.list_types:
        print(json.dumps(list_cpu_flavors(api_key), indent=2))
        return

    pubkey = read_local_ssh_pubkey()
    pod_ids: list[str] = []
    try:
        for i in range(args.pods):
            pod = create_cpu_pod(api_key, f"truckcfd-cpu-{i+1}", pubkey, flavor_override=args.flavor, vcpus_override=args.vcpus)
            pod_ids.append(pod["id"])

        def worker_loop(idx: int, pid: str) -> None:
            label = f"RunPod-CPU-{idx+1}"
            ip, port, vcpus = wait_for_pod_ssh(api_key, pid)
            bootstrap_pod_worker(ip, port)
            n_cores = max(4, min(vcpus, 32))
            while True:
                job = claim_next_queued_run(label, include_ultimate=args.include_ultimate)
                if not job:
                    print(f"[{label} {ip}] No more queued jobs — exiting cleanly.", flush=True)
                    return
                try:
                    run_job_on_pod(ip, port, label, job, n_cores=n_cores)
                except Exception as exc:
                    print(f"[{label} {ip}] ERROR on {job['run']['id']}: {exc} — re-queuing cleanly", flush=True)
                    requeue_on_error(job, str(exc))
                    return

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pod_ids)) as ex:
            futs = [ex.submit(worker_loop, i, pid) for i, pid in enumerate(pod_ids)]
            for f in futs:
                f.result()
    finally:
        for pid in pod_ids:
            terminate_pod(api_key, pid)


if __name__ == "__main__":
    main()
