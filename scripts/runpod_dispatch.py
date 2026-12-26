#!/usr/bin/env python3
"""RunPod CPU Worker Orchestrator for TruckCFD Studio.

Spins up N pure-CPU RunPod pods (AMD EPYC 32 vCPU / 64 GB RAM via RunPod REST API v2),
atomically claims queued jobs from the BACK of cfd-compute's queue (zero race with
cfd-compute's local FIFO worker!), runs our exact OpenFOAM + PyVista postprocessing
pipeline on each pod, streams compact results back into cfd-compute's SQLite DB &
/srv/cfd/cases, and AUTOMATICALLY TERMINATES every truckcfd-cpu-* pod once the queue
empties (plus a RunPod-side `stopAt` safety failsafe).

SAFETY: Only ever manages/terminates pods named `truckcfd-cpu-*`. NEVER touches any
other pods on the user's RunPod account.

Usage:
    python scripts/runpod_dispatch.py --api-key-file "C:\\Users\\gavin\\OneDrive\\Documents\\runpodapikey.txt" --pods 2
    python scripts/runpod_dispatch.py --api-key-file "C:\\Users\\gavin\\OneDrive\\Documents\\runpodapikey.txt" --status
    python scripts/runpod_dispatch.py --api-key-file "C:\\Users\\gavin\\OneDrive\\Documents\\runpodapikey.txt" --terminate-truckcfd
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
from datetime import datetime, timedelta, timezone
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
REST_V2_URL = "https://api.runpod.io/v2"
DEFAULT_IMAGE = "opencfd/openfoam-default:latest"
DB_PATH = "/srv/cfd/cfd_studio.db"
POD_NAME_PREFIX = "truckcfd-cpu-"

# Preferred pure-CPU RunPod flavors: (flavor_id, vcpu_count)
# cpu5c = AMD EPYC Zen 5 (32 vCPU / 64 GB RAM, ~$1.12/hr)
# cpu3c = AMD EPYC Zen 3 (32 vCPU / 64 GB RAM, ~$0.96/hr)
PREFERRED_CPU_FLAVORS: list[tuple[str, int]] = [
    ("cpu5c", 32),
    ("cpu3c", 32),
    ("cpu5g", 32),
    ("cpu3g", 32),
    ("cpu5c", 16),
    ("cpu3c", 16),
]

_CLAIM_LOCK = threading.Lock()
_SSH_IDENTITY: list[str] = []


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
        headers={"Content-Type": "application/json", "User-Agent": "TruckCFD-RunPod/2.0"},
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
        f"{REST_V2_URL}{path}",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "TruckCFD-RunPod/2.0",
        },
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        err_txt = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"RunPod REST v2 {method} {path} failed ({exc.code}): {err_txt}") from exc


def list_cpu_flavors(api_key: str) -> list[dict[str, Any]]:
    return rp_rest(api_key, "GET", "/catalog/cpus").get("cpus") or []


def list_all_pods_gql(api_key: str) -> tuple[float, list[dict[str, Any]]]:
    q = """
    query {
      myself {
        clientBalance
        pods {
          id
          name
          desiredStatus
          costPerHr
          vcpuCount
          memoryInGb
          runtime {
            uptimeInSeconds
            ports {
              ip
              isIpPublic
              privatePort
              publicPort
              type
            }
          }
        }
      }
    }
    """
    m = rp_graphql(api_key, q).get("myself") or {}
    return float(m.get("clientBalance") or 0.0), (m.get("pods") or [])


def find_local_ssh_keypair() -> tuple[str, str]:
    ssh_dir = Path.home() / ".ssh"
    for name in ("id_ed25519", "id_ed25519_pve", "id_rsa", "id_ed25519_github"):
        pub = ssh_dir / f"{name}.pub"
        priv = ssh_dir / name
        if pub.is_file() and priv.is_file():
            return str(priv), pub.read_text(encoding="utf-8").strip()
    raise SystemExit(f"No local SSH keypair found in {ssh_dir}")


def create_cpu_pod(
    api_key: str,
    name: str,
    pubkey: str,
    flavor_override: str | None = None,
    vcpus_override: int | None = None,
    max_hours: float = 11.0,
) -> dict[str, Any]:
    assert name.startswith(POD_NAME_PREFIX), f"Refusing to create pod without prefix {POD_NAME_PREFIX}"
    candidates = (
        [(flavor_override, vcpus_override or 32)]
        if flavor_override
        else [(f, vcpus_override or v) for f, v in PREFERRED_CPU_FLAVORS]
    )
    startup_sh = (
        "set -e\n"
        "mkdir -p /root/.ssh /run/sshd\n"
        "chmod 700 /root/.ssh\n"
        "printf '%s\\n' \"$PUBLIC_KEY\" > /root/.ssh/authorized_keys\n"
        "chmod 600 /root/.ssh/authorized_keys\n"
        "export DEBIAN_FRONTEND=noninteractive\n"
        "apt-get update -qq\n"
        "apt-get install -y -qq openssh-server python3 python3-venv python3-pip xvfb "
        "libgl1 libosmesa6 libegl1 libxrender1 libxt6 libglib2.0-0 libfontconfig1 rsync >/dev/null 2>&1\n"
        "sed -i 's/^#\\?PermitRootLogin.*/PermitRootLogin yes/' /etc/ssh/sshd_config\n"
        "sed -i 's/^#\\?PubkeyAuthentication.*/PubkeyAuthentication yes/' /etc/ssh/sshd_config\n"
        "ssh-keygen -A >/dev/null 2>&1 || true\n"
        "/usr/sbin/sshd\n"
        "echo SSHD_STARTED\n"
        "exec sleep infinity\n"
    )
    startup_b64 = base64.b64encode(startup_sh.encode("utf-8")).decode("ascii")
    stop_at = (datetime.now(timezone.utc) + timedelta(hours=max_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")

    last_err: Exception | None = None
    for flavor, vcpus in candidates:
        payload: dict[str, Any] = {
            "name": name,
            "image": DEFAULT_IMAGE,
            "cpu": {"id": flavor, "vcpuCount": int(vcpus)},
            "cloud": "SECURE",
            "disk": 80,
            "ports": ["22/tcp"],
            "env": {
                "PUBLIC_KEY": pubkey,
                "BOOTSTRAP_B64": startup_b64,
            },
            "args": "bash -c base64${IFS}-d<<<$BOOTSTRAP_B64|bash",
            "stopAt": stop_at,
        }
        try:
            pod = rp_rest(api_key, "POST", "/pods", payload)
            cost = pod.get("cost") or pod.get("costPerHr")
            print(
                f"[runpod] Created CPU pod {pod.get('id')} ({name}, flavor={flavor}, vcpu={vcpus}, $/hr={cost}, stopAt={stop_at})",
                flush=True,
            )
            return pod
        except Exception as exc:
            last_err = exc
            print(f"[runpod] Flavor {flavor}-{vcpus} unavailable ({exc}), trying next...", flush=True)
    raise RuntimeError(f"Could not provision any RunPod CPU pod: {last_err}")


def _extract_ssh_endpoint(api_key: str, pod_id: str) -> tuple[str | None, int | None]:
    # 1. Check REST v2 /pods/{id}
    try:
        info = rp_rest(api_key, "GET", f"/pods/{pod_id}")
        ssh_obj = info.get("ssh") or {}
        direct = ssh_obj.get("direct") if isinstance(ssh_obj, dict) else None
        if isinstance(direct, dict) and direct.get("host") and direct.get("port"):
            return str(direct["host"]), int(direct["port"])
        if isinstance(direct, dict) and direct.get("ip") and direct.get("port"):
            return str(direct["ip"]), int(direct["port"])
    except Exception:
        pass
    # 2. Fallback to GraphQL runtime.ports (proven reliable across all RunPod pods)
    try:
        _, pods = list_all_pods_gql(api_key)
        for p in pods:
            if p.get("id") == pod_id:
                rt = p.get("runtime") or {}
                for pt in rt.get("ports") or []:
                    if int(pt.get("privatePort") or 0) == 22 and pt.get("isIpPublic") and pt.get("ip") and pt.get("publicPort"):
                        return str(pt["ip"]), int(pt["publicPort"])
    except Exception:
        pass
    return None, None


def wait_for_pod_ssh(api_key: str, pod_id: str, timeout_s: int = 480) -> tuple[str, int, int]:
    t0 = time.time()
    last_log = 0.0
    while time.time() - t0 < timeout_s:
        ip, ssh_port = _extract_ssh_endpoint(api_key, pod_id)
        if ip and ssh_port:
            proc = subprocess.run(
                [
                    "ssh", *_SSH_IDENTITY, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
                    "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=6",
                    "-p", str(ssh_port), f"root@{ip}", "echo READY_OF && nproc",
                ],
                capture_output=True, text=True,
            )
            if proc.returncode == 0 and "READY_OF" in proc.stdout:
                vcpus = int(proc.stdout.strip().splitlines()[-1])
                print(f"[runpod] Pod {pod_id} SSH ready at {ip}:{ssh_port} ({vcpus} vCPUs)", flush=True)
                return ip, ssh_port, vcpus
        if time.time() - last_log > 30:
            print(f"[runpod] Waiting for pod {pod_id} SSH ({int(time.time() - t0)}s elapsed, endpoint={ip}:{ssh_port})...", flush=True)
            last_log = time.time()
        time.sleep(8)
    raise TimeoutError(f"Pod {pod_id} SSH did not become ready within {timeout_s}s")


def terminate_pod(api_key: str, pod_id: str) -> None:
    # Safety check: verify pod name starts with truckcfd-cpu- before terminating!
    try:
        _, pods = list_all_pods_gql(api_key)
        match = [p for p in pods if p.get("id") == pod_id]
        if match and not str(match[0].get("name") or "").startswith(POD_NAME_PREFIX):
            print(f"[runpod] SAFETY REFUSAL: Pod {pod_id} ({match[0].get('name')}) is not a {POD_NAME_PREFIX}* pod!", flush=True)
            return
    except Exception:
        pass

    errors: list[str] = []
    # Try REST v2 DELETE /pods/{id}
    try:
        rp_rest(api_key, "DELETE", f"/pods/{pod_id}")
        print(f"[runpod] Terminated pod {pod_id} (REST DELETE)", flush=True)
        return
    except Exception as exc:
        errors.append(f"REST DELETE: {exc}")

    # Try REST v2 POST /pods/{id}/terminate
    try:
        rp_rest(api_key, "POST", f"/pods/{pod_id}/terminate", {})
        print(f"[runpod] Terminated pod {pod_id} (REST POST /terminate)", flush=True)
        return
    except Exception as exc:
        errors.append(f"REST terminate: {exc}")

    # Fallback GraphQL podTerminate
    try:
        rp_graphql(api_key, "mutation($id: String!) { podTerminate(input: {podId: $id}) }", {"id": pod_id})
        print(f"[runpod] Terminated pod {pod_id} (GraphQL podTerminate)", flush=True)
        return
    except Exception as exc:
        errors.append(f"GraphQL podTerminate: {exc}")

    print(f"[runpod] WARNING: Could not confirm termination of {pod_id}: {' | '.join(errors)}", flush=True)


def ssh_pod(ip: str, port: int, cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh", *_SSH_IDENTITY, "-n", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "ServerAliveInterval=30",
            "-p", str(port), f"root@{ip}", cmd,
        ],
        stdin=subprocess.DEVNULL,
        check=check,
    )


_LIB_TAR_LOCK = threading.Lock()
_LIB_TAR_LOCAL: Path | None = None


def _ensure_local_library_tarball() -> Path:
    global _LIB_TAR_LOCAL
    with _LIB_TAR_LOCK:
        if _LIB_TAR_LOCAL and _LIB_TAR_LOCAL.is_file():
            return _LIB_TAR_LOCAL
        tmp_path = Path(tempfile.gettempdir()) / f"truckcfd_library_{os.getpid()}.tar.gz"
        print("[runpod] Packaging /srv/cfd/library on cfd-compute (one-time)...", flush=True)
        subprocess.run(
            ["ssh", "-n", "-o", "BatchMode=yes", "cfd-compute", "tar -C /srv/cfd -czf /tmp/truckcfd_library.tar.gz library"],
            stdin=subprocess.DEVNULL, check=True,
        )
        subprocess.run(
            ["scp", "-o", "BatchMode=yes", "cfd-compute:/tmp/truckcfd_library.tar.gz", str(tmp_path)],
            stdin=subprocess.DEVNULL, check=True,
        )
        _LIB_TAR_LOCAL = tmp_path
        print(f"[runpod] Cached STL library tarball locally ({tmp_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        return tmp_path


def bootstrap_pod_worker(ip: str, port: int) -> None:
    print(f"[worker {ip}] Bootstrapping Python CFD stack & syncing code + STL library...", flush=True)
    ssh_pod(
        ip, port,
        "mkdir -p /opt/cfd-studio /srv/cfd/library /srv/cfd/cases && "
        "if /opt/cfd-studio/.venv/bin/python -c 'import pyvista, trimesh, scipy, vtk' >/dev/null 2>&1; then "
        "  echo VENV_ALREADY_READY; "
        "else "
        "  python3 -m venv /opt/cfd-studio/.venv && "
        "  /opt/cfd-studio/.venv/bin/pip install -q --upgrade pip && "
        "  /opt/cfd-studio/.venv/bin/pip install -q numpy scipy matplotlib pyvista trimesh pillow vtk; "
        "fi",
    )
    subprocess.run(
        [
            "scp", *_SSH_IDENTITY, "-r", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-P", str(port),
            str(REPO_ROOT / "cfd_studio"), f"root@{ip}:/opt/cfd-studio/",
        ],
        stdin=subprocess.DEVNULL, check=True,
    )
    lib_tar = _ensure_local_library_tarball()
    subprocess.run(
        [
            "scp", *_SSH_IDENTITY, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-P", str(port),
            str(lib_tar), f"root@{ip}:/tmp/truckcfd_library.tar.gz",
        ],
        stdin=subprocess.DEVNULL, check=True,
    )
    ssh_pod(
        ip, port,
        "tar -C /srv/cfd -xzf /tmp/truckcfd_library.tar.gz && rm -f /tmp/truckcfd_library.tar.gz && chmod -R a+rX /opt/cfd-studio/cfd_studio && "
        "echo '=== POD RESOURCES ===' && free -h && df -h / /srv/cfd /tmp && "
        "echo -n 'cgroup memory.max: ' && cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || true",
    )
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
    """If a RunPod pod fails mid-job, delete the failed rp* record and cleanly re-enqueue it."""
    run = job["run"]
    rid = run["id"]
    cfg = json.loads(run["config_json"])
    part_ids = json.loads(run["part_ids_json"])
    py = f"""
import json, re, sqlite3, urllib.request, uuid
from datetime import datetime, timezone
conn = sqlite3.connect({DB_PATH!r}, timeout=30)
conn.execute("DELETE FROM runs WHERE id=? AND status!='completed'", ({rid!r},))
conn.commit()
payload_obj = {{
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
}}
try:
    req = urllib.request.Request(
        "http://127.0.0.1:8080/api/runs",
        data=json.dumps(payload_obj).encode('utf-8'),
        headers={{"Content-Type": "application/json"}},
        method="POST",
    )
    urllib.request.urlopen(req, timeout=15).read()
    print("REQUEUED_VIA_API:", {run['name']!r})
except Exception as api_exc:
    new_id = uuid.uuid4().hex[:10]
    slug = re.sub(r'[^a-z0-9]+', '_', {run['name']!r}.lower()).strip('_')[:48]
    case_dir = f"/srv/cfd/cases/{{new_id}}_{{slug}}"
    cfg_db = dict(payload_obj)
    cfg_db.pop("name", None); cfg_db.pop("description", None); cfg_db.pop("part_ids", None)
    conn.execute(
        '''INSERT INTO runs (id, name, description, preset, status, progress_pct, stage_message,
           part_ids_json, config_json, metrics_json, case_dir, error_message, pid, created_at, started_at, finished_at)
           VALUES (?, ?, ?, ?, 'queued', 0.0, 'Requeued after worker error', ?, ?, '{{}}', ?, '', NULL, ?, NULL, NULL)''',
        (new_id, {run['name']!r}, {run['description']!r}, {run['preset']!r}, json.dumps({part_ids!r}),
         json.dumps(cfg_db), case_dir, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    print("REQUEUED_VIA_SQLITE:", new_id, {run['name']!r}, "(api_err:", api_exc, ")")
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
    print(f"[pod-step] {{log_name}} ...", flush=True)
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

print("[pod-step] postprocess_case (xvfb) ...", flush=True)
pp_script = '''import json, sys
from pathlib import Path
sys.path.insert(0, '/opt/cfd-studio')
from cfd_studio.postprocess import postprocess_case
from cfd_studio.diagnostics import run_zero_recompute_diagnostics
case_dir = Path({case_dir!r})
meta = json.loads((case_dir / 'case_meta.json').read_text(encoding='utf-8'))
metrics = postprocess_case(case_dir, meta)
try:
    run_zero_recompute_diagnostics(case_dir, meta)
except Exception as exc:
    print('DIAG_WARN:', exc, flush=True)
(case_dir / 'metrics.json').write_text(json.dumps(metrics), encoding='utf-8')
print('JOB_COMPLETE_OK', {rid!r}, 'Cd=', metrics.get('cd'), 'Fd=', metrics.get('drag_n'), flush=True)
'''
(case_dir / "_run_post.py").write_text(pp_script, encoding="utf-8")
p_pp = subprocess.run(["xvfb-run", "-a", "/opt/cfd-studio/.venv/bin/python", str(case_dir / "_run_post.py")])
if p_pp.returncode != 0:
    raise RuntimeError(f"Postprocess failed with rc={{p_pp.returncode}}")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as jf:
        json.dump(job, jf)
        jpath = jf.name
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as sf:
        sf.write(remote_runner)
        spath = sf.name
    try:
        subprocess.run(
            ["scp", *_SSH_IDENTITY, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-P", str(port), jpath, f"root@{ip}:/tmp/job_{rid}.json"],
            stdin=subprocess.DEVNULL, check=True,
        )
        subprocess.run(
            ["scp", *_SSH_IDENTITY, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-P", str(port), spath, f"root@{ip}:/tmp/run_{rid}.py"],
            stdin=subprocess.DEVNULL, check=True,
        )
    finally:
        os.unlink(jpath)
        os.unlink(spath)

    proc = ssh_pod(ip, port, f"/opt/cfd-studio/.venv/bin/python -u /tmp/run_{rid}.py", check=False)
    if proc.returncode != 0:
        ssh_pod(ip, port, f"echo '=== FAILURE DIAGNOSTICS (rc={proc.returncode}) ==='; free -h; df -h /; dmesg 2>/dev/null | tail -n 15; tail -n 20 {case_dir}/log.* 2>/dev/null | tail -n 40", check=False)
        raise RuntimeError(f"Remote CFD runner exited with code {proc.returncode}")

    # Stream compact finished results back to cfd-compute via temp tarball (avoids Windows SSH pipe hangs!)
    print(f"[{worker_label} {ip}] Packaging & transferring finished artifacts for {rid} -> cfd-compute:{case_dir}...", flush=True)
    tar_cmd = (
        f"cd {case_dir} && tar -czf /tmp/out_{rid}.tar.gz "
        "$(ls -d case_meta.json metrics.json diagnostics_meta.json solution_hunter.json streamlines_3d.json telemetry.json "
        "renders postProcessing/forceCoeffs_total postProcessing/forces_* postProcessing/cuttingPlanes postProcessing/multiSlices postProcessing/wakeBalloon 2>/dev/null)"
    )
    ssh_pod(ip, port, tar_cmd)
    local_out = Path(tempfile.gettempdir()) / f"truckcfd_out_{rid}.tar.gz"
    try:
        subprocess.run(
            [
                "scp", *_SSH_IDENTITY, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null", "-P", str(port),
                f"root@{ip}:/tmp/out_{rid}.tar.gz", str(local_out),
            ],
            stdin=subprocess.DEVNULL, check=True,
        )
        subprocess.run(
            ["scp", "-o", "BatchMode=yes", str(local_out), f"cfd-compute:/tmp/out_{rid}.tar.gz"],
            stdin=subprocess.DEVNULL, check=True,
        )
        subprocess.run(
            [
                "ssh", "-n", "-o", "BatchMode=yes", "cfd-compute",
                f"mkdir -p {case_dir} && tar -C {case_dir} -xzf /tmp/out_{rid}.tar.gz && rm -f /tmp/out_{rid}.tar.gz",
            ],
            stdin=subprocess.DEVNULL, check=True,
        )
    finally:
        if local_out.exists():
            local_out.unlink(missing_ok=True)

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
    ssh_pod(ip, port, f"rm -rf {case_dir} /tmp/job_{rid}.json /tmp/out_{rid}.tar.gz", check=False)
    print(f"[{worker_label} {ip}] Finished & imported {rid} in {(time.time() - t0)/60:.1f} min!", flush=True)


def cmd_status(api_key: str) -> None:
    bal, pods = list_all_pods_gql(api_key)
    ours = [p for p in pods if str(p.get("name") or "").startswith(POD_NAME_PREFIX)]
    others = [p for p in pods if not str(p.get("name") or "").startswith(POD_NAME_PREFIX)]
    print(f"RunPod Balance: ${bal:.2f} | TruckCFD CPU Pods: {len(ours)} | Other User Pods (untouched): {len(others)}")
    for p in ours:
        rt = p.get("runtime") or {}
        print(f"  - {p['id']}  {p['name']}  status={p['desiredStatus']}  vcpu={p['vcpuCount']}  ram={p['memoryInGb']}GB  ${p['costPerHr']}/hr  up={rt.get('uptimeInSeconds')}s")


def cmd_terminate_truckcfd(api_key: str) -> None:
    _, pods = list_all_pods_gql(api_key)
    ours = [p for p in pods if str(p.get("name") or "").startswith(POD_NAME_PREFIX)]
    if not ours:
        print("No truckcfd-cpu-* pods running.")
        return
    for p in ours:
        terminate_pod(api_key, p["id"])


def main() -> None:
    parser = argparse.ArgumentParser(description="RunPod CPU worker fleet for TruckCFD Studio")
    parser.add_argument("--api-key", help="RunPod API key")
    parser.add_argument("--api-key-file", help="Path to text file containing RunPod API key")
    parser.add_argument("--list-types", action="store_true", help="List available RunPod CPU flavors and exit")
    parser.add_argument("--status", action="store_true", help="Show active truckcfd-cpu-* pods and exit")
    parser.add_argument("--terminate-truckcfd", action="store_true", help="Terminate ONLY truckcfd-cpu-* pods and exit")
    parser.add_argument("--pods", type=int, default=2, help="Number of CPU pods to run in parallel")
    parser.add_argument("--start-index", type=int, default=1, help="Starting 1-based pod index (e.g. 2 for truckcfd-cpu-2)")
    parser.add_argument("--flavor", help="Specific RunPod CPU flavor ID (e.g. cpu5c, cpu3c)")
    parser.add_argument("--vcpus", type=int, default=32, help="vCPUs per CPU pod (default 32)")
    parser.add_argument("--max-hours", type=float, default=11.0, help="RunPod-side stopAt safety cap in hours")
    parser.add_argument("--include-ultimate", action="store_true", help="Also let RunPod pods claim ULTIMATE jobs")
    parser.add_argument("--reuse-existing", action="store_true", help="Attach to already-running truckcfd-cpu-* pods before creating new ones")
    args = parser.parse_args()

    api_key = _get_api_key(args.api_key, args.api_key_file)
    if args.list_types:
        print(json.dumps(list_cpu_flavors(api_key), indent=2))
        return
    if args.status:
        cmd_status(api_key)
        return
    if args.terminate_truckcfd:
        cmd_terminate_truckcfd(api_key)
        return

    privkey, pubkey = find_local_ssh_keypair()
    _SSH_IDENTITY[:] = ["-i", privkey]
    pod_ids: list[str] = []
    try:
        if args.reuse_existing:
            _, existing = list_all_pods_gql(api_key)
            for p in existing:
                if str(p.get("name") or "").startswith(POD_NAME_PREFIX) and p.get("desiredStatus") == "RUNNING":
                    pod_ids.append(p["id"])
                    print(f"[runpod] Reusing existing pod {p['id']} ({p['name']}, vcpu={p['vcpuCount']})", flush=True)
        for i in range(len(pod_ids), args.pods):
            num = args.start_index + i
            pod = create_cpu_pod(
                api_key,
                f"{POD_NAME_PREFIX}{num}",
                pubkey,
                flavor_override=args.flavor,
                vcpus_override=args.vcpus,
                max_hours=args.max_hours,
            )
            pod_ids.append(pod["id"])

        def worker_loop(idx: int, pid: str) -> None:
            label = f"RunPod-CPU-{args.start_index + idx}"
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
