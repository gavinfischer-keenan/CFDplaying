#!/usr/bin/env python3
"""Atomically deploy the exported static TruckCFD Web Explorer from cfd-compute -> CT 703
(/srv/tripofisch/current/windtunnel-app/), matching the TripoFisch sub-app deploy model.

Usage:
    python scripts/deploy_tripofisch.py              # Re-run incremental export on cfd-compute + deploy to CT 703
    python scripts/deploy_tripofisch.py --skip-export # Deploy already-exported /srv/cfd/static_export immediately
    python scripts/deploy_tripofisch.py --force-export # Force-rebuild all WebP & 3D binaries then deploy
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REMOTE_SUBDIR = "windtunnel-app"
COMPUTE_EXPORT_DIR = "/srv/cfd/static_export"


def sync_frontend_and_export(force: bool = False) -> None:
    print("[1/3] Syncing static_app/, web/faceted.js, and export_static_site.py -> cfd-compute...")
    subprocess.run(["ssh", "cfd-compute", "mkdir -p /opt/cfd-studio/static_app/vendor"], check=True)
    subprocess.run(
        ["scp", "-r", str(REPO_ROOT / "static_app") + "/.", "cfd-compute:/opt/cfd-studio/static_app/"],
        check=True,
    )
    subprocess.run(
        ["scp", str(REPO_ROOT / "web" / "faceted.js"), "cfd-compute:/opt/cfd-studio/web/faceted.js"],
        check=True,
    )
    subprocess.run(
        ["scp", str(REPO_ROOT / "scripts" / "export_static_site.py"), "cfd-compute:/opt/cfd-studio/scripts/export_static_site.py"],
        check=True,
    )

    print("[2/3] Running static exporter on cfd-compute...")
    flag = " --force" if force else ""
    subprocess.run(
        [
            "ssh",
            "cfd-compute",
            f"/opt/cfd-studio/.venv/bin/python /opt/cfd-studio/scripts/export_static_site.py "
            f"--frontend /opt/cfd-studio/static_app --out {COMPUTE_EXPORT_DIR} --workers 12{flag}",
        ],
        check=True,
    )


def deploy_to_ct703() -> None:
    print(f"[3/3] Streaming {COMPUTE_EXPORT_DIR} from cfd-compute -> CT 703 (/srv/tripofisch/current/{REMOTE_SUBDIR})...")
    tar_proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "cfd-compute", f"tar -C {COMPUTE_EXPORT_DIR} -czf - ."],
        capture_output=True,
        check=True,
    )
    payload = tar_proc.stdout
    print(f"  Tarball ready: {len(payload) / (1024 * 1024):.2f} MB gzipped")

    remote_py = f"""
import hashlib, io, json, os, shutil, sys, tarfile, tempfile
from pathlib import Path

cur = Path('/srv/tripofisch/current').resolve()
assert cur.is_dir(), cur
target = cur / {REMOTE_SUBDIR!r}
staging = Path(tempfile.mkdtemp(prefix='.deploy-windtunnel-', dir=str(cur)))
old = cur / '.old-windtunnel-app'
try:
    os.chmod(staging, 0o755)
    data = sys.stdin.buffer.read()
    count = 0
    total_bytes = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tar:
        for m in tar.getmembers():
            if not m.isfile():
                continue
            rel = Path(m.name)
            assert '..' not in rel.parts and not rel.is_absolute()
            dst = staging / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            for parent in dst.parents:
                if parent == staging or staging in parent.parents:
                    os.chmod(parent, 0o755)
            content = tar.extractfile(m).read()
            dst.write_bytes(content)
            os.chmod(dst, 0o644)
            count += 1
            total_bytes += len(content)
    assert (staging / 'index.html').is_file(), 'Missing index.html in bundle'
    assert (staging / 'data' / 'manifest.json').is_file(), 'Missing data/manifest.json in bundle'
    if old.exists():
        shutil.rmtree(old)
    if target.exists():
        target.rename(old)
    staging.rename(target)
    if old.exists():
        shutil.rmtree(old)
    print(json.dumps({{"target": str(target), "files": count, "bytes": total_bytes}}))
except Exception:
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    raise
"""
    b64 = base64.b64encode(remote_py.encode("utf-8")).decode("ascii")
    cmd = f"pct exec 703 -- python3 -c \"import base64; exec(base64.b64decode('{b64}').decode())\""
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "webserver", cmd],
        input=payload,
        capture_output=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout.decode("utf-8", errors="replace"))
        sys.stderr.write(proc.stderr.decode("utf-8", errors="replace"))
        raise SystemExit(f"Upload to CT 703 failed (rc={proc.returncode})")
    res = json.loads(proc.stdout.decode("utf-8"))
    print(f"  Deployed {res['files']} files ({res['bytes'] / (1024 * 1024):.2f} MB) atomically to {res['target']}!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--force-export", action="store_true")
    args = parser.parse_args()
    if not args.skip_export:
        sync_frontend_and_export(force=args.force_export)
    deploy_to_ct703()


if __name__ == "__main__":
    main()
