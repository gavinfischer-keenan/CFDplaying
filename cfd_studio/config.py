"""Configuration & environment discovery for TruckCFD Studio."""
from __future__ import annotations

import glob
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("CFD_DATA_ROOT", "/srv/cfd"))
LIBRARY_DIR = DATA_ROOT / "library"
CASES_DIR = DATA_ROOT / "cases"
EXPORTS_DIR = DATA_ROOT / "exports"
DB_PATH = DATA_ROOT / "cfd_studio.db"

APP_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = APP_ROOT / "web"

DEFAULT_CORES = int(os.environ.get("CFD_DEFAULT_CORES", "16"))
MAX_CORES = int(os.environ.get("CFD_MAX_CORES", str(os.cpu_count() or 16)))

AIR_DENSITY = 1.225       # kg/m^3 (sea level standard)
AIR_NU = 1.5e-5           # m^2/s kinematic viscosity
P_REF_ACOUSTIC = 20e-6    # Pa (20 microPascals, human hearing threshold)


def find_openfoam_bashrc() -> str | None:
    """Locate the newest installed OpenFOAM ESI bashrc."""
    env_override = os.environ.get("OPENFOAM_BASHRC")
    if env_override and Path(env_override).exists():
        return env_override

    candidates = sorted(
        glob.glob("/usr/lib/openfoam/openfoam*/etc/bashrc")
        + glob.glob("/opt/openfoam*/etc/bashrc"),
        reverse=True,
    )
    return candidates[0] if candidates else None


def ensure_dirs() -> None:
    for d in (DATA_ROOT, LIBRARY_DIR, CASES_DIR, EXPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
