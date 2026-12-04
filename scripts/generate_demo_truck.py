"""Generate parametric truck + roof rack (open vs sealed) + top box STL fixtures for pipeline validation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


def _box(xmin: float, xmax: float, ymin: float, ymax: float, zmin: float, zmax: float) -> trimesh.Trimesh:
    ext = [xmax - xmin, ymax - ymin, zmax - zmin]
    center = [0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)]
    m = trimesh.creation.box(extents=ext)
    m.apply_translation(center)
    return m


def _wheel(cx: float, cy: float, cz: float, radius: float = 0.39, width: float = 0.25) -> trimesh.Trimesh:
    w = trimesh.creation.cylinder(radius=radius, height=width, sections=24)
    w.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    w.apply_translation([cx, cy, cz])
    return w


def generate_validation_parts(out_dir: Path) -> dict[str, Path]:
    """Create a realistic Honda Ridgeline-proportioned test truck + roof rack + top box (in meters, nose at -X)."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Base Truck (5.33m long, 1.99m wide, 1.80m tall)
    hood = _box(0.0, 1.45, -0.96, 0.96, 0.28, 1.12)
    cab = _box(1.30, 3.35, -0.94, 0.94, 0.28, 1.78)
    # Angled windshield wedge approximated by extruding profile
    bed_floor = _box(3.35, 5.33, -0.96, 0.96, 0.28, 0.85)
    bed_left = _box(3.35, 5.33, -0.96, -0.82, 0.85, 1.24)
    bed_right = _box(3.35, 5.33, 0.82, 0.96, 0.85, 1.24)
    tailgate = _box(5.18, 5.33, -0.96, 0.96, 0.85, 1.24)

    wheels = [
        _wheel(0.95, -0.88, 0.39),
        _wheel(0.95, 0.88, 0.39),
        _wheel(4.12, -0.88, 0.39),
        _wheel(4.12, 0.88, 0.39),
    ]
    base_truck = trimesh.util.concatenate([hood, cab, bed_floor, bed_left, bed_right, tailgate] + wheels)
    base_path = out_dir / "sample_ridgeline_base.stl"
    base_truck.export(str(base_path))

    # 2. Roof Rack (open crossbars & side rails with open slot gaps)
    rack_parts = [
        _box(1.55, 3.25, -0.78, -0.73, 1.78, 1.88),  # Left side rail
        _box(1.55, 3.25, 0.73, 0.78, 1.78, 1.88),    # Right side rail
        _box(1.75, 1.83, -0.78, 0.78, 1.83, 1.87),   # Front crossbar
        _box(2.35, 2.43, -0.78, 0.78, 1.83, 1.87),   # Mid crossbar
        _box(2.98, 3.06, -0.78, 0.78, 1.83, 1.87),   # Rear crossbar
    ]
    rack = trimesh.util.concatenate(rack_parts)
    rack_path = out_dir / "sample_roof_rack.stl"
    rack.export(str(rack_path))

    # 3. Top Cargo Box mounted on the rack
    top_box = _box(1.50, 3.45, -0.46, 0.46, 1.87, 2.26)
    box_path = out_dir / "sample_top_box.stl"
    top_box.export(str(box_path))

    return {"base": base_path, "roof_rack": rack_path, "top_box": box_path}


if __name__ == "__main__":
    paths = generate_validation_parts(Path("/tmp/cfd_sample_parts"))
    for k, v in paths.items():
        print(f"{k}: {v}")
