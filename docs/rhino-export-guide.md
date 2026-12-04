# Rhino 3D → TruckCFD Export Guide

This guide ensures your **Honda Ridgeline** base truck and every mod (roof rack, sealed holes, fairings, top box) mesh cleanly and align automatically in TruckCFD Studio.

---

## 1. The Golden Rule: Keep Everything in the Same Rhino World Coordinates

Do **not** move or re-center individual mod parts before exporting!
- Upload your **Base Truck** once and configure its **Canonical Transform** (units, yaw so nose faces `-X`, ground plane `Z = 0`) in the TruckCFD Studio 3D viewport.
- Export every mod (`roof_rack.stl`, `roof_rack_holes_sealed.stl`, `top_box.stl`, etc.) from the **exact same Rhino file / coordinate origin**.
- TruckCFD Studio automatically applies the saved Base Truck transform to every mod, so they snap onto the truck with sub-millimeter precision.

---

## 2. Recommended File Formats

1. **Binary `.stl` (Best for individual parts/mods)**
   - Select only the objects for one logical component (e.g. `roof_rack_stock`), then **File → Export Selected → `.stl` (Binary)**.
   - Export separate STL files for parts you want broken out in the **Per-Part Drag Table** (e.g., `base_truck.stl`, `roof_rack.stl`, `top_box.stl`, `wind_fairing.stl`).
2. **`.obj` with Object/Layer Groups**
   - Great if you want to export multiple sub-parts in one file (TruckCFD preserves named groups).
3. **`.3dm` (Direct Rhino File Inspection)**
   - You can also upload a `.3dm` file directly; TruckCFD uses `rhino3dm` to list its Rhino layers and extract render/mesh geometry per layer! *(Note: for cleanest NURBS tessellation on small rack holes, exporting Binary STL directly from Rhino with custom mesh settings below gives you full control.)*

---

## 3. Rhino STL Mesh Export Settings

In Rhino's **Polygon Mesh Detailed Options** dialog:

### Base Truck Body
- **Maximum distance, edge to surface:** `2.0 mm` (or `0.08 in`)
- **Maximum angle:** `15°`
- **Minimum edge length:** `1.0 mm` (prevents microscopic degenerate slivers)
- **Maximum aspect ratio:** `6.0`
- **Refine mesh:** Checked
- **Jagged seams:** Unchecked (critical for watertightness!)
- **Simple planes:** Checked

### Small Acoustic Features (Roof Rack, Crossbars, Mounting Holes, Fairing)
- **Maximum distance, edge to surface:** `0.25 mm` – `0.5 mm` (or `0.01 – 0.02 in`)
- **Maximum angle:** `10°`
- **Minimum edge length:** `0.2 mm`

> **Why this matters for sound:** Roof rack whistles (500 Hz – 3 kHz) are driven by sharp slot edges, cavity mouths, and tube diameters. A crisp 0.25–0.5 mm STL around the rack lets the **Whistle Hunter** solver resolve the exact shear layer and vortex shedding frequency!

---

## 4. Quick Pre-Export Checklist in Rhino

- **Close open gaps if possible:** OpenFOAM's `snappyHexMesh` handles minor non-watertight seams surprisingly well, *as long as* the interior isn't wide open to the wind tunnel. If the wheel wells or engine bay are open, add a simple flat underbody tray in Rhino on a `base_underbody` layer.
- **Tires touching ground:** Don't worry if the tires sit slightly above or below `Z = 0` — TruckCFD's Base Transform auto-snaps the lowest tire contact point to `Z = 0` (and slightly clips 5–10 mm into the ground plane to form realistic tire contact patches, preventing degenerate acute mesh cells under the tires!).
- **Comparing Open vs. Sealed Roof Rack Holes:**
  1. Export `roof_rack_open_holes.stl` (original rack with holes/slots).
  2. In Rhino, cap/plug those holes on a duplicate layer and export `roof_rack_sealed_holes.stl`.
  3. In TruckCFD Studio, run **Case A** (`Base + roof_rack_open_holes`) and **Case B** (`Base + roof_rack_sealed_holes`) using the **Roof Zoom Whistle Hunter** preset (~20–45 min each) to see the exact dB whistle peak vanish!
