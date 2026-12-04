# CFDplaying — TruckCFD Studio (OpenFOAM + Aeroacoustics Workbench)

An open-source computational fluid dynamics (CFD) and aeroacoustics workbench built for iterative aerodynamic & wind-noise optimization of a **Honda Ridgeline** (and any derived roof rack, hole-sealing, fairing, or top-box modification) modeled in **Rhino 3D**.

Hosted on Proxmox private compute server `192.168.5.10` (`private`) inside dedicated LXC container **`cfd-compute` (`192.168.5.12`)** — 24 vCPUs (AMD Ryzen AI Max+ 395 Zen 5), 80 GB RAM, 500 GB NVMe + 1 TB `/srv/cfd` storage.

---

## Core Design: "Base Truck + Mod Layers"

Because every test is a derivation of the same truck:
1. **Upload the Base Truck once** (`.stl`, `.obj`, or `.3dm`). Set units, wind direction (`+X` airflow, nose pointing `-X`), and ground height (`Z = 0`) in the 3D inspector. That canonical transform is locked in.
2. **Upload Mod parts in the same Rhino coordinate system** (`roof_rack_stock.stl`, `roof_rack_sealed.stl`, `top_box.stl`, `wind_fairing_v2.stl`, etc.). The workbench automatically applies the Base Truck transform so every part snaps into exact alignment.
3. **Toggle mods on/off & run standardized virtual wind-tunnel tests**:
   - **Per-component drag & lift breakdown** (how much drag the body vs. roof rack vs. top box creates).
   - **Apples-to-apples A/B comparisons** (`Cd`, `CdA`, drag force in N & lbf, highway power penalty in kW & HP, estimated MPG delta).
   - **Two-tier Aeroacoustics (Sound)**:
     - *Broadband Wind Roar Map* (Proudman acoustic power & turbulent kinetic energy heatmaps in steady RANS).
     - *Whistle Hunter* (Transient IDDES with virtual microphone probes around the driver window, roof, and rack holes → SPL dB vs. Hz FFT spectra, tonal whistle peak detection, and playable `.wav` audio synthesis of pressure fluctuations).
     - *Local Roof/Rack Zoom Whistle Hunter* (cropped ultra-fine mesh around windshield + roof + rack holes for fast 500 Hz – 4 kHz whistle hunting).

---

## Open-Source Stack

| Layer | Tools |
|---|---|
| **CFD Mesher & Solver** | OpenFOAM ESI (`blockMesh`, `surfaceFeatureExtract`, `snappyHexMesh`, `simpleFoam`, `pimpleFoam`, `kOmegaSST`, `kOmegaSSTIDDES`) + OpenMPI |
| **Aeroacoustics** | OpenFOAM transient pressure probes + SciPy Welch PSD / FFT / 1/3-octave / A-weighting (dBA) + WAV audio synthesizer + Proudman broadband noise source field |
| **Geometry Processing** | `trimesh`, `rhino3dm`, `gmsh` (STL, OBJ, 3DM ingestion, unit scaling, watertightness checks, projected frontal area) |
| **Post-Processing** | Headless PyVista / VTK + ParaView (`pvpython`) + Matplotlib |
| **Web Studio** | FastAPI + Three.js 3D viewport + Plotly live telemetry & spectra |

---

## Quick Start

### Access the Web UI
- **LAN:** `http://192.168.5.12:8080`
- **SSH:** `ssh cfd-compute`

### Deploy Updates from Windows
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\deploy.ps1
```

### Rhino Export Workflow
See [docs/rhino-export-guide.md](docs/rhino-export-guide.md) for the exact settings to export your Honda Ridgeline base truck and roof-rack / top-box mods cleanly from Rhino.
