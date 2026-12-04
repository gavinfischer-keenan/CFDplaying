# Fabrication & 3D-Printing Spec Sheet — Honda Ridgeline Aero Solution Mods

Every Solution Mod tested in TruckCFD Studio is generated parametrically in **real-world millimeters** so whichever mods prove themselves in CFD & Whistle Hunter can go straight to your 3D printer (Bambu / Prusa / Voron) or SendCutSend!

Exported 1:1 millimeter `.stl` files live on `cfd-compute` at `/srv/cfd/exports/fabricate/`, and every mod is also downloadable directly via the **`STL ↓`** button in the TruckCFD Studio **Garage** library.

---

## 1. Vantech Teardrop Airfoil Post Sleeves (`fabricate_vantech_sleeve_200mm.stl`)
- **Target:** Your #1 add-on drag culprit (`68.3 N` / `7.0%` of total truck drag + 28 open whistle holes on the 4 Vantech round posts).
- **Profile:** Symmetric **NACA-0038** teardrop airfoil (`178 mm` / `7.0"` chord × `72.4 mm` / `2.85"` max thickness, `2.5 mm` blunt durable trailing edge).
- **Print Spec (fits standard `220×220 mm` or `256×256 mm` printer):**
  - Modular `200 mm` tall snap/clamshell sections (print 2 stacked sections per post = `400 mm` full coverage of both telescoping tube & outer tube, sealing all 7 adjustment holes per post!).
  - **Material:** **ASA** (best UV/heat resistance outdoors on a dark truck) or **PETG-CF**.
  - **Slicer Settings:** `3–4` perimeters (`1.6–2.0 mm` wall), `15%` gyroid infill, print upright (`Z = 200 mm`) with zero supports needed!
  - **Mounting:** Split down the centerline in your slicer (or Rhino) into left/right halves around the `2.5"` tube, fastened with recessed zip-ties or M5 stainless bolts + EPDM foam tape inside to eliminate rattle.

---

## 2. Cleaver-to-GrandTour-Lo Smooth Bridge Fairing (`fabricate_cleaver_bridge_mm.stl`)
- **Target:** Closes the `~5"` open aerodynamic trench between the top of the No-Lo Cleaver front fairing and the rounded nose of the Yakima GrandTour Lo, preventing high-speed air from diving onto the open T-slot bar and underneath the box.
- **Overall Span:** `~1,120 mm` (`44"`) wide at Cleaver fairing tapering to `~900 mm` (`35.5"`) at box nose × `330 mm` (`13"`) chord × `170 mm` (`6.7"`) rise.
- **Two Easy Fabrication Options:**
  - **Option A — Sheet Metal (SendCutSend — Strongest & Cleanest):** `0.125"` (`3.2 mm`) **5052-H32 Aluminum**, laser-cut trapezoid (`44"` leading edge → `35.5"` trailing edge × `13.5"` slant length) with a single gentle press-brake bend + black powder coat + automotive edge-bulb seal along both roof and box-nose lips. Bolts straight into the front Cleaver T-slot crossbar!
  - **Option B — 3D Printed Modular (4× interlocking `250 mm` ASA segments):** Cut into 4 dovetailed sections in Bambu Studio / PrusaSlicer and bolt to an aluminum backing angle bar across the front Cleaver T-slot.

---

## 3. OpenRoad 78" Awning 8" Parabolic Nose Cone (`fabricate_awning_nose_cone_mm.stl`)
- **Target:** Cuts drag on the blunt `7.0" × 7.5"` (`178 × 190 mm`) rectangular passenger-side awning front face (`24.0 N` stock).
- **Dimensions:** `181 mm × 194 mm` base × `254 mm` (`10"` total: `8"` smooth parabolic nose + `2"` slip-over mounting collar).
- **Print Spec (Single-Piece Print on `256 × 256 × 256 mm` Bed!):**
  - Print upright on the open collar end (`Z = 0` at collar, nose pointing up — zero supports!).
  - **Material:** **ASA** (black, UV-stable) or **TPU 95A** (indestructible flexible nose bumper!).
  - **Slicer Settings:** Hollow shell (`vase/3–4 walls` = `2.0–2.5 mm` wall thickness, `0%` infill inside the slip-over cavity).
  - **Mounting:** Slips `2"` over the front end of the zippered awning bag, secured with 2× heavy-duty UV webbing/Velcro cinch straps around the bag behind the collar.

---

## 4. 5-Gal Octagonal Water Tank Aero Cones (`fabricate_tank_boattail_mm.stl`)
- **Target:** Smooths the rear wake transition behind the `44.5"` octagonal aluminum water tank (matched to your `5.7°` toe-in angle).
- **Dimensions:**
  - **Front Nose Cap:** `181 × 149 mm` octagonal collar × `127 mm` (`5"`) tapered cap.
  - **Rear Boat-Tail Cone:** `181 × 149 mm` octagonal collar × `203 mm` (`8"`) tapered boat-tail (trim a small `25 mm` notch on the lower-left side for the chrome shower spigot!).
- **Print Spec (Single-Piece Print on ANY `220 × 220 mm` Bed!):**
  - **Material:** Black **ASA** or **PETG**, `3` perimeters, hollow shell, secured with hose-clamp/Velcro strap or existing end-cap screws.
