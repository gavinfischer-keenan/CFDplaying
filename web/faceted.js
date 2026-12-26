// Shared Faceted Build Configurator & Canonical Naming Engine
// Used by both live TruckCFD Studio (web/app.js) and the Tripofisch.com Static Explorer.

export const FACET_GROUPS = [
  { id: 'stance', label: 'Stance (Lift & Tires)', icon: '🛞', exclusive: true },
  { id: 'covers', label: 'Bed Covers & Campers', icon: '🏕', exclusive: false },
  { id: 'bed_racks', label: 'Bed Racks', icon: '🧱', exclusive: false },
  { id: 'roof_racks', label: 'Roof Racks & Crossbars', icon: '📏', exclusive: false },
  { id: 'cargo_tents', label: 'Tents, Boxes & Roof Cargo', icon: '⛺', exclusive: false },
  { id: 'exterior_hitch', label: 'Exterior, Armor & Hitch', icon: '🛡', exclusive: false },
];

export const PRESET_META = {
  quick_aero: { short: 'Quick Aero', tier: 1, cls: 'tier-quick' },
  eng_aero: { short: 'Detailed 2x', tier: 2, cls: 'tier-eng' },
  fine_aero: { short: 'Ultra-Fine', tier: 3, cls: 'tier-fine' },
  whistle_hunter: { short: 'Whistle IDDES', tier: 3, cls: 'tier-whistle' },
  roof_zoom_whistle: { short: 'Roof Zoom IDDES', tier: 2, cls: 'tier-whistle' },
  ultimate: { short: 'ULTIMATE', tier: 4, cls: 'tier-ultimate' },
};

export const TIRE_SHORT_MAP = {
  stock: 'Stock 29.6"',
  at_30_5: '30.5" A/T Tires',
  at_31_6: '31.6" A/T Tires',
  mt_32_5: '32.5" M/T Tires',
};

export function presetInfo(preset) {
  return PRESET_META[preset] || { short: preset || 'Aero', tier: 1, cls: 'tier-quick' };
}

export function normalizeStanceObj(st) {
  const lift = Math.max(0, Math.min(6, Math.round((parseFloat(st?.lift_in || 0) || 0) * 4) / 4));
  const rawTire = String(st?.tire_size || st?.tire_preset || 'stock');
  const tire = TIRE_SHORT_MAP[rawTire] ? rawTire : 'stock';
  return { lift_in: lift, tire_size: tire };
}

export function stanceKeyFromConfig(cfg) {
  const st = normalizeStanceObj(cfg?.stance);
  if (st.lift_in <= 0.001 && st.tire_size === 'stock') return 'stock';
  return `lift_${st.lift_in.toFixed(2)}__${st.tire_size}`;
}

export function stanceLabelFromKey(key) {
  if (!key || key === 'stock') return 'Stock Height · 29.6" Tires';
  const m = key.match(/^lift_([\d.]+)__(.+)$/);
  if (!m) return key;
  const lift = parseFloat(m[1]);
  const tire = m[2];
  const parts = [];
  if (lift > 0.001) parts.push(`${lift % 1 === 0 ? lift.toFixed(1) : lift}" Lift`);
  if (tire !== 'stock') parts.push(TIRE_SHORT_MAP[tire] || tire);
  else if (lift > 0.001) parts.push('Stock 29.6" Tires');
  return parts.join(' + ') || 'Stock Height · 29.6" Tires';
}

export function shortPartName(name = '') {
  let s = String(name).trim();
  const replacements = [
    [/^Honda OEM Hard Tri-Fold Tonneau Cover$/i, 'OEM Hard Tri-Fold Tonneau'],
    [/^BAKFlip MX4 Flush Low-Profile Folding Tonneau Cover$/i, 'BAKFlip MX4 Flush Tonneau'],
    [/^Softopper Folding Canvas Truck Cap \(Cab-Height\)$/i, 'Softopper Canvas Cap'],
    [/^Thule Motion 3 XL Roof Cargo Box \(84\.7x35x17in\)$/i, 'Thule Motion 3 XL Box'],
    [/^JSport Plateau 2\.0 Roof Rack \(60x50\.5in Cab Platform\)$/i, 'JSport Plateau 2.0 Roof Rack'],
    [/^Thule WingBar Evo Crossbars \(Aero Teardrop\)$/i, 'Thule WingBar Evo Crossbars'],
    [/^Yakima LockNLoad Platform Rack \(55x49in Flat Tray\)$/i, 'Yakima LockNLoad Platform'],
    [/^Front Runner Slimline II Over-Bed Rack \(62x53in\)$/i, 'Front Runner Slimline II Bed Rack'],
    [/^Honda OEM Die-Cast Running Boards \(5\.25in Flush\)$/i, 'OEM Die-Cast Running Boards'],
    [/^Go Rhino RB20 Running Boards \(7\.5in Wide Raptor-Style\)$/i, 'Go Rhino RB20 Boards (7.5")'],
    [/^N-FAB Podium Hoop Drop Steps \(4 Drop Hoops\)$/i, 'N-FAB Podium Drop Steps'],
    [/^Tyger Rider 3\.5in Oval Nerf Bars \(Pair\)$/i, 'Tyger Rider 3.5" Oval Bars'],
    [/^No-Lo Designs Full Underbody Skid Plate Kit \(Front\+Mid\+Tank\)$/i, 'No-Lo Underbody Skid Plates'],
    [/^Hard Fiberglass Camper Shell \(ARE \/ Leer Cab-Height\)$/i, 'Hard Fiberglass Cap (ARE/Leer)'],
    [/^WildTop Soft Truck Cap \(Closed w\/ Top Rack\)$/i, 'WildTop Soft Cap (Closed)'],
    [/^WildTop Soft Truck Cap \(Safari Mode — Sides Rolled Up\)$/i, 'WildTop Soft Cap (Safari)'],
    [/^MilesRunner V2 Inflatable Camper Shell$/i, 'MilesRunner V2 Inflatable Cap'],
    [/^FLATED Air-Topper Mid-Short HR MR53 \(Mid-Rise\)$/i, 'FLATED Air-Topper MR53'],
    [/^GAIA Campers Ridgeline Pop-Up Camper \(Closed\)$/i, 'GAIA Pop-Up Camper'],
    [/^Honda OEM Bed Extender \(Stowed Inside Bed\)$/i, 'OEM Bed Extender (Stowed)'],
    [/^Honda OEM Bed Extender \(Flipped Out \+16in\)$/i, 'OEM Bed Extender (Flipped Out)'],
    [/^TRUKD V2 Bed Rack \(12\.5in Low\)$/i, 'TRUKD V2 Rack (12.5" Low)'],
    [/^TRUKD V2 Bed Rack \(18\.5in Mid\)$/i, 'TRUKD V2 Rack (18.5" Mid)'],
    [/^TRUKD V2 Bed Rack \(24\.5in High\)$/i, 'TRUKD V2 Rack (24.5" High)'],
    [/^TRUKD V2 Bed Rack \(Double-Decker 12\.5\+24\.5in\)$/i, 'TRUKD V2 Double-Decker Rack'],
    [/^Vantech 19in Bed Rack \(Open Holes & Ends\)$/i, 'Vantech 19" Bed Rack (Open)'],
    [/^Vantech 19in Bed Rack \(Sealed Holes & Ends\)$/i, 'Vantech 19" Bed Rack (Sealed)'],
    [/^Honda OEM Roof Rails & Crossbars \(Pair\)$/i, 'OEM Roof Rails & Crossbars'],
    [/^No-Lo Cleaver Roof Rack \(Open T-Slots\)$/i, 'No-Lo Cleaver Roof Rack'],
    [/^No-Lo Cleaver Roof Rack \(Sealed Slots & Fairing\)$/i, 'No-Lo Cleaver (Sealed)'],
    [/^No-Lo Cleaver Roof Rack \(Top Rungs T-Slots Sealed Only\)$/i, 'No-Lo Cleaver (Top Sealed)'],
    [/^Aluminum Wedge RTT \(82x50x7in — 12\.5in Low Rack\)$/i, 'Aluminum Wedge RTT (Low)'],
    [/^Aluminum Wedge RTT \(82x50x7in — 18\.5in Mid Rack\)$/i, 'Aluminum Wedge RTT (Mid)'],
    [/^Aluminum Wedge RTT \(82x50x7in — 24\.5in High Cab-Over\)$/i, 'Aluminum Wedge RTT (High)'],
    [/^Soft-Shell Fold-Out RTT \(56x48x13in Boxy Cover\)$/i, 'Soft-Shell Fold-Out RTT'],
    [/^Yakima GrandTour Lo Cargo Box \(91x37x10\)$/i, 'Yakima GrandTour Lo Box'],
    [/^Honda OEM Roof Basket \(38\.5x31x9 in\)$/i, 'OEM Roof Basket'],
    [/^OpenRoad 78in 270-Deg Awning \(Stowed\)$/i, 'OpenRoad 270° Awning'],
    [/^Gazelle T4 4-Person Hub Tent \(Stowed 67\.5x8x8\)$/i, 'Gazelle T4 Tent (Stowed)'],
    [/^5-Gal Octagonal Hot Water Tank \(44\.5in, 5\.7deg offset\)$/i, '5-Gal Roof Water Tank'],
    [/^Honda OEM Sunroof Wind Deflector Visor$/i, 'OEM Sunroof Wind Visor'],
    [/^Honda OEM Hood Air Deflector \/ Bug Shield \(Optional\)$/i, 'OEM Hood Bug Shield'],
    [/^Door Window Rain Guards \/ Vent Visors \(Set of 4\)$/i, 'Window Rain Guards (4pc)'],
    [/^Honda OEM Splash Guards \/ Mud Flaps \(Set of 4\)$/i, 'OEM Mud Flaps (4pc)'],
    [/^A-Pillar Ditch Lights \(Pair of 3in LED Pods\)$/i, 'A-Pillar 3" Ditch Lights'],
    [/^Front 3in Bull Bar & Skid Plate$/i, 'Front 3" Bull Bar & Skid'],
    [/^Ionic 3in Black Nerf Bars \(Pair\)$/i, 'Ionic 3" Nerf Bars'],
    [/^Rear 35in Chrome Hitch Step Bar$/i, 'Rear 35" Hitch Step Bar'],
    [/^Rear Hitch Cargo Carrier \(60x20in — Empty Basket\)$/i, 'Hitch Cargo Carrier (Empty)'],
    [/^Rear Hitch Cargo Carrier \(60x20in — Loaded Totes & Cooler\)$/i, 'Hitch Cargo Carrier (Loaded)'],
    [/^Rear Hitch 2-Bike Tray Rack \(w\/ 2 Mountain Bikes\)$/i, 'Hitch 2-Bike Rack (2 MTBs)'],
    [/^Bed Diamond-Plate Toolbox$/i, 'Bed Diamond Toolbox'],
  ];
  for (const [rx, rep] of replacements) {
    if (rx.test(s)) return rep;
  }
  return s.replace(/\s*\(Optional\)/i, '').replace(/\s*\(Set of 4\)/i, '');
}

export function classifyPartFacet(part) {
  const n = (part?.name || '').toLowerCase();
  if (/tonneau|camper|fiberglass|wildtop|milesrunner|flated|gaia|softopper|toolbox|bed extender/.test(n)) {
    return 'covers';
  }
  if (/trukd|vantech|slimline|over-bed/.test(n)) {
    return 'bed_racks';
  }
  if (/cleaver|roof rails|crossbar|plateau|wingbar|locknload/.test(n)) {
    return 'roof_racks';
  }
  if (/rtt|grandtour|motion 3|cargo box|roof basket|awning|gazelle|water tank|tent/.test(n)) {
    return 'cargo_tents';
  }
  return 'exterior_hitch';
}

export function getRunModPartIds(run, partsById) {
  const raw = run?.part_ids || [];
  const mods = [];
  for (const pid of raw) {
    const p = partsById.get(pid);
    if (p) {
      if (p.role !== 'base') mods.push(pid);
    } else if (pid !== '2dba0a5255') {
      mods.push(pid);
    }
  }
  return mods.sort();
}

export function getRunPartNames(run, partsById) {
  return getRunModPartIds(run, partsById).map(id => shortPartName(partsById.get(id)?.name || id));
}

export function canonicalBuildTitle(run, partsById) {
  const modIds = getRunModPartIds(run, partsById);
  const stKey = stanceKeyFromConfig(run?.config);
  const stShort = stKey === 'stock' ? '' : stanceLabelFromKey(stKey);

  if (modIds.length === 0) {
    return stShort ? `Base Truck + ${stShort}` : 'Base Truck (Stock)';
  }
  const names = modIds.map(id => shortPartName(partsById.get(id)?.name || id));
  if (names.length > 4) {
    // Clean, transparent summary of actual mounted parts (no insider nicknames)
    const head = names.slice(0, 3).join(' + ');
    const rest = names.length - 3;
    return `${stShort ? `${stShort} + ` : ''}${head} + ${rest} more (${names.length} mods)`;
  }
  if (stShort) names.unshift(stShort);
  return names.join(' + ');
}

export function canonicalRunLabel(run, partsById, { includePreset = true, includeSpeed = false } = {}) {
  const title = canonicalBuildTitle(run, partsById);
  const parts = [title];
  const spd = Math.round(parseFloat(run?.config?.speed_mph || 70) || 70);
  const yaw = parseFloat(run?.config?.yaw_deg || 0) || 0;
  if (spd !== 70) parts.push(`(${spd} mph)`);
  if (Math.abs(yaw) >= 0.5) parts.push(`(Yaw ${yaw > 0 ? '+' : ''}${yaw.toFixed(0)}°)`);
  if (includePreset) parts.push(`[${presetInfo(run?.preset).short}]`);
  if (includeSpeed && spd === 70) {
    parts.push(`${spd} mph`);
  }
  return parts.join(' ');
}

/**
 * Build a faceted index across all completed runs & parts.
 */
export function buildFacetIndex(completedRuns, parts) {
  const partsById = new Map((parts || []).map(p => [p.id, p]));
  const modParts = (parts || []).filter(p => p.role !== 'base');

  // Normalize each run into a compact record
  const records = (completedRuns || [])
    .filter(r => r.status === 'completed' || r.metrics?.cd !== undefined)
    .map(r => {
      const modIds = getRunModPartIds(r, partsById);
      const stKey = stanceKeyFromConfig(r.config);
      const pInfo = presetInfo(r.preset);
      const yawDeg = Math.round((parseFloat(r.config?.yaw_deg || 0) || 0) * 10) / 10;
      const speedMph = Math.round(parseFloat(r.config?.speed_mph || 70) || 70);
      return {
        run: r,
        id: r.id,
        modIds,
        modSet: new Set(modIds),
        stanceKey: stKey,
        yawDeg,
        speedMph,
        preset: r.preset || 'quick_aero',
        presetTier: pInfo.tier,
        presetShort: pInfo.short,
        title: canonicalBuildTitle(r, partsById),
        fullLabel: canonicalRunLabel(r, partsById, { includePreset: true }),
        buildKey: `${stKey}|${modIds.join(',')}`,
      };
    });

  // Collect all stances present in completed runs (stock always first)
  const stanceKeys = new Set(['stock']);
  for (const rec of records) stanceKeys.add(rec.stanceKey);
  const stanceOptions = Array.from(stanceKeys)
    .sort((a, b) => (a === 'stock' ? -1 : b === 'stock' ? 1 : a.localeCompare(b)))
    .map(key => ({
      id: key,
      kind: 'stance',
      group: 'stance',
      label: stanceLabelFromKey(key),
      fullName: stanceLabelFromKey(key),
    }));

  // Collect all mod parts grouped into the 5 accessory column boxes
  const groupBuckets = new Map(FACET_GROUPS.map(g => [g.id, []]));
  groupBuckets.set('stance', stanceOptions);

  for (const p of modParts) {
    const grp = classifyPartFacet(p);
    groupBuckets.get(grp).push({
      id: p.id,
      kind: 'part',
      group: grp,
      label: shortPartName(p.name),
      fullName: p.name,
      category: p.category,
    });
  }
  for (const g of FACET_GROUPS) {
    if (g.id === 'stance') continue;
    groupBuckets.get(g.id).sort((a, b) => a.label.localeCompare(b.label));
  }

  return { partsById, records, groupBuckets };
}

/**
 * Evaluate compatibility for the current selection:
 *   selectedStance: null (unconstrained, defaults to 'stock' for exact match) OR specific stanceKey
 *   selectedPartIds: Set<string>
 *   tierFilter: 'all' | preset string
 */
export function evaluateFacetState(index, { selectedStance = null, selectedPartIds = new Set(), tierFilter = 'all' } = {}) {
  const pool = tierFilter === 'all'
    ? index.records
    : index.records.filter(rec => rec.preset === tierFilter);

  const matchesSelection = (rec, stanceKey, partSet) => {
    if (stanceKey && rec.stanceKey !== stanceKey) return false;
    for (const pid of partSet) {
      if (!rec.modSet.has(pid)) return false;
    }
    return true;
  };

  // All runs compatible with current selection (superset of selected parts + matching stance)
  const compatibleRuns = pool.filter(rec => matchesSelection(rec, selectedStance, selectedPartIds));

  // Exact match runs (same modIds AND same stance, treating null stance as 'stock')
  // Sort: 70 mph calm 0° yaw first, then highest preset tier, then ascending |yaw|, then alternate speeds
  const effStance = selectedStance || 'stock';
  const exactRuns = compatibleRuns
    .filter(rec => rec.stanceKey === effStance && rec.modIds.length === selectedPartIds.size)
    .sort((a, b) => {
      const a70 = a.speedMph === 70 ? 0 : 1;
      const b70 = b.speedMph === 70 ? 0 : 1;
      if (a70 !== b70) return a70 - b70;
      const aCalm = Math.abs(a.yawDeg) < 0.5 ? 0 : 1;
      const bCalm = Math.abs(b.yawDeg) < 0.5 ? 0 : 1;
      if (aCalm !== bCalm) return aCalm - bCalm;
      if (a.yawDeg !== b.yawDeg) return Math.abs(a.yawDeg) - Math.abs(b.yawDeg) || a.yawDeg - b.yawDeg;
      return b.presetTier - a.presetTier;
    });

  // Build option states for every column box
  const columns = FACET_GROUPS.map(g => {
    const rawOpts = index.groupBuckets.get(g.id) || [];
    const options = rawOpts.map(opt => {
      if (opt.kind === 'stance') {
        const isSelected = selectedStance === opt.id;
        // Available if at least 1 run in pool has this stance AND all currently selectedPartIds
        const matching = pool.filter(rec => matchesSelection(rec, opt.id, selectedPartIds));
        return {
          ...opt,
          selected: isSelected,
          available: isSelected || matching.length > 0,
          runCount: matching.length,
        };
      } else {
        const isSelected = selectedPartIds.has(opt.id);
        if (isSelected) {
          return {
            ...opt,
            selected: true,
            available: true,
            runCount: compatibleRuns.length,
          };
        }
        // Check if adding this part keeps >= 1 compatible run!
        const nextSet = new Set(selectedPartIds);
        nextSet.add(opt.id);
        const matching = pool.filter(rec => matchesSelection(rec, selectedStance, nextSet));
        return {
          ...opt,
          selected: false,
          available: matching.length > 0,
          runCount: matching.length,
        };
      }
    });

    // Put selected first? No — keep stable alphabetical order so buttons never jump under the user's mouse!
    const availCount = options.filter(o => o.available).length;
    return { ...g, options, availCount };
  });

  // Deduplicate compatibleRuns by buildKey (prefer highest tier per unique build) for subset suggestions
  const byBuild = new Map();
  for (const rec of compatibleRuns) {
    const prev = byBuild.get(rec.buildKey);
    if (!prev || rec.presetTier > prev.presetTier) byBuild.set(rec.buildKey, rec);
  }
  const uniqueCompatibleBuilds = Array.from(byBuild.values())
    .sort((a, b) => a.modIds.length - b.modIds.length || (a.run.metrics?.drag_n || 0) - (b.run.metrics?.drag_n || 0));

  return {
    pool,
    compatibleRuns,
    exactRuns,
    uniqueCompatibleBuilds,
    columns,
  };
}
