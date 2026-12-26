import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import {
  buildFacetIndex,
  canonicalBuildTitle,
  canonicalRunLabel,
  evaluateFacetState,
  presetInfo,
  shortPartName,
  stanceLabelFromKey,
} from './faceted.js?v=7';

// ---------- Global State ----------
const state = {
  system: null,
  parts: [],
  selectedPartIds: new Set(),
  partOffsets: {},       // { part_id: { dx_in, dy_in, dz_in, dyaw_deg } }
  stance: { lift_in: 0.0, tire_size: 'stock' },
  openOffsetIds: new Set(),
  accModalOpen: false,
  accModalCategory: 'all',
  accModalSearch: '',
  familySelectedVariant: {}, // { familyId: partId }
  viewportRefreshTimer: null,
  vpRenderSeq: 0,
  stlGeomCache: new Map(), // client-side THREE.BufferGeometry cache (max 48)
  weightOverrides: {},     // { part_id: lbs }
  lastStability: null,
  savedSetups: [],
  baseTransform: null,
  runs: [],
  activeLogRunId: null,
  probes: [],
  activeResultRun: null,
  activeResultSurfaces: [],
  activeDiagnostics: null,
  lastRunsSig: '',
  lastCompletedSig: '',
  lightboxItems: [],
  lightboxIndex: 0,
  // Faceted Column-Box Configurator & Pin-to-Compare state
  facetStance: null,            // null = unconstrained (stock for exact match)
  facetPartIds: new Set(),
  facetTier: 'all',
  facetSelectedRunId: null,     // chosen tier when multiple exact runs exist
  pinnedRunIds: [],             // ordered list of pinned run IDs for Multi-Compare
  pinnedInitialized: false,
};

function getPartsById() {
  return new Map((state.parts || []).map(p => [p.id, p]));
}

function cleanRunName(run, opts = {}) {
  return canonicalRunLabel(run, getPartsById(), opts);
}

function cleanBuildName(run) {
  return canonicalBuildTitle(run, getPartsById());
}

const TIRE_PRESETS_FALLBACK = {
  stock:   { label: 'Stock 245/60R18 (29.6" OD)', short: 'Stock 29.6"', od_in: 29.6, width_mm: 245, note: 'Factory Ridgeline touring all-season' },
  at_30_5: { label: '265/60R18 A/T (30.5" OD · +0.8" wider)', short: '30.5" A/T', od_in: 30.5, width_mm: 265, note: 'Popular no-rub Ridgeline A/T upgrade' },
  at_31_6: { label: '265/65R18 A/T (31.6" OD · +0.8" wider)', short: '31.6" A/T', od_in: 31.6, width_mm: 265, note: 'Tall overland A/T (pairs w/ 1.5"-2.0" lift)' },
  mt_32_5: { label: '275/65R18 M/T (32.5" OD · +1.2" wider)', short: '32.5" M/T', od_in: 32.5, width_mm: 275, note: 'Aggressive trail tire (pairs w/ 2.0"-3.5" lift)' },
};

const LIFT_PRESETS_FALLBACK = [
  { lift_in: 0.0, label: 'Stock (0")', note: 'Factory suspension' },
  { lift_in: 0.5, label: '0.5" Mild', note: 'Subtle 0.5" lift' },
  { lift_in: 1.0, label: '1.0" Level', note: 'Mild spacer lift' },
  { lift_in: 1.5, label: '1.5" Lift', note: 'Traxda / HRG overland' },
  { lift_in: 2.0, label: '2.0" Lift', note: 'Traxda / JSport trail' },
  { lift_in: 3.5, label: '3.5" Lift', note: 'Subframe drop lift' },
];

function getTirePresets() {
  return state.system?.tire_presets || TIRE_PRESETS_FALLBACK;
}
function getLiftPresets() {
  return state.system?.lift_presets || LIFT_PRESETS_FALLBACK;
}
function normalizeStanceClient(st) {
  const presets = getTirePresets();
  const lift = Math.max(0, Math.min(6, Math.round((parseFloat(st?.lift_in ?? 0) || 0) * 100) / 100));
  const ts = presets[st?.tire_size] ? st.tire_size : 'stock';
  return { lift_in: lift, tire_size: ts };
}
function isStockStance(st = state.stance) {
  const s = normalizeStanceClient(st);
  return Math.abs(s.lift_in) < 1e-4 && s.tire_size === 'stock';
}
function formatStanceText(st = state.stance) {
  const s = normalizeStanceClient(st);
  const tp = getTirePresets()[s.tire_size] || TIRE_PRESETS_FALLBACK.stock;
  if (isStockStance(s)) return `Stock (0" Lift · 245/60R18 29.6")`;
  const liftTxt = s.lift_in > 0 ? `${s.lift_in}" Lift` : 'Stock Height';
  return `${liftTxt} · ${tp.short}`;
}
function computeBodyLiftInches(st = state.stance) {
  const s = normalizeStanceClient(st);
  const tp = getTirePresets()[s.tire_size] || TIRE_PRESETS_FALLBACK.stock;
  const tireGain = 0.5 * (tp.od_in - 29.6);
  return +(s.lift_in + tireGain).toFixed(2);
}
function scheduleViewportRefresh(delayMs = 140) {
  if (state.viewportRefreshTimer) clearTimeout(state.viewportRefreshTimer);
  state.viewportRefreshTimer = setTimeout(() => {
    state.viewportRefreshTimer = null;
    refreshViewport();
  }, delayMs);
}

function getPartOffset(partId) {
  return state.partOffsets[partId] || { dx_in: 0, dy_in: 0, dz_in: 0, dyaw_deg: 0 };
}

function hasNonZeroOffset(off) {
  if (!off) return false;
  return ['dx_in', 'dy_in', 'dz_in', 'dyaw_deg'].some(k => Math.abs(parseFloat(off[k] || 0)) > 1e-4);
}

function activeOffsetsPayload() {
  const out = {};
  for (const pid of state.selectedPartIds) {
    const off = state.partOffsets[pid];
    if (hasNonZeroOffset(off)) out[pid] = off;
  }
  return out;
}

// ---------- Image Lightbox + Static Slice Switcher (Click to Expand / Click Image or Esc to Close) ----------
const lbSliceState = {
  active: false,
  group: 'vertical',   // 'vertical' | 'horizontal'
  key: 'y3_centerline',
  field: 'u_mag',      // 'u_mag' | 'cp' | 'noise_db'
};

function openLightbox(items, startIdx = 0) {
  if (!items || !items.length) return;
  lbSliceState.active = false;
  el('lb-slice-bar')?.classList.add('hidden');
  state.lightboxItems = items;
  state.lightboxIndex = Math.max(0, Math.min(startIdx, items.length - 1));
  updateLightboxView();
  el('img-lightbox').classList.remove('hidden');
}

function openSliceLightbox(group = 'vertical', sliceKey = null, field = 'u_mag') {
  const run = state.activeResultRun;
  const slices = state.activeDiagnostics?.slices || {};
  const zKeys = ['z1_roof', 'z2_windows', 'z3_doors', 'z4_wheels'].filter(k => slices[k]);
  const yKeys = ['y1_driver_outer', 'y2_driver_quarter', 'y3_centerline', 'y4_pass_quarter', 'y5_pass_outer'].filter(k => slices[k]);
  if (!run || (!zKeys.length && !yKeys.length)) return false;

  lbSliceState.active = true;
  lbSliceState.group = group === 'horizontal' ? 'horizontal' : 'vertical';
  lbSliceState.field = field || 'u_mag';
  const keys = lbSliceState.group === 'horizontal' ? zKeys : yKeys;
  lbSliceState.key = (sliceKey && keys.includes(sliceKey))
    ? sliceKey
    : (lbSliceState.group === 'vertical' && keys.includes('y3_centerline') ? 'y3_centerline' : keys[0]);

  el('lb-slice-bar')?.classList.remove('hidden');
  renderSliceLightboxView();
  el('img-lightbox').classList.remove('hidden');
  return true;
}

function renderSliceLightboxView() {
  const run = state.activeResultRun;
  const slices = state.activeDiagnostics?.slices || {};
  if (!run) return;
  const zKeys = ['z1_roof', 'z2_windows', 'z3_doors', 'z4_wheels'].filter(k => slices[k]);
  const yKeys = ['y1_driver_outer', 'y2_driver_quarter', 'y3_centerline', 'y4_pass_quarter', 'y5_pass_outer'].filter(k => slices[k]);
  const keys = lbSliceState.group === 'horizontal' ? zKeys : yKeys;
  if (!keys.length) return;
  if (!keys.includes(lbSliceState.key)) {
    lbSliceState.key = (lbSliceState.group === 'vertical' && keys.includes('y3_centerline')) ? 'y3_centerline' : keys[0];
  }

  document.querySelectorAll('.lb-group-btn').forEach(b => b.classList.toggle('active', b.dataset.group === lbSliceState.group));
  document.querySelectorAll('.lb-field-btn').forEach(b => b.classList.toggle('active', b.dataset.field === lbSliceState.field));

  const levelBar = el('lb-level-pills');
  if (levelBar) {
    levelBar.innerHTML = keys.map(k => `
      <button type="button" class="btn-xs lb-level-btn ${k === lbSliceState.key ? 'active' : ''}" data-key="${k}">${slices[k].short}</button>
    `).join('');
    levelBar.querySelectorAll('.lb-level-btn').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        lbSliceState.key = btn.dataset.key;
        renderSliceLightboxView();
      });
    });
  }

  const s = slices[lbSliceState.key];
  const imgFile = s?.images?.[lbSliceState.field] || Object.values(s?.images || {})[0];
  const fieldNames = { u_mag: 'Velocity |U|', cp: 'Pressure Cp', noise_db: 'Broadband Noise' };
  const idx = keys.indexOf(lbSliceState.key);
  if (imgFile) {
    el('lb-img').src = `/api/runs/${run.id}/files/${imgFile}`;
  }
  el('lb-caption').textContent = `${s?.label || lbSliceState.key} — ${fieldNames[lbSliceState.field] || lbSliceState.field} (${idx + 1} / ${keys.length})`;
  el('lb-prev').classList.toggle('hidden', keys.length <= 1);
  el('lb-next').classList.toggle('hidden', keys.length <= 1);
}

function stepSliceLightbox(delta) {
  const slices = state.activeDiagnostics?.slices || {};
  const keys = (lbSliceState.group === 'horizontal'
    ? ['z1_roof', 'z2_windows', 'z3_doors', 'z4_wheels']
    : ['y1_driver_outer', 'y2_driver_quarter', 'y3_centerline', 'y4_pass_quarter', 'y5_pass_outer']
  ).filter(k => slices[k]);
  if (!keys.length) return;
  const idx = Math.max(0, keys.indexOf(lbSliceState.key));
  lbSliceState.key = keys[(idx + delta + keys.length) % keys.length];
  renderSliceLightboxView();
}

function updateLightboxView() {
  const item = state.lightboxItems[state.lightboxIndex];
  if (!item) return;
  el('lb-img').src = item.src;
  el('lb-caption').textContent = `${item.caption} (${state.lightboxIndex + 1} / ${state.lightboxItems.length})`;
  const multi = state.lightboxItems.length > 1;
  el('lb-prev').classList.toggle('hidden', !multi);
  el('lb-next').classList.toggle('hidden', !multi);
}

function closeLightbox() {
  lbSliceState.active = false;
  el('img-lightbox').classList.add('hidden');
}

// ---------- Interactive 3D Field Viewer Modal ----------
const v3d = {
  initialized: false,
  scene: null,
  camera: null,
  renderer: null,
  controls: null,
  meshGroup: null,
  probeGroup: null,
  streamGroup: null,
  wakeGroup: null,
  hotspotGroup: null,
  runId: null,
  runName: '',
  cache: new Map(),
  streamCache: new Map(),
  wakeCache: new Map(),
  lastBounds: null,
  active: false,
  renderSeq: 0,
};

function decodeB64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function initViewer3D() {
  if (v3d.initialized) return;
  const host = el('v3d-canvas-host');
  v3d.scene = new THREE.Scene();
  v3d.scene.background = new THREE.Color(0x090d14);

  v3d.camera = new THREE.PerspectiveCamera(42, host.clientWidth / Math.max(host.clientHeight, 1), 0.05, 250);
  v3d.camera.up.set(0, 0, 1);
  v3d.camera.position.set(-4.8, -5.0, 2.7);

  v3d.renderer = new THREE.WebGLRenderer({ antialias: true });
  v3d.renderer.setPixelRatio(window.devicePixelRatio);
  v3d.renderer.setSize(host.clientWidth, host.clientHeight);
  host.appendChild(v3d.renderer.domElement);

  v3d.controls = new OrbitControls(v3d.camera, v3d.renderer.domElement);
  v3d.controls.enableDamping = true;
  v3d.controls.dampingFactor = 0.08;
  v3d.controls.target.set(2.5, 0, 1.0);

  // Balanced matte-friendly CFD lighting (avoids overexposing/washing out colormap vertex colors!)
  v3d.scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 0.82));
  const dl1 = new THREE.DirectionalLight(0xffffff, 0.52);
  dl1.position.set(-6, -8, 12);
  v3d.scene.add(dl1);
  const dl2 = new THREE.DirectionalLight(0xcbd5e1, 0.28);
  dl2.position.set(10, 9, 6);
  v3d.scene.add(dl2);

  // Ground grid on Z=0
  const grid = new THREE.GridHelper(22, 44, 0x334155, 0x1e293b);
  grid.rotation.x = Math.PI / 2;
  grid.position.set(2.5, 0, 0);
  v3d.scene.add(grid);

  // Wind direction arrows (+X)
  for (const y of [-1.2, 0, 1.2]) {
    const arrow = new THREE.ArrowHelper(
      new THREE.Vector3(1, 0, 0),
      new THREE.Vector3(-2.3, y, 1.1),
      1.35,
      0x38bdf8,
      0.32,
      0.16
    );
    v3d.scene.add(arrow);
  }

  v3d.meshGroup = new THREE.Group();
  v3d.probeGroup = new THREE.Group();
  v3d.streamGroup = new THREE.Group();
  v3d.wakeGroup = new THREE.Group();
  v3d.hotspotGroup = new THREE.Group();
  v3d.scene.add(v3d.meshGroup);
  v3d.scene.add(v3d.probeGroup);
  v3d.scene.add(v3d.streamGroup);
  v3d.scene.add(v3d.wakeGroup);
  v3d.scene.add(v3d.hotspotGroup);

  window.addEventListener('resize', () => {
    if (!v3d.active) return;
    const w = host.clientWidth;
    const h = Math.max(host.clientHeight, 1);
    v3d.camera.aspect = w / h;
    v3d.camera.updateProjectionMatrix();
    v3d.renderer.setSize(w, h);
  });

  function loop() {
    requestAnimationFrame(loop);
    if (!v3d.active) return;
    v3d.controls.update();
    v3d.renderer.render(v3d.scene, v3d.camera);
  }
  loop();
  v3d.initialized = true;
}

function setV3DCamera(mode) {
  const b = v3d.lastBounds || [0, 5.3, -1.1, 1.1, 0, 2.2];
  const cx = 0.5 * (b[0] + b[1]);
  const cy = 0.5 * (b[2] + b[3]);
  const cz = 0.5 * (b[4] + b[5]);
  const L = Math.max(b[1] - b[0], 3.0);
  v3d.controls.target.set(cx, cy, cz);

  if (mode === 'iso_rear') v3d.camera.position.set(cx + L * 1.1, cy - L * 0.95, cz + L * 0.55);
  else if (mode === 'side') v3d.camera.position.set(cx, cy - L * 1.45, cz + 0.15);
  else if (mode === 'top') v3d.camera.position.set(cx, cy - 0.01, cz + L * 1.5);
  else if (mode === 'front') v3d.camera.position.set(cx - L * 1.35, cy, cz + 0.25);
  else if (mode === 'roof') {
    v3d.controls.target.set(cx, cy, b[5] - 0.15);
    v3d.camera.position.set(cx - L * 0.55, cy - L * 0.55, b[5] + 0.85);
  } else if (mode === 'rack_gap') {
    v3d.controls.target.set(2.35, -0.35, 1.88);
    v3d.camera.position.set(1.35, -1.65, 2.25);
  } else {
    v3d.camera.position.set(cx - L * 1.05, cy - L * 0.95, cz + L * 0.52);
  }
  v3d.controls.update();
}

async function fetchV3DSurface(runId, surfaceName, field) {
  const key = `${runId}:${surfaceName}:${field}`;
  if (v3d.cache.has(key)) return v3d.cache.get(key);
  const data = await api(`/api/runs/${runId}/field3d/${surfaceName}?field=${encodeURIComponent(field)}&clip=true`);
  v3d.cache.set(key, data);
  if (v3d.cache.size > 24) {
    v3d.cache.delete(v3d.cache.keys().next().value);
  }
  return data;
}

function boostCFDContrast(colBytes, gain = 2.2, isSlice = false) {
  // High-contrast chroma & luminance boost so subtle off-surface pressure/velocity ripples pop clearly
  if (gain <= 1.01) return colBytes;
  const out = new Uint8Array(colBytes.length);
  const satBoost = 1.0 + (gain - 1.0) * (isSlice ? 1.35 : 0.95);
  const lumContrast = 1.0 + (gain - 1.0) * (isSlice ? 0.42 : 0.28);
  for (let i = 0; i < colBytes.length; i += 3) {
    let r = colBytes[i] / 255.0;
    let g = colBytes[i + 1] / 255.0;
    let b = colBytes[i + 2] / 255.0;
    // Slight dark-neutral pull on bright slices so Cp≈0 white doesn't blind subtle suction halos
    const luma0 = 0.299 * r + 0.587 * g + 0.114 * b;
    const chroma = Math.max(r, g, b) - Math.min(r, g, b);
    if (isSlice && luma0 > 0.72 && chroma < 0.25) {
      const dim = 1.0 - Math.min(0.28, (gain - 1.0) * 0.12);
      r *= dim; g *= dim; b *= dim;
    }
    // Stretch contrast around midpoint 0.5
    r = Math.min(1, Math.max(0, (r - 0.5) * lumContrast + 0.5));
    g = Math.min(1, Math.max(0, (g - 0.5) * lumContrast + 0.5));
    b = Math.min(1, Math.max(0, (b - 0.5) * lumContrast + 0.5));
    // Strong saturation boost so faint blue/red off-surface gradients stand out unmistakably
    const luma = 0.299 * r + 0.587 * g + 0.114 * b;
    r = Math.min(1, Math.max(0, luma + (r - luma) * satBoost));
    g = Math.min(1, Math.max(0, luma + (g - luma) * satBoost));
    b = Math.min(1, Math.max(0, luma + (b - luma) * satBoost));
    out[i] = Math.round(r * 255);
    out[i + 1] = Math.round(g * 255);
    out[i + 2] = Math.round(b * 255);
  }
  return out;
}

function buildMeshFromPayload(payload, { flatLit = false, opacity = 1.0, wireframe = false, contrast = 2.2 } = {}) {
  const posBytes = decodeB64ToBytes(payload.positions_b64);
  const idxBytes = decodeB64ToBytes(payload.indices_b64);
  const rawCol = decodeB64ToBytes(payload.colors_b64);
  const effContrast = (payload.field === 'u_mag' || payload.field === 'noise_db')
    ? Math.max(1.0, 1.0 + (contrast - 2.2) * 0.6)
    : contrast;
  const colBytes = payload.field === 'solid' ? rawCol : boostCFDContrast(rawCol, effContrast, flatLit);

  const positions = new Float32Array(posBytes.buffer, posBytes.byteOffset, posBytes.byteLength / 4);
  const indices = new Uint32Array(idxBytes.buffer, idxBytes.byteOffset, idxBytes.byteLength / 4);

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('color', new THREE.BufferAttribute(colBytes, 3, true));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  geom.computeVertexNormals();

  const mat = flatLit
    ? new THREE.MeshBasicMaterial({
        vertexColors: true,
        side: THREE.DoubleSide,
        transparent: opacity < 0.99,
        opacity,
        wireframe,
      })
    : new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.84,
        metalness: 0.0,
        side: THREE.DoubleSide,
        transparent: opacity < 0.99,
        opacity,
        wireframe,
      });

  return new THREE.Mesh(geom, mat);
}

async function refreshViewer3DScene() {
  if (!v3d.runId || !v3d.initialized) return;
  const seq = ++v3d.renderSeq;
  const statusEl = el('v3d-status');
  statusEl.textContent = 'Loading 3D CFD surfaces...';

  const field = el('v3d-field').value;
  const showTruck = el('v3d-chk-truck').checked;
  const solidTruck = el('v3d-chk-truck-solid').checked;
  const zSliceName = el('v3d-z-slice').value;
  const ySliceName = el('v3d-y-slice').value;
  const showWake = el('v3d-chk-wake').checked;
  const showHotspots = el('v3d-chk-hotspots').checked;
  const showProbes = el('v3d-chk-probes').checked;
  const wireframe = el('v3d-chk-wire').checked;
  const sliceAlpha = parseFloat(el('v3d-opacity').value || '0.90');
  const contrast = parseFloat(el('v3d-contrast')?.value || '2.2');
  const activeRakes = Array.from(document.querySelectorAll('.v3d-rake-chk:checked')).map(c => c.value);

  // Clear previous scene groups
  for (const grp of [v3d.meshGroup, v3d.probeGroup, v3d.streamGroup, v3d.wakeGroup, v3d.hotspotGroup]) {
    while (grp.children.length) {
      const o = grp.children.pop();
      o.geometry?.dispose();
      o.material?.dispose();
    }
  }

  let legendPayload = null;
  let probesList = [];
  let totalTris = 0;

  try {
    const tasks = [];
    if (showTruck) {
      const truckField = solidTruck ? 'solid' : field;
      tasks.push({ name: 'truck_surface', field: truckField, isSlice: false });
    }
    const sliceField = field === 'drag_density' ? 'u_mag' : field;
    if (ySliceName) {
      // Fall back to legacy centerline_y0 if multiSlices haven't been generated yet
      const targetY = state.activeResultSurfaces.includes(ySliceName) ? ySliceName : (ySliceName === 'y3_centerline' ? 'centerline_y0' : ySliceName);
      tasks.push({ name: targetY, field: sliceField, isSlice: true });
    }
    if (zSliceName) {
      const targetZ = state.activeResultSurfaces.includes(zSliceName) ? zSliceName : (zSliceName === 'z1_roof' ? 'roof_z' : zSliceName);
      tasks.push({ name: targetZ, field: sliceField, isSlice: true });
    }

    const payloads = await Promise.all(
      tasks.map(async t => {
        try {
          let p = await fetchV3DSurface(v3d.runId, t.name, t.field);
          if (t.name === 'truck_surface' && t.field === 'u_mag' && p.label === 'Velocity Magnitude |U|') {
            p = await fetchV3DSurface(v3d.runId, t.name, 'solid');
          }
          return { ...t, payload: p };
        } catch (_) {
          return null;
        }
      })
    );
    if (seq !== v3d.renderSeq) return;

    for (const item of payloads) {
      if (!item) continue;
      const p = item.payload;
      const mesh = buildMeshFromPayload(p, {
        flatLit: item.isSlice,
        opacity: item.isSlice ? sliceAlpha : 1.0,
        wireframe,
        contrast,
      });
      v3d.meshGroup.add(mesh);
      totalTris += p.n_triangles;
      if (item.name === 'truck_surface') v3d.lastBounds = p.bounds;
      else if (!v3d.lastBounds) v3d.lastBounds = p.bounds;
      if (p.probes?.length) probesList = p.probes;
      if (item.field !== 'solid') legendPayload = p;
    }

    // 3D Smoke-Wand Streamlines
    let streamCount = 0;
    if (activeRakes.length) {
      let sdata = v3d.streamCache.get(v3d.runId);
      if (!sdata) {
        try {
          sdata = await api(`/api/runs/${v3d.runId}/streamlines3d`);
          v3d.streamCache.set(v3d.runId, sdata);
        } catch (_) { sdata = null; }
      }
      if (sdata?.rakes) {
        const legacyMap = {
          rake_v3_centerline: 'rake_roof',
          rake_v2_driver_quarter: 'rake_driver_tank',
          rake_v5_pass_outer: 'rake_pass_awning',
          rake_h1_underbody: 'rake_lower_nerf',
          rake_h3_rack_gaps: 'rake_rack_gaps',
        };
        const drawn = new Set();
        for (const rkey of activeRakes) {
          const actualKey = sdata.rakes[rkey] ? rkey : (legacyMap[rkey] && sdata.rakes[legacyMap[rkey]] ? legacyMap[rkey] : null);
          if (!actualKey || drawn.has(actualKey)) continue;
          drawn.add(actualKey);
          const rake = sdata.rakes[actualKey];
          if (!rake?.lines) continue;
          for (const ln of rake.lines) {
            const g = new THREE.BufferGeometry();
            g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(ln.pts), 3));
            g.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(ln.rgb), 3, true));
            const mat = new THREE.LineBasicMaterial({ vertexColors: true, linewidth: 2 });
            v3d.streamGroup.add(new THREE.Line(g, mat));
            streamCount++;
          }
        }
        if (!legendPayload && sdata.cmap_stops) {
          legendPayload = { label: '3D Streamer Speed |U|', unit: sdata.unit, vmin: sdata.vmin, vmax: sdata.vmax, cmap_stops: sdata.cmap_stops };
        }
      }
    }

    // 3D Wake Loss Balloons (translucent purple total-pressure loss iso-surface)
    if (showWake) {
      let wdata = v3d.wakeCache.get(v3d.runId);
      if (!wdata) {
        try {
          wdata = await api(`/api/runs/${v3d.runId}/wake3d`);
          v3d.wakeCache.set(v3d.runId, wdata);
        } catch (_) { wdata = null; }
      }
      if (wdata) {
        const wmesh = buildMeshFromPayload(wdata, { flatLit: false, opacity: 0.32, wireframe: false });
        wmesh.material.depthWrite = false;
        v3d.wakeGroup.add(wmesh);
        totalTris += wdata.n_triangles;
      }
    }

    // Solution Hunter Hotspot Callout Pins
    if (showHotspots && state.activeDiagnostics?.solution_hunter?.hotspots) {
      for (const h of state.activeDiagnostics.solution_hunter.hotspots) {
        const col = h.kind === 'noise' ? 0xf43f5e : 0xf59e0b;
        const pin = new THREE.Mesh(
          new THREE.SphereGeometry(0.085, 18, 18),
          new THREE.MeshBasicMaterial({ color: col })
        );
        pin.position.set(h.pos[0], h.pos[1], h.pos[2]);
        v3d.hotspotGroup.add(pin);
        const halo = new THREE.Mesh(
          new THREE.RingGeometry(0.10, 0.14, 24),
          new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide })
        );
        halo.position.set(h.pos[0], h.pos[1], h.pos[2] + 0.01);
        v3d.hotspotGroup.add(halo);
      }
    }

    if (showProbes && probesList.length) {
      for (const pr of probesList) {
        const s = new THREE.Mesh(
          new THREE.SphereGeometry(0.06, 16, 16),
          new THREE.MeshBasicMaterial({ color: 0xf43f5e })
        );
        s.position.set(pr.pos[0], pr.pos[1], pr.pos[2]);
        v3d.probeGroup.add(s);
      }
    }

    // Update Colorbar Legend
    if (legendPayload) {
      el('v3d-colorbar').classList.remove('hidden');
      el('v3d-cb-title').textContent = `${legendPayload.label} [${legendPayload.unit}]`;
      el('v3d-cb-bar').style.background = `linear-gradient(90deg, ${legendPayload.cmap_stops.join(', ')})`;
      const mid = 0.5 * (legendPayload.vmin + legendPayload.vmax);
      el('v3d-cb-min').textContent = legendPayload.vmin.toFixed(1);
      el('v3d-cb-mid').textContent = mid.toFixed(1);
      el('v3d-cb-max').textContent = legendPayload.vmax.toFixed(1);
    } else {
      el('v3d-colorbar').classList.add('hidden');
    }

    statusEl.textContent = `${(totalTris / 1000).toFixed(1)}k tris${streamCount ? ` · ${streamCount} streamers` : ''}`;
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  }
}

async function open3DViewer(runId, runName, opts = {}) {
  v3d.runId = runId;
  v3d.runName = runName;
  v3d.lastBounds = null;
  v3d.active = true;

  el('v3d-title').textContent = runName || '3D CFD Field Viewer';
  el('v3d-field').value = opts.field || 'cp';
  el('v3d-chk-truck').checked = opts.showTruck ?? true;
  el('v3d-chk-truck-solid').checked = opts.solidTruck ?? false;
  el('v3d-y-slice').value = opts.ySlice ?? (opts.showY0 ? 'y3_centerline' : '');
  el('v3d-z-slice').value = opts.zSlice ?? (opts.showRoof ? 'z1_roof' : '');
  el('v3d-chk-wake').checked = opts.showWake ?? false;
  el('v3d-chk-hotspots').checked = opts.showHotspots ?? false;
  el('v3d-chk-probes').checked = opts.showProbes ?? false;
  el('v3d-chk-wire').checked = false;

  const initRakes = new Set(opts.rakes || []);
  document.querySelectorAll('.v3d-rake-chk').forEach(c => { c.checked = initRakes.has(c.value); });

  el('viewer3d-modal').classList.remove('hidden');
  initViewer3D();
  const host = el('v3d-canvas-host');
  v3d.camera.aspect = host.clientWidth / Math.max(host.clientHeight, 1);
  v3d.camera.updateProjectionMatrix();
  v3d.renderer.setSize(host.clientWidth, host.clientHeight);

  await refreshViewer3DScene();
  if (opts.focusPos) {
    const [fx, fy, fz] = opts.focusPos;
    v3d.controls.target.set(fx, fy, fz);
    v3d.camera.position.set(fx - 1.35, fy - 1.55, fz + 0.85);
    v3d.controls.update();
  } else {
    setV3DCamera(opts.cam || 'iso');
  }
}

function close3DViewer() {
  v3d.active = false;
  el('viewer3d-modal').classList.add('hidden');
}

const MOD_COLORS = [0xf59e0b, 0x38bdf8, 0xa78bfa, 0x22c55e, 0xf43f5e, 0xe879f9];

// ---------- Helpers ----------
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || JSON.stringify(err);
    } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

function el(id) { return document.getElementById(id); }

function statusBadgeClass(status) {
  if (status === 'completed') return 'badge-ok';
  if (status === 'failed') return 'badge-err';
  if (['meshing', 'solving', 'postprocessing'].includes(status)) return 'badge-run';
  return '';
}

// ---------- Three.js 3D Wind Tunnel Viewport ----------
let scene, camera, renderer, controls;
let assemblyGroup, probeGroup, windGroup;
const stlLoader = new STLLoader();

function initThree() {
  const host = el('three-canvas-host');
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x090d14);

  camera = new THREE.PerspectiveCamera(42, host.clientWidth / Math.max(host.clientHeight, 1), 0.05, 200);
  camera.up.set(0, 0, 1); // Z-up matches Rhino & OpenFOAM!
  camera.position.set(-4.5, -5.2, 2.8);

  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setSize(host.clientWidth, host.clientHeight);
  host.appendChild(renderer.domElement);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(2.5, 0, 0.9);

  // Lighting
  scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.95));
  const dir1 = new THREE.DirectionalLight(0xffffff, 1.25);
  dir1.position.set(-6, -8, 10);
  scene.add(dir1);
  const dir2 = new THREE.DirectionalLight(0x38bdf8, 0.45);
  dir2.position.set(10, 8, 5);
  scene.add(dir2);

  // Ground grid on Z=0
  const grid = new THREE.GridHelper(24, 48, 0x334155, 0x1e293b);
  grid.rotation.x = Math.PI / 2; // lay flat in XY plane (Z=0)
  grid.position.set(2.5, 0, 0);
  scene.add(grid);

  // Axes helper
  scene.add(new THREE.AxesHelper(1.2));

  // Wind direction arrows (+X airflow)
  windGroup = new THREE.Group();
  for (const y of [-1.2, 0, 1.2]) {
    for (const z of [0.5, 1.6]) {
      const arrow = new THREE.ArrowHelper(
        new THREE.Vector3(1, 0, 0),
        new THREE.Vector3(-2.4, y, z),
        1.5,
        0x38bdf8,
        0.35,
        0.18
      );
      windGroup.add(arrow);
    }
  }
  scene.add(windGroup);

  assemblyGroup = new THREE.Group();
  probeGroup = new THREE.Group();
  scene.add(assemblyGroup);
  scene.add(probeGroup);

  window.addEventListener('resize', () => {
    if (!host.clientWidth || !host.clientHeight) return;
    camera.aspect = host.clientWidth / host.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(host.clientWidth, host.clientHeight);
  });

  function animate() {
    requestAnimationFrame(animate);
    // Pause Garage WebGL rendering when on another tab, minimized, or inside 3D Field modal
    if (document.hidden || v3d.active || !el('tab-garage')?.classList.contains('active')) return;
    controls.update();
    renderer.render(scene, camera);
  }
  animate();
}

function setCameraView(mode) {
  const box = new THREE.Box3().setFromObject(assemblyGroup);
  const center = box.isEmpty() ? new THREE.Vector3(2.5, 0, 0.9) : box.getCenter(new THREE.Vector3());
  const size = box.isEmpty() ? new THREE.Vector3(5.3, 2.0, 1.8) : box.getSize(new THREE.Vector3());
  const dist = Math.max(size.x, size.y, size.z, 3.0) * 1.45;
  controls.target.copy(center);

  if (mode === 'side') camera.position.set(center.x, center.y - dist * 1.2, center.z + 0.15);
  else if (mode === 'top') camera.position.set(center.x, center.y - 0.01, center.z + dist * 1.35);
  else if (mode === 'front') camera.position.set(center.x - dist * 1.2, center.y, center.z + 0.2);
  else camera.position.set(center.x - dist * 0.9, center.y - dist * 0.9, center.z + dist * 0.55);
  controls.update();
}

function disposeAssemblyOnlyMaterials() {
  while (assemblyGroup.children.length) {
    const obj = assemblyGroup.children.pop();
    // Note: geometry lives in state.stlGeomCache so we only dispose per-mesh material
    obj.material?.dispose();
  }
}

function cacheStlGeom(key, geom) {
  state.stlGeomCache.set(key, geom);
  if (state.stlGeomCache.size > 48) {
    const oldestKey = state.stlGeomCache.keys().next().value;
    const oldGeom = state.stlGeomCache.get(oldestKey);
    oldGeom?.dispose();
    state.stlGeomCache.delete(oldestKey);
  }
}

async function refreshViewport() {
  const seq = ++state.vpRenderSeq;
  disposeAssemblyOnlyMaterials();
  while (probeGroup.children.length) {
    const obj = probeGroup.children.pop();
    obj.geometry?.dispose();
    obj.material?.dispose();
  }

  const activeParts = state.parts.filter(p => state.selectedPartIds.has(p.id));
  updateRunPartsChips();
  if (!activeParts.length) {
    el('vp-dims').textContent = 'Assembly: select parts on the left';
    el('vp-area').textContent = 'Frontal Area: —';
    return;
  }

  const st = normalizeStanceClient(state.stance);
  const backendStanceReady = Boolean(state.system?.stance_ready);
  const fallbackDzM = (!backendStanceReady && !isStockStance(st)) ? (computeBodyLiftInches(st) * 0.0254) : 0;
  const tfSig = JSON.stringify(state.baseTransform || {});

  el('vp-dims').textContent = `Loading 3D assembly (${activeParts.length} part${activeParts.length === 1 ? '' : 's'})...`;

  let modIdx = 0;
  const loadItems = activeParts.map(part => {
    const color = part.role === 'base' ? 0x64748b : MOD_COLORS[modIdx++ % MOD_COLORS.length];
    const off = getPartOffset(part.id);
    const qs = new URLSearchParams({
      transformed: 'true',
      dx_in: String(off.dx_in || 0),
      dy_in: String(off.dy_in || 0),
      dz_in: String(off.dz_in || 0),
      dyaw_deg: String(off.dyaw_deg || 0),
      lift_in: String(st.lift_in || 0),
      tire_size: st.tire_size || 'stock',
    });
    const cacheKey = `${part.id}|${qs.toString()}|${tfSig}`;
    return { part, color, qs, cacheKey };
  });

  // Load all active STLs in parallel (cached geometries resolve in 0 ms!)
  const loaded = await Promise.all(
    loadItems.map(async (item) => {
      try {
        let geom = state.stlGeomCache.get(item.cacheKey);
        if (!geom) {
          geom = await stlLoader.loadAsync(`/api/parts/${item.part.id}/stl?${item.qs.toString()}`);
          geom.computeVertexNormals();
          cacheStlGeom(item.cacheKey, geom);
        }
        return { ...item, geom };
      } catch (err) {
        console.error('Failed loading STL', item.part.name, err);
        return null;
      }
    })
  );

  // Abort if a newer refresh superseded this one
  if (seq !== state.vpRenderSeq) return;

  disposeAssemblyOnlyMaterials();
  for (const item of loaded) {
    if (!item) continue;
    const mat = new THREE.MeshStandardMaterial({
      color: item.color,
      metalness: item.part.role === 'base' ? 0.35 : 0.2,
      roughness: item.part.role === 'base' ? 0.55 : 0.4,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(item.geom, mat);
    if (fallbackDzM > 1e-4) {
      mesh.position.z = fallbackDzM;
    }
    assemblyGroup.add(mesh);
  }

  // Show immediate 3D bounding-box dimensions right away before probe preview returns
  const box = new THREE.Box3().setFromObject(assemblyGroup);
  if (!box.isEmpty()) {
    const sz = box.getSize(new THREE.Vector3());
    const stTag = isStockStance(st) ? '' : ` · ${formatStanceText(st)}`;
    el('vp-dims').textContent = `L ${sz.x.toFixed(2)}m (${(sz.x * 39.37).toFixed(1)}") × W ${sz.y.toFixed(2)}m × H ${sz.z.toFixed(2)}m${stTag}`;
  }

  // Fetch probe preview & exact frontal area asynchronously without blocking 3D interaction
  try {
    const info = await api('/api/probes/preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        part_ids: Array.from(state.selectedPartIds),
        part_offsets: activeOffsetsPayload(),
        stance: st,
        yaw_deg: 0,
      }),
    });
    if (seq !== state.vpRenderSeq) return;
    state.probes = info.probes || [];
    if (info.extents_m) {
      const [lx, wy, hz] = info.extents_m;
      const stTag = isStockStance(st) ? '' : ` · ${formatStanceText(st)}`;
      el('vp-dims').textContent = `L ${lx.toFixed(2)}m (${(lx * 39.37).toFixed(1)}") × W ${wy.toFixed(2)}m × H ${hz.toFixed(2)}m${stTag}`;
      el('vp-area').textContent = `Frontal Area: ${info.frontal_area_m2.toFixed(3)} m² (${(info.frontal_area_m2 * 10.7639).toFixed(2)} ft²)`;
    }
    renderProbeMarkers();
  } catch (err) {
    console.error(err);
  }
}

function renderProbeMarkers() {
  while (probeGroup.children.length) {
    const o = probeGroup.children.pop();
    o.geometry?.dispose();
    o.material?.dispose();
  }
  if (!el('chk-probes').checked) return;
  for (const pr of state.probes) {
    const sphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.055, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0xf43f5e })
    );
    sphere.position.set(pr.pos[0], pr.pos[1], pr.pos[2]);
    probeGroup.add(sphere);
  }
}

// ---------- Data Loading & UI Rendering ----------
async function loadSystem() {
  const sys = await api('/api/system/status');
  state.system = sys;

  const pOf = el('pill-of');
  pOf.textContent = sys.openfoam_ready ? `OpenFOAM: ${sys.openfoam_version}` : 'OpenFOAM: Missing';
  pOf.className = 'pill ' + (sys.openfoam_ready ? 'ok' : '');
  el('pill-hw').textContent = `CPU ${sys.cpu_percent}% (${sys.cpu_count}c) · RAM ${sys.ram_used_gb}/${sys.ram_total_gb} GB`;
  el('pill-disk').textContent = `/srv/cfd Free: ${sys.disk_free_gb} GB`;

  // Populate presets once (Wind Tunnel Runner + Batch Launcher)
  for (const selId of ['run-preset', 'batch-preset']) {
    const sel = el(selId);
    if (sel && !sel.options.length && sys.presets) {
      for (const [key, p] of Object.entries(sys.presets)) {
        const opt = document.createElement('option');
        opt.value = key;
        opt.textContent = p.label;
        sel.appendChild(opt);
      }
    }
  }
  if (el('run-preset')) {
    updatePresetDescription();
    el('run-cores').max = sys.max_cores;
    el('run-cores').value = sys.default_cores;
  }
  if (el('batch-cores')) {
    el('batch-cores').max = sys.max_cores;
    el('batch-cores').value = Math.min(20, sys.max_cores);
  }
}

function updatePresetDescription() {
  const key = el('run-preset').value;
  const p = state.system?.presets?.[key];
  el('preset-desc').textContent = p ? p.description : '';
  const rwChk = el('run-rotating-wheels');
  if (rwChk && p) {
    rwChk.checked = Boolean(p.rotating_wheels);
    rwChk.disabled = Boolean(p.roof_zoom);
  }
}

async function loadTransform() {
  const tf = await api('/api/base-transform');
  state.baseTransform = tf;
  el('tf-unit').value = tf.unit_label || 'm';
  el('tf-yaw').value = tf.yaw_deg ?? 0;
  el('tf-clip').value = tf.ground_clip_m ?? 0.008;
  el('tf-scale').value = tf.unit_scale ?? 1.0;
}

async function loadParts(autoSelectAll = false, doRefresh = true) {
  state.parts = await api('/api/parts');
  if (autoSelectAll) {
    state.parts.forEach(p => state.selectedPartIds.add(p.id));
  } else if (state.selectedPartIds.size === 0 && doRefresh) {
    // Default safely to Base Truck only (never all 28 overlapping accessories!)
    const base = state.parts.find(p => p.role === 'base');
    if (base) state.selectedPartIds.add(base.id);
  }
  renderPartsList();
  if (doRefresh) await refreshViewport();
}

// ---------- Accessory Families, Categorization & Pop-Out Configurator ----------
const ACC_CATEGORIES = [
  { id: 'all', label: 'All Accessories' },
  { id: 'stance', label: 'Stance (Lift & Tires)' },
  { id: 'roof_racks', label: 'Roof Racks' },
  { id: 'bed_racks', label: 'Bed Racks & Caps' },
  { id: 'cargo', label: 'Cargo & Camping' },
  { id: 'oem_exterior', label: 'OEM & Exterior' },
  { id: 'base', label: 'Base Vehicle' },
];

const ACCESSORY_FAMILIES = [
  {
    id: 'nolo_cleaver',
    title: 'No-Lo Designs Cleaver Roof Rack',
    brand: 'No-Lo Designs',
    category: 'roof_racks',
    description: 'Low-profile aluminum Ridgeline roof rack with front wind fairing and T-slot crossbars. Choose open vs. sealed aero mod inside.',
    match: (p) => /cleaver/i.test(p.name),
    variantLabel: (p) => {
      if (/fully\s*sealed/i.test(p.name)) return 'Fully Sealed (Slots & Roof Fairing Gap)';
      if (/top\s*rungs|rungs\s*sealed/i.test(p.name)) return 'Top Rungs Sealed (T-Slots Taped)';
      return 'Open T-Slots (As-Built)';
    },
    variantOrder: (p) => (/open/i.test(p.name) ? 0 : (/rungs/i.test(p.name) ? 1 : 2)),
  },
  {
    id: 'vantech_bed_rack',
    title: 'Vantech 19" Bed Rack',
    brand: 'Vantech',
    category: 'bed_racks',
    description: 'Tall 19" cab-height aluminum bed rack over the Ridgeline bed. Toggle open mounting holes/ends vs. taped/sealed.',
    match: (p) => /vantech/i.test(p.name),
    variantLabel: (p) => (/sealed/i.test(p.name) ? 'Sealed Holes & Bar Ends (Whistle Fix)' : 'Open Holes & Ends (As-Built)'),
    variantOrder: (p) => (/open/i.test(p.name) ? 0 : 1),
  },
  {
    id: 'trukd_v2',
    title: 'TRUKD V2 Bed Rack (Honda Ridgeline)',
    brand: 'CampingRandy · TRUKD',
    category: 'bed_racks',
    description: 'Modular Ridgeline bed rack compatible with OEM tonneau cover. Pick height or Double-Decker configuration.',
    match: (p) => /trukd/i.test(p.name),
    variantLabel: (p) => {
      if (/double/i.test(p.name)) return 'Double-Decker (12.5" + 24.5" Dual Tier)';
      if (/12\.5/i.test(p.name)) return '12.5" Low Profile';
      if (/18\.5/i.test(p.name)) return '18.5" Mid Height';
      if (/24\.5/i.test(p.name)) return '24.5" Full Cab-Height';
      return p.name;
    },
    variantOrder: (p) => (/12\.5/i.test(p.name) && !/double/i.test(p.name) ? 0 : /18\.5/i.test(p.name) ? 1 : /24\.5/i.test(p.name) && !/double/i.test(p.name) ? 2 : 3),
  },
  {
    id: 'wildtop_cap',
    title: 'WildTop Soft Truck Cap (5\'4" Bed)',
    brand: 'WildTop',
    category: 'bed_racks',
    description: 'Heavy-duty canvas truck cap with integrated structural overhead T-slot rack. Compare Closed vs. Safari Rolled-Up mode.',
    match: (p) => /wildtop/i.test(p.name),
    variantLabel: (p) => (/safari/i.test(p.name) ? 'Safari Mode — Sides Rolled Up' : 'Closed w/ Integrated Overhead Rack'),
    variantOrder: (p) => (/safari/i.test(p.name) ? 1 : 0),
  },
  {
    id: 'oem_bed_extender',
    title: 'Honda OEM Ridgeline Bed Extender',
    brand: 'Honda OEM · CampingRandy',
    category: 'oem_exterior',
    description: 'Factory tubular aluminum U-frame extender (08L26-T6Z-100). Switch between Stowed Inside vs. Flipped Out +16" over tailgate.',
    match: (p) => /bed\s*extender/i.test(p.name),
    variantLabel: (p) => (/flipped|out/i.test(p.name) ? 'Flipped Out (+16" Tailgate Open)' : 'Stowed Inside Bed (Tailgate Closed)'),
    variantOrder: (p) => (/stowed|inside/i.test(p.name) ? 0 : 1),
  },
  {
    id: 'wedge_rtt',
    title: 'Low-Profile Aluminum Wedge RTT (82×50×7")',
    brand: 'Overland RTT',
    category: 'cargo',
    description: 'Clamshell aluminum wedge rooftop tent (iKamper BDV / Roofnest Falcon class). Compare Low tucked behind cab vs. Mid vs. High cab-over.',
    match: (p) => /wedge\s*rtt/i.test(p.name),
    variantLabel: (p) => {
      if (/12\.5|low/i.test(p.name)) return '12.5" Low Rack (Tucked Behind Cab)';
      if (/18\.5|mid/i.test(p.name)) return '18.5" Mid Rack (Cab-Flush)';
      return '24.5" High Rack (Cab-Over)';
    },
    variantOrder: (p) => (/12\.5|low/i.test(p.name) ? 0 : /18\.5|mid/i.test(p.name) ? 1 : 2),
  },
  {
    id: 'hitch_cargo_carrier',
    title: 'Rear Hitch Cargo Carrier (60×20")',
    brand: 'Hitch Cargo',
    category: 'cargo',
    description: '2" receiver steel cargo basket behind tailgate. Compare Empty Basket vs. Loaded (2 Storage Totes & 45-qt Cooler).',
    match: (p) => /hitch\s*cargo/i.test(p.name),
    variantLabel: (p) => (/loaded/i.test(p.name) ? 'Loaded (2 Totes & 45-qt Cooler)' : 'Empty Steel Basket'),
    variantOrder: (p) => (/loaded/i.test(p.name) ? 1 : 0),
  },
];

function classifyStandalonePart(p) {
  if (p.role === 'base') return { category: 'base', brand: 'Base Vehicle', desc: 'Fixed reference vehicle body & wheels (lift/tire stance modifies this automatically).' };
  const n = p.name || '';
  if (/milesrunner|flated|gaia|fiberglass|tonneau|camper|topper|cap\b/i.test(n)) {
    const brand = /milesrunner/i.test(n) ? 'MilesRunner'
      : /flated/i.test(n) ? 'FLATED Air-Topper'
      : /gaia/i.test(n) ? 'GAIA Campers'
      : /fiberglass|are\s*\/\s*leer/i.test(n) ? 'ARE / Leer'
      : /honda\s*oem/i.test(n) ? 'Honda OEM'
      : 'Truck Cap / Cover';
    return { category: 'bed_racks', brand, desc: p.notes || 'Truck bed cover, cap, or overland camper shell for 2017–2026 Honda Ridgeline 5\'4" bed.' };
  }
  if (/roof\s*rack|roof\s*rails|cross\s*bar/i.test(n) || p.category === 'roof_rack') {
    const brand = /honda\s*oem/i.test(n) ? 'Honda OEM' : 'Roof Rack';
    return { category: 'roof_racks', brand, desc: p.notes || 'Roof-mounted rack or crossbar assembly.' };
  }
  if (/grandtour|roof\s*basket|awning|water\s*tank|gazelle|tent|rtt|toolbox|cargo|bike/i.test(n) || p.category === 'top_box') {
    const brand = /honda\s*oem/i.test(n) ? 'Honda OEM · CampingRandy'
      : /grandtour/i.test(n) ? 'Yakima / Cargo Box'
      : /openroad/i.test(n) ? 'OpenRoad Overland'
      : /gazelle/i.test(n) ? 'Gazelle Tents'
      : /bike/i.test(n) ? 'Hitch Bike Rack'
      : /rtt/i.test(n) ? 'Overland RTT'
      : 'Cargo & Overland';
    return { category: 'cargo', brand, desc: p.notes || 'Roof, bed, or hitch-mounted cargo / camping gear.' };
  }
  const brand = /honda\s*oem/i.test(n) ? 'Honda OEM · CampingRandy'
    : /ionic/i.test(n) ? 'Ionic'
    : /rain\s*guard/i.test(n) ? 'Honda OEM / WeatherTech'
    : /ditch\s*light/i.test(n) ? 'Overland Lighting'
    : /bull\s*bar/i.test(n) ? 'Front Protection'
    : 'Exterior Mod';
  return { category: 'oem_exterior', brand, desc: p.notes || 'Exterior aero, protection, or step accessory.' };
}

function buildAccessoryCatalog() {
  const claimedIds = new Set();
  const entries = [];

  for (const fam of ACCESSORY_FAMILIES) {
    const members = state.parts.filter(p => fam.match(p)).sort((a, b) => fam.variantOrder(a) - fam.variantOrder(b));
    if (!members.length) continue;
    members.forEach(m => claimedIds.add(m.id));
    const activeMember = members.find(m => state.selectedPartIds.has(m.id)) || null;
    let currentMember = activeMember
      || members.find(m => m.id === state.familySelectedVariant[fam.id])
      || members[0];
    state.familySelectedVariant[fam.id] = currentMember.id;
    entries.push({
      key: `fam:${fam.id}`,
      isFamily: true,
      familyId: fam.id,
      title: fam.title,
      brand: fam.brand,
      category: fam.category,
      description: fam.description,
      isBase: false,
      active: Boolean(activeMember),
      currentPart: currentMember,
      variants: members.map(m => ({ part: m, label: fam.variantLabel(m) })),
    });
  }

  for (const p of state.parts) {
    if (claimedIds.has(p.id)) continue;
    const meta = classifyStandalonePart(p);
    entries.push({
      key: `part:${p.id}`,
      isFamily: false,
      familyId: null,
      title: p.name,
      brand: meta.brand,
      category: meta.category,
      description: meta.desc,
      isBase: p.role === 'base',
      active: state.selectedPartIds.has(p.id),
      currentPart: p,
      variants: [],
    });
  }

  // Sort: base first on 'base', otherwise active items float nicely or alphabetical within category
  return entries;
}

function getDisplayLabelForPart(p) {
  for (const fam of ACCESSORY_FAMILIES) {
    if (fam.match(p)) return { title: fam.title, variant: fam.variantLabel(p) };
  }
  return { title: p.name, variant: '' };
}

function renderPartsList() {
  // 1. Update Garage Sidebar Compact Build Summary
  const activeParts = state.parts.filter(p => state.selectedPartIds.has(p.id));
  const modCount = activeParts.filter(p => p.role !== 'base').length;
  const badge = el('build-count-badge');
  if (badge) {
    badge.textContent = `${modCount} mod${modCount === 1 ? '' : 's'} active`;
  }
  const openBtn = el('btn-open-acc-modal');
  if (openBtn) {
    openBtn.textContent = `⚙ Configure Accessories & Stance (${modCount} active) ⤢`;
  }
  const stBar = el('stance-summary-bar');
  const stTxt = el('stance-summary-text');
  if (stTxt) stTxt.textContent = formatStanceText(state.stance);
  if (stBar) stBar.classList.toggle('modified', !isStockStance(state.stance));

  const sumHost = el('active-parts-summary');
  if (sumHost) {
    if (!activeParts.length) {
      sumHost.innerHTML = '<div class="empty-state" style="padding:12px;">No parts active. Click <strong>Configure Accessories</strong> above.</div>';
    } else {
      sumHost.innerHTML = activeParts.map(p => {
        const info = getDisplayLabelForPart(p);
        const off = getPartOffset(p.id);
        const moved = hasNonZeroOffset(off);
        const offTxt = moved ? ` · Nudge ΔX ${off.dx_in || 0}" ΔY ${off.dy_in || 0}" ΔZ ${off.dz_in || 0}"` : '';
        return `
          <div class="active-part-chip ${p.role === 'base' ? 'is-base' : ''}">
            <div style="min-width:0;">
              <div class="active-part-chip-name">${info.title}</div>
              ${info.variant || moved ? `<div class="active-part-chip-sub">${info.variant}${offTxt}</div>` : ''}
            </div>
            ${p.role === 'mod'
              ? `<button type="button" class="active-part-chip-x" data-id="${p.id}" title="Remove from truck">×</button>`
              : '<span class="badge badge-base">BASE</span>'}
          </div>
        `;
      }).join('');
      sumHost.querySelectorAll('.active-part-chip-x').forEach(btn => {
        btn.addEventListener('click', () => {
          state.selectedPartIds.delete(btn.dataset.id);
          renderPartsList();
          scheduleViewportRefresh(50);
        });
      });
    }
  }

  // 2. Refresh Pop-Out Configurator Modal if open
  if (state.accModalOpen) {
    renderAccModal();
  }
}

function openAccModal(initialCategory = null) {
  if (initialCategory) state.accModalCategory = initialCategory;
  state.accModalOpen = true;
  el('acc-modal')?.classList.remove('hidden');
  renderAccModal();
}

function closeAccModal() {
  state.accModalOpen = false;
  el('acc-modal')?.classList.add('hidden');
}

function resetBuildToStock() {
  const baseParts = state.parts.filter(p => p.role === 'base');
  state.selectedPartIds = new Set(baseParts.map(p => p.id));
  state.partOffsets = {};
  state.openOffsetIds.clear();
  state.stance = { lift_in: 0.0, tire_size: 'stock' };
  renderPartsList();
  scheduleViewportRefresh(50);
}

function renderAccStancePanel() {
  const panel = el('acc-stance-panel');
  if (!panel) return;
  const showFull = state.accModalCategory === 'stance' || (state.accModalCategory === 'all' && !state.accModalSearch.trim());
  panel.classList.toggle('hidden', !showFull);
  if (!showFull) return;

  const st = normalizeStanceClient(state.stance);
  const lifts = getLiftPresets();
  const tires = getTirePresets();
  const tp = tires[st.tire_size] || TIRE_PRESETS_FALLBACK.stock;
  const tireGainIn = +(0.5 * (tp.od_in - 29.6)).toFixed(2);
  const totalRiseIn = computeBodyLiftInches(st);
  const widthDeltaIn = +((tp.width_mm - 245) / 25.4).toFixed(2);
  const ready = Boolean(state.system?.stance_ready);

  panel.innerHTML = `
    <div class="acc-stance-header">
      <div>
        <h3>Suspension Lift Kit &amp; Tire Size <span class="badge ${isStockStance(st) ? '' : 'badge-cyan'}" style="margin-left:6px;">${formatStanceText(st)}</span></h3>
        <div class="hint">Stock 245/60R18 (29.6") &amp; 0" lift is default. Lifting raises body + all mounted accessories while keeping all 4 tires planted on Z = 0.</div>
      </div>
      ${!isStockStance(st) ? '<button type="button" class="btn-xs" id="btn-stance-reset">Reset to Stock Stance</button>' : ''}
    </div>

    ${!ready ? '<div class="preset-callout" style="margin-bottom:10px;">Live visual lift preview is active now — full split-wheel &amp; wider-tire CFD solver activates automatically once the current baseline runs finish and the backend restarts.</div>' : ''}

    <div class="stance-grid-2">
      <div class="stance-group">
        <div class="stance-group-title">
          <span>1. Suspension Lift Kit</span>
          <span class="badge badge-cyan">${st.lift_in.toFixed(1)}" Lift</span>
        </div>
        <div class="stance-option-grid">
          ${lifts.map(lp => `
            <button type="button" class="stance-opt-btn stance-lift-btn ${Math.abs(st.lift_in - lp.lift_in) < 0.05 ? 'active' : ''}" data-lift="${lp.lift_in}">
              <div class="stance-opt-main">${lp.label}</div>
              <div class="stance-opt-sub">${lp.note}</div>
            </button>
          `).join('')}
        </div>
        <div class="stance-custom-row">
          <span>Custom Lift:</span>
          <input type="range" id="stance-lift-slider" min="0" max="6" step="0.5" value="${st.lift_in}" />
          <strong style="min-width:40px;text-align:right;">${st.lift_in.toFixed(1)}"</strong>
        </div>
      </div>

      <div class="stance-group">
        <div class="stance-group-title">
          <span>2. Tire Size &amp; Tread Width</span>
          <span class="badge badge-cyan">${tp.short}</span>
        </div>
        <div class="stance-option-grid">
          ${Object.entries(tires).map(([key, t]) => `
            <button type="button" class="stance-opt-btn stance-tire-btn ${st.tire_size === key ? 'active' : ''}" data-tire="${key}">
              <div class="stance-opt-main">${t.short}</div>
              <div class="stance-opt-sub">${t.label}</div>
            </button>
          `).join('')}
        </div>
        <div class="stance-readout-strip">
          <span class="badge">Suspension: +${st.lift_in.toFixed(1)}"</span>
          <span class="badge">Tire Radius Gain: +${tireGainIn.toFixed(2)}"</span>
          <span class="badge badge-cyan">Total Roof / Body Rise: +${totalRiseIn.toFixed(2)}"</span>
          <span class="badge">Tire Width: ${tp.width_mm}mm (${widthDeltaIn > 0 ? `+${widthDeltaIn}"` : 'Stock'})</span>
        </div>
      </div>
    </div>
  `;

  panel.querySelector('#btn-stance-reset')?.addEventListener('click', () => {
    state.stance = { lift_in: 0.0, tire_size: 'stock' };
    renderPartsList();
    scheduleViewportRefresh(80);
  });
  panel.querySelectorAll('.stance-lift-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      state.stance = normalizeStanceClient({ ...state.stance, lift_in: parseFloat(btn.dataset.lift) });
      renderPartsList();
      scheduleViewportRefresh(120);
    });
  });
  panel.querySelector('#stance-lift-slider')?.addEventListener('input', (e) => {
    state.stance = normalizeStanceClient({ ...state.stance, lift_in: parseFloat(e.target.value) });
    renderPartsList();
    scheduleViewportRefresh(180);
  });
  panel.querySelectorAll('.stance-tire-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      state.stance = normalizeStanceClient({ ...state.stance, tire_size: btn.dataset.tire });
      renderPartsList();
      scheduleViewportRefresh(120);
    });
  });
}

function renderAccModal() {
  const catalog = buildAccessoryCatalog();
  const activeCount = state.parts.filter(p => p.role !== 'base' && state.selectedPartIds.has(p.id)).length;
  const cntEl = el('acc-modal-active-count');
  if (cntEl) cntEl.textContent = `${activeCount} mod${activeCount === 1 ? '' : 's'} active`;
  const footEl = el('acc-modal-footer-summary');
  if (footEl) footEl.textContent = `${formatStanceText(state.stance)} · ${activeCount} accessory mod${activeCount === 1 ? '' : 's'} active · Syncs live to 3D viewport`;

  // Render Category Tabs with live counts
  const tabsHost = el('acc-modal-tabs');
  if (tabsHost) {
    tabsHost.innerHTML = ACC_CATEGORIES.map(cat => {
      let count = 0;
      if (cat.id === 'all') count = catalog.filter(e => !e.isBase).length;
      else if (cat.id === 'stance') count = isStockStance(state.stance) ? 0 : 1;
      else count = catalog.filter(e => e.category === cat.id).length;
      const badgeTxt = cat.id === 'stance' ? (count ? 'MOD' : 'STOCK') : String(count);
      return `
        <button type="button" class="acc-tab-btn ${state.accModalCategory === cat.id ? 'active' : ''}" data-cat="${cat.id}">
          <span>${cat.label}</span>
          <span class="acc-tab-count">${badgeTxt}</span>
        </button>
      `;
    }).join('');
    tabsHost.querySelectorAll('.acc-tab-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        state.accModalCategory = btn.dataset.cat;
        renderAccModal();
      });
    });
  }

  // Render Stance panel
  renderAccStancePanel();

  // Filter & render accessory cards
  const grid = el('acc-catalog-grid');
  if (!grid) return;
  if (state.accModalCategory === 'stance') {
    grid.innerHTML = '';
    return;
  }

  const q = (state.accModalSearch || '').trim().toLowerCase();
  const filtered = catalog.filter(entry => {
    if (state.accModalCategory === 'all') {
      if (entry.isBase && !q) return false;
    } else if (entry.category !== state.accModalCategory) {
      return false;
    }
    if (!q) return true;
    const hay = [
      entry.title,
      entry.brand,
      entry.description,
      ...entry.variants.map(v => `${v.label} ${v.part.name}`),
    ].join(' ').toLowerCase();
    return hay.includes(q);
  });

  if (!filtered.length) {
    grid.innerHTML = '<div class="empty-state" style="grid-column:1/-1;">No matching accessories found. Try another search term or upload a custom STL/3DM in the sidebar.</div>';
    return;
  }

  grid.innerHTML = '';
  for (const entry of filtered) {
    const p = entry.currentPart;
    const ext = p.transformed_extents_m || [0, 0, 0];
    const extIn = ext.map(v => Math.round(v * 39.37));
    const off = getPartOffset(p.id);
    const moved = hasNonZeroOffset(off);
    const drawerOpen = state.openOffsetIds.has(p.id);

    const card = document.createElement('div');
    card.className = `acc-card ${entry.active ? 'active' : ''} ${entry.isBase ? 'is-base' : ''}`;
    card.innerHTML = `
      <div class="acc-card-top">
        <div style="min-width:0;">
          <div class="acc-card-title">${entry.title}</div>
          <div class="acc-card-badges">
            <span class="badge ${entry.isBase ? 'badge-base' : 'badge-mod'}">${entry.brand}</span>
            ${entry.isFamily ? `<span class="badge badge-cyan">${entry.variants.length} configs</span>` : ''}
            ${moved ? '<span class="badge badge-cyan">Offset</span>' : ''}
          </div>
        </div>
        <label class="acc-toggle ${entry.active ? 'on' : ''}">
          <input type="checkbox" class="acc-entry-chk" data-key="${entry.key}" ${entry.active ? 'checked' : ''} />
          <span>${entry.active ? '✓ Mounted' : '+ Mount'}</span>
        </label>
      </div>

      <div class="acc-card-desc">${entry.description}</div>

      ${entry.isFamily ? `
        <div class="acc-variant-box">
          <div class="acc-variant-label">Configuration / Mod Option</div>
          <select class="acc-variant-sel" data-fam="${entry.familyId}">
            ${entry.variants.map(v => `<option value="${v.part.id}" ${v.part.id === p.id ? 'selected' : ''}>${v.label}</option>`).join('')}
          </select>
        </div>
      ` : ''}

      ${!entry.isBase && drawerOpen ? `
        <div class="part-offset-drawer" data-id="${p.id}">
          <label>Fore/Aft [in]<input type="number" step="0.5" class="off-in" data-field="dx_in" value="${off.dx_in || 0}" title="- Forward, + Backward" /></label>
          <label>Drv/Pass [in]<input type="number" step="0.5" class="off-in" data-field="dy_in" value="${off.dy_in || 0}" title="- Driver, + Passenger" /></label>
          <label>Up/Dn [in]<input type="number" step="0.5" class="off-in" data-field="dz_in" value="${off.dz_in || 0}" /></label>
          <label>Yaw [°]<input type="number" step="0.5" class="off-in" data-field="dyaw_deg" value="${off.dyaw_deg || 0}" /></label>
          <button type="button" class="btn-xs btn-reset-off" data-id="${p.id}">0</button>
        </div>
      ` : ''}

      <div class="acc-card-foot">
        <div class="acc-card-meta">
          ${extIn[0]}"×${extIn[1]}"×${extIn[2]}" (${(p.stats.triangles / 1000).toFixed(1)}k tris)
        </div>
        <div class="acc-card-actions">
          ${!entry.isBase ? `<a class="btn-xs" style="text-decoration:none;" href="/api/parts/${p.id}/stl?transformed=false" title="Download STL for Rhino / 3D Printing">STL ↓</a>` : ''}
          ${!entry.isBase ? `<button type="button" class="btn-xs btn-toggle-move" data-id="${p.id}">${drawerOpen ? 'Hide Move' : 'Move'}</button>` : ''}
          <button type="button" class="btn-danger btn-del-part" data-id="${p.id}" title="Delete this part variant from library">Del</button>
        </div>
      </div>
    `;
    grid.appendChild(card);

    // Wire Mount / Unmount toggle
    card.querySelector('.acc-entry-chk')?.addEventListener('change', (e) => {
      const on = e.target.checked;
      if (entry.isFamily) {
        entry.variants.forEach(v => state.selectedPartIds.delete(v.part.id));
        if (on) state.selectedPartIds.add(p.id);
      } else {
        if (on) state.selectedPartIds.add(p.id);
        else state.selectedPartIds.delete(p.id);
      }
      renderPartsList();
      scheduleViewportRefresh(80);
    });

    // Wire Nested Variant dropdown (swaps variant cleanly & transfers offset!)
    card.querySelector('.acc-variant-sel')?.addEventListener('change', (e) => {
      const newId = e.target.value;
      const oldId = p.id;
      state.familySelectedVariant[entry.familyId] = newId;
      // Preserve custom offset if user nudged the previous variant
      if (hasNonZeroOffset(state.partOffsets[oldId]) && !hasNonZeroOffset(state.partOffsets[newId])) {
        state.partOffsets[newId] = { ...state.partOffsets[oldId] };
      }
      if (state.openOffsetIds.has(oldId)) {
        state.openOffsetIds.delete(oldId);
        state.openOffsetIds.add(newId);
      }
      // Auto-mount the selected variant (mutually exclusive within family)
      entry.variants.forEach(v => state.selectedPartIds.delete(v.part.id));
      state.selectedPartIds.add(newId);
      renderPartsList();
      scheduleViewportRefresh(80);
    });

    // Wire Move/Nudge drawer
    card.querySelector('.btn-toggle-move')?.addEventListener('click', () => {
      if (state.openOffsetIds.has(p.id)) state.openOffsetIds.delete(p.id);
      else state.openOffsetIds.add(p.id);
      renderAccModal();
    });

    const drawer = card.querySelector('.part-offset-drawer');
    if (drawer) {
      drawer.querySelectorAll('.off-in').forEach(inp => {
        inp.addEventListener('change', () => {
          const cur = { ...getPartOffset(p.id) };
          cur[inp.dataset.field] = parseFloat(inp.value || '0') || 0;
          state.partOffsets[p.id] = cur;
          renderPartsList();
          scheduleViewportRefresh(120);
        });
      });
      drawer.querySelector('.btn-reset-off')?.addEventListener('click', () => {
        delete state.partOffsets[p.id];
        renderPartsList();
        scheduleViewportRefresh(80);
      });
    }

    // Wire Delete
    card.querySelector('.btn-del-part')?.addEventListener('click', async () => {
      if (!confirm(`Delete "${p.name}" from the library? Any saved setups using this part will also be removed.`)) return;
      await api(`/api/parts/${p.id}`, { method: 'DELETE' });
      state.selectedPartIds.delete(p.id);
      delete state.partOffsets[p.id];
      await loadParts(false);
      await loadSavedSetups();
    });
  }
}

async function loadSavedSetups() {
  state.savedSetups = await api('/api/setups');
  const sel = el('setup-select');
  const prev = sel.value;
  sel.innerHTML = '';
  if (!state.savedSetups.length) {
    sel.innerHTML = '<option value="">No saved setups yet</option>';
    el('setup-desc').textContent = '';
    return;
  }
  for (const s of state.savedSetups) {
    const opt = document.createElement('option');
    opt.value = s.id;
    opt.textContent = s.name;
    sel.appendChild(opt);
  }
  if (prev && state.savedSetups.some(s => s.id === prev)) sel.value = prev;
  updateSetupDescription();
  renderBatchSetupsGrid();
}

function renderBatchSetupsGrid() {
  const grid = el('batch-setups-grid');
  if (!grid) return;
  if (!state.savedSetups.length) {
    grid.innerHTML = '<div class="empty-state">No saved setups yet.</div>';
    return;
  }
  grid.innerHTML = state.savedSetups.map((s) => `
    <label class="batch-item">
      <input type="checkbox" class="batch-setup-chk" value="${s.id}" data-name="${s.name}" />
      <div>
        <div class="batch-item-title">${s.name}</div>
        <div class="batch-item-desc">${s.description || ''}</div>
      </div>
    </label>
  `).join('');
}

function updateSetupDescription() {
  const id = el('setup-select').value;
  const s = state.savedSetups.find(x => x.id === id);
  el('setup-desc').textContent = s?.description || '';
}

async function applySavedSetup(setupId) {
  const s = state.savedSetups.find(x => x.id === setupId);
  if (!s) return;
  const validIds = new Set(state.parts.map(p => p.id));
  state.selectedPartIds = new Set((s.part_ids || []).filter(id => validIds.has(id)));
  state.partOffsets = JSON.parse(JSON.stringify(s.part_offsets || {}));
  state.stance = normalizeStanceClient(s.stance || { lift_in: 0.0, tire_size: 'stock' });
  // Auto-open Move drawers on any parts that have a non-zero offset so it's obvious what shifted!
  state.openOffsetIds = new Set(Object.keys(state.partOffsets).filter(id => hasNonZeroOffset(state.partOffsets[id])));
  renderPartsList();
  await refreshViewport();
  // Also pre-fill Run Name in Wind Tunnel Runner for fast A/B launching
  if (el('run-name') && !el('run-name').value) {
    el('run-name').placeholder = `${s.name} (70 mph)`;
  }
}

function updateRunPartsChips() {
  const box = el('run-parts-summary');
  const active = state.parts.filter(p => state.selectedPartIds.has(p.id));
  if (!active.length) {
    box.innerHTML = '<span class="hint">Select at least one part in Garage tab</span>';
    return;
  }
  const stanceChip = isStockStance(state.stance)
    ? ''
    : `<span class="badge badge-cyan">Stance: ${formatStanceText(state.stance)}</span>`;
  box.innerHTML = stanceChip + active
    .map(p => {
      const off = state.partOffsets[p.id];
      const tag = hasNonZeroOffset(off)
        ? ` [${off.dx_in ? `ΔX ${off.dx_in}" ` : ''}${off.dy_in ? `ΔY ${off.dy_in}" ` : ''}${off.dyaw_deg ? `Yaw ${off.dyaw_deg}°` : ''}]`.trim()
        : '';
      return `<span class="badge ${p.role === 'base' ? 'badge-base' : 'badge-mod'}">${p.name}${tag}</span>`;
    })
    .join('');
}

// ---------- Runs & Live Telemetry ----------
async function loadRuns(force = false) {
  const runs = await api('/api/runs');
  const runsSig = runs.map(r => `${r.id}:${r.status}:${r.progress_pct}:${r.stage_message}`).join('|');
  const compSig = runs.filter(r => r.status === 'completed').map(r => `${r.id}:${r.metrics?.cd ?? ''}`).join('|');
  state.runs = runs;
  if (force || runsSig !== state.lastRunsSig) {
    state.lastRunsSig = runsSig;
    renderRunsList();
  }
  if (force || compSig !== state.lastCompletedSig) {
    state.lastCompletedSig = compSig;
    populateResultSelectors();
  }
}

function renderRunsList() {
  const host = el('runs-table-wrap');
  const activeStatuses = new Set(['meshing', 'solving', 'postprocessing']);
  const running = state.runs.filter(r => activeStatuses.has(r.status));
  // Queue executes oldest-first (FIFO), whereas /api/runs returns newest-first — reverse queued so Next Up is at top!
  const queued = state.runs.filter(r => r.status === 'queued').slice().reverse();
  const errored = state.runs.filter(r => r.status === 'failed' || r.status === 'cancelled');
  const completedCount = state.runs.filter(r => r.status === 'completed').length;

  const badge = el('queue-summary-badge');
  if (badge) {
    if (running.length || queued.length) {
      badge.textContent = `${running.length} Running · ${queued.length} Queued`;
      badge.className = 'badge badge-run';
    } else {
      badge.textContent = 'Idle';
      badge.className = 'badge';
    }
  }
  const goBtn = el('btn-goto-results');
  if (goBtn) goBtn.textContent = `Completed Runs (${completedCount}) →`;

  // Auto-follow the currently running job for live telemetry if nothing active is explicitly selected
  const activeList = [...running, ...queued, ...errored];
  if (running.length && (!state.activeLogRunId || !activeList.some(r => r.id === state.activeLogRunId))) {
    state.activeLogRunId = running[0].id;
  } else if (state.activeLogRunId && !activeList.some(r => r.id === state.activeLogRunId)) {
    state.activeLogRunId = activeList[0]?.id || null;
  }

  if (!activeList.length) {
    host.innerHTML = `<div class="empty-state">Queue is idle (${completedCount} completed run${completedCount === 1 ? '' : 's'} ready in <strong>3. Results &amp; Aeroacoustics</strong>).</div>`;
    return;
  }

  host.innerHTML = '';
  let qIdx = 0;
  for (const r of activeList) {
    const isRunning = activeStatuses.has(r.status);
    const isQueued = r.status === 'queued';
    if (isQueued) qIdx += 1;
    const statusLabel = isQueued ? `QUEUED (#${qIdx} up)` : `${r.status.toUpperCase()} ${Math.round(r.progress_pct || 0)}%`;
    const div = document.createElement('div');
    div.className = 'run-row' + (state.activeLogRunId === r.id ? ' selected' : '') + (isRunning ? ' running' : '');
    div.innerHTML = `
      <div class="run-row-top">
        <strong>${isRunning ? '▶ ' : ''}${r.name}</strong>
        <div style="display:flex;gap:6px;align-items:center;">
          <span class="badge ${statusBadgeClass(r.status)}">${statusLabel}</span>
          ${(isRunning || isQueued) ? `<button class="btn-xs btn-cancel" data-id="${r.id}">Stop</button>` : ''}
          <button class="btn-danger btn-del-run" data-id="${r.id}" title="Delete run">×</button>
        </div>
      </div>
      <div class="run-row-meta">
        <span>${r.preset} · ${r.config.speed_mph} mph · yaw ${r.config.yaw_deg}° · ${r.config.n_cores}c</span>
        <span>${r.stage_message || r.error_message || ''}</span>
      </div>
      <div class="progress-track"><div class="progress-fill" style="width:${r.progress_pct || 0}%"></div></div>
    `;
    div.addEventListener('click', (e) => {
      if (e.target.tagName === 'BUTTON') return;
      state.activeLogRunId = r.id;
      renderRunsList();
      refreshLiveTelemetry();
    });
    host.appendChild(div);
  }

  host.querySelectorAll('.btn-cancel').forEach(b => b.addEventListener('click', async () => {
    await api(`/api/runs/${b.dataset.id}/cancel`, { method: 'POST' });
    loadRuns();
  }));
  host.querySelectorAll('.btn-del-run').forEach(b => b.addEventListener('click', async () => {
    if (!confirm('Delete this run and all its mesh/result files?')) return;
    await api(`/api/runs/${b.dataset.id}`, { method: 'DELETE' });
    if (state.activeLogRunId === b.dataset.id) state.activeLogRunId = null;
    loadRuns();
  }));
}

async function refreshLiveTelemetry() {
  const activeRun = state.runs.find(r => ['meshing', 'solving', 'postprocessing'].includes(r.status));
  const id = state.activeLogRunId || activeRun?.id || state.runs[0]?.id;
  if (!id) return;
  try {
    const [run, logData] = await Promise.all([
      api(`/api/runs/${id}`),
      api(`/api/runs/${id}/log?tail=160`),
    ]);
    el('live-title').textContent = `Telemetry: ${run.name}`;
    const b = el('live-badge');
    b.textContent = `${run.status} (${Math.round(run.progress_pct || 0)}%)`;
    b.className = 'badge ' + statusBadgeClass(run.status);

    const logEl = el('live-log');
    logEl.textContent = (logData.lines && logData.lines.length)
      ? logData.lines.join('\n')
      : (run.error_message || 'Waiting for OpenFOAM output...');
    logEl.scrollTop = logEl.scrollHeight;

    const tel = run.telemetry || {};
    if (tel.time && tel.time.length > 1) {
      const traces = ['Ux', 'Uy', 'Uz', 'p', 'k', 'omega']
        .filter(k => tel[k] && tel[k].some(v => v != null))
        .map(k => ({ x: tel.time, y: tel[k], name: k, mode: 'lines' }));
      Plotly.react('live-residuals-plot', traces, {
        paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
        font: { color: '#cbd5e1', size: 11 },
        margin: { l: 55, r: 15, t: 10, b: 32 },
        yaxis: { type: 'log', title: 'Residual', gridcolor: '#1e293b' },
        xaxis: { title: 'Iter / Time', gridcolor: '#1e293b' },
        legend: { orientation: 'h', y: 1.18 },
      }, { displayModeBar: false, responsive: true });
    }
  } catch (_) {}
}

// ---------- Results & Aeroacoustics Tab ----------
function populateResultSelectors() {
  const completed = state.runs.filter(r => r.status === 'completed');
  const pMap = getPartsById();
  for (const selId of ['res-run-select', 'cmp-base', 'cmp-mod', 'multi-ref-run']) {
    const sel = el(selId);
    if (!sel) continue;
    const prev = sel.value;
    sel.innerHTML = '';
    for (const r of completed) {
      const opt = document.createElement('option');
      opt.value = r.id;
      opt.textContent = `${canonicalRunLabel(r, pMap, { includePreset: true })} (Cd ${r.metrics?.cd?.toFixed(3) ?? '—'}, ${r.config.speed_mph} mph)`;
      sel.appendChild(opt);
    }
    if (prev && completed.some(r => r.id === prev)) {
      sel.value = prev;
    } else if (selId === 'multi-ref-run' || selId === 'cmp-base') {
      // Default baseline reference to stock Base Truck (prefer Quick Aero so solo Quick mods compare apples-to-apples!)
      const stockQuick = completed.find(r => {
        const mods = (r.part_ids || []).filter(id => pMap.get(id)?.role !== 'base' && id !== '2dba0a5255');
        const st = r.config?.stance || {};
        return mods.length === 0 && (!st.lift_in || st.lift_in === 0) && (!st.tire_size || st.tire_size === 'stock') && r.preset === 'quick_aero';
      });
      const stockAny = stockQuick || completed.find(r => /base truck/i.test(canonicalBuildTitle(r, pMap)));
      if (stockAny) sel.value = stockAny.id;
    }
  }
  if (completed.length >= 2 && el('cmp-base').value === el('cmp-mod').value) {
    const other = completed.find(r => r.id !== el('cmp-base').value);
    if (other) el('cmp-mod').value = other.id;
  }
  if (completed.length && el('res-content').classList.contains('hidden')) {
    loadRunDetails(completed[0].id);
  }
  renderCompletedHistoryGrid(completed);
  initDefaultPinnedRuns(completed);
  renderFacetConfigurator(completed);
  renderMultiCompareControls(completed);

  // Also populate optional CFD coupling dropdown in Tab 5 (Weight & Balance)
  const wbSel = el('wb-cfd-run');
  if (wbSel) {
    const prev = wbSel.value;
    wbSel.innerHTML = '<option value="">Use 3D Geometry + SAE Bluff-Body Model (Instant)</option>';
    for (const r of completed) {
      const opt = document.createElement('option');
      opt.value = r.id;
      opt.textContent = `${canonicalRunLabel(r, pMap, { includePreset: true })} (Cl ${r.metrics?.cl?.toFixed(3) ?? '—'}, Yaw ${r.config.yaw_deg}°)`;
      wbSel.appendChild(opt);
    }
    if (prev && completed.some(r => r.id === prev)) wbSel.value = prev;
  }
}

function renderCompletedHistoryGrid(completed) {
  const host = el('res-history-grid');
  const cnt = el('res-history-count');
  const pMap = getPartsById();
  if (cnt) cnt.textContent = String(completed.length);
  if (!host) return;
  if (!completed.length) {
    host.innerHTML = '<div class="hint">Completed runs will appear here as soon as they finish.</div>';
    return;
  }
  const activeId = el('res-run-select')?.value || state.activeResultRun?.id || completed[0].id;
  host.innerHTML = completed.map(r => {
    const m = r.metrics || {};
    const cd = m.cd != null ? `Cd ${m.cd.toFixed(4)}` : '—';
    const drag = m.drag_n != null ? `${m.drag_n.toFixed(1)} N` : '';
    const sel = r.id === activeId ? ' active' : '';
    const title = canonicalBuildTitle(r, pMap);
    const pInfo = presetInfo(r.preset);
    return `
      <div class="res-hist-card${sel}" data-id="${r.id}">
        <div class="res-hist-top">
          <strong title="${title}">${title}</strong>
          <button type="button" class="btn-danger btn-del-hist" data-id="${r.id}" title="Delete completed run">×</button>
        </div>
        <div class="res-hist-meta">
          <span>${cd}${drag ? ` · ${drag}` : ''}</span>
          <span class="tier-badge ${pInfo.cls}">${pInfo.short}</span>
        </div>
      </div>
    `;
  }).join('');

  host.querySelectorAll('.res-hist-card').forEach(card => {
    card.addEventListener('click', (e) => {
      if (e.target.closest('button')) return;
      const id = card.dataset.id;
      if (el('res-run-select')) el('res-run-select').value = id;
      loadRunDetails(id);
      renderCompletedHistoryGrid(state.runs.filter(r => r.status === 'completed'));
    });
  });

  host.querySelectorAll('.btn-del-hist').forEach(btn => {
    btn.addEventListener('click', async (e) => {
      e.stopPropagation();
      if (!confirm('Delete this completed run and all its mesh/result files?')) return;
      await api(`/api/runs/${btn.dataset.id}`, { method: 'DELETE' });
      if (state.activeResultRun?.id === btn.dataset.id) {
        state.activeResultRun = null;
        el('res-content')?.classList.add('hidden');
      }
      await loadRuns();
    });
  });
}

// ---------- Faceted Column-Box Configurator & Pin-to-Compare ----------
function initDefaultPinnedRuns(completed) {
  const valid = new Set(completed.map(r => r.id));
  state.pinnedRunIds = state.pinnedRunIds.filter(id => valid.has(id));
  if (state.pinnedInitialized || !completed.length) return;
  state.pinnedInitialized = true;
  const idx = buildFacetIndex(completed, state.parts);
  // Start with a clean, curated set: Base Truck (Quick) + top 5 lowest-drag Quick builds + TrueAsBuilt (Quick)
  const quickRuns = idx.records.filter(r => r.preset === 'quick_aero' && r.run.metrics?.drag_n != null);
  const picks = [];
  const stockBase = quickRuns.find(r => r.modIds.length === 0 && r.stanceKey === 'stock');
  if (stockBase) picks.push(stockBase.id);
  const sortedQuick = [...quickRuns].sort((a, b) => a.run.metrics.drag_n - b.run.metrics.drag_n);
  for (const r of sortedQuick.slice(0, 6)) {
    if (!picks.includes(r.id)) picks.push(r.id);
  }
  const tab = quickRuns.find(r => r.modIds.length >= 8);
  if (tab && !picks.includes(tab.id)) picks.push(tab.id);
  if (!picks.length) picks.push(...completed.slice(0, 6).map(r => r.id));
  state.pinnedRunIds = picks;
}

function togglePinRun(runId) {
  if (!runId) return;
  const i = state.pinnedRunIds.indexOf(runId);
  if (i >= 0) state.pinnedRunIds.splice(i, 1);
  else state.pinnedRunIds.push(runId);
  const completed = state.runs.filter(r => r.status === 'completed');
  renderFacetConfigurator(completed);
  renderMultiCompareControls(completed);
}

function renderFacetConfigurator(completed) {
  const grid = el('facet-columns-grid');
  const activeStrip = el('facet-active-strip');
  const matchBanner = el('facet-match-banner');
  if (!grid || !activeStrip || !matchBanner) return;

  if (!completed.length) {
    activeStrip.innerHTML = '<span class="facet-base-pill">Base Truck</span><span class="hint">Complete a CFD run to populate the configurator.</span>';
    matchBanner.innerHTML = '';
    grid.innerHTML = '';
    return;
  }

  const index = buildFacetIndex(completed, state.parts);
  const evalState = evaluateFacetState(index, {
    selectedStance: state.facetStance,
    selectedPartIds: state.facetPartIds,
    tierFilter: state.facetTier,
  });

  // Update Tier pill active states
  document.querySelectorAll('#facet-tier-pills .facet-tier-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.tier === state.facetTier);
  });

  // 1. Active Selection Breadcrumb Strip
  const crumbs = ['<span class="facet-base-pill">Base Truck</span>'];
  if (state.facetStance && state.facetStance !== 'stock') {
    crumbs.push(`<button type="button" class="facet-crumb" data-remove-stance="1">${stanceLabelFromKey(state.facetStance)} <span>×</span></button>`);
  } else if (state.facetStance === 'stock') {
    crumbs.push(`<button type="button" class="facet-crumb" data-remove-stance="1">Stock Height &amp; Tires <span>×</span></button>`);
  }
  for (const pid of state.facetPartIds) {
    const p = index.partsById.get(pid);
    crumbs.push(`<button type="button" class="facet-crumb" data-remove-part="${pid}">${shortPartName(p?.name || pid)} <span>×</span></button>`);
  }
  if (state.facetPartIds.size === 0 && !state.facetStance) {
    crumbs.push(`<span class="hint">Showing all ${evalState.pool.length} completed runs — click any accessory or stance box below to filter</span>`);
  } else {
    crumbs.push(`<span class="hint">${evalState.compatibleRuns.length} compatible run${evalState.compatibleRuns.length === 1 ? '' : 's'}</span>`);
  }
  activeStrip.innerHTML = crumbs.join('');

  activeStrip.querySelectorAll('[data-remove-stance]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.facetStance = null;
      state.facetSelectedRunId = null;
      renderFacetConfigurator(state.runs.filter(r => r.status === 'completed'));
    });
  });
  activeStrip.querySelectorAll('[data-remove-part]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.facetPartIds.delete(btn.dataset.removePart);
      state.facetSelectedRunId = null;
      renderFacetConfigurator(state.runs.filter(r => r.status === 'completed'));
    });
  });

  // 2. Live Match Banner (Exact Match vs Compatible Subset Builds)
  const refRun = state.runs.find(r => r.id === el('multi-ref-run')?.value) || completed[0];
  const refDrag = refRun?.metrics?.drag_n || 0;
  const refMpg = parseFloat(el('multi-ref-mpg')?.value || '21.0');
  const refGal100 = 100.0 / refMpg;

  if (evalState.exactRuns.length > 0) {
    let activeRec = evalState.exactRuns.find(r => r.id === state.facetSelectedRunId) || evalState.exactRuns[0];
    state.facetSelectedRunId = activeRec.id;
    const m = activeRec.run.metrics || {};
    const dDrag = refDrag ? (m.drag_n - refDrag) : 0;
    const dPct = refDrag ? (100 * dDrag / refDrag) : 0;
    const dGal = (m.aero_gal_per_100mi || 0) - (refRun?.metrics?.aero_gal_per_100mi || 0);
    const estMpg = 100.0 / Math.max(0.5, refGal100 + dGal);
    const isPinned = state.pinnedRunIds.includes(activeRec.id);
    const tierBtns = evalState.exactRuns.length > 1
      ? `<div class="facet-tier-pills" style="margin-top:6px;">` +
        evalState.exactRuns.map(er => {
          const pi = presetInfo(er.preset);
          return `<button type="button" class="facet-tier-btn${er.id === activeRec.id ? ' active' : ''}" data-pick-exact="${er.id}">${pi.short} (${er.run.metrics?.drag_n?.toFixed(0) ?? '—'} N)</button>`;
        }).join('') + `</div>`
      : '';

    matchBanner.innerHTML = `
      <div class="facet-match-banner">
        <div>
          <div class="facet-match-title">
            ${activeRec.title}
            <span class="tier-badge ${presetInfo(activeRec.preset).cls}" style="margin-left:6px;">${activeRec.presetShort}</span>
          </div>
          <div class="facet-match-kpis">
            <span>Cd <strong>${m.cd?.toFixed(4) ?? '—'}</strong></span>
            <span>Drag <strong>${m.drag_n?.toFixed(1) ?? '—'} N</strong> (${dDrag >= 0 ? '+' : ''}${dDrag.toFixed(1)} N / ${dPct >= 0 ? '+' : ''}${dPct.toFixed(1)}%)</span>
            <span>Est. Hwy <strong>${estMpg.toFixed(2)} MPG</strong></span>
            <span>Power <strong>${m.aero_power_hp?.toFixed(1) ?? '—'} HP</strong></span>
          </div>
          ${tierBtns}
        </div>
        <div class="facet-match-actions">
          <button type="button" class="${isPinned ? 'btn-secondary' : 'btn-primary'}" id="btn-facet-pin-exact">${isPinned ? '✓ Pinned in Compare' : '+ Pin to Compare'}</button>
          <button type="button" class="btn-secondary" id="btn-facet-inspect-exact">Inspect Full Run →</button>
        </div>
      </div>
    `;
    matchBanner.querySelectorAll('[data-pick-exact]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.facetSelectedRunId = btn.dataset.pickExact;
        renderFacetConfigurator(state.runs.filter(r => r.status === 'completed'));
      });
    });
    el('btn-facet-pin-exact')?.addEventListener('click', () => togglePinRun(activeRec.id));
    el('btn-facet-inspect-exact')?.addEventListener('click', () => {
      if (el('res-run-select')) el('res-run-select').value = activeRec.id;
      loadRunDetails(activeRec.id);
      renderCompletedHistoryGrid(state.runs.filter(r => r.status === 'completed'));
      switchTab('results');
    });
  } else if (evalState.uniqueCompatibleBuilds.length > 0) {
    matchBanner.innerHTML = `
      <div class="facet-match-banner subset">
        <div style="width:100%;">
          <div class="facet-match-title">Subset Match — ${evalState.uniqueCompatibleBuilds.length} Tested Build${evalState.uniqueCompatibleBuilds.length === 1 ? '' : 's'} Include Your Selection</div>
          <div class="hint" style="margin-top:2px;">Keep clicking highlighted accessories below to complete the build, or jump directly to a matching tested run:</div>
          <div class="facet-subset-list">
            ${evalState.uniqueCompatibleBuilds.slice(0, 6).map(rec => `
              <button type="button" class="facet-subset-btn" data-select-build="${rec.id}">
                ${rec.title} · ${rec.run.metrics?.drag_n?.toFixed(0) ?? '—'} N (${rec.presetShort}) →
              </button>
            `).join('')}
          </div>
        </div>
      </div>
    `;
    matchBanner.querySelectorAll('[data-select-build]').forEach(btn => {
      btn.addEventListener('click', () => {
        const rec = index.records.find(r => r.id === btn.dataset.selectBuild);
        if (!rec) return;
        state.facetStance = rec.stanceKey === 'stock' ? null : rec.stanceKey;
        state.facetPartIds = new Set(rec.modIds);
        state.facetSelectedRunId = rec.id;
        renderFacetConfigurator(state.runs.filter(r => r.status === 'completed'));
      });
    });
  } else {
    matchBanner.innerHTML = `
      <div class="facet-match-banner subset">
        <div class="facet-match-title">No completed runs match this filter tier. Switch to "All Tiers" or reset.</div>
      </div>
    `;
  }

  // 3. Render the 6 Grouped Column Boxes (incompatible options cleanly grayed out & disabled!)
  grid.innerHTML = evalState.columns.map(col => `
    <div class="facet-col">
      <div class="facet-col-head">
        <span class="facet-col-title">${col.icon} ${col.label}</span>
        <span class="facet-col-count">${col.availCount}/${col.options.length}</span>
      </div>
      <div class="facet-col-list">
        ${col.options.map(opt => `
          <button type="button"
            class="facet-opt${opt.selected ? ' selected' : ''}${!opt.available ? ' disabled' : ''}"
            data-facet-kind="${opt.kind}"
            data-facet-id="${opt.id}"
            title="${opt.fullName}${opt.available ? ` (${opt.runCount} compatible run${opt.runCount === 1 ? '' : 's'})` : ' — not tested with current selection'}"
            ${!opt.available ? 'disabled' : ''}>
            <span>${opt.label}</span>
            <span class="facet-opt-cnt">${opt.available ? opt.runCount : '—'}</span>
          </button>
        `).join('')}
      </div>
    </div>
  `).join('');

  grid.querySelectorAll('.facet-opt:not(:disabled)').forEach(btn => {
    btn.addEventListener('click', () => {
      const kind = btn.dataset.facetKind;
      const id = btn.dataset.facetId;
      state.facetSelectedRunId = null;
      if (kind === 'stance') {
        state.facetStance = (state.facetStance === id) ? null : id;
      } else {
        if (state.facetPartIds.has(id)) state.facetPartIds.delete(id);
        else state.facetPartIds.add(id);
      }
      renderFacetConfigurator(state.runs.filter(r => r.status === 'completed'));
    });
  });
}

function renderMultiCompareControls(completed) {
  const tray = el('pin-tray');
  const cntBadge = el('pin-count-badge');
  const pMap = getPartsById();
  if (!tray) return;

  const valid = new Map(completed.map(r => [r.id, r]));
  state.pinnedRunIds = state.pinnedRunIds.filter(id => valid.has(id));
  if (cntBadge) cntBadge.textContent = `${state.pinnedRunIds.length} Pinned`;

  const refId = el('multi-ref-run')?.value;
  if (!state.pinnedRunIds.length) {
    tray.innerHTML = '<span class="hint">No builds pinned yet — click <strong>+ Pin to Compare</strong> in the Column Selector above or pick a quick preset button.</span>';
  } else {
    tray.innerHTML = state.pinnedRunIds.map(id => {
      const r = valid.get(id);
      const isRef = id === refId;
      const pi = presetInfo(r.preset);
      return `
        <span class="pin-chip${isRef ? ' is-ref' : ''}">
          ${isRef ? '<span class="badge badge-cyan" style="padding:1px 5px;font-size:9.5px;">REF</span>' : ''}
          <span>${canonicalBuildTitle(r, pMap)}</span>
          <span class="tier-badge ${pi.cls}">${pi.short}</span>
          <button type="button" class="pin-chip-x" data-unpin="${id}" title="Remove from comparison">×</button>
        </span>
      `;
    }).join('');
    tray.querySelectorAll('[data-unpin]').forEach(btn => {
      btn.addEventListener('click', () => togglePinRun(btn.dataset.unpin));
    });
  }
  renderMultiComparePlots();
}

function renderMultiComparePlots() {
  const tableWrap = el('multi-table-wrap');
  if (!tableWrap) return;
  const pMap = getPartsById();
  const pinnedSet = new Set(state.pinnedRunIds);
  const runs = state.runs.filter(r => r.status === 'completed' && pinnedSet.has(r.id) && r.metrics?.cd !== undefined);
  if (!runs.length) {
    tableWrap.innerHTML = '<div class="empty-state">Pin one or more builds above to compare drag, MPG, wind noise, and component breakdown.</div>';
    for (const id of ['multi-drag-chart', 'multi-pareto-chart', 'multi-parts-chart', 'multi-acoustics-chart']) {
      if (el(id)) el(id).innerHTML = '';
    }
    return;
  }

  const refId = el('multi-ref-run')?.value || runs[runs.length - 1].id;
  const refRun = state.runs.find(r => r.id === refId) || runs[0];
  const refM = refRun.metrics || {};
  const refMpg = parseFloat(el('multi-ref-mpg')?.value || '21.0');
  const refGal100 = 100.0 / refMpg;

  // Sort by lowest total drag first!
  const sorted = [...runs].sort((a, b) => (a.metrics.drag_n || 0) - (b.metrics.drag_n || 0));

  const rows = sorted.map(r => {
    const m = r.metrics;
    const dDrag = m.drag_n - (refM.drag_n || m.drag_n);
    const dPct = (refM.drag_n ? (100.0 * dDrag / refM.drag_n) : 0);
    const dHp = m.aero_power_hp - (refM.aero_power_hp || m.aero_power_hp);
    const dGal = (m.aero_gal_per_100mi || 0) - (refM.aero_gal_per_100mi || 0);
    const estMpg = 100.0 / Math.max(0.5, refGal100 + dGal);
    const dMpg = estMpg - refMpg;
    const ac = m.acoustics || {};
    const noiseNum = ac.available ? ac.max_oaspl_dba : ac.broadband_roof_peak_db;
    const noiseLabel = ac.available ? `${ac.max_oaspl_dba} dBA` : (ac.broadband_roof_peak_db != null ? `${ac.broadband_roof_peak_db} dB (BB)` : '—');
    const whistleTxt = ac.top_whistle ? `${ac.top_whistle.frequency_hz} Hz` : '—';
    const label = canonicalBuildTitle(r, pMap);
    const pInfo = presetInfo(r.preset);
    return { run: r, label, pInfo, m, dDrag, dPct, dHp, estMpg, dMpg, noiseNum, noiseLabel, whistleTxt };
  });

  const fmtSign = (v, dec = 1) => `${v > 0 ? '+' : ''}${v.toFixed(dec)}`;
  tableWrap.innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Rank / Build</th>
          <th>Tier</th>
          <th>Cd</th>
          <th>CdA [m²]</th>
          <th>Drag [N]</th>
          <th>ΔDrag vs Ref</th>
          <th>Power [HP]</th>
          <th>Est. Hwy MPG</th>
          <th>Wind Noise</th>
          <th>Top Whistle</th>
        </tr>
      </thead>
      <tbody>
        ${rows.map((x, idx) => `
          <tr>
            <td><strong>#${idx + 1} ${x.label}</strong>${x.run.id === refRun.id ? ' <span class="badge badge-cyan">REF</span>' : ''}</td>
            <td><span class="tier-badge ${x.pInfo.cls}">${x.pInfo.short}</span></td>
            <td>${x.m.cd.toFixed(4)}</td>
            <td>${x.m.cda_m2.toFixed(3)}</td>
            <td><strong>${x.m.drag_n.toFixed(1)}</strong></td>
            <td class="${x.dDrag <= 0 ? 'kpi-good' : 'kpi-bad'}">${fmtSign(x.dDrag, 1)} N (${fmtSign(x.dPct, 1)}%)</td>
            <td>${x.m.aero_power_hp.toFixed(1)} (${fmtSign(x.dHp, 1)})</td>
            <td class="${x.dMpg >= 0 ? 'kpi-good' : 'kpi-bad'}"><strong>${x.estMpg.toFixed(2)}</strong> (${fmtSign(x.dMpg, 2)})</td>
            <td>${x.noiseLabel}</td>
            <td>${x.whistleTxt}</td>
          </tr>
        `).join('')}
      </tbody>
    </table>
  `;

  // 1. Multi-Setup Drag Force Bar Chart (sorted lowest -> highest)
  const chartNames = rows.map(x => `${x.label} [${x.pInfo.short}]`);
  Plotly.react('multi-drag-chart', [{
    type: 'bar',
    orientation: 'h',
    y: chartNames.slice().reverse(),
    x: rows.map(x => x.m.drag_n).reverse(),
    text: rows.map(x => `${x.m.drag_n.toFixed(0)} N · ${x.estMpg.toFixed(1)} MPG`).reverse(),
    textposition: 'auto',
    marker: {
      color: rows.map(x => x.run.id === refRun.id ? '#38bdf8' : (x.dDrag <= 0 ? '#22c55e' : '#f59e0b')).reverse(),
    },
  }], {
    title: { text: 'Total Aero Drag Across Pinned Builds (Lower = Better)', font: { size: 12, color: '#e2e8f0' } },
    paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
    font: { color: '#cbd5e1', size: 11 },
    margin: { l: 240, r: 20, t: 36, b: 40 },
    xaxis: { title: 'Total Drag Force [N]', gridcolor: '#1e293b' },
  }, { displayModeBar: false, responsive: true });

  // 2. Drag vs Wind Noise Pareto Scatter Plot (bottom-left = lowest drag AND quietest!)
  const noiseRows = rows.filter(x => x.noiseNum != null);
  if (noiseRows.length) {
    Plotly.react('multi-pareto-chart', [{
      type: 'scatter',
      mode: 'markers+text',
      x: noiseRows.map(x => x.m.drag_n),
      y: noiseRows.map(x => x.noiseNum),
      text: noiseRows.map((x, i) => `#${i + 1} ${x.label.slice(0, 26)}`),
      textposition: 'top center',
      marker: {
        size: 13,
        color: noiseRows.map(x => x.run.id === refRun.id ? '#38bdf8' : '#a78bfa'),
        line: { color: '#f8fafc', width: 1.5 },
      },
    }], {
      title: { text: 'Drag vs. Wind Noise Tradeoff (Bottom-Left = Best)', font: { size: 12, color: '#e2e8f0' } },
      paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
      font: { color: '#cbd5e1', size: 11 },
      margin: { l: 60, r: 20, t: 36, b: 42 },
      xaxis: { title: 'Total Drag Force [N]', gridcolor: '#1e293b' },
      yaxis: { title: 'Wind Noise [dBA or Broadband dB]', gridcolor: '#1e293b' },
    }, { displayModeBar: false, responsive: true });
  } else {
    el('multi-pareto-chart').innerHTML = '<div class="empty-state">Noise tradeoff chart populates once runs have acoustic data.</div>';
  }

  // 3. Stacked Per-Component Drag Breakdown across ALL pinned builds
  const partNames = Array.from(new Set(rows.flatMap(x => (x.m.part_breakdown || []).map(p => p.name))));
  if (partNames.length) {
    const stackTraces = partNames.map(pname => ({
      type: 'bar',
      name: shortPartName(pname),
      x: chartNames,
      y: rows.map(x => (x.m.part_breakdown || []).find(p => p.name === pname)?.drag_n || 0),
    }));
    Plotly.react('multi-parts-chart', stackTraces, {
      title: { text: 'Per-Component Drag Breakdown Across Pinned Builds [N]', font: { size: 12, color: '#e2e8f0' } },
      barmode: 'stack',
      paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
      font: { color: '#cbd5e1', size: 10.5 },
      margin: { l: 55, r: 15, t: 36, b: 85 },
      yaxis: { title: 'Drag [N]', gridcolor: '#1e293b' },
      legend: { orientation: 'h', y: -0.35 },
    }, { displayModeBar: false, responsive: true });
  }

  // 4. Multi-Run Acoustic FFT Overlay (for all pinned transient runs)
  const acRuns = rows.filter(x => x.m.acoustics?.available && x.m.acoustics.probes?.length);
  if (acRuns.length) {
    const fftTraces = acRuns.map(x => {
      const pr = x.m.acoustics.probes.find(p => p.name === 'roof_mid_rack') || x.m.acoustics.probes[0];
      return {
        x: pr.freqs_hz,
        y: pr.spl_dba,
        name: `${x.label} (${pr.oaspl_dba} dBA)`,
        mode: 'lines',
      };
    });
    Plotly.react('multi-acoustics-chart', fftTraces, {
      title: { text: 'Multi-Setup Wind Noise Spectrum Overlay (Rack Zone)', font: { size: 12, color: '#e2e8f0' } },
      paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
      font: { color: '#cbd5e1', size: 11 },
      margin: { l: 55, r: 15, t: 36, b: 42 },
      xaxis: { title: 'Frequency [Hz]', type: 'log', gridcolor: '#1e293b' },
      yaxis: { title: 'SPL [dBA]', gridcolor: '#1e293b' },
      legend: { orientation: 'h', y: -0.28 },
    }, { displayModeBar: false, responsive: true });
  } else {
    el('multi-acoustics-chart').innerHTML = '<div class="empty-state">Pin 1+ ULTIMATE / Whistle Hunter transient runs to overlay their FFT noise spectra here.</div>';
  }
}

async function loadRunDetails(runId) {
  if (!runId) return;
  const run = await api(`/api/runs/${runId}`);
  const m = run.metrics;
  if (!m || m.cd === undefined) {
    el('res-empty').classList.remove('hidden');
    el('res-content').classList.add('hidden');
    return;
  }
  el('res-empty').classList.add('hidden');
  el('res-content').classList.remove('hidden');

  const runStance = run.config?.stance || run.case_meta?.stance;
  const stanceBadge = (runStance && !isStockStance(runStance))
    ? `<span class="badge badge-cyan">${formatStanceText(runStance)}</span>`
    : '';
  const rotBadge = (m.rotating_wheels || run.case_meta?.rotating_wheels)
    ? '<span class="badge badge-ok">Spinning Wheels</span>'
    : '';
  el('res-meta-badges').innerHTML = `
    <span class="badge badge-cyan">${run.preset}</span>
    <span class="badge">${m.speed_mph} mph (${m.speed_ms} m/s)</span>
    <span class="badge">Yaw ${m.yaw_deg}°</span>
    ${stanceBadge}
    ${rotBadge}
    ${m.cell_count ? `<span class="badge">${(m.cell_count / 1e6).toFixed(2)}M cells</span>` : ''}
    <span class="badge">A_ref ${m.ref_area_m2} m²</span>
  `;

  const ac = m.acoustics || {};
  const noiseVal = ac.available
    ? `${ac.max_oaspl_dba} dBA`
    : (ac.broadband_roof_peak_db != null ? `${ac.broadband_roof_peak_db} dB` : 'N/A');
  const noiseSub = ac.available
    ? (ac.top_whistle ? `Whistle @ ${ac.top_whistle.frequency_hz} Hz` : 'No sharp whistle detected')
    : 'Broadband roof source index';

  el('res-kpis').innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Drag Coeff (Cd)</div><div class="kpi-val">${m.cd.toFixed(4)}</div><div class="kpi-sub">Lift Cl: ${m.cl.toFixed(4)}</div></div>
    <div class="kpi-card"><div class="kpi-label">Drag Area (CdA)</div><div class="kpi-val">${m.cda_m2.toFixed(3)} m²</div><div class="kpi-sub">${m.cda_ft2} ft²</div></div>
    <div class="kpi-card"><div class="kpi-label">Aero Drag Force</div><div class="kpi-val">${m.drag_n.toFixed(1)} N</div><div class="kpi-sub">${m.drag_lbf.toFixed(1)} lbf</div></div>
    <div class="kpi-card"><div class="kpi-label">Aero Power @ ${m.speed_mph}mph</div><div class="kpi-val">${m.aero_power_kw} kW</div><div class="kpi-sub">${m.aero_power_hp} HP</div></div>
    <div class="kpi-card"><div class="kpi-label">Aero Fuel Load</div><div class="kpi-val">${m.aero_gal_per_100mi}</div><div class="kpi-sub">gal / 100 mi (drag only)</div></div>
    <div class="kpi-card"><div class="kpi-label">Wind Noise Metric</div><div class="kpi-val">${noiseVal}</div><div class="kpi-sub">${noiseSub}</div></div>
  `;

  // Per-part breakdown table + bar chart
  const parts = m.part_breakdown || [];
  el('res-part-table').innerHTML = `
    <table class="data-table">
      <thead><tr><th>Component</th><th>Role</th><th>Drag [N]</th><th>Drag [lbf]</th><th>Share</th><th>ΔCd</th></tr></thead>
      <tbody>
        ${parts.map(p => `
          <tr>
            <td><strong>${p.name}</strong></td>
            <td><span class="badge ${p.role === 'base' ? 'badge-base' : 'badge-mod'}">${p.role}</span></td>
            <td>${p.drag_n.toFixed(1)}</td>
            <td>${p.drag_lbf.toFixed(1)}</td>
            <td>${p.drag_pct.toFixed(1)}%</td>
            <td>${p.cd_contribution.toFixed(4)}</td>
          </tr>`).join('')}
      </tbody>
    </table>
  `;

  Plotly.react('res-part-chart', [{
    type: 'bar',
    orientation: 'h',
    y: parts.map(p => p.name),
    x: parts.map(p => p.drag_n),
    marker: { color: parts.map(p => p.role === 'base' ? '#64748b' : '#f59e0b') },
  }], {
    paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
    font: { color: '#cbd5e1', size: 11 },
    margin: { l: 130, r: 20, t: 10, b: 32 },
    xaxis: { title: 'Drag Force [N]', gridcolor: '#1e293b' },
  }, { displayModeBar: false, responsive: true });

  // Cd/Cl convergence
  const hist = m.force_history || {};
  if (hist.time && hist.time.length) {
    Plotly.react('res-cd-chart', [
      { x: hist.time, y: hist.cd, name: 'Cd', line: { color: '#38bdf8', width: 2 } },
      { x: hist.time, y: hist.cl, name: 'Cl', line: { color: '#a78bfa', width: 1.5 } },
    ], {
      paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
      font: { color: '#cbd5e1', size: 11 },
      margin: { l: 50, r: 15, t: 15, b: 36 },
      xaxis: { title: 'Iteration / Time', gridcolor: '#1e293b' },
      yaxis: { title: 'Coefficient', gridcolor: '#1e293b' },
      legend: { orientation: 'h', y: 1.12 },
    }, { displayModeBar: false, responsive: true });
  }

  // Pressure (Wake) vs Viscous (Skin-Friction) Drag Breakdown Chart
  if (parts.length && el('res-pv-chart')) {
    Plotly.react('res-pv-chart', [
      {
        type: 'bar',
        orientation: 'h',
        name: 'Pressure / Wake Drag [N]',
        y: parts.map(p => p.name),
        x: parts.map(p => p.pressure_drag_n ?? p.drag_n),
        marker: { color: '#f97316' },
      },
      {
        type: 'bar',
        orientation: 'h',
        name: 'Viscous / Friction Drag [N]',
        y: parts.map(p => p.name),
        x: parts.map(p => p.viscous_drag_n ?? 0),
        marker: { color: '#38bdf8' },
      },
    ], {
      barmode: 'stack',
      paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
      font: { color: '#cbd5e1', size: 11 },
      margin: { l: 155, r: 15, t: 15, b: 36 },
      xaxis: { title: 'Drag Force [N] (Orange = Fixable Wake/Form Drag)', gridcolor: '#1e293b' },
      legend: { orientation: 'h', y: 1.13 },
    }, { displayModeBar: false, responsive: true });
  }

  // Highway Speed Curve (45 - 85 mph): Aero Drag [lbf] & Aero Power [HP] from solved CdA
  if (m.cda_m2 && el('res-speed-chart')) {
    const speedsMph = [45, 50, 55, 60, 65, 70, 75, 80, 85];
    const dragLbf = speedsMph.map(v => {
      const ms = v * 0.44704;
      return +(0.5 * 1.225 * ms * ms * m.cda_m2 * 0.224809).toFixed(1);
    });
    const powerHp = speedsMph.map(v => {
      const ms = v * 0.44704;
      return +(0.5 * 1.225 * ms * ms * ms * m.cda_m2 / 745.7).toFixed(1);
    });
    Plotly.react('res-speed-chart', [
      { x: speedsMph, y: powerHp, name: 'Aero Power [HP]', mode: 'lines+markers', line: { color: '#ef4444', width: 2.5 }, yaxis: 'y' },
      { x: speedsMph, y: dragLbf, name: 'Drag Force [lbf]', mode: 'lines+markers', line: { color: '#38bdf8', width: 2, dash: 'dot' }, yaxis: 'y2' },
    ], {
      paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
      font: { color: '#cbd5e1', size: 11 },
      margin: { l: 50, r: 52, t: 18, b: 36 },
      xaxis: { title: 'Highway Speed [mph]', gridcolor: '#1e293b' },
      yaxis: { title: 'Aero Power [HP]', gridcolor: '#1e293b', titlefont: { color: '#ef4444' } },
      yaxis2: { title: 'Drag Force [lbf]', overlaying: 'y', side: 'right', showgrid: false, titlefont: { color: '#38bdf8' } },
      legend: { orientation: 'h', y: 1.13 },
    }, { displayModeBar: false, responsive: true });
  }

  // Set activeResultRun BEFORE rendering diagnostics & visuals
  state.activeResultRun = run;

  // Load Solution Hunter & 9-Slice Diagnostics
  let diag = { available: false };
  try {
    diag = await api(`/api/runs/${runId}/diagnostics`);
  } catch (_) {}
  state.activeDiagnostics = diag;

  let avail3d = [];
  try {
    const s3d = await api(`/api/runs/${runId}/field3d/surfaces`);
    avail3d = s3d.surfaces || [];
  } catch (_) {}
  state.activeResultSurfaces = avail3d;

  renderSolutionHunter(run, diag);
  renderCleanVisualSquares(run, m, diag, avail3d);

  // Aeroacoustics Lab
  renderAcousticsSection(runId, ac);
}

function renderCleanVisualSquares(run, m, diag, avail3d) {
  const rg = el('res-renders-grid');
  const hero3d = el('res-3d-hero');
  const renders = m.renders || {};
  const slices = diag?.slices || {};
  const runId = run.id;

  const yKeys = ['y1_driver_outer', 'y2_driver_quarter', 'y3_centerline', 'y4_pass_quarter', 'y5_pass_outer'].filter(k => slices[k]);
  const zKeys = ['z1_roof', 'z2_windows', 'z3_doors', 'z4_wheels'].filter(k => slices[k]);

  const makeSelect = (keys, defKey) => {
    if (!keys.length) return '';
    return `<select class="slice-card-sel box-slice-sel">${keys.map(k => `<option value="${k}" ${k === defKey ? 'selected' : ''}>${slices[k].short}</option>`).join('')}</select>`;
  };

  // Exact 6 Static Slice Boxes in order: (Side then Top) × (Velocity -> Pressure -> Wind Noise)
  const boxes = [
    {
      id: 'box-side-vel',
      title: '1. Side View — Velocity |U|',
      group: 'vertical',
      field: 'u_mag',
      defaultKey: 'y3_centerline',
      keys: yKeys,
      src: slices.y3_centerline?.images?.u_mag || renders.centerline_velocity,
    },
    {
      id: 'box-top-vel',
      title: '2. Top-Down — Velocity |U|',
      group: 'horizontal',
      field: 'u_mag',
      defaultKey: 'z1_roof',
      keys: zKeys,
      src: slices.z1_roof?.images?.u_mag || renders.roof_plan_velocity,
    },
    {
      id: 'box-side-cp',
      title: '3. Side View — Pressure Cp',
      group: 'vertical',
      field: 'cp',
      defaultKey: 'y3_centerline',
      keys: yKeys,
      src: slices.y3_centerline?.images?.cp || renders.centerline_cp,
    },
    {
      id: 'box-top-cp',
      title: '4. Top-Down — Pressure Cp',
      group: 'horizontal',
      field: 'cp',
      defaultKey: 'z1_roof',
      keys: zKeys,
      src: slices.z1_roof?.images?.cp || null,
    },
    {
      id: 'box-side-noise',
      title: '5. Side View — Broadband Wind Noise',
      group: 'vertical',
      field: 'noise_db',
      defaultKey: 'y3_centerline',
      keys: yKeys,
      src: slices.y3_centerline?.images?.noise_db || renders.centerline_noise,
    },
    {
      id: 'box-top-noise',
      title: '6. Top-Down — Broadband Wind Noise',
      group: 'horizontal',
      field: 'noise_db',
      defaultKey: 'z1_roof',
      keys: zKeys,
      src: slices.z1_roof?.images?.noise_db || null,
    },
  ].filter(b => b.src);

  if (!boxes.length) {
    rg.innerHTML = '<div class="empty-state">No flow renders generated for this run.</div>';
  } else {
    rg.innerHTML = boxes.map((b, idx) => `
      <div class="render-card" data-box-idx="${idx}">
        <div class="render-img-wrap" data-box-idx="${idx}">
          <img id="${b.id}-img" src="/api/runs/${runId}/files/${b.src}" alt="${b.title}" loading="lazy" />
          <span class="render-zoom-tag">Click to Expand ⤢</span>
        </div>
        <div class="render-caption">
          <strong>${b.title}</strong>
          ${b.keys.length ? makeSelect(b.keys, b.defaultKey) : ''}
        </div>
      </div>
    `).join('');

    // Wire per-box slice dropdowns
    rg.querySelectorAll('.render-card').forEach(card => {
      const idx = parseInt(card.dataset.boxIdx, 10);
      const b = boxes[idx];
      const sliceSel = card.querySelector('.box-slice-sel');
      const imgEl = card.querySelector('img');
      sliceSel?.addEventListener('change', () => {
        const imgFile = slices[sliceSel.value]?.images?.[b.field];
        if (imgFile && imgEl) imgEl.src = `/api/runs/${runId}/files/${imgFile}`;
      });
    });

    // Click any static image -> full-screen Lightbox with slice & field controls
    const legacyItems = boxes.map(b => ({ src: `/api/runs/${runId}/files/${b.src}`, caption: b.title }));
    rg.querySelectorAll('.render-img-wrap').forEach(wrap => {
      wrap.addEventListener('click', () => {
        const idx = parseInt(wrap.dataset.boxIdx, 10);
        const b = boxes[idx];
        const curKey = wrap.closest('.render-card').querySelector('.box-slice-sel')?.value || b.defaultKey;
        if (!openSliceLightbox(b.group, curKey, b.field)) {
          openLightbox(legacyItems, idx);
        }
      });
    });
  }

  // Featured 3D Wind Tunnel card below the 6 static slice boxes (THE single entry point into 3D!)
  const surfThumb = renders.surface_cp;
  const can3d = avail3d.includes('truck_surface');
  if (hero3d) {
    if (surfThumb) {
      hero3d.innerHTML = `
        <div class="render-card render-card-3d render-card-3d-hero">
          <div class="render-img-wrap" id="box-3d-hero-wrap">
            <img src="/api/runs/${runId}/files/${surfThumb}" alt="3D Wind Tunnel" loading="lazy" />
            <span class="render-zoom-tag" style="border-color:#38bdf8;color:#7dd3fc;">${can3d ? 'Interactive 3D Wind Tunnel · Click to Spin ⟳' : '3D Surface Pressure Cp'}</span>
          </div>
          <div class="render-caption">
            <strong>7. Interactive 3D Model &amp; Wind Tunnel</strong>
            <span class="hint">Click to Spin 360° · 9-Rake Full-Height Streamers · Wake Balloons · High-Contrast Drag Map</span>
          </div>
        </div>
      `;
      el('box-3d-hero-wrap')?.addEventListener('click', () => {
        if (can3d) {
          open3DViewer(runId, run.name, { field: 'cp', showTruck: true, solidTruck: false, rakes: ['rake_v3_centerline', 'rake_h1_underbody'], cam: 'iso' });
        } else {
          openLightbox([{ src: `/api/runs/${runId}/files/${surfThumb}`, caption: '3D Surface Pressure Cp' }], 0);
        }
      });
    } else {
      hero3d.innerHTML = '';
    }
  }
}

function renderSolutionHunter(run, diag) {
  const h3dBtn = el('btn-hunter-3d');
  const hGrid = el('hunter-grid');
  const hStatus = el('hunter-status');

  hStatus.textContent = '';
  if (!diag || !diag.available) {
    h3dBtn?.classList.add('hidden');
    hGrid.innerHTML = '<div class="empty-state">Hotspot diagnostics not yet generated for this older run.</div>';
    return;
  }

  h3dBtn?.classList.remove('hidden');

  const hs = diag.solution_hunter?.hotspots || [];
  if (!hs.length) {
    hGrid.innerHTML = '<div class="empty-state">No major mod hotspots detected on this run.</div>';
  } else {
    hGrid.innerHTML = hs.map((h, idx) => `
      <div class="hunter-card ${h.kind === 'noise' ? 'noise' : ''}">
        <div class="hunter-card-top">
          <strong>#${h.rank} ${h.zone}</strong>
          <span class="badge ${h.kind === 'noise' ? 'badge-err' : 'badge-mod'}">${h.severity}</span>
        </div>
        <div class="hunter-rec">${h.recommendation}</div>
        <div class="hunter-foot">
          <span>XYZ: (${h.pos[0]}, ${h.pos[1]}, ${h.pos[2]}) m</span>
          <button type="button" class="btn-xs btn-focus-hs" data-idx="${idx}">Focus in 3D →</button>
        </div>
      </div>
    `).join('');

    hGrid.querySelectorAll('.btn-focus-hs').forEach(btn => {
      btn.addEventListener('click', () => {
        const h = hs[parseInt(btn.dataset.idx, 10)];
        open3DViewer(run.id, run.name, {
          field: h.kind === 'noise' ? 'noise_db' : 'drag_density',
          showTruck: true,
          solidTruck: false,
          showWake: true,
          showHotspots: true,
          rakes: ['rake_v3_centerline', 'rake_h3_rack_gaps'],
          focusPos: h.pos,
        });
      });
    });
  }
}

function renderAcousticsSection(runId, ac) {
  const badge = el('acoustics-summary-badge');
  const wBox = el('acoustics-whistles');
  const plotsBox = el('res-acoustics-plots');
  const aGrid = el('acoustics-audio-grid');

  if (!ac || !ac.available) {
    badge.textContent = 'Steady RANS (Broadband Map Only)';
    badge.className = 'badge';
    if (plotsBox) plotsBox.classList.add('hidden');
    const whistleRuns = state.runs.filter(r => r.status === 'completed' && r.metrics?.acoustics?.available);
    const jumpHtml = whistleRuns.length
      ? `<div style="margin-top:8px;display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
          <span class="hint">Completed Whistle Hunter runs ready to inspect:</span>
          ${whistleRuns.map(wr => {
            const wac = wr.metrics.acoustics;
            const wt = wac.top_whistle ? ` · ${wac.top_whistle.frequency_hz} Hz` : '';
            return `<button type="button" class="btn-primary btn-jump-whistle" data-id="${wr.id}">Open: ${wr.name} (${wac.max_oaspl_dba} dBA${wt}) →</button>`;
          }).join('')}
        </div>`
      : '';
    wBox.innerHTML = `<div class="tiny-help">This run used a steady RANS preset (fast drag &amp; broadband noise map). Select a <strong>Whistle Hunter</strong> run for transient FFT spectra, tonal whistle frequencies (Hz), and listenable <code>.wav</code> audio previews.</div>${jumpHtml}`;
    wBox.querySelectorAll('.btn-jump-whistle').forEach(btn => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.id;
        if (el('res-run-select')) el('res-run-select').value = id;
        loadRunDetails(id);
        renderCompletedHistoryGrid(state.runs.filter(r => r.status === 'completed'));
      });
    });
    Plotly.purge('res-acoustics-fft');
    Plotly.purge('res-acoustics-oct');
    aGrid.innerHTML = '';
    return;
  }

  if (plotsBox) plotsBox.classList.remove('hidden');

  badge.textContent = `Transient IDDES · Fs ${ac.sample_rate_hz} Hz (Nyquist ${ac.nyquist_hz} Hz) · Peak ${ac.max_oaspl_dba} dBA`;
  badge.className = 'badge badge-ok';

  // Whistle pills
  const allW = [];
  for (const pr of ac.probes) {
    for (const w of (pr.whistles || [])) allW.push({ ...w, probe: pr.label });
  }
  wBox.innerHTML = allW.length
    ? allW.map(w => `<div class="whistle-pill"><strong>Whistle @ ${w.frequency_hz} Hz</strong> (+${w.prominence_db} dB above floor, ${w.level_db} dB) · ${w.probe} · Est. feature ~${w.est_strouhal_feature_mm} mm</div>`).join('')
    : '<span class="badge badge-ok">No strong tonal whistles detected above broadband floor</span>';

  // FFT / Welch SPL (dBA) spectra across all probes
  const fftTraces = ac.probes.map(pr => ({
    x: pr.freqs_hz,
    y: pr.spl_dba,
    name: `${pr.name} (${pr.oaspl_dba} dBA)`,
    mode: 'lines',
  }));
  Plotly.react('res-acoustics-fft', fftTraces, {
    title: { text: 'Narrowband Wind Noise Spectrum (A-Weighted SPL)', font: { size: 12, color: '#e2e8f0' } },
    paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
    font: { color: '#cbd5e1', size: 11 },
    margin: { l: 55, r: 15, t: 36, b: 40 },
    xaxis: { title: 'Frequency [Hz]', type: 'log', gridcolor: '#1e293b' },
    yaxis: { title: 'SPL [dBA re 20 µPa]', gridcolor: '#1e293b' },
    legend: { orientation: 'h', y: -0.25 },
  }, { displayModeBar: false, responsive: true });

  // 1/3-octave band bar chart for top 2 probes
  const octTraces = ac.probes.slice(0, 3).map(pr => ({
    type: 'bar',
    name: pr.name,
    x: pr.third_octave.map(b => `${b.fc_hz}`),
    y: pr.third_octave.map(b => b.spl_db),
  }));
  Plotly.react('res-acoustics-oct', octTraces, {
    title: { text: '1/3-Octave Band SPL [dB]', font: { size: 12, color: '#e2e8f0' } },
    barmode: 'group',
    paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
    font: { color: '#cbd5e1', size: 11 },
    margin: { l: 55, r: 15, t: 36, b: 40 },
    xaxis: { title: 'Center Frequency [Hz]', gridcolor: '#1e293b' },
    yaxis: { title: 'Band SPL [dB]', gridcolor: '#1e293b' },
    legend: { orientation: 'h', y: -0.25 },
  }, { displayModeBar: false, responsive: true });

  // Audio player cards
  aGrid.innerHTML = ac.probes.map(pr => `
    <div class="audio-card">
      <div><strong>${pr.label}</strong></div>
      <div class="part-meta">OASPL: ${pr.oaspl_db} dB · ${pr.oaspl_dba} dBA · p_rms: ${pr.p_rms_pa} Pa</div>
      ${pr.wav_file ? `<audio controls src="/api/runs/${runId}/files/${pr.wav_file}"></audio>` : '<div class="tiny-help">Audio unavailable</div>'}
    </div>
  `).join('');
}

// ---------- A/B Compare Tab ----------
async function runCompare() {
  const baseId = el('cmp-base').value;
  const modId = el('cmp-mod').value;
  const mpg = parseFloat(el('cmp-mpg').value || '21.0');
  if (!baseId || !modId) return;

  const data = await api(`/api/compare?baseline_id=${baseId}&mod_id=${modId}&baseline_mpg=${mpg}`);
  el('cmp-output').classList.remove('hidden');

  const d = data.deltas;
  const sign = (v) => (v > 0 ? `+${v}` : `${v}`);
  const dragCls = d.drag_n <= 0 ? 'kpi-good' : 'kpi-bad';
  const mpgCls = d.delta_mpg >= 0 ? 'kpi-good' : 'kpi-bad';
  const noiseDelta = d.oaspl_dba != null ? `${sign(d.oaspl_dba)} dBA` : (d.broadband_roof_peak_db != null ? `${sign(d.broadband_roof_peak_db)} dB` : 'N/A');
  const noiseVal = d.oaspl_dba ?? d.broadband_roof_peak_db ?? 0;
  const noiseCls = noiseVal <= 0 ? 'kpi-good' : 'kpi-bad';

  el('cmp-kpis').innerHTML = `
    <div class="kpi-card"><div class="kpi-label">ΔCd (Mod − Base)</div><div class="kpi-val ${dragCls}">${sign(d.cd)}</div><div class="kpi-sub">ΔCdA: ${sign(d.cda_m2)} m²</div></div>
    <div class="kpi-card"><div class="kpi-label">ΔDrag Force</div><div class="kpi-val ${dragCls}">${sign(d.drag_n)} N</div><div class="kpi-sub">${sign(d.drag_lbf)} lbf (${sign(d.drag_pct)}%)</div></div>
    <div class="kpi-card"><div class="kpi-label">ΔAero Power</div><div class="kpi-val ${dragCls}">${sign(d.aero_power_hp)} HP</div><div class="kpi-sub">${sign(d.aero_power_kw)} kW</div></div>
    <div class="kpi-card"><div class="kpi-label">Est. Highway MPG</div><div class="kpi-val ${mpgCls}">${d.est_mod_mpg} MPG</div><div class="kpi-sub">${sign(d.delta_mpg)} MPG vs ${d.baseline_mpg}</div></div>
    <div class="kpi-card"><div class="kpi-label">ΔWind Noise</div><div class="kpi-val ${noiseCls}">${noiseDelta}</div><div class="kpi-sub">Negative = quieter</div></div>
  `;

  // Per-part bar comparison
  const bp = data.baseline.metrics.part_breakdown || [];
  const mp = data.mod.metrics.part_breakdown || [];
  const names = Array.from(new Set([...bp.map(x => x.name), ...mp.map(x => x.name)]));
  Plotly.react('cmp-parts-chart', [
    { type: 'bar', name: `Base: ${data.baseline.name}`, x: names, y: names.map(n => bp.find(x => x.name === n)?.drag_n || 0), marker: { color: '#64748b' } },
    { type: 'bar', name: `Mod: ${data.mod.name}`, x: names, y: names.map(n => mp.find(x => x.name === n)?.drag_n || 0), marker: { color: '#38bdf8' } },
  ], {
    barmode: 'group',
    paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
    font: { color: '#cbd5e1', size: 11 },
    margin: { l: 55, r: 15, t: 15, b: 60 },
    yaxis: { title: 'Drag [N]', gridcolor: '#1e293b' },
    legend: { orientation: 'h', y: 1.15 },
  }, { displayModeBar: false, responsive: true });

  // Acoustics overlay
  const ab = data.baseline.metrics.acoustics;
  const am = data.mod.metrics.acoustics;
  if (ab?.available && am?.available) {
    const pb = ab.probes[0];
    const pm = am.probes[0];
    Plotly.react('cmp-acoustics-chart', [
      { x: pb.freqs_hz, y: pb.spl_dba, name: `Base (${pb.oaspl_dba} dBA)`, line: { color: '#94a3b8' } },
      { x: pm.freqs_hz, y: pm.spl_dba, name: `Mod (${pm.oaspl_dba} dBA)`, line: { color: '#f43f5e' } },
    ], {
      paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
      font: { color: '#cbd5e1', size: 11 },
      margin: { l: 55, r: 15, t: 15, b: 40 },
      xaxis: { title: 'Frequency [Hz]', type: 'log', gridcolor: '#1e293b' },
      yaxis: { title: 'SPL [dBA]', gridcolor: '#1e293b' },
      legend: { orientation: 'h', y: 1.15 },
    }, { displayModeBar: false, responsive: true });
  } else {
    el('cmp-acoustics-chart').innerHTML = '<div class="empty-state">Overlay available when both runs are Whistle Hunter transient acoustic runs.</div>';
  }

  // Side-by-side centerline velocity + noise + surface Cp maps (all click-to-zoom + Spin in 3D!)
  const cmpItems = [];
  const cmpCards = [];
  for (const key of ['centerline_velocity', 'centerline_noise', 'surface_cp']) {
    const fb = data.baseline.metrics.renders?.[key];
    const fm = data.mod.metrics.renders?.[key];
    if (fb && fm) {
      const idxB = cmpItems.length;
      cmpItems.push({ src: `/api/runs/${baseId}/files/${fb}`, caption: `Baseline: ${data.baseline.name} (${key})` });
      const idxM = cmpItems.length;
      cmpItems.push({ src: `/api/runs/${modId}/files/${fm}`, caption: `Mod: ${data.mod.name} (${key})` });
      cmpCards.push(`
        <div class="render-card">
          <div class="render-img-wrap cmp-zoom" data-idx="${idxB}">
            <img src="/api/runs/${baseId}/files/${fb}" />
            <span class="render-zoom-tag">Click to Zoom ⤢</span>
          </div>
          <div class="render-caption">
            <span>Baseline: ${data.baseline.name} (${key})</span>
            <button type="button" class="btn-xs cmp-spin3d" data-run="${baseId}" data-name="${data.baseline.name}" data-key="${key}">Spin in 3D ⟳</button>
          </div>
        </div>
        <div class="render-card">
          <div class="render-img-wrap cmp-zoom" data-idx="${idxM}">
            <img src="/api/runs/${modId}/files/${fm}" />
            <span class="render-zoom-tag">Click to Zoom ⤢</span>
          </div>
          <div class="render-caption">
            <span>Mod: ${data.mod.name} (${key})</span>
            <button type="button" class="btn-xs cmp-spin3d" data-run="${modId}" data-name="${data.mod.name}" data-key="${key}">Spin in 3D ⟳</button>
          </div>
        </div>
      `);
    }
  }
  const cmpHost = el('cmp-renders');
  cmpHost.innerHTML = cmpCards.join('') || '<div class="empty-state">No matching renders available.</div>';
  cmpHost.querySelectorAll('.cmp-zoom').forEach(w => {
    w.addEventListener('click', () => openLightbox(cmpItems, parseInt(w.dataset.idx, 10)));
  });
  cmpHost.querySelectorAll('.cmp-spin3d').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const key = btn.dataset.key;
      const opts = key === 'surface_cp'
        ? { field: 'cp', showTruck: true, solidTruck: false, showY0: false, cam: 'iso' }
        : key === 'centerline_noise'
          ? { field: 'noise_db', showTruck: true, solidTruck: true, showY0: true, cam: 'iso' }
          : { field: 'u_mag', showTruck: true, solidTruck: true, showY0: true, cam: 'side' };
      open3DViewer(btn.dataset.run, btn.dataset.name, opts);
    });
  });
}

// ---------- Tab 5: Aircraft-Style Weight & Balance / Tip-Over Stability ----------
async function loadSavedWeights() {
  try {
    state.weightOverrides = await api('/api/stability/weights');
  } catch (_) {}
}

function getWbPayloadCfg() {
  return {
    curb_weight_lbs: parseFloat(el('wb-curb')?.value || '4480') || 4480,
    driver_lbs: parseFloat(el('wb-driver')?.value || '0') || 0,
    front_pass_lbs: parseFloat(el('wb-fpass')?.value || '0') || 0,
    rear_pass_lbs: parseFloat(el('wb-rpass')?.value || '0') || 0,
    bed_cargo_lbs: parseFloat(el('wb-bed-cargo')?.value || '0') || 0,
    roof_cargo_lbs: parseFloat(el('wb-roof-cargo')?.value || '0') || 0,
    corner_g: parseFloat(el('wb-corner-g')?.value || '0.35') || 0.35,
  };
}

async function refreshStabilityAnalysis() {
  if (!state.selectedPartIds.size) return;
  const stBadge = el('wb-stance-badge');
  if (stBadge) stBadge.textContent = formatStanceText(state.stance);
  try {
    const res = await api('/api/stability/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        part_ids: Array.from(state.selectedPartIds),
        part_offsets: activeOffsetsPayload(),
        stance: normalizeStanceClient(state.stance),
        weight_overrides: state.weightOverrides,
        payload_cfg: getWbPayloadCfg(),
        run_id: el('wb-cfd-run')?.value || null,
      }),
    });
    state.lastStability = res;
    renderStabilityResults(res);
  } catch (err) {
    const warn = el('wb-warnings');
    if (warn) {
      warn.classList.remove('hidden');
      warn.innerHTML = `<div class="wb-warn-pill">Weight &amp; Balance backend will activate as soon as the active baseline CFD run finishes and the server restarts. (${err.message})</div>`;
    }
  }
}

function renderStabilityResults(res) {
  const s = res.summary;
  const warnEl = el('wb-warnings');
  if (warnEl) {
    if (res.warnings?.length) {
      warnEl.classList.remove('hidden');
      warnEl.innerHTML = res.warnings.map(w => `<div class="wb-warn-pill ${w.level === 'danger' ? 'danger' : ''}">${w.level === 'danger' ? '⚠ ' : '⚡ '}${w.msg}</div>`).join('');
    } else {
      warnEl.classList.add('hidden');
      warnEl.innerHTML = '';
    }
  }

  // Hero KPIs
  const dCgSign = s.delta_cg_height_in >= 0 ? '+' : '';
  const dTipSign = s.delta_tip_dyn_deg >= 0 ? '+' : '';
  const latStr = Math.abs(s.cg_lat_in) < 0.05 ? 'Centered' : `${Math.abs(s.cg_lat_in).toFixed(1)}" ${s.cg_lat_in < 0 ? 'Drv' : 'Pass'}`;
  const cornerG = s.corner_g ?? (parseFloat(el('wb-corner-g')?.value || '0.35') || 0.35);
  const rollGradTxt = s.roll_gradient_deg_per_g != null
    ? ` · Body Roll ${s.roll_gradient_deg_per_g}°/g (stock ${s.stock_roll_gradient_deg_per_g}°/g)`
    : '';
  const curveRollTxt = s.roll_angle_curve_deg != null ? ` · Lean ${s.roll_angle_curve_deg}°` : '';
  el('wb-kpis').innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Gross Loaded Weight</div>
      <div class="kpi-val ${s.gvwr_pct > 100 ? 'kpi-bad' : ''}">${Math.round(s.total_weight_lbs).toLocaleString()} lbs</div>
      <div class="kpi-sub">${s.gvwr_pct}% GVWR · ${Math.round(s.payload_remaining_lbs)} lbs margin</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">3D CG Height (Z)</div>
      <div class="kpi-val">${s.cg_height_in.toFixed(1)}"</div>
      <div class="kpi-sub">${dCgSign}${s.delta_cg_height_in.toFixed(2)}" vs stock · L/R: ${latStr}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Static Stability (SSF)</div>
      <div class="kpi-val ${s.ssf < 1.12 ? 'kpi-bad' : 'kpi-good'}">${s.ssf.toFixed(3)}</div>
      <div class="kpi-sub">Stock ${s.stock_ssf.toFixed(3)} · Max corner ${s.max_corner_g.toFixed(2)} g</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Trail Tip-Over Angle</div>
      <div class="kpi-val ${s.min_tip_dyn_deg < 38 ? 'kpi-bad' : 'kpi-good'}">${s.min_tip_dyn_deg.toFixed(1)}°</div>
      <div class="kpi-sub">${dTipSign}${s.delta_tip_dyn_deg.toFixed(1)}° vs stock · Drv ${s.tip_drv_dyn_deg}° / Pass ${s.tip_pass_dyn_deg}°</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">70 mph Straight Gust</div>
      <div class="kpi-val">${s.gust_tip_70_straight_mph} mph</div>
      <div class="kpi-sub">50% unload @ ${s.gust_warn_70_straight_mph} mph · 50mph gust = ${s.side_force_70mph_50gust_lbf} lbf</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">70 mph Curve (${cornerG.toFixed(2)}g) Gust</div>
      <div class="kpi-val ${s.gust_tip_70_curve_mph < 55 ? 'kpi-bad' : ''}">${s.gust_tip_70_curve_mph} mph</div>
      <div class="kpi-sub">75% warn @ ${s.gust_warn_70_curve_mph} mph${curveRollTxt} · Sail ${s.side_area_ft2} ft²</div>
    </div>
  `;

  // Balance bars
  el('wb-sail-meta').textContent = `Side Sail Area: ${s.side_area_ft2} ft² (${s.side_area_m2} m²) · Wind CP: ${s.side_cp_height_in}" · Roof Load: ${Math.round(s.roof_load_lbs)} lbs${rollGradTxt}`;
  el('wb-balance-bars').innerHTML = `
    <div class="wb-bar-card">
      <div class="wb-bar-labels">
        <span>Front Axle: ${Math.round(s.front_axle_lbs).toLocaleString()} lbs (${s.front_pct}%)</span>
        <span>Rear Axle: ${Math.round(s.rear_axle_lbs).toLocaleString()} lbs (${s.rear_pct}%)</span>
      </div>
      <div class="wb-bar-track">
        <div class="wb-bar-fill-a" style="width:${s.front_pct}%"></div>
        <div class="wb-bar-fill-b" style="width:${s.rear_pct}%"></div>
      </div>
      <div class="hint" style="margin-top:5px;">GAWR Limits: Front 3,197 lbs · Rear 3,263 lbs · CG Station ${s.cg_station_in.toFixed(1)}" aft of front axle</div>
    </div>
    <div class="wb-bar-card">
      <div class="wb-bar-labels">
        <span>Driver Side (L): ${Math.round(s.drv_side_lbs).toLocaleString()} lbs (${s.drv_pct}%)</span>
        <span>Pass Side (R): ${Math.round(s.pass_side_lbs).toLocaleString()} lbs (${s.pass_pct}%)</span>
      </div>
      <div class="wb-bar-track">
        <div class="wb-bar-fill-a" style="width:${s.drv_pct}%"></div>
        <div class="wb-bar-fill-b" style="width:${s.pass_pct}%"></div>
      </div>
      <div class="hint" style="margin-top:5px;">Effective Track: ${s.track_in.toFixed(1)}" · Lateral CG: ${latStr}</div>
    </div>
  `;

  // Editable mounted accessories weight table
  const tbl = el('wb-items-table');
  const editableItems = (res.items || []).filter(it => it.editable);
  if (!editableItems.length) {
    tbl.innerHTML = '<div class="empty-state" style="padding:14px;">Stock truck only — mount accessories in the Garage tab to edit their weights &amp; 3D CG impact.</div>';
  } else {
    tbl.innerHTML = editableItems.map(it => {
      const zIn = (it.z_m * 39.37).toFixed(1);
      const yIn = (it.y_m * 39.37).toFixed(1);
      const sideTag = Math.abs(it.y_m) < 0.03 ? 'Center' : (it.y_m < 0 ? `${Math.abs(parseFloat(yIn)).toFixed(0)}" Drv` : `${Math.abs(parseFloat(yIn)).toFixed(0)}" Pass`);
      return `
        <div class="wb-item-row">
          <div>
            <div class="wb-item-name">${it.name}${it.is_roof_load ? ' <span class="badge badge-mod">Roof</span>' : ''}</div>
            <div class="wb-item-arm">CG Height: ${zIn}" · Lateral: ${sideTag}</div>
          </div>
          <input type="number" class="wb-part-w" data-id="${it.id}" value="${it.weight_lbs}" min="0" max="1200" step="1" title="Weight in lbs" />
        </div>
      `;
    }).join('');
    tbl.querySelectorAll('.wb-part-w').forEach(inp => {
      inp.addEventListener('change', () => {
        state.weightOverrides[inp.dataset.id] = Math.max(0, parseFloat(inp.value || '0') || 0);
        refreshStabilityAnalysis();
      });
    });
  }

  // 1. Aircraft-Style W&B Envelope Chart
  const env = res.wb_envelope;
  const polyX = [...env.min_station_in, ...env.max_station_in.slice().reverse(), env.min_station_in[0]];
  const polyY = [...env.weights_lbs, ...env.weights_lbs.slice().reverse(), env.weights_lbs[0]];
  Plotly.react('wb-envelope-chart', [
    {
      x: polyX, y: polyY,
      fill: 'toself',
      fillcolor: 'rgba(34, 197, 94, 0.13)',
      line: { color: '#22c55e', width: 2 },
      name: 'Safe Legal Envelope (GVWR & Axle GAWR)',
      mode: 'lines',
    },
    {
      x: [env.stock_point.station_in, env.loaded_point.station_in],
      y: [env.stock_point.weight_lbs, env.loaded_point.weight_lbs],
      mode: 'lines+markers+text',
      line: { color: '#38bdf8', width: 2.5, dash: 'dot' },
      marker: { size: [11, 14], color: ['#94a3b8', s.gvwr_pct > 100 ? '#f43f5e' : '#38bdf8'], line: { color: '#f8fafc', width: 2 } },
      text: ['Stock Empty', 'Current Build'],
      textposition: ['bottom center', 'top center'],
      name: 'CG Shift Vector',
    },
  ], {
    paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
    font: { color: '#cbd5e1', size: 11 },
    margin: { l: 62, r: 22, t: 18, b: 44 },
    xaxis: { title: 'CG Station [inches aft of Front Axle] (Left = Nose Heavy · Right = Tail Heavy)', gridcolor: '#1e293b', range: [36, 92] },
    yaxis: { title: 'Total Gross Vehicle Weight [lbs]', gridcolor: '#1e293b', range: [4100, Math.max(6300, s.total_weight_lbs + 250)] },
    legend: { orientation: 'h', y: 1.13 },
  }, { displayModeBar: false, responsive: true });

  // 2 & 3. Crosswind Gust Rollover Envelopes (Straight 0.0g & Curve 0.35g)
  const cw = res.crosswind_envelope;
  const colorscale = [
    [0.0, '#0f2922'],
    [0.35, '#15803d'],
    [0.55, '#ca8a04'],
    [0.78, '#ea580c'],
    [1.0, '#dc2626'],
  ];
  const makeGustPlot = (divId, zGrid, subtitle) => {
    Plotly.react(divId, [{
      type: 'contour',
      x: cw.speeds_mph,
      y: cw.gusts_mph,
      z: zGrid,
      zmin: 0,
      zmax: 110,
      colorscale,
      contours: {
        coloring: 'heatmap',
        showlabels: true,
        start: 25,
        end: 100,
        size: 25,
        labelfont: { size: 11, color: '#ffffff' },
      },
      colorbar: { title: 'Unload %', thickness: 12, tickfont: { size: 10 } },
      hovertemplate: 'Speed: %{x} mph<br>Crosswind Gust: %{y} mph<br>Windward Tire Unload: %{z:.1f}%<extra></extra>',
    }], {
      title: { text: subtitle, font: { size: 11.5, color: '#cbd5e1' } },
      paper_bgcolor: '#131926', plot_bgcolor: '#0d1117',
      font: { color: '#cbd5e1', size: 11 },
      margin: { l: 55, r: 50, t: 32, b: 44 },
      xaxis: { title: 'Truck Highway Speed [mph]', gridcolor: '#1e293b' },
      yaxis: { title: 'Perpendicular Crosswind Gust [mph]', gridcolor: '#1e293b' },
    }, { displayModeBar: false, responsive: true });
  };

  makeGustPlot('wb-gust-straight-chart', cw.unloading_straight_pct, 'Straight Highway (0.0 g) — 100% = Windward Wheel Lift');
  makeGustPlot('wb-gust-curve-chart', cw.unloading_curve_035g_pct, `Highway Curve / Swerve (${cornerG.toFixed(2)} g) + Crosswind Gust`);
}

// ---------- Event Listeners & Navigation ----------
function switchTab(tabName) {
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tabName));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === `tab-${tabName}`));
  if (tabName === 'stability') {
    refreshStabilityAnalysis();
  }
}

function bindEvents() {
  document.querySelectorAll('.nav-btn').forEach(btn => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  // Auto-inspect Rhino .3dm layers on file select
  el('part-file').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    const box = el('rhino-layers-box');
    const list = el('rhino-layers-list');
    if (!file) { box.classList.add('hidden'); return; }
    if (!el('part-name').value) {
      el('part-name').value = file.name.replace(/\.[^/.]+$/, '').replace(/[_-]+/g, ' ');
    }
    if (file.name.toLowerCase().endsWith('.3dm')) {
      box.classList.remove('hidden');
      list.innerHTML = '<span class="hint">Inspecting Rhino layers...</span>';
      try {
        const fd = new FormData();
        fd.append('file', file);
        const info = await api('/api/parts/inspect-3dm', { method: 'POST', body: fd });
        list.innerHTML = info.layers.map(l => `
          <label><input type="checkbox" class="rhino-layer-chk" value="${l.name}" checked /> ${l.name} (${l.object_count})</label>
        `).join('');
      } catch (err) {
        list.innerHTML = `<span class="status-msg err">${err.message}</span>`;
      }
    } else {
      box.classList.add('hidden');
    }
  });

  el('btn-layers-all').addEventListener('click', () => {
    const chks = Array.from(document.querySelectorAll('.rhino-layer-chk'));
    const allChecked = chks.every(c => c.checked);
    chks.forEach(c => { c.checked = !allChecked; });
  });

  // Upload part
  el('upload-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const file = el('part-file').files?.[0];
    if (!file) return;
    const status = el('upload-status');
    status.className = 'status-msg';
    status.textContent = 'Uploading & processing geometry...';
    el('btn-upload').disabled = true;

    try {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('name', el('part-name').value);
      fd.append('role', el('part-role').value);
      fd.append('category', el('part-category').value);
      fd.append('notes', el('part-notes').value);
      if (file.name.toLowerCase().endsWith('.3dm')) {
        const selLayers = Array.from(document.querySelectorAll('.rhino-layer-chk:checked')).map(c => c.value);
        fd.append('layers_json', JSON.stringify(selLayers));
      }
      const res = await api('/api/parts', { method: 'POST', body: fd });
      state.selectedPartIds.add(res.part.id);
      status.textContent = `Uploaded "${res.part.name}" (${(res.part.stats.triangles / 1000).toFixed(1)}k tris)`;
      el('upload-form').reset();
      el('rhino-layers-box').classList.add('hidden');
      await loadTransform();
      await loadParts(false);
    } catch (err) {
      status.className = 'status-msg err';
      status.textContent = err.message;
    } finally {
      el('btn-upload').disabled = false;
    }
  });

  // Base transform controls
  async function applyTransform() {
    const unit = el('tf-unit').value;
    const payload = {
      unit_label: unit,
      unit_scale: unit === 'custom' ? parseFloat(el('tf-scale').value) : null,
      target_length_m: el('tf-target-len').value ? parseFloat(el('tf-target-len').value) : null,
      yaw_deg: parseFloat(el('tf-yaw').value || '0'),
      ground_clip_m: parseFloat(el('tf-clip').value || '0.008'),
      center_y: true,
      shift_x_nose_to_zero: true,
    };
    const tf = await api('/api/base-transform', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    state.baseTransform = tf;
    el('tf-scale').value = tf.unit_scale;
    el('tf-unit').value = tf.unit_label;
    el('tf-target-len').value = '';
    await loadParts(false);
  }

  el('btn-apply-tf').addEventListener('click', applyTransform);
  el('btn-rot-90').addEventListener('click', () => {
    el('tf-yaw').value = (parseFloat(el('tf-yaw').value || '0') + 90) % 360;
    applyTransform();
  });
  el('btn-rot-180').addEventListener('click', () => {
    el('tf-yaw').value = (parseFloat(el('tf-yaw').value || '0') + 180) % 360;
    applyTransform();
  });

  // Viewport camera & probe toggle
  el('chk-probes').addEventListener('change', renderProbeMarkers);
  el('btn-cam-iso').addEventListener('click', () => setCameraView('iso'));
  el('btn-cam-side').addEventListener('click', () => setCameraView('side'));
  el('btn-cam-top').addEventListener('click', () => setCameraView('top'));
  el('btn-cam-front').addEventListener('click', () => setCameraView('front'));

  // Pop-Out Accessories & Stance Configurator Modal
  el('btn-open-acc-modal')?.addEventListener('click', () => openAccModal());
  el('btn-open-stance-tab')?.addEventListener('click', () => openAccModal('stance'));
  el('btn-reset-stock-quick')?.addEventListener('click', resetBuildToStock);
  el('btn-acc-reset-stock')?.addEventListener('click', resetBuildToStock);
  el('btn-acc-close')?.addEventListener('click', closeAccModal);
  el('btn-acc-apply-close')?.addEventListener('click', closeAccModal);
  el('acc-modal')?.addEventListener('click', (e) => {
    if (e.target === el('acc-modal')) closeAccModal();
  });
  el('acc-search')?.addEventListener('input', (e) => {
    state.accModalSearch = e.target.value || '';
    renderAccModal();
  });

  // Saved Setups controls
  el('setup-select').addEventListener('change', updateSetupDescription);
  el('btn-load-setup').addEventListener('click', () => applySavedSetup(el('setup-select').value));
  el('btn-del-setup').addEventListener('click', async () => {
    const id = el('setup-select').value;
    if (!id || !confirm('Delete this saved setup?')) return;
    await api(`/api/setups/${id}`, { method: 'DELETE' });
    await loadSavedSetups();
  });
  el('btn-save-setup').addEventListener('click', async () => {
    const name = el('setup-new-name').value.trim();
    if (!name) return;
    const stDesc = isStockStance(state.stance) ? '' : ` · ${formatStanceText(state.stance)}`;
    const saved = await api('/api/setups', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name,
        description: `${state.selectedPartIds.size} active parts${stDesc}`,
        part_ids: Array.from(state.selectedPartIds),
        part_offsets: activeOffsetsPayload(),
        stance: normalizeStanceClient(state.stance),
      }),
    });
    el('setup-new-name').value = '';
    await loadSavedSetups();
    el('setup-select').value = saved.id;
    updateSetupDescription();
  });

  // Runner form
  el('run-preset').addEventListener('change', updatePresetDescription);
  el('run-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const msg = el('run-launch-msg');
    msg.className = 'status-msg';
    if (!state.selectedPartIds.size) {
      msg.className = 'status-msg err';
      msg.textContent = 'Select at least one truck/mod part in the Garage tab first.';
      return;
    }
    const payload = {
      name: el('run-name').value,
      description: el('run-desc').value,
      preset: el('run-preset').value,
      part_ids: Array.from(state.selectedPartIds),
      part_offsets: activeOffsetsPayload(),
      stance: normalizeStanceClient(state.stance),
      speed_mph: parseFloat(el('run-speed').value),
      yaw_deg: parseFloat(el('run-yaw').value),
      n_cores: parseInt(el('run-cores').value, 10),
      rotating_wheels: Boolean(el('run-rotating-wheels')?.checked),
    };
    if (el('run-rans-iters').value) payload.rans_iters = parseInt(el('run-rans-iters').value, 10);
    if (el('run-end-time').value) payload.end_time = parseFloat(el('run-end-time').value);
    if (el('run-dt').value) payload.delta_t = parseFloat(el('run-dt').value);

    try {
      const run = await api('/api/runs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      state.activeLogRunId = run.id;
      msg.textContent = `Queued run "${run.name}" (${run.id})`;
      el('run-name').value = '';
      await loadRuns();
      refreshLiveTelemetry();
    } catch (err) {
      msg.className = 'status-msg err';
      msg.textContent = err.message;
    }
  });

  el('btn-refresh-runs').addEventListener('click', () => { loadRuns(); refreshLiveTelemetry(); });

  // Tab 5: Weight & Balance / Tip-Over controls
  for (const id of ['wb-curb', 'wb-driver', 'wb-fpass', 'wb-rpass', 'wb-bed-cargo', 'wb-roof-cargo', 'wb-cfd-run', 'wb-corner-g']) {
    el(id)?.addEventListener('change', refreshStabilityAnalysis);
  }
  el('btn-wb-recalc')?.addEventListener('click', refreshStabilityAnalysis);
  el('btn-wb-save-weights')?.addEventListener('click', async () => {
    const msg = el('wb-save-msg');
    try {
      await api('/api/stability/weights', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(state.weightOverrides),
      });
      if (msg) {
        msg.className = 'status-msg';
        msg.textContent = 'Saved custom accessory weights to server.';
      }
    } catch (err) {
      if (msg) {
        msg.className = 'status-msg err';
        msg.textContent = err.message;
      }
    }
  });
  el('btn-goto-results')?.addEventListener('click', () => switchTab('results'));
  el('res-run-select').addEventListener('change', (e) => {
    loadRunDetails(e.target.value);
    renderCompletedHistoryGrid(state.runs.filter(r => r.status === 'completed'));
  });
  el('btn-run-compare').addEventListener('click', runCompare);

  // Batch Experiment Queue & Multi-Compare controls
  el('btn-batch-all')?.addEventListener('click', () => {
    document.querySelectorAll('.batch-setup-chk').forEach(c => { c.checked = true; });
  });
  el('btn-batch-none')?.addEventListener('click', () => {
    document.querySelectorAll('.batch-setup-chk').forEach(c => { c.checked = false; });
  });
  el('btn-launch-batch')?.addEventListener('click', async () => {
    const setupIds = Array.from(document.querySelectorAll('.batch-setup-chk:checked')).map(c => c.value);
    const msg = el('batch-msg');
    msg.className = 'status-msg';
    if (!setupIds.length) {
      msg.className = 'status-msg err';
      msg.textContent = 'Check at least one setup above to queue.';
      return;
    }
    el('btn-launch-batch').disabled = true;
    msg.textContent = `Queuing ${setupIds.length} setups...`;
    try {
      const res = await api('/api/runs/batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          setup_ids: setupIds,
          preset: el('batch-preset').value,
          speed_mph: parseFloat(el('batch-speed').value),
          yaw_deg: parseFloat(el('batch-yaw').value),
          n_cores: parseInt(el('batch-cores').value, 10),
        }),
      });
      msg.textContent = `Queued ${res.queued_count} runs! Switch to Wind Tunnel Runner to watch live progress, or let .5.10 run unattended.`;
      await loadRuns();
    } catch (err) {
      msg.className = 'status-msg err';
      msg.textContent = err.message;
    } finally {
      el('btn-launch-batch').disabled = false;
    }
  });
  el('multi-ref-run')?.addEventListener('change', () => {
    const completed = state.runs.filter(r => r.status === 'completed');
    renderFacetConfigurator(completed);
    renderMultiCompareControls(completed);
  });
  el('multi-ref-mpg')?.addEventListener('change', () => {
    const completed = state.runs.filter(r => r.status === 'completed');
    renderFacetConfigurator(completed);
    renderMultiComparePlots();
  });

  // Faceted Column-Box Configurator & Pin Tray quick buttons
  document.querySelectorAll('#facet-tier-pills .facet-tier-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      state.facetTier = btn.dataset.tier;
      state.facetSelectedRunId = null;
      renderFacetConfigurator(state.runs.filter(r => r.status === 'completed'));
    });
  });
  el('btn-facet-reset')?.addEventListener('click', () => {
    state.facetStance = null;
    state.facetPartIds.clear();
    state.facetSelectedRunId = null;
    renderFacetConfigurator(state.runs.filter(r => r.status === 'completed'));
  });
  const applyPinPreset = (filterFn) => {
    const completed = state.runs.filter(r => r.status === 'completed');
    const idx = buildFacetIndex(completed, state.parts);
    const refId = el('multi-ref-run')?.value;
    const next = refId ? [refId] : [];
    for (const rec of filterFn(idx)) {
      if (!next.includes(rec.id)) next.push(rec.id);
    }
    state.pinnedRunIds = next;
    renderFacetConfigurator(completed);
    renderMultiCompareControls(completed);
  };
  el('btn-pin-top8')?.addEventListener('click', () => applyPinPreset(idx =>
    idx.records.filter(r => r.preset === 'quick_aero' && r.run.metrics?.drag_n != null)
      .sort((a, b) => a.run.metrics.drag_n - b.run.metrics.drag_n)
      .slice(0, 8)
  ));
  el('btn-pin-covers')?.addEventListener('click', () => applyPinPreset(idx =>
    idx.records.filter(r => r.preset === 'quick_aero' && r.modIds.length === 1 && idx.groupBuckets.get('covers').some(o => o.id === r.modIds[0]))
  ));
  el('btn-pin-racks')?.addEventListener('click', () => applyPinPreset(idx =>
    idx.records.filter(r => r.preset === 'quick_aero' && r.modIds.some(id =>
      idx.groupBuckets.get('bed_racks').some(o => o.id === id) ||
      idx.groupBuckets.get('roof_racks').some(o => o.id === id) ||
      idx.groupBuckets.get('cargo_tents').some(o => o.id === id)
    ) && r.modIds.length <= 2)
  ));
  el('btn-pin-all-solo')?.addEventListener('click', () => applyPinPreset(idx =>
    idx.records.filter(r => r.preset === 'quick_aero' && r.modIds.length <= 1)
  ));
  el('btn-pin-clear')?.addEventListener('click', () => {
    state.pinnedRunIds = [];
    const completed = state.runs.filter(r => r.status === 'completed');
    renderFacetConfigurator(completed);
    renderMultiCompareControls(completed);
  });

  // Lightbox + Static Slice Switcher controls (click image or backdrop to close; bar buttons stay open!)
  el('img-lightbox').addEventListener('click', (e) => {
    if (e.target.closest('.lightbox-nav') || e.target.closest('#lb-slice-bar')) return;
    closeLightbox();
  });
  el('lb-close-btn')?.addEventListener('click', (e) => {
    e.stopPropagation();
    closeLightbox();
  });
  document.querySelectorAll('.lb-group-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      lbSliceState.group = btn.dataset.group;
      renderSliceLightboxView();
    });
  });
  document.querySelectorAll('.lb-field-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      lbSliceState.field = btn.dataset.field;
      renderSliceLightboxView();
    });
  });
  el('lb-prev').addEventListener('click', (e) => {
    e.stopPropagation();
    if (lbSliceState.active) {
      stepSliceLightbox(-1);
    } else {
      state.lightboxIndex = (state.lightboxIndex - 1 + state.lightboxItems.length) % state.lightboxItems.length;
      updateLightboxView();
    }
  });
  el('lb-next').addEventListener('click', (e) => {
    e.stopPropagation();
    if (lbSliceState.active) {
      stepSliceLightbox(1);
    } else {
      state.lightboxIndex = (state.lightboxIndex + 1) % state.lightboxItems.length;
      updateLightboxView();
    }
  });

  // Solution Hunter 3D focus shortcut
  el('btn-hunter-3d')?.addEventListener('click', () => {
    if (!state.activeResultRun) return;
    open3DViewer(state.activeResultRun.id, state.activeResultRun.name, {
      field: 'drag_density',
      showTruck: true,
      solidTruck: false,
      showWake: true,
      showHotspots: true,
      rakes: ['rake_v3_centerline', 'rake_h3_rack_gaps'],
      cam: 'iso',
    });
  });

  // 3D Viewer Modal controls (opened from the single 3D square or Solution Hunter)
  el('v3d-close').addEventListener('click', close3DViewer);
  el('viewer3d-modal').addEventListener('click', (e) => {
    if (e.target === el('viewer3d-modal')) close3DViewer();
  });
  el('v3d-field').addEventListener('change', () => {
    const f = el('v3d-field').value;
    if (f === 'u_mag' && !el('v3d-y-slice').value && !el('v3d-z-slice').value) {
      el('v3d-y-slice').value = 'y3_centerline';
    }
    refreshViewer3DScene();
  });
  for (const id of ['v3d-z-slice', 'v3d-y-slice', 'v3d-chk-truck', 'v3d-chk-truck-solid', 'v3d-chk-wake', 'v3d-chk-hotspots', 'v3d-chk-probes', 'v3d-chk-wire', 'v3d-opacity', 'v3d-contrast']) {
    el(id)?.addEventListener('change', refreshViewer3DScene);
  }
  el('v3d-contrast')?.addEventListener('input', refreshViewer3DScene);
  document.querySelectorAll('.v3d-rake-chk').forEach(c => c.addEventListener('change', refreshViewer3DScene));
  el('v3d-rakes-all')?.addEventListener('click', () => {
    document.querySelectorAll('.v3d-rake-chk').forEach(c => { c.checked = true; });
    refreshViewer3DScene();
  });
  el('v3d-rakes-vert')?.addEventListener('click', () => {
    document.querySelectorAll('.v3d-rake-chk').forEach(c => { c.checked = c.value.startsWith('rake_v'); });
    refreshViewer3DScene();
  });
  el('v3d-rakes-horiz')?.addEventListener('click', () => {
    document.querySelectorAll('.v3d-rake-chk').forEach(c => { c.checked = c.value.startsWith('rake_h'); });
    refreshViewer3DScene();
  });
  el('v3d-rakes-none')?.addEventListener('click', () => {
    document.querySelectorAll('.v3d-rake-chk').forEach(c => { c.checked = false; });
    refreshViewer3DScene();
  });
  document.querySelectorAll('[data-v3d-cam]').forEach(btn => {
    btn.addEventListener('click', () => setV3DCamera(btn.dataset.v3dCam));
  });

  // Keyboard shortcuts (Esc to close lightbox, 3D viewer, or Accessories modal; Left/Right arrows in lightbox)
  window.addEventListener('keydown', (e) => {
    if (!el('img-lightbox').classList.contains('hidden')) {
      if (e.key === 'Escape') closeLightbox();
      else if (e.key === 'ArrowLeft') el('lb-prev').click();
      else if (e.key === 'ArrowRight') el('lb-next').click();
    } else if (!el('viewer3d-modal').classList.contains('hidden')) {
      if (e.key === 'Escape') close3DViewer();
    } else if (!el('acc-modal')?.classList.contains('hidden')) {
      if (e.key === 'Escape') closeAccModal();
    }
  });
}

async function loadFabricateFiles() {
  const host = el('hunter-fab-strip');
  if (!host) return;
  try {
    const res = await api('/api/fabricate');
    const files = res.files || [];
    if (!files.length) {
      host.innerHTML = '';
      return;
    }
    host.innerHTML =
      '<span class="hint" style="margin-right:6px;">3D-Print Ready STLs (1:1 mm):</span>' +
      files.map(f => `<a class="btn-xs" style="text-decoration:none;" href="${f.url}" download="${f.filename}">↓ ${f.filename} (${f.size_kb} KB)</a>`).join('');
  } catch (_) {}
}

// ---------- Boot ----------
async function boot() {
  initThree();
  bindEvents();

  // Fetch core metadata in parallel so the UI is interactive in <200ms (never blocks on 28 STLs!)
  await Promise.all([
    loadSystem(),
    loadTransform(),
    loadParts(false, false),
    loadSavedSetups(),
    loadSavedWeights(),
    loadRuns(),
  ]);
  loadFabricateFiles();
  refreshLiveTelemetry();

  // Apply the first Saved Setup (or Base Truck only) and load its 3D STLs once in parallel
  if (state.savedSetups.length) {
    applySavedSetup(state.savedSetups[0].id);
  } else {
    const base = state.parts.find(p => p.role === 'base');
    if (base) state.selectedPartIds.add(base.id);
    renderPartsList();
    refreshViewport();
  }

  // Periodic polling for live status & active solver telemetry (paused when tab is backgrounded)
  setInterval(async () => {
    if (document.hidden) return;
    await loadSystem();
    await loadRuns();
    if (state.runs.some(r => ['queued', 'meshing', 'solving', 'postprocessing'].includes(r.status))) {
      refreshLiveTelemetry();
    }
  }, 4000);
}

boot();
