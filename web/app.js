import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';

// ---------- Global State ----------
const state = {
  system: null,
  parts: [],
  selectedPartIds: new Set(),
  baseTransform: null,
  runs: [],
  activeLogRunId: null,
  probes: [],
};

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

async function refreshViewport() {
  // Clear existing meshes
  while (assemblyGroup.children.length) {
    const obj = assemblyGroup.children.pop();
    obj.geometry?.dispose();
    obj.material?.dispose();
  }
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

  let modIdx = 0;
  for (const part of activeParts) {
    const color = part.role === 'base' ? 0x64748b : MOD_COLORS[modIdx++ % MOD_COLORS.length];
    try {
      const geom = await stlLoader.loadAsync(`/api/parts/${part.id}/stl?transformed=true&t=${Date.now()}`);
      geom.computeVertexNormals();
      const mat = new THREE.MeshStandardMaterial({
        color,
        metalness: part.role === 'base' ? 0.35 : 0.2,
        roughness: part.role === 'base' ? 0.55 : 0.4,
        side: THREE.DoubleSide,
      });
      const mesh = new THREE.Mesh(geom, mat);
      assemblyGroup.add(mesh);
    } catch (err) {
      console.error('Failed loading STL', part.name, err);
    }
  }

  // Fetch probe preview & exact frontal area
  try {
    const info = await api('/api/probes/preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ part_ids: Array.from(state.selectedPartIds), yaw_deg: 0 }),
    });
    state.probes = info.probes || [];
    if (info.extents_m) {
      const [lx, wy, hz] = info.extents_m;
      el('vp-dims').textContent = `L ${lx.toFixed(2)}m (${(lx * 39.37).toFixed(1)}") × W ${wy.toFixed(2)}m × H ${hz.toFixed(2)}m`;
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

  // Populate presets once
  const sel = el('run-preset');
  if (!sel.options.length && sys.presets) {
    for (const [key, p] of Object.entries(sys.presets)) {
      const opt = document.createElement('option');
      opt.value = key;
      opt.textContent = p.label;
      sel.appendChild(opt);
    }
    updatePresetDescription();
    el('run-cores').max = sys.max_cores;
    el('run-cores').value = sys.default_cores;
  }
}

function updatePresetDescription() {
  const key = el('run-preset').value;
  const p = state.system?.presets?.[key];
  el('preset-desc').textContent = p ? p.description : '';
}

async function loadTransform() {
  const tf = await api('/api/base-transform');
  state.baseTransform = tf;
  el('tf-unit').value = tf.unit_label || 'm';
  el('tf-yaw').value = tf.yaw_deg ?? 0;
  el('tf-clip').value = tf.ground_clip_m ?? 0.008;
  el('tf-scale').value = tf.unit_scale ?? 1.0;
}

async function loadParts(autoSelectAll = false) {
  state.parts = await api('/api/parts');
  if (autoSelectAll || state.selectedPartIds.size === 0) {
    state.parts.forEach(p => state.selectedPartIds.add(p.id));
  }
  renderPartsList();
  await refreshViewport();
}

function renderPartsList() {
  const host = el('parts-list');
  if (!state.parts.length) {
    host.innerHTML = '<div class="empty-state">No parts uploaded yet. Upload your Base Truck STL/OBJ/3DM above.</div>';
    return;
  }
  host.innerHTML = '';
  for (const p of state.parts) {
    const checked = state.selectedPartIds.has(p.id) ? 'checked' : '';
    const wt = p.stats.is_watertight ? 'Watertight' : 'Open surface (OK for snappyHexMesh)';
    const ext = p.transformed_extents_m || [0, 0, 0];
    const div = document.createElement('div');
    div.className = 'part-item';
    div.innerHTML = `
      <div class="part-left">
        <input type="checkbox" class="part-chk" data-id="${p.id}" ${checked} />
        <div>
          <div class="part-title">
            <span>${p.name}</span>
            <span class="badge ${p.role === 'base' ? 'badge-base' : 'badge-mod'}">${p.role}</span>
            <span class="badge">${p.category}</span>
          </div>
          <div class="part-meta">
            ${(p.stats.triangles / 1000).toFixed(1)}k tris · ${ext[0]}×${ext[1]}×${ext[2]} m · ${wt}
          </div>
        </div>
      </div>
      <button class="btn-danger btn-del-part" data-id="${p.id}">Del</button>
    `;
    host.appendChild(div);
  }

  host.querySelectorAll('.part-chk').forEach(chk => {
    chk.addEventListener('change', () => {
      const id = chk.dataset.id;
      if (chk.checked) state.selectedPartIds.add(id);
      else state.selectedPartIds.delete(id);
      refreshViewport();
    });
  });

  host.querySelectorAll('.btn-del-part').forEach(btn => {
    btn.addEventListener('click', async () => {
      if (!confirm('Delete this part from the library?')) return;
      await api(`/api/parts/${btn.dataset.id}`, { method: 'DELETE' });
      state.selectedPartIds.delete(btn.dataset.id);
      await loadParts(false);
    });
  });
}

function updateRunPartsChips() {
  const box = el('run-parts-summary');
  const active = state.parts.filter(p => state.selectedPartIds.has(p.id));
  if (!active.length) {
    box.innerHTML = '<span class="hint">Select at least one part in Garage tab</span>';
    return;
  }
  box.innerHTML = active
    .map(p => `<span class="badge ${p.role === 'base' ? 'badge-base' : 'badge-mod'}">${p.name}</span>`)
    .join('');
}

// ---------- Runs & Live Telemetry ----------
async function loadRuns() {
  state.runs = await api('/api/runs');
  renderRunsList();
  populateResultSelectors();
}

function renderRunsList() {
  const host = el('runs-table-wrap');
  if (!state.runs.length) {
    host.innerHTML = '<div class="empty-state">No CFD runs yet. Configure a case on the left and launch!</div>';
    return;
  }
  host.innerHTML = '';
  for (const r of state.runs) {
    const cdTxt = r.metrics?.cd ? `Cd ${r.metrics.cd.toFixed(3)} · ${r.metrics.drag_n} N` : r.stage_message;
    const isRunning = ['queued', 'meshing', 'solving', 'postprocessing'].includes(r.status);
    const div = document.createElement('div');
    div.className = 'run-row' + (state.activeLogRunId === r.id ? ' selected' : '');
    div.innerHTML = `
      <div class="run-row-top">
        <strong>${r.name}</strong>
        <div style="display:flex;gap:6px;align-items:center;">
          <span class="badge ${statusBadgeClass(r.status)}">${r.status} ${Math.round(r.progress_pct || 0)}%</span>
          ${isRunning ? `<button class="btn-xs btn-cancel" data-id="${r.id}">Stop</button>` : ''}
          ${r.status === 'completed' ? `<button class="btn-xs btn-inspect" data-id="${r.id}">Inspect</button>` : ''}
          <button class="btn-danger btn-del-run" data-id="${r.id}">×</button>
        </div>
      </div>
      <div class="run-row-meta">
        <span>${r.preset} · ${r.config.speed_mph} mph · yaw ${r.config.yaw_deg}° · ${r.config.n_cores}c</span>
        <span>${cdTxt}</span>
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
  host.querySelectorAll('.btn-inspect').forEach(b => b.addEventListener('click', () => {
    switchTab('results');
    el('res-run-select').value = b.dataset.id;
    loadRunDetails(b.dataset.id);
  }));
}

async function refreshLiveTelemetry() {
  const id = state.activeLogRunId || state.runs[0]?.id;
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
  for (const selId of ['res-run-select', 'cmp-base', 'cmp-mod']) {
    const sel = el(selId);
    const prev = sel.value;
    sel.innerHTML = '';
    for (const r of completed) {
      const opt = document.createElement('option');
      opt.value = r.id;
      opt.textContent = `${r.name} (Cd ${r.metrics?.cd?.toFixed(3) ?? '—'}, ${r.config.speed_mph} mph)`;
      sel.appendChild(opt);
    }
    if (prev && completed.some(r => r.id === prev)) sel.value = prev;
  }
  if (completed.length >= 2 && el('cmp-base').value === el('cmp-mod').value) {
    el('cmp-base').value = completed[completed.length - 1].id;
    el('cmp-mod').value = completed[0].id;
  }
  if (completed.length && el('res-content').classList.contains('hidden')) {
    loadRunDetails(completed[0].id);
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

  el('res-meta-badges').innerHTML = `
    <span class="badge badge-cyan">${run.preset}</span>
    <span class="badge">${m.speed_mph} mph (${m.speed_ms} m/s)</span>
    <span class="badge">Yaw ${m.yaw_deg}°</span>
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

  // Renders Gallery
  const renderLabels = {
    centerline_velocity: 'Centerline Velocity Magnitude (Side View + Virtual Mics)',
    centerline_cp: 'Centerline Pressure Coefficient Cp (Stagnation & Suction)',
    centerline_noise: 'Broadband Wind Noise Source Map (Proudman Acoustic Power dB)',
    roof_plan_velocity: 'Top-Down Roof / Rack Slice Velocity',
    surface_cp: '3D Truck Surface Pressure Cp',
  };
  const renders = m.renders || {};
  const rg = el('res-renders-grid');
  rg.innerHTML = Object.entries(renders).map(([key, file]) => `
    <div class="render-card">
      <img src="/api/runs/${runId}/files/${file}" alt="${key}" loading="lazy" />
      <div class="render-caption">${renderLabels[key] || key}</div>
    </div>
  `).join('') || '<div class="empty-state">No flow renders generated for this run.</div>';

  // Aeroacoustics Lab
  renderAcousticsSection(runId, ac);
}

function renderAcousticsSection(runId, ac) {
  const badge = el('acoustics-summary-badge');
  const wBox = el('acoustics-whistles');
  const aGrid = el('acoustics-audio-grid');

  if (!ac || !ac.available) {
    badge.textContent = 'Steady RANS (Broadband Map Only)';
    badge.className = 'badge';
    wBox.innerHTML = `<div class="tiny-help">Run a <strong>Whistle Hunter</strong> or <strong>Roof &amp; Rack Zoom Whistle Hunter</strong> preset to capture transient pressure FFT spectra, tonal whistle frequencies (Hz), and listenable <code>.wav</code> wind-noise audio previews.</div>`;
    Plotly.purge('res-acoustics-fft');
    Plotly.purge('res-acoustics-oct');
    aGrid.innerHTML = '';
    return;
  }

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

  // Side-by-side centerline velocity + noise maps
  const imgs = [];
  for (const key of ['centerline_velocity', 'centerline_noise']) {
    const fb = data.baseline.metrics.renders?.[key];
    const fm = data.mod.metrics.renders?.[key];
    if (fb && fm) {
      imgs.push(`
        <div class="render-card"><img src="/api/runs/${baseId}/files/${fb}" /><div class="render-caption">Baseline: ${data.baseline.name} (${key})</div></div>
        <div class="render-card"><img src="/api/runs/${modId}/files/${fm}" /><div class="render-caption">Mod: ${data.mod.name} (${key})</div></div>
      `);
    }
  }
  el('cmp-renders').innerHTML = imgs.join('') || '<div class="empty-state">No matching renders available.</div>';
}

// ---------- Event Listeners & Navigation ----------
function switchTab(tabName) {
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tabName));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === `tab-${tabName}`));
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
      speed_mph: parseFloat(el('run-speed').value),
      yaw_deg: parseFloat(el('run-yaw').value),
      n_cores: parseInt(el('run-cores').value, 10),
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
  el('res-run-select').addEventListener('change', (e) => loadRunDetails(e.target.value));
  el('btn-run-compare').addEventListener('click', runCompare);
}

// ---------- Boot ----------
async function boot() {
  initThree();
  bindEvents();
  await loadSystem();
  await loadTransform();
  await loadParts(true);
  await loadRuns();
  refreshLiveTelemetry();

  // Periodic polling for live status & active solver telemetry
  setInterval(async () => {
    await loadSystem();
    await loadRuns();
    if (state.runs.some(r => ['queued', 'meshing', 'solving', 'postprocessing'].includes(r.status))) {
      refreshLiveTelemetry();
    }
  }, 4000);
}

boot();
