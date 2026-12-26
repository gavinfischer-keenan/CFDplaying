// Pure client-side Aircraft-Style Weight & Balance, 3D CG, Off-Camber Tip-Over,
// and Coil-Spring Crosswind Rollover Stability engine (1:1 port of cfd_studio/stability.py).

const AIR_DENSITY = 1.225;
const LBS_TO_KG = 0.45359237;
const G_ACCEL = 9.80665;
const M_TO_IN = 39.3700787;
const MPH_TO_MS = 0.44704;

export const BASE_VEHICLE_DEFAULTS = {
  name: 'Honda Ridgeline AWD (Mk2)',
  curb_weight_lbs: 4480.0,
  gvwr_lbs: 6019.0,
  front_gawr_lbs: 3197.0,
  rear_gawr_lbs: 3263.0,
  roof_dynamic_limit_lbs: 165.0,
  front_weight_frac: 0.58,
  stock_cg_height_m: 0.648,
  x_front_axle_m: 0.9684,
  x_rear_axle_m: 4.1293,
  stock_track_m: 1.684,
  unsprung_wheels_lbs: 240.0,
  roll_stiffness_nm_rad: 65000.0,
  roll_center_z_m: 0.30,
  tire_sidewall_factor: 0.95,
  max_susp_roll_deg: 16.0,
  base_side_area_m2: 5.35,
  base_side_cp_x_m: 2.48,
  base_side_cp_z_m: 0.96,
  base_ref_area_m2: 2.98,
};

export const TIRE_PRESETS_WB = {
  stock:   { short: 'Stock 29.6"', od_in: 29.6, width_mm: 245.0, extra_lbs: 0.0 },
  at_30_5: { short: '30.5" A/T',   od_in: 30.5, width_mm: 265.0, extra_lbs: 24.0 },
  at_31_6: { short: '31.6" A/T',   od_in: 31.6, width_mm: 265.0, extra_lbs: 48.0 },
  mt_32_5: { short: '32.5" M/T',   od_in: 32.5, width_mm: 275.0, extra_lbs: 72.0 },
};

function crosswindCy(yawRad) {
  const s = Math.abs(Math.sin(yawRad));
  const c = Math.max(0.0, Math.abs(Math.cos(yawRad)));
  return Math.min(1.32, 1.95 * s * Math.pow(c, 0.45) + 1.18 * (s * s));
}

function round(v, d = 1) {
  const f = Math.pow(10, d);
  return Math.round(v * f) / f;
}

export function analyzeWeightBalanceClient({
  modParts = [],       // array of part objects from manifest (with geo, default_weight_lbs, is_roof_load)
  partOffsets = {},    // { part_id: { dx_in, dy_in, dz_in } }
  stance = { lift_in: 0, tire_size: 'stock' },
  weightOverrides = {}, // { part_id: lbs }
  payloadCfg = {},
  cfdMetrics = null,
}) {
  const liftIn = Math.max(0, Math.min(6, parseFloat(stance?.lift_in || 0) || 0));
  const tireKey = TIRE_PRESETS_WB[stance?.tire_size] ? stance.tire_size : 'stock';
  const tireInfo = TIRE_PRESETS_WB[tireKey];
  const tireOdGainM = 0.5 * (tireInfo.od_in - 29.6) * 0.0254;
  const tireWidthGainM = (tireInfo.width_mm - 245.0) * 0.001;
  const dzBodyM = liftIn * 0.0254 + tireOdGainM;

  const veh = BASE_VEHICLE_DEFAULTS;
  const xFront = veh.x_front_axle_m;
  const xRear = veh.x_rear_axle_m;
  const wheelbaseM = xRear - xFront;
  const effTrackM = veh.stock_track_m + 0.8 * Math.max(0.0, tireWidthGainM);

  const curbLbs = parseFloat(payloadCfg.curb_weight_lbs) || veh.curb_weight_lbs;
  const unsprungLbs = veh.unsprung_wheels_lbs;
  const sprungLbs = Math.max(1000.0, curbLbs - unsprungLbs);
  const xBaseCg = xFront + (1.0 - veh.front_weight_frac) * wheelbaseM;
  const zStockCg = veh.stock_cg_height_m;
  const zWheelStock = 0.369;
  const zSprungStock = (curbLbs * zStockCg - unsprungLbs * zWheelStock) / sprungLbs;
  const zSprungNow = zSprungStock + dzBodyM;
  const zWheelNow = zWheelStock + tireOdGainM;

  const kPhi = veh.roll_stiffness_nm_rad;
  const zRcStock = veh.roll_center_z_m;
  const zRcNow = zRcStock + tireOdGainM;
  const tsf = veh.tire_sidewall_factor;
  const maxRollRad = (veh.max_susp_roll_deg * Math.PI) / 180.0;

  function springRollGradient(mSprungKg, zCgS, zRc) {
    const hRoll = Math.max(0.05, zCgS - zRc);
    const mGravPend = mSprungKg * G_ACCEL * hRoll;
    const kEff = Math.max(8000.0, kPhi - mGravPend);
    return { rg: mGravPend / kEff, hRoll, kEff };
  }

  function dynamicTipAngleDeg(halfTrackM, totalMKg, zCgTot, mSprungKg, zCgS, zRc) {
    const { rg, hRoll } = springRollGradient(mSprungKg, zCgS, zRc);
    let lo = 0.0;
    let hi = (65.0 * Math.PI) / 180.0;
    for (let i = 0; i < 22; i++) {
      const th = 0.5 * (lo + hi);
      const phi = Math.min(maxRollRad, rg * Math.sin(th));
      const dyRoll = (mSprungKg / Math.max(totalMKg, 1.0)) * hRoll * Math.sin(phi);
      const effArm = Math.max(0.05, halfTrackM * tsf - dyRoll);
      const mTip = totalMKg * G_ACCEL * Math.sin(th) * zCgTot;
      const mStab = totalMKg * G_ACCEL * Math.cos(th) * effArm;
      if (mTip < mStab) lo = th;
      else hi = th;
    }
    return (lo * 180.0) / Math.PI;
  }

  const stockSsf = veh.stock_track_m / (2.0 * zStockCg);
  const stockMSprungKg = sprungLbs * LBS_TO_KG;
  const stockRg = springRollGradient(stockMSprungKg, zSprungStock, zRcStock);
  const stockRollGradDegG = (stockRg.rg * 180.0) / Math.PI;
  const stockTipDynDeg = dynamicTipAngleDeg(
    0.5 * veh.stock_track_m,
    curbLbs * LBS_TO_KG,
    zStockCg,
    stockMSprungKg,
    zSprungStock,
    zRcStock
  );

  const items = [
    {
      id: 'base_sprung',
      name: 'Ridgeline Sprung Chassis & Body',
      category: 'vehicle',
      weight_lbs: round(sprungLbs, 1),
      x_m: round(xBaseCg, 4),
      y_m: 0.0,
      z_m: round(zSprungNow, 4),
      is_roof_load: false,
      editable: false,
    },
    {
      id: 'base_wheels',
      name: `4 Wheels & Tires (${tireInfo.short})`,
      category: 'vehicle',
      weight_lbs: round(unsprungLbs + tireInfo.extra_lbs, 1),
      x_m: round(0.5 * (xFront + xRear), 4),
      y_m: 0.0,
      z_m: round(zWheelNow, 4),
      is_roof_load: false,
      editable: false,
    },
  ];

  const driverLbs = Math.max(0, parseFloat(payloadCfg.driver_lbs ?? 185) || 0);
  const frontPassLbs = Math.max(0, parseFloat(payloadCfg.front_pass_lbs ?? 0) || 0);
  const rearPassLbs = Math.max(0, parseFloat(payloadCfg.rear_pass_lbs ?? 0) || 0);
  const bedCargoLbs = Math.max(0, parseFloat(payloadCfg.bed_cargo_lbs ?? 0) || 0);
  const roofCargoLbs = Math.max(0, parseFloat(payloadCfg.roof_cargo_lbs ?? 0) || 0);

  if (driverLbs > 0) items.push({ id: 'load_driver', name: 'Driver (Front Left)', category: 'occupants', weight_lbs: round(driverLbs, 1), x_m: 2.24, y_m: -0.40, z_m: round(0.92 + dzBodyM, 4), is_roof_load: false, editable: false });
  if (frontPassLbs > 0) items.push({ id: 'load_front_pass', name: 'Front Passenger', category: 'occupants', weight_lbs: round(frontPassLbs, 1), x_m: 2.24, y_m: 0.40, z_m: round(0.92 + dzBodyM, 4), is_roof_load: false, editable: false });
  if (rearPassLbs > 0) items.push({ id: 'load_rear_pass', name: 'Rear Passengers', category: 'occupants', weight_lbs: round(rearPassLbs, 1), x_m: 3.05, y_m: 0.0, z_m: round(0.95 + dzBodyM, 4), is_roof_load: false, editable: false });
  if (bedCargoLbs > 0) items.push({ id: 'load_bed_cargo', name: 'Bed Cargo / Cooler', category: 'cargo', weight_lbs: round(bedCargoLbs, 1), x_m: 4.35, y_m: 0.0, z_m: round(1.10 + dzBodyM, 4), is_roof_load: false, editable: false });
  if (roofCargoLbs > 0) items.push({ id: 'load_roof_cargo', name: 'Roof Box / Overhead Cargo', category: 'cargo', weight_lbs: round(roofCargoLbs, 1), x_m: 2.65, y_m: 0.0, z_m: round(2.05 + dzBodyM, 4), is_roof_load: true, editable: false });

  let sideAreaTotal = veh.base_side_area_m2 + 0.14 * Math.max(0.0, dzBodyM / 0.0254);
  let sideMx = veh.base_side_area_m2 * veh.base_side_cp_x_m;
  let sideMz = veh.base_side_area_m2 * (veh.base_side_cp_z_m + 0.75 * dzBodyM);
  if (dzBodyM > 0) {
    sideMx += (0.14 * (dzBodyM / 0.0254)) * 2.55;
    sideMz += (0.14 * (dzBodyM / 0.0254)) * 0.45;
  }

  let roofLoadLbs = roofCargoLbs;
  let accessoriesLbs = 0.0;

  for (const p of modParts) {
    const defW = parseFloat(p.default_weight_lbs ?? 25.0);
    const wLbs = Math.max(0.0, weightOverrides[p.id] != null ? parseFloat(weightOverrides[p.id]) : defW);
    const geo = p.geo || { centroid: [3.5, 0, 1.6], side_area_m2: 0.15, side_cp_x: 3.5, side_cp_z: 1.6 };
    const off = partOffsets[p.id] || {};
    const dxM = (parseFloat(off.dx_in || 0) || 0) * 0.0254;
    const dyM = (parseFloat(off.dy_in || 0) || 0) * 0.0254;
    const dzM = (parseFloat(off.dz_in || 0) || 0) * 0.0254 + dzBodyM;

    const cx = geo.centroid[0] + dxM;
    const cy = geo.centroid[1] + dyM;
    const cz = geo.centroid[2] + dzM;
    items.push({
      id: p.id,
      name: p.name,
      category: 'accessory',
      weight_lbs: round(wLbs, 1),
      default_weight_lbs: round(defW, 1),
      x_m: round(cx, 4),
      y_m: round(cy, 4),
      z_m: round(cz, 4),
      is_roof_load: Boolean(p.is_roof_load),
      editable: true,
    });
    accessoriesLbs += wLbs;
    if (p.is_roof_load) roofLoadLbs += wLbs;

    const sa = parseFloat(geo.side_area_m2 || 0);
    if (sa > 0.005) {
      sideAreaTotal += sa;
      sideMx += sa * (geo.side_cp_x + dxM);
      sideMz += sa * (geo.side_cp_z + dzM);
    }
  }

  const sideCpZ = sideMz / Math.max(sideAreaTotal, 1e-6);
  const totalLbs = items.reduce((a, b) => a + b.weight_lbs, 0);
  const totalKg = totalLbs * LBS_TO_KG;
  const xCg = items.reduce((a, b) => a + b.weight_lbs * b.x_m, 0) / Math.max(totalLbs, 1e-6);
  const yCg = items.reduce((a, b) => a + b.weight_lbs * b.y_m, 0) / Math.max(totalLbs, 1e-6);
  const zCg = items.reduce((a, b) => a + b.weight_lbs * b.z_m, 0) / Math.max(totalLbs, 1e-6);

  const sprungItems = items.filter(it => it.id !== 'base_wheels');
  const sprungTotalLbs = sprungItems.reduce((a, b) => a + b.weight_lbs, 0);
  const sprungTotalKg = sprungTotalLbs * LBS_TO_KG;
  const zCgSprung = sprungItems.reduce((a, b) => a + b.weight_lbs * b.z_m, 0) / Math.max(sprungTotalLbs, 1e-6);
  const rgInfo = springRollGradient(sprungTotalKg, zCgSprung, zRcNow);
  const rollGradRadG = rgInfo.rg;
  const hRollM = rgInfo.hRoll;
  const kEffRoll = rgInfo.kEff;
  const rollGradDegG = (rollGradRadG * 180.0) / Math.PI;

  const rearFrac = Math.max(0.05, Math.min(0.95, (xCg - xFront) / wheelbaseM));
  const frontFrac = 1.0 - rearFrac;
  const frontAxleLbs = totalLbs * frontFrac;
  const rearAxleLbs = totalLbs * rearFrac;

  const passFrac = Math.max(0.1, Math.min(0.9, 0.5 + yCg / effTrackM));
  const drvFrac = 1.0 - passFrac;
  const drvSideLbs = totalLbs * drvFrac;
  const passSideLbs = totalLbs * passFrac;

  const halfT = 0.5 * effTrackM;
  const ssfSym = effTrackM / (2.0 * zCg);
  const halfTPassDown = Math.max(0.1, halfT - yCg);
  const halfTDrvDown = Math.max(0.1, halfT + yCg);
  const tipPassDynDeg = dynamicTipAngleDeg(halfTPassDown, totalKg, zCg, sprungTotalKg, zCgSprung, zRcNow);
  const tipDrvDynDeg = dynamicTipAngleDeg(halfTDrvDown, totalKg, zCg, sprungTotalKg, zCgSprung, zRcNow);
  const minTipDynDeg = Math.min(tipPassDynDeg, tipDrvDynDeg);

  const minHalfT = Math.min(halfTPassDown, halfTDrvDown);
  let loG = 0.0;
  let hiG = 1.8;
  for (let i = 0; i < 20; i++) {
    const ag = 0.5 * (loG + hiG);
    const phiC = Math.min(maxRollRad, rollGradRadG * ag);
    const dyC = (sprungTotalKg / Math.max(totalKg, 1.0)) * hRollM * Math.sin(phiC);
    const effArmC = Math.max(0.05, minHalfT * tsf - dyC);
    if (ag * zCg < effArmC) loG = ag;
    else hiG = ag;
  }
  const maxLatG = loG;

  const cornerG = Math.max(0.10, Math.min(0.85, parseFloat(payloadCfg.corner_g ?? 0.35) || 0.35));
  const rollAngleCurveDeg = round((Math.min(maxRollRad, rollGradRadG * cornerG) * 180.0) / Math.PI, 1);

  const clRef = parseFloat(cfdMetrics?.cl ?? 0.14) || 0.14;
  const aFront = parseFloat(cfdMetrics?.ref_area_m2 ?? veh.base_ref_area_m2) || veh.base_ref_area_m2;
  let cfdCyScale = 1.0;
  if (cfdMetrics && Math.abs(parseFloat(cfdMetrics.yaw_deg || 0)) >= 4.0 && Math.abs(parseFloat(cfdMetrics.cs || 0)) > 0.05) {
    const betaRun = (Math.abs(parseFloat(cfdMetrics.yaw_deg)) * Math.PI) / 180.0;
    const fyCfd = Math.abs(parseFloat(cfdMetrics.cs)) * aFront;
    const fyModel = crosswindCy(betaRun) * sideAreaTotal;
    if (fyModel > 0.1) cfdCyScale = Math.max(0.65, Math.min(1.5, fyCfd / fyModel));
  }

  function calcUnloadingPct(vTruckMph, vGustMph, latG) {
    const vt = vTruckMph * MPH_TO_MS;
    const vg = vGustMph * MPH_TO_MS;
    const vRelSq = vt * vt + vg * vg;
    const beta = Math.atan2(vg, Math.max(vt, 0.1));
    const q = 0.5 * AIR_DENSITY * vRelSq;
    const fyN = q * sideAreaTotal * crosswindCy(beta) * cfdCyScale;
    const fzLiftN = 0.5 * AIR_DENSITY * (vt * vt) * aFront * Math.max(-0.2, clRef);
    const wEffN = Math.max(1000.0, totalKg * G_ACCEL - fzLiftN);

    const mRollSprung = fyN * Math.max(0.1, sideCpZ - zRcNow) + (sprungTotalKg * latG * G_ACCEL) * hRollM;
    const phiRoll = Math.min(maxRollRad, mRollSprung / kEffRoll);
    const dyRoll = (sprungTotalKg / Math.max(totalKg, 1.0)) * hRollM * Math.sin(phiRoll);
    const effArm = Math.max(0.05, minHalfT * tsf - dyRoll);

    const mStab = wEffN * effArm;
    const mAero = fyN * sideCpZ;
    const mCorner = (totalKg * latG * G_ACCEL) * zCg;
    const unloadPct = (100.0 * (mAero + mCorner)) / Math.max(mStab, 1.0);
    return {
      unloadPct: round(unloadPct, 1),
      sideForceLbf: round(fyN * 0.224809, 1),
      rollMomentFtlb: round((mAero + mCorner) * 0.737562, 1),
    };
  }

  const speedsMph = [45, 55, 65, 70, 75, 85];
  const gustsMph = [0, 15, 25, 35, 45, 55, 65, 75];
  const gridStraight = [];
  const gridCurve = [];
  for (const gMph of gustsMph) {
    const rowS = [];
    const rowC = [];
    for (const sMph of speedsMph) {
      rowS.push(calcUnloadingPct(sMph, gMph, 0.0).unloadPct);
      rowC.push(calcUnloadingPct(sMph, gMph, cornerG).unloadPct);
    }
    gridStraight.push(rowS);
    gridCurve.push(rowC);
  }

  function findGustLimit(vMph, latG, targetPct) {
    let lo = 0.0;
    let hi = 140.0;
    for (let i = 0; i < 18; i++) {
      const mid = 0.5 * (lo + hi);
      if (calcUnloadingPct(vMph, mid, latG).unloadPct < targetPct) lo = mid;
      else hi = mid;
    }
    return round(lo, 1);
  }

  const gustWarn70S = findGustLimit(70.0, 0.0, 50.0);
  const gustTip70S = findGustLimit(70.0, 0.0, 100.0);
  const gustWarn70C = findGustLimit(70.0, cornerG, 75.0);
  const gustTip70C = findGustLimit(70.0, cornerG, 100.0);
  const u70_50 = calcUnloadingPct(70.0, 50.0, 0.0);

  const warnings = [];
  if (totalLbs > veh.gvwr_lbs) {
    warnings.push({ level: 'danger', msg: `OVER GVWR: ${Math.round(totalLbs)} lbs exceeds Honda ${veh.gvwr_lbs} lb limit by ${Math.round(totalLbs - veh.gvwr_lbs)} lbs.` });
  } else if (totalLbs > veh.gvwr_lbs * 0.92) {
    warnings.push({ level: 'warn', msg: `Near GVWR: ${Math.round(veh.gvwr_lbs - totalLbs)} lbs payload margin remaining.` });
  }
  if (frontAxleLbs > veh.front_gawr_lbs) {
    warnings.push({ level: 'danger', msg: `FRONT AXLE OVER GAWR: ${Math.round(frontAxleLbs)} lbs > ${veh.front_gawr_lbs} lbs.` });
  }
  if (rearAxleLbs > veh.rear_gawr_lbs) {
    warnings.push({ level: 'danger', msg: `REAR AXLE OVER GAWR: ${Math.round(rearAxleLbs)} lbs > ${veh.rear_gawr_lbs} lbs.` });
  }
  if (roofLoadLbs > veh.roof_dynamic_limit_lbs) {
    warnings.push({ level: 'warn', msg: `Roof-zone weight (${Math.round(roofLoadLbs)} lbs) exceeds Honda OEM 165 lb dynamic crossbar rating (verify aftermarket rack rating).` });
  }
  if (Math.abs(yCg * M_TO_IN) > 1.2) {
    const sideStr = yCg < 0 ? 'Driver' : 'Passenger';
    warnings.push({ level: 'warn', msg: `Lateral CG bias: ${Math.abs(yCg * M_TO_IN).toFixed(1)}" toward ${sideStr} side (${(Math.max(drvFrac, passFrac) * 100).toFixed(1)}%/${(Math.min(drvFrac, passFrac) * 100).toFixed(1)}% L/R).` });
  }
  if (minTipDynDeg < 38.0) {
    warnings.push({ level: 'warn', msg: `Elevated CG: coil-spring dynamic tip-over angle dropped to ${minTipDynDeg.toFixed(1)}° (down ${(stockTipDynDeg - minTipDynDeg).toFixed(1)}° from stock).` });
  }

  const wbIn = wheelbaseM * M_TO_IN;
  const stockStationIn = (xBaseCg - xFront) * M_TO_IN;
  const loadedStationIn = (xCg - xFront) * M_TO_IN;
  const envWeights = [4200, 4600, 5000, 5400, 5800, 6019];
  const envMinSta = envWeights.map(w => round(Math.max(0.32 * wbIn, wbIn * (1.0 - veh.front_gawr_lbs / w)), 2));
  const envMaxSta = envWeights.map(w => round(Math.min(0.68 * wbIn, wbIn * (veh.rear_gawr_lbs / w)), 2));

  return {
    vehicle: veh,
    stance: { lift_in: liftIn, tire_size: tireKey },
    summary: {
      total_weight_lbs: round(totalLbs, 1),
      accessories_weight_lbs: round(accessoriesLbs, 1),
      payload_remaining_lbs: round(veh.gvwr_lbs - totalLbs, 1),
      gvwr_pct: round((100.0 * totalLbs) / veh.gvwr_lbs, 1),
      roof_load_lbs: round(roofLoadLbs, 1),
      front_axle_lbs: round(frontAxleLbs, 1),
      rear_axle_lbs: round(rearAxleLbs, 1),
      front_pct: round(frontFrac * 100.0, 1),
      rear_pct: round(rearFrac * 100.0, 1),
      drv_side_lbs: round(drvSideLbs, 1),
      pass_side_lbs: round(passSideLbs, 1),
      drv_pct: round(drvFrac * 100.0, 1),
      pass_pct: round(passFrac * 100.0, 1),
      cg_station_in: round(loadedStationIn, 2),
      cg_height_in: round(zCg * M_TO_IN, 2),
      delta_cg_height_in: round((zCg - zStockCg) * M_TO_IN, 2),
      cg_lat_in: round(yCg * M_TO_IN, 2),
      track_in: round(effTrackM * M_TO_IN, 2),
      ssf: round(ssfSym, 3),
      stock_ssf: round(stockSsf, 3),
      tip_drv_dyn_deg: round(tipDrvDynDeg, 1),
      tip_pass_dyn_deg: round(tipPassDynDeg, 1),
      min_tip_dyn_deg: round(minTipDynDeg, 1),
      stock_tip_dyn_deg: round(stockTipDynDeg, 1),
      delta_tip_dyn_deg: round(minTipDynDeg - stockTipDynDeg, 1),
      max_corner_g: round(maxLatG, 2),
      corner_g: round(cornerG, 2),
      roll_gradient_deg_per_g: round(rollGradDegG, 1),
      stock_roll_gradient_deg_per_g: round(stockRollGradDegG, 1),
      roll_angle_curve_deg: rollAngleCurveDeg,
      side_area_m2: round(sideAreaTotal, 2),
      side_area_ft2: round(sideAreaTotal * 10.7639, 1),
      side_cp_height_in: round(sideCpZ * M_TO_IN, 1),
      gust_warn_70_straight_mph: gustWarn70S,
      gust_tip_70_straight_mph: gustTip70S,
      gust_warn_70_curve_mph: gustWarn70C,
      gust_tip_70_curve_mph: gustTip70C,
      side_force_70mph_50gust_lbf: u70_50.sideForceLbf,
    },
    wb_envelope: {
      weights_lbs: envWeights,
      min_station_in: envMinSta,
      max_station_in: envMaxSta,
      stock_point: { station_in: round(stockStationIn, 2), weight_lbs: round(curbLbs, 1) },
      loaded_point: { station_in: round(loadedStationIn, 2), weight_lbs: round(totalLbs, 1) },
    },
    crosswind_envelope: {
      speeds_mph: speedsMph,
      gusts_mph: gustsMph,
      corner_g: round(cornerG, 2),
      unloading_straight_pct: gridStraight,
      unloading_curve_035g_pct: gridCurve,
    },
    items,
    warnings,
  };
}
