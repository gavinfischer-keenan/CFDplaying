"""Aeroacoustics analysis: virtual microphone FFT/PSD, SPL (dB / dBA), 1/3-octave bands, whistle detector, WAV synthesis."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .config import AIR_DENSITY, P_REF_ACOUSTIC

# Standard 1/3-octave center frequencies (Hz) relevant to automotive wind noise
THIRD_OCTAVE_CENTERS = [
    50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630,
    800, 1000, 1250, 1600, 2000, 2500, 3150, 4000,
]


def a_weighting_db(freqs: np.ndarray) -> np.ndarray:
    """IEC 61672 A-weighting curve in dB for an array of frequencies (Hz)."""
    f = np.maximum(freqs, 1.0)
    f2 = f ** 2
    num = (12194.0 ** 2) * (f2 ** 2)
    den = (
        (f2 + 20.6 ** 2)
        * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
        * (f2 + 12194.0 ** 2)
    )
    ra = num / np.maximum(den, 1e-30)
    return 20.0 * np.log10(np.maximum(ra, 1e-30)) + 2.0


def parse_openfoam_scalar_probes(probe_file: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse OpenFOAM postProcessing/acousticProbes/<time>/p into (times, pressures_Pa).
    OpenFOAM incompressible solvers store kinematic pressure p/rho [m^2/s^2], so we multiply by AIR_DENSITY.
    """
    times = []
    rows = []
    with probe_file.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            try:
                t = float(parts[0])
                vals = [float(v) * AIR_DENSITY for v in parts[1:]]
                if vals:
                    times.append(t)
                    rows.append(vals)
            except ValueError:
                continue
    if not times:
        return np.array([]), np.empty((0, 0))
    return np.array(times, dtype=np.float64), np.array(rows, dtype=np.float64)


def detect_whistle_peaks(freqs: np.ndarray, spl_db: np.ndarray, speed_ms: float) -> list[dict[str, Any]]:
    """Detect tonal whistling peaks protruding >= 6 dB above the local broadband noise floor."""
    if len(freqs) < 16:
        return []
    # Restrict search to audible automotive whistle band (150 Hz to Nyquist*0.92)
    f_max = min(float(freqs[-1]) * 0.92, 6000.0)
    mask = (freqs >= 150.0) & (freqs <= f_max)
    if mask.sum() < 10:
        return []

    f_band = freqs[mask]
    s_band = spl_db[mask]

    # Estimate broadband baseline using median filter
    win = max(7, min(31, (len(s_band) // 8) | 1))
    baseline = signal.medfilt(s_band, kernel_size=win)
    prominence_curve = s_band - baseline

    peaks, props = signal.find_peaks(prominence_curve, height=5.5, distance=max(3, len(s_band) // 40))
    results = []
    for idx in peaks:
        freq_hz = float(f_band[idx])
        level_db = float(s_band[idx])
        prom_db = float(prominence_curve[idx])
        # Strouhal characteristic length estimate (St ~ 0.2 for circular/bluff crossbars & slots)
        est_feature_mm = round((0.20 * speed_ms / max(freq_hz, 1.0)) * 1000.0, 1)
        results.append(
            {
                "frequency_hz": round(freq_hz, 1),
                "level_db": round(level_db, 1),
                "prominence_db": round(prom_db, 1),
                "est_strouhal_feature_mm": est_feature_mm,
            }
        )
    results.sort(key=lambda x: x["prominence_db"], reverse=True)
    return results[:5]


def synthesize_probe_wav(times: np.ndarray, p_pa: np.ndarray, out_wav: Path, target_sr: int = 16000) -> bool:
    """Synthesize a listenable .wav audio preview of unsteady wind pressure fluctuations.
    Repeats the steady-state transient segment with smooth crossfade so the user gets a ~2.5s loopable clip.
    """
    if len(times) < 64:
        return False
    dt = float(np.median(np.diff(times)))
    if dt <= 0:
        return False
    fs = 1.0 / dt

    # Remove DC offset & linear drift
    p_fluc = signal.detrend(p_pa - np.mean(p_pa))
    if np.std(p_fluc) < 1e-9:
        return False

    # High-pass above 60 Hz to strip slow flow-settling drift
    if fs > 200.0:
        sos = signal.butter(3, 60.0, btype="highpass", fs=fs, output="sos")
        p_fluc = signal.sosfiltfilt(sos, p_fluc)

    # Resample to standard audio sample rate (16 kHz)
    n_target = max(256, int(round(len(p_fluc) * (target_sr / fs))))
    audio = signal.resample(p_fluc, n_target)

    # Apply Tukey window and loop with overlap-add to reach ~2.5 seconds for easy listening
    desired_samples = int(target_sr * 2.5)
    if len(audio) < desired_samples and len(audio) > 400:
        fade = min(len(audio) // 5, int(0.03 * target_sr))
        hop = len(audio) - fade
        reps = max(1, int(math.ceil(desired_samples / hop)))
        win = np.ones(len(audio))
        ramp = np.linspace(0.0, 1.0, fade)
        win[:fade] = ramp
        win[-fade:] = ramp[::-1]
        seg = audio * win
        out_buf = np.zeros(reps * hop + fade)
        for r in range(reps):
            start = r * hop
            out_buf[start : start + len(seg)] += seg
        audio = out_buf[:desired_samples]

    # Normalize gently to -3 dBFS
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-12:
        return False
    audio_norm = np.clip(audio / peak * 0.72, -1.0, 1.0)
    pcm16 = (audio_norm * 32767.0).astype(np.int16)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out_wav), target_sr, pcm16)
    return True


def analyze_transient_acoustics(
    case_dir: Path,
    probes_meta: list[dict[str, Any]],
    speed_ms: float,
    discard_initial_frac: float = 0.25,
) -> dict[str, Any]:
    """Analyze all virtual microphone probes from a transient OpenFOAM run."""
    probe_root = case_dir / "postProcessing" / "acousticProbes"
    if not probe_root.exists():
        return {"available": False, "reason": "No transient acousticProbes data found"}

    # Gather all time directories sorted numerically and concatenate
    time_dirs = []
    for d in probe_root.iterdir():
        if d.is_dir() and (d / "p").exists():
            try:
                time_dirs.append((float(d.name), d / "p"))
            except ValueError:
                pass
    if not time_dirs:
        return {"available": False, "reason": "No pressure probe time series found"}
    time_dirs.sort(key=lambda x: x[0])

    all_t, all_p = [], []
    last_t = -1.0
    for _, pfile in time_dirs:
        t, p = parse_openfoam_scalar_probes(pfile)
        if len(t) == 0:
            continue
        keep = t > last_t + 1e-12
        if np.any(keep):
            all_t.append(t[keep])
            all_p.append(p[keep])
            last_t = float(t[keep][-1])

    if not all_t:
        return {"available": False, "reason": "Probe file contained no valid samples"}

    times = np.concatenate(all_t)
    pressures = np.vstack(all_p)  # shape: (N_samples, N_probes)

    # Discard initial startup transient so statistics reflect developed shedding
    start_idx = int(len(times) * discard_initial_frac)
    if len(times) - start_idx < 32:
        start_idx = 0
    times_ss = times[start_idx:]
    pressures_ss = pressures[start_idx:, :]

    dt = float(np.median(np.diff(times_ss)))
    fs = 1.0 / dt if dt > 0 else 1.0
    audio_dir = case_dir / "renders" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    probe_results = []
    max_oaspl_dba = 0.0
    all_whistles = []

    n_probes = pressures_ss.shape[1]
    for i in range(n_probes):
        meta = probes_meta[i] if i < len(probes_meta) else {"name": f"probe_{i}", "label": f"Probe {i}", "pos": [0, 0, 0]}
        p_sig = pressures_ss[:, i]
        p_fluc = signal.detrend(p_sig - np.mean(p_sig))
        p_rms = float(np.sqrt(np.mean(p_fluc ** 2)))
        oaspl_db = float(20.0 * np.log10(max(p_rms, 1e-12) / P_REF_ACOUSTIC))

        nperseg = min(len(p_fluc), max(64, 2 ** int(math.floor(math.log2(max(64, len(p_fluc) // 2))))))
        freqs, psd = signal.welch(p_fluc, fs=fs, window="hann", nperseg=nperseg, scaling="spectrum")
        # Convert mean-square pressure spectrum [Pa^2] -> SPL [dB re 20 uPa]
        spl_db = 10.0 * np.log10(np.maximum(psd, 1e-24) / (P_REF_ACOUSTIC ** 2))
        a_wt = a_weighting_db(freqs)
        spl_dba = spl_db + a_wt

        # Overall A-weighted SPL (integrate A-weighted energy across >20 Hz)
        valid_f = freqs >= 20.0
        if np.any(valid_f):
            p2_a = np.sum(psd[valid_f] * (10.0 ** (a_wt[valid_f] / 10.0)))
            oaspl_dba = float(10.0 * np.log10(max(p2_a, 1e-24) / (P_REF_ACOUSTIC ** 2)))
        else:
            oaspl_dba = oaspl_db

        # 1/3-octave band levels
        octave_bands = []
        for fc in THIRD_OCTAVE_CENTERS:
            f_lo = fc / (2.0 ** (1.0 / 6.0))
            f_hi = fc * (2.0 ** (1.0 / 6.0))
            if f_lo > freqs[-1]:
                break
            bmask = (freqs >= f_lo) & (freqs < f_hi)
            if np.any(bmask):
                band_e = float(np.sum(psd[bmask]))
                band_db = float(10.0 * np.log10(max(band_e, 1e-24) / (P_REF_ACOUSTIC ** 2)))
                octave_bands.append({"fc_hz": fc, "spl_db": round(band_db, 1)})

        whistles = detect_whistle_peaks(freqs, spl_db, speed_ms)
        for w in whistles:
            all_whistles.append({**w, "probe": meta["name"], "probe_label": meta["label"]})

        wav_name = f"{meta['name']}.wav"
        has_wav = synthesize_probe_wav(times_ss, p_sig, audio_dir / wav_name)

        # Downsample spectrum to ~250 points for snappy Plotly rendering
        step = max(1, len(freqs) // 250)
        probe_results.append(
            {
                "name": meta["name"],
                "label": meta["label"],
                "pos": meta["pos"],
                "p_rms_pa": round(p_rms, 4),
                "oaspl_db": round(oaspl_db, 1),
                "oaspl_dba": round(oaspl_dba, 1),
                "whistles": whistles,
                "wav_file": f"audio/{wav_name}" if has_wav else None,
                "freqs_hz": [round(float(x), 1) for x in freqs[::step]],
                "spl_db": [round(float(x), 1) for x in spl_db[::step]],
                "spl_dba": [round(float(x), 1) for x in spl_dba[::step]],
                "third_octave": octave_bands,
            }
        )
        max_oaspl_dba = max(max_oaspl_dba, oaspl_dba)

    all_whistles.sort(key=lambda x: x["prominence_db"], reverse=True)
    return {
        "available": True,
        "sample_rate_hz": round(fs, 1),
        "nyquist_hz": round(0.5 * fs, 1),
        "duration_s": round(float(times_ss[-1] - times_ss[0]), 4),
        "n_samples": int(len(times_ss)),
        "max_oaspl_dba": round(max_oaspl_dba, 1),
        "top_whistle": all_whistles[0] if all_whistles else None,
        "whistle_count": len(all_whistles),
        "probes": probe_results,
    }


def compute_proudman_acoustic_power_db(k: np.ndarray, omega: np.ndarray, c0: float = 343.0) -> np.ndarray:
    """Compute Proudman broadband acoustic power level L_w [dB re 1e-12 W/m^3] from steady RANS k & omega.
    P_A = alpha_eps * rho * epsilon * M_t^5, where epsilon = 0.09 * k * omega, M_t = sqrt(2k) / c0.
    """
    k_pos = np.maximum(k, 1e-10)
    om_pos = np.maximum(omega, 1e-6)
    eps = 0.09 * k_pos * om_pos
    mt = np.sqrt(2.0 * k_pos) / c0
    alpha_eps = 0.1
    pa = alpha_eps * AIR_DENSITY * eps * (mt ** 5)
    return 10.0 * np.log10(np.maximum(pa, 1e-18) / 1e-12)
