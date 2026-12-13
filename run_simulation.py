"""
run_simulation.py
-----------------
Reproduces every number and figure of the final report.

    python run_simulation.py               # full study, 1000 Monte Carlo trials
    python run_simulation.py --quick       # 100 trials, for a fast check
    python run_simulation.py --trials 500

Figures go to figures/, numbers to results/results.json, and the console
output to results/run_log.txt.  All random generators are seeded, so a given
trial count reproduces exactly.  Monte Carlo loops use all CPU cores.
"""

import os
import sys
import json
import time
import argparse
from multiprocessing import Pool, cpu_count

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

from waveform_config import WaveformConfig, CFG_59GHZ, C_LIGHT        # noqa
from waveform_design import (REQ_77GHZ, design_waveform, min_cp_ratio,  # noqa
                             sir_ici_db)
from ofdm_transmitter import generate_tx_grid, papr_db, noise_enhancement_db  # noqa
from channel_model import (Target, BUDGET, propagate_fd, propagate_td,  # noqa
                           diagonal_channel, target_paths, cn, validate_scenario)
import radar_receiver as rx                                            # noqa
import detection as det                                                # noqa
import crlb                                                            # noqa
import comms                                                           # noqa
import visualisation as viz                                            # noqa

FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
R_MIN = 2.0

SCENE = [
    Target("oncoming car", 18.5, -8.0, rcs=10.0),
    Target("lead car", 35.0, 15.0, rcs=10.0),
    Target("stationary car", 50.0, 0.0, rcs=10.0),
    Target("pedestrian", 62.0, -1.5, rcs=1.0),
]


class Tee:
    def __init__(self, path):
        self.f = open(path, "w")
        self.o = sys.stdout

    def write(self, s):
        self.o.write(s)
        self.f.write(s)

    def flush(self):
        self.o.flush()
        self.f.flush()


def banner(t):
    print("\n" + "=" * 88 + "\n" + t + "\n" + "=" * 88)


COMPUTE_TIME = {}


def _timed(args):
    fn, job = args
    t0 = time.time()
    out = fn(job)
    return out, time.time() - t0


def pmap(fn, jobs, tag=None):
    """Run fn over jobs on all CPU cores.  With a tag, each job's result is
    cached in results/cache/, so an interrupted run resumes where it stopped
    (delete that folder to force a fresh computation)."""
    import pickle
    paths = ([os.path.join(RES, "cache", f"{tag}_{i:03d}.pkl") for i in range(len(jobs))]
             if tag else [None] * len(jobs))
    todo = [i for i, p in enumerate(paths) if p is None or not os.path.exists(p)]
    n = cpu_count()
    work = [(fn, jobs[i]) for i in todo]
    if n > 1 and len(work) > 1:
        with Pool(n) as pool:
            done = pool.map(_timed, work)
    else:
        done = []
        for i, w in zip(todo, work):
            res = _timed(w)
            done.append(res)
            if tag:
                os.makedirs(os.path.dirname(paths[i]), exist_ok=True)
                with open(paths[i], "wb") as f:
                    pickle.dump(res, f)
    out = [None] * len(jobs)
    for i, res in zip(todo, done):
        out[i] = res
        if tag and n > 1:
            os.makedirs(os.path.dirname(paths[i]), exist_ok=True)
            with open(paths[i], "wb") as f:
                pickle.dump(res, f)
    for i, p in enumerate(paths):
        if out[i] is None:
            with open(p, "rb") as f:
                out[i] = pickle.load(f)
    if tag:
        COMPUTE_TIME[tag] = sum(o[1] for o in out)
    return [o[0] for o in out]


def make_cfg(d, M=None):
    return WaveformConfig("77 GHz (derived)", REQ_77GHZ.fc, d["B"], d["N"],
                          d["M"] if M is None else M, d["T_cp"])


# ----------------------------------------------------------------------
# E0  waveform design
# ----------------------------------------------------------------------
def e0_design(res):
    banner("E0  WAVEFORM DESIGN FROM THE SENSING REQUIREMENT")
    d = design_waveform(REQ_77GHZ, verbose=True)
    cfg = make_cfg(d)
    cfg.print_summary()
    for lab, r in (("5G NR normal CP (7 %)", 0.07), ("T/4", 0.25)):
        Rm = r * C_LIGHT ** 2 * REQ_77GHZ.ici_budget / (4 * REQ_77GHZ.v_max * REQ_77GHZ.fc)
        print(f"  largest R_max at v_max = 30 m/s with {lab:<22}: {Rm:6.1f} m")
    viz.fig_design(REQ_77GHZ, d, FIG, min_cp_ratio)
    viz.fig_cp_ratio(REQ_77GHZ, d, FIG, min_cp_ratio)
    res["design"] = {
        "B": d["B"], "N": d["N"], "M": d["M"], "delta_f": d["delta_f"],
        "T": d["T"], "T_cp": d["T_cp"], "N_cp": d["N_cp"], "T_sym": d["T_sym"],
        "df_min": d["df_min"], "eta": REQ_77GHZ.ici_budget,
        "eta_exact": REQ_77GHZ.eta_exact,
        "achieved": d["achieved"],
        "checks": [[a, float(v), op, float(l)] for a, v, op, l in d["checks"]],
        "Rmax_nr_normal_cp": 0.07 * C_LIGHT ** 2 * 0.05 / (4 * 30 * 77e9),
        "Rmax_quarter_cp": 0.25 * C_LIGHT ** 2 * 0.05 / (4 * 30 * 77e9),
    }
    return d, cfg


# ----------------------------------------------------------------------
# E1  scene with radar-equation amplitudes and CFAR detection
# ----------------------------------------------------------------------
def e1_scene(cfg, res):
    banner("E1  ROAD SCENE: RADAR EQUATION, CA-CFAR, SUB-BIN REFINEMENT")
    b = BUDGET
    print(f"  link budget: Pt = {b.Pt_dbm} dBm, G = {b.G_dbi} dBi (Tx and Rx), "
          f"NF = {b.NF_db} dB, T0 = {b.T0} K")
    validate_scenario(cfg, SCENE)
    rng = np.random.default_rng(42)
    X, _ = generate_tx_grid(cfg.M, cfg.N, "qpsk", rng=rng)
    Y, H = propagate_fd(cfg, X, SCENE, rng)
    RDMp, rp, vp, D = rx.range_doppler_map(cfg, Y, X, "hann", 2, 2)
    RDM0, r0, v0, _ = rx.range_doppler_map(cfg, Y, X, "hann", 1, 1)
    cfar = det.CACFAR(pfa=1e-6)
    Dw = D * rx.make_2d_window(cfg.M, cfg.N, "hann")
    dets = det.detect_scene(cfg, RDM0, r0, v0, RDMp, rp, vp, cfar, Dw=Dw)
    rows, false = det.match(SCENE, dets, cfg)
    dets_raw = det.detect_scene(cfg, RDM0, r0, v0, RDMp, rp, vp, cfar,
                                interpolate=False)
    rows_raw, _ = det.match(SCENE, dets_raw, cfg)
    gain = 10 * np.log10(cfg.M * cfg.N)
    print(f"  CA-CFAR: N_ref = {cfar.n_ref}, P_fa = 1e-6, alpha = "
          f"{10*np.log10(cfar.alpha):.2f} dB;  coherent gain MN = {gain:.1f} dB\n")
    print(f"  {'target':<16}{'RCS':>6}{'SNR/elem':>10}{'true R,v':>18}"
          f"{'estimate':>20}{'|eR| cm':>9}{'|ev| m/s':>10}")
    out = []
    for t, r in zip(SCENE, rows):
        s = t.snr_db(cfg)
        if r["detected"]:
            print(f"  {t.name:<16}{t.rcs:6.1f}{s:9.1f} dB{t.R:9.2f},{t.v:+7.2f}"
                  f"{r['R_hat']:11.3f},{r['v_hat']:+8.3f}{100*abs(r['err_R']):9.3f}"
                  f"{abs(r['err_v']):10.4f}")
        else:
            print(f"  {t.name:<16} NOT DETECTED")
        out.append({**r, "rcs": t.rcs, "snr_db": s})
    eR = np.array([r["err_R"] for r in rows if r["detected"]])
    ev = np.array([r["err_v"] for r in rows if r["detected"]])
    eRr = np.array([r["err_R"] for r in rows_raw if r["detected"]])
    evr = np.array([r["err_v"] for r in rows_raw if r["detected"]])
    rm = lambda e: float(np.sqrt(np.mean(e ** 2)))
    print(f"\n  false alarms: {len(false)}")
    print(f"  RMSE with interpolation   : {100*rm(eR):.3f} cm, {rm(ev):.4f} m/s")
    print(f"  RMSE grid only (no interp): {100*rm(eRr):.3f} cm, {rm(evr):.4f} m/s")
    print(f"  padded bin sizes: {rp[1]-rp[0]:.4f} m, {vp[1]-vp[0]:.4f} m/s")
    viz.fig_grids(X, D, H, FIG)
    viz.fig_scene(rx.to_db(RDMp), rp, vp, SCENE, dets, cfg, FIG)
    res["scene"] = {"rows": out, "false_alarms": len(false),
                    "rmse_R_cm": 100 * rm(eR), "rmse_v": rm(ev),
                    "rmse_R_cm_grid": 100 * rm(eRr), "rmse_v_grid": rm(evr),
                    "bin_R": float(rp[1] - rp[0]), "bin_v": float(vp[1] - vp[0]),
                    "cfar_nref": cfar.n_ref, "cfar_alpha_db": 10 * np.log10(cfar.alpha),
                    "gain_db": gain}


# ----------------------------------------------------------------------
# E2  windowing
# ----------------------------------------------------------------------
HARRIS_3DB = {"rect": 0.89, "hamming": 1.30, "hann": 1.44, "blackman": 1.68}


def e2_windows(cfg, res):
    banner("E2  WINDOWING: SIDELOBES, MAINLOBE WIDTH, MASKING")
    rng = np.random.default_rng(7)
    X, _ = generate_tx_grid(cfg.M, cfg.N, "qpsk", rng=rng)
    lone = [Target("reflector", 30.0, 10.0, snr_db=0.0)]
    Y, _ = propagate_fd(cfg, X, lone, rng, noise=False)
    # masking pair: weak target 40 dB down, 5 m (16.7 resolution cells)
    # further, i.e. outside the CFAR reference window (11 range cells), so
    # that only the window sidelobes can hide it
    sep, contrast = 5.0, 40.0
    # the strong target sits half a range cell off the grid (worst-case
    # leakage); the weak one 5 m further out at the same velocity
    R_s = 30.0 + 0.5 * cfg.range_resolution
    pair = [Target("strong", R_s, 10.0, snr_db=10.0),
            Target("weak", R_s + sep, 10.0, snr_db=10.0 - contrast)]
    Yp, _ = propagate_fd(cfg, X, pair, np.random.default_rng(8))
    cfar = det.CACFAR(pfa=1e-6)
    cuts, table = {}, []
    labels = {"rect": "rectangular", "hann": "Hann", "hamming": "Hamming",
              "blackman": "Blackman"}
    for w in ("rect", "hamming", "hann", "blackman"):
        RDM, r_ax, v_ax, _ = rx.range_doppler_map(cfg, Y, X, w, 8, 2)
        iv = np.unravel_index(np.argmax(np.abs(RDM)), RDM.shape)[0]
        cut = 20 * np.log10(np.abs(RDM[iv]) + 1e-15)
        cut -= cut.max()
        pslr, width, null = rx.range_cut_metrics(cut, r_ax)
        cuts[labels[w]] = cut
        Rp, rp, vp, _ = rx.range_doppler_map(cfg, Yp, X, w, 2, 2)
        R0, r0, v0, _ = rx.range_doppler_map(cfg, Yp, X, w, 1, 1)
        d = det.detect_scene(cfg, R0, r0, v0, Rp, rp, vp, cfar)
        found = any(abs(x["range_m"] - R_s - sep) < 0.5 for x in d)
        n_false = len([x for x in d if min(abs(x["range_m"] - R_s),
                                           abs(x["range_m"] - R_s - sep)) > 0.5])
        w_norm = width / cfg.range_resolution
        print(f"  {w:<9} first null {null/cfg.range_resolution:4.2f} dR  "
              f"PSLR = {pslr:5.1f} dB  -3 dB width = {100*width:5.1f} cm "
              f"= {w_norm:.2f} dR (Harris {HARRIS_3DB[w]:.2f})  weak: "
              f"{'detected' if found else 'MASKED'}, false alarms {n_false}")
        table.append({"window": w, "pslr_db": float(pslr), "width_m": float(width),
                      "width_dR": float(w_norm), "harris_dR": HARRIS_3DB[w],
                      "first_null_dR": float(null / cfg.range_resolution),
                      "weak_detected": bool(found), "false_alarms": n_false})
    viz.fig_windows(cuts, r_ax, FIG)
    res["windows"] = {"table": table, "contrast_db": contrast, "separation_m": sep}


# ----------------------------------------------------------------------
# E3  CFAR: P_fa and P_d
# ----------------------------------------------------------------------
def _noise_frame(args):
    cfg, seed, alphas = args
    rng = np.random.default_rng(seed)
    X, _ = generate_tx_grid(cfg.M, cfg.N, "qpsk", rng=rng)
    W = cn((cfg.M, cfg.N), rng)
    RDM0, _, _, _ = rx.range_doppler_map(cfg, W, X, "hann", 1, 1)
    P = np.abs(RDM0) ** 2
    s = det.CACFAR().statistic(P)
    return [int(np.sum(s > a)) for a in alphas], float(P.mean()), P.size


def _pd_trials(args):
    cfg, snr, seeds, alphas, sig2 = args
    c = det.CACFAR()
    hits = np.zeros((2, len(alphas)))
    for seed in seeds:
        rng = np.random.default_rng(seed)
        R = 10 + 60 * rng.random()
        v = -25 + 50 * rng.random()
        X, _ = generate_tx_grid(cfg.M, cfg.N, "qpsk", rng=rng)
        Y, _ = propagate_fd(cfg, X, [Target("t", R, v, snr_db=snr)], rng)
        RDM0, r0, v0, _ = rx.range_doppler_map(cfg, Y, X, "hann", 1, 1)
        P = np.abs(RDM0) ** 2
        ir = int(round(R / (r0[1] - r0[0])))
        iv = int(np.argmin(np.abs(v0 - v)))
        blk = P[np.arange(iv - 1, iv + 2) % cfg.M][:, ir - 1:ir + 2]
        a, b = np.unravel_index(np.argmax(blk), blk.shape)
        cv, cr = (iv - 1 + a) % cfg.M, ir - 1 + b
        hv, hr = c.gv + c.tv, c.gr + c.tr
        box = P[np.arange(cv - hv, cv + hv + 1) % cfg.M][:, max(0, cr - hr):cr + hr + 1]
        inner = P[np.arange(cv - c.gv, cv + c.gv + 1) % cfg.M][:, cr - c.gr:cr + c.gr + 1]
        n_ref = box.size - inner.size
        noise = (box.sum() - inner.sum()) / n_ref
        for j, (al, ideal) in enumerate(alphas):
            hits[0, j] += P[cv, cr] / noise > al
            hits[1, j] += P[cv, cr] / sig2 > ideal
    return hits


def e3_cfar(cfg, res, trials):
    banner("E3  CA-CFAR: FALSE-ALARM AND DETECTION PROBABILITY")
    c = det.CACFAR()
    pfas = np.array([1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
    alphas = [det.cfar_alpha(c.n_ref, p) for p in pfas]
    n_frames = max(30, trials // 3)
    t0 = time.time()
    out = pmap(_noise_frame, [(cfg, 900000 + k, alphas) for k in range(n_frames)],
               tag=f"e3noise_{n_frames}")
    counts = np.sum([o[0] for o in out], axis=0)
    cells = sum(o[2] for o in out)
    sig2 = float(np.mean([o[1] for o in out]))
    pfa_meas = counts / cells
    print(f"  {n_frames} noise-only frames, {cells:.3g} cells, guard (2,3), "
          f"training (4,8), N_ref = {c.n_ref}")
    for p, m, k in zip(pfas, pfa_meas, counts):
        print(f"    design P_fa = {p:.0e}   measured = {m:.2e}   ({k} exceedances)")
    snr = np.arange(-50, -29, 2.0)
    pd_pfas = (1e-4, 1e-6)
    al = [(det.cfar_alpha(c.n_ref, p), -np.log(p)) for p in pd_pfas]
    jobs = [(cfg, s, range(700000 + 10000 * i, 700000 + 10000 * i + trials), al, sig2)
            for i, s in enumerate(snr)]
    hits = pmap(_pd_trials, jobs, tag=f"e3pd_{trials}")
    pd = {}
    for j, p in enumerate(pd_pfas):
        pd[f"CA-CFAR, $P_{{fa}}$=1e{int(np.log10(p))}"] = [h[0, j] / trials for h in hits]
        pd[f"ideal, $P_{{fa}}$=1e{int(np.log10(p))}"] = [h[1, j] / trials for h in hits]
    print(f"\n  P_d over {trials} trials per point (random R, v):")
    for k, s in enumerate(snr):
        print("    SNR = %5.1f dB  " % s + "  ".join(
            f"{lab.split(',')[0][:7]} {lab[-4:]}: {pd[lab][k]:.3f}" for lab in pd))
    cfar_loss = {}
    for p in pd_pfas:
        tag = f"1e{int(np.log10(p))}"
        a = np.interp(0.5, pd[f"CA-CFAR, $P_{{fa}}$={tag}"], snr)
        b = np.interp(0.5, pd[f"ideal, $P_{{fa}}$={tag}"], snr)
        cfar_loss[tag] = (float(a), float(b))
        print(f"  P_d = 0.5 at P_fa={tag}: CFAR {a:.2f} dB, ideal {b:.2f} dB, "
              f"CFAR loss {a-b:.2f} dB")
    print(f"  compute time {COMPUTE_TIME[f'e3noise_{n_frames}'] + COMPUTE_TIME[f'e3pd_{trials}']:.0f} s")
    viz.fig_cfar(snr, pd, pfas, pfa_meas, FIG)
    res["cfar"] = {"pfa_design": pfas.tolist(), "pfa_measured": pfa_meas.tolist(),
                   "counts": counts.tolist(), "cells": cells, "n_ref": c.n_ref,
                   "snr": snr.tolist(), "pd": {k: list(map(float, v)) for k, v in pd.items()},
                   "pd50": cfar_loss, "trials": trials, "noise_frames": n_frames}


# ----------------------------------------------------------------------
# E4  Monte Carlo accuracy against the CRLB
# ----------------------------------------------------------------------
def _mc_trials(args):
    cfg, snr, seeds = args
    e = {k: [] for k in ("hann", "rect", "nointerp", "single")}
    fail = {"hann": 0, "rect": 0}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        R = 10 + 60 * rng.random()
        v = -25 + 50 * rng.random()
        X, _ = generate_tx_grid(cfg.M, cfg.N, "qpsk", rng=rng)
        Y, _ = propagate_fd(cfg, X, [Target("t", R, v, snr_db=snr)], rng)
        D = Y / X
        for w in ("hann", "rect"):
            (Rh, vh), (Rg, vg), (R1, v1) = det.fast_estimate(cfg, D, w)
            if abs(Rh - R) > cfg.range_resolution or abs(vh - v) > cfg.velocity_resolution:
                fail[w] += 1
                continue
            e[w].append((Rh - R, vh - v))
            if w == "hann":
                e["nointerp"].append((Rg - R, vg - v))
                e["single"].append((R1 - R, v1 - v))
    return e, fail


def _stats(err):
    if not err:
        return np.nan, np.nan, np.nan, np.nan
    a = np.array(err)
    return (float(np.sqrt(np.mean(a[:, 0] ** 2))), float(np.sqrt(np.mean(a[:, 1] ** 2))),
            float(np.mean(a[:, 0])), float(np.mean(a[:, 1])))


def e4_crlb(cfg, res, trials):
    banner("E4  MONTE CARLO ACCURACY AGAINST THE CRAMER-RAO LOWER BOUND")
    snr = np.arange(-45, 6, 5.0)
    t0 = time.time()
    out = pmap(_mc_trials, [(cfg, s, range(100000 * (i + 1), 100000 * (i + 1) + trials))
                            for i, s in enumerate(snr)], tag=f"e4_{trials}")
    el = COMPUTE_TIME[f"e4_{trials}"]
    mc = {k: {"R": [], "v": [], "bR": [], "bv": []}
          for k in ("hann", "rect", "nointerp", "single")}
    fails = {"hann": [], "rect": []}
    for e, f in out:
        for k in mc:
            r = _stats(e[k])
            for key, val in zip(("R", "v", "bR", "bv"), r):
                mc[k][key].append(val)
        for k in fails:
            fails[k].append(f[k])
    bound = {"R": crlb.crlb_range(cfg, snr), "v": crlb.crlb_velocity(cfg, snr)}
    pR, pV = crlb.windowed_std(cfg, snr, "hann")
    loss = crlb.efficiency_loss_db(cfg, "hann")
    print(f"  {trials} trials per SNR point; target R ~ U(10,70) m, v ~ U(-25,25) m/s")
    print(f"  predicted Hann efficiency loss: range {loss[0]:.2f} dB, velocity {loss[1]:.2f} dB\n")
    print(f"  {'SNR':>5} | {'Hann R cm':>9} {'rect R cm':>9} {'CRLB cm':>8} | "
          f"{'Hann v':>8} {'rect v':>8} {'CRLB v':>8} | {'bias R cm':>9} | fail H/R")
    for i, s in enumerate(snr):
        print(f"  {s:5.0f} | {100*mc['hann']['R'][i]:9.4f} {100*mc['rect']['R'][i]:9.4f} "
              f"{100*bound['R'][i]:8.4f} | {mc['hann']['v'][i]:8.5f} {mc['rect']['v'][i]:8.5f} "
              f"{bound['v'][i]:8.5f} | {100*mc['hann']['bR'][i]:9.4f} | "
              f"{fails['hann'][i]}/{fails['rect'][i]}")
    # measured gap over the noise-limited region
    sel = (snr >= -35) & (snr <= -10)
    gap = {}
    for k in ("hann", "rect"):
        gap[k] = (float(np.mean(20 * np.log10(np.array(mc[k]["R"])[sel] / bound["R"][sel]))),
                  float(np.mean(20 * np.log10(np.array(mc[k]["v"])[sel] / bound["v"][sel]))))
        print(f"  measured {k:<4} gap to CRLB (-35..-10 dB): range {gap[k][0]:.2f} dB, "
              f"velocity {gap[k][1]:.2f} dB")
    print(f"  Hann, single parabolic step, RMSE at 5 dB: {100*mc['single']['R'][-1]:.4f} cm, "
          f"{mc['single']['v'][-1]:.5f} m/s (iterated: {100*mc['hann']['R'][-1]:.4f} cm, "
          f"{mc['hann']['v'][-1]:.5f} m/s)")
    print(f"  grid-only RMSE at 5 dB: {100*mc['nointerp']['R'][-1]:.2f} cm, "
          f"{mc['nointerp']['v'][-1]:.3f} m/s  (bin/sqrt(12) = "
          f"{100*cfg.range_resolution/2/np.sqrt(12):.2f} cm, "
          f"{cfg.velocity_resolution/2/np.sqrt(12):.3f} m/s)")
    print(f"  compute time {el:.0f} s "
          f"({1000*el/(trials*len(snr)):.1f} ms per trial, two windows)")
    viz.fig_crlb(snr, mc, bound, {"R": pR, "v": pV}, cfg, FIG)
    res["crlb"] = {"snr": snr.tolist(), "mc": mc, "fails": fails, "trials": trials,
                   "crlb_R": bound["R"].tolist(), "crlb_v": bound["v"].tolist(),
                   "pred_R": pR.tolist(), "pred_v": pV.tolist(),
                   "pred_loss_db": loss, "measured_gap_db": gap,
                   "runtime_s": el, "cores": cpu_count()}


# ----------------------------------------------------------------------
# E9  efficiency of four windows against the CRLB (depth on aspect 2)
# ----------------------------------------------------------------------
WINDOWS = ("rect", "hamming", "hann", "blackman")


def _eff_trials(args):
    cfg, snr, seeds = args
    e = {w: [] for w in WINDOWS}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        R = 10 + 60 * rng.random()
        v = -25 + 50 * rng.random()
        X, _ = generate_tx_grid(cfg.M, cfg.N, "qpsk", rng=rng)
        Y, _ = propagate_fd(cfg, X, [Target("t", R, v, snr_db=snr)], rng)
        D = Y / X
        for w in WINDOWS:
            (Rh, vh), _, _ = det.fast_estimate(cfg, D, w)
            if abs(Rh - R) <= cfg.range_resolution and abs(vh - v) <= cfg.velocity_resolution:
                e[w].append((Rh - R, vh - v))
    return e


def e9_window_efficiency(cfg, res, trials):
    banner("E9  ESTIMATOR EFFICIENCY OF FOUR WINDOWS (PREDICTED AND MEASURED)")
    snr = np.array([-30.0, -20.0, -10.0])
    out = pmap(_eff_trials, [(cfg, s, range(500000 + 10000 * i, 500000 + 10000 * i + trials))
                             for i, s in enumerate(snr)], tag=f"e9_{trials}")
    cR, cV = crlb.crlb_range(cfg, snr), crlb.crlb_velocity(cfg, snr)
    table = []
    print(f"  {trials} trials at each of SNR = {snr.tolist()} dB, same noise for all windows")
    for w in WINDOWS:
        rR = np.array([np.sqrt(np.mean(np.array(o[w])[:, 0] ** 2)) for o in out])
        rV = np.array([np.sqrt(np.mean(np.array(o[w])[:, 1] ** 2)) for o in out])
        mR = float(np.mean(20 * np.log10(rR / cR)))
        mV = float(np.mean(20 * np.log10(rV / cV)))
        pR, pV = crlb.efficiency_loss_db(cfg, w)
        print(f"  {w:<9} predicted {pR:5.2f} / {pV:5.2f} dB   measured {mR:5.2f} / {mV:5.2f} dB"
              "   (range / velocity)")
        table.append({"window": w, "pred_R": float(pR), "pred_V": float(pV),
                      "meas_R": mR, "meas_V": mV})
    print(f"  compute time {COMPUTE_TIME[f'e9_{trials}']:.0f} s")
    names = ["rect.", "Hamming", "Hann", "Blackman"]
    viz.fig_window_eff(names, [t["pred_R"] for t in table], [t["meas_R"] for t in table],
                       [t["meas_V"] for t in table], FIG)
    res["window_eff"] = {"snr": snr.tolist(), "table": table, "trials": trials}


# ----------------------------------------------------------------------
# E5  payload modulation and removal method
# ----------------------------------------------------------------------
def _payload_trials(args):
    cfg, snr, seeds = args
    e = {k: [] for k in ("qpsk", "zf", "mf", "lmmse")}
    g = 10 ** (snr / 10)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        R = 10 + 60 * rng.random()
        v = -25 + 50 * rng.random()
        tg = [Target("t", R, v, snr_db=snr)]
        Xq, _ = generate_tx_grid(cfg.M, cfg.N, "qpsk", rng=rng)
        Yq, _ = propagate_fd(cfg, Xq, tg, rng)
        Xs, _ = generate_tx_grid(cfg.M, cfg.N, "16qam", rng=rng)
        Ys, _ = propagate_fd(cfg, Xs, tg, rng)
        Ds = {"qpsk": Yq / Xq, "zf": Ys / Xs, "mf": Ys * np.conj(Xs),
              "lmmse": Ys * np.conj(Xs) / (np.abs(Xs) ** 2 + 1 / g)}
        for k, D in Ds.items():
            (Rh, vh), _, _ = det.fast_estimate(cfg, D, "hann")
            if abs(Rh - R) <= cfg.range_resolution and abs(vh - v) <= cfg.velocity_resolution:
                e[k].append((Rh - R, vh - v))
    return e


def e5_payload(cfg, res, trials):
    banner("E5  PAYLOAD: QPSK AGAINST 16-QAM, DIVISION / MATCHED / LMMSE")
    snr = np.arange(-40, 21, 5.0)
    t0 = time.time()
    out = pmap(_payload_trials, [(cfg, s, range(300000 + 10000 * i, 300000 + 10000 * i + trials))
                                 for i, s in enumerate(snr)], tag=f"e5_{trials}")
    el = COMPUTE_TIME[f"e5_{trials}"]
    names = {"qpsk": "QPSK (all methods)", "zf": "16-QAM, division",
             "mf": "16-QAM, matched filter", "lmmse": "16-QAM, LMMSE"}
    curves, cv, nfail = {}, {}, {}
    for k in names:
        st = [_stats(o[k]) for o in out]
        curves[names[k]] = [s[0] for s in st]
        cv[k] = [s[1] for s in st]
        nfail[k] = [trials - len(o[k]) for o in out]
    ne = noise_enhancement_db("16qam")
    print(f"  {trials} trials per point;  predicted division penalty for 16-QAM = "
          f"10log10 E[1/|X|^2] = {ne:.2f} dB")
    print(f"  {'SNR':>5} " + " ".join(f"{names[k][:18]:>20}" for k in names) + "   (range RMSE, cm)")
    for i, s in enumerate(snr):
        print(f"  {s:5.0f} " + " ".join(f"{100*curves[names[k]][i]:20.4f}" for k in names)
              + "   fails " + "/".join(str(nfail[k][i]) for k in names))
    sel = (snr >= -30) & (snr <= -10)
    q = np.array(curves[names["qpsk"]])
    pen = {k: float(np.mean(20 * np.log10(np.array(curves[names[k]])[sel] / q[sel])))
           for k in ("zf", "mf", "lmmse")}
    hi = snr == 20
    pen_hi = {k: float(20 * np.log10(np.array(curves[names[k]])[hi][0] / q[hi][0]))
              for k in ("zf", "mf", "lmmse")}
    print("  matched-filter self-noise (|X|^2 - 1) H is real and in phase with the"
          " signal,\n  so to first order it does not move the estimate; it raises the map floor:")
    for k in pen:
        print(f"  {names[k]:<24} penalty vs QPSK: {pen[k]:5.2f} dB at -30..-10 dB, "
              f"{pen_hi[k]:5.2f} dB at +20 dB")
    # data-dependent floor of each removal method (noise-free, 16-QAM)
    rng = np.random.default_rng(6)
    Xs, _ = generate_tx_grid(cfg.M, cfg.N, "16qam", rng=rng)
    Ys, _ = propagate_fd(cfg, Xs, [Target("t", 30.0, 10.0, snr_db=20.0)], rng, noise=False)
    floors = {}
    for k in ("zf", "mf", "lmmse"):
        RDM0, _, _, _ = rx.range_doppler_map(cfg, Ys, Xs, "hann", 1, 1, method=k, gamma=100.0)
        P = np.abs(RDM0) ** 2
        iv, ir = np.unravel_index(np.argmax(P), P.shape)
        mask = np.ones_like(P, bool)
        mask[max(0, iv - 8):iv + 9, :] = False
        mask[:, max(0, ir - 8):ir + 9] = False
        floors[k] = float(10 * np.log10(P[mask].mean() / P.max()))
        print(f"  noise-free 16-QAM floor, {names[k]:<24}: {floors[k]:7.1f} dB below the peak")
    wv, wr = rx.window_1d(cfg.M, "hann"), rx.window_1d(cfg.N, "hann")
    kappa = 0.32                                    # E|X|^4 - 1 for 16-QAM
    pred_floor = 10 * np.log10(kappa * np.sum(wv**2) * np.sum(wr**2)
                               / (np.sum(wv)**2 * np.sum(wr)**2))
    floors["mf_predicted"] = float(pred_floor)
    print(f"  predicted matched-filter floor kappa sum(w^2)/(sum w)^2 = {pred_floor:.1f} dB")
    rng = np.random.default_rng(5)
    pap = {}
    for mod in ("qpsk", "16qam"):
        X, _ = generate_tx_grid(cfg.M, cfg.N, mod, rng=rng)
        p = papr_db(X, 4)
        pap[mod] = {"mean": float(p.mean()), "p99": float(np.percentile(p, 99)),
                    "max": float(p.max())}
        print(f"  PAPR {mod:<5} (per symbol, 4x oversampled): mean {p.mean():.2f} dB, "
              f"99th pct {np.percentile(p,99):.2f} dB, max {p.max():.2f} dB")
    print(f"  compute time {el:.0f} s")
    viz.fig_payload(snr, curves, crlb.crlb_range(cfg, snr), FIG)
    res["payload"] = {"snr": snr.tolist(), "range_rmse": curves,
                      "vel_rmse": cv, "fails": nfail, "pred_zf_db": ne,
                      "penalty_low_db": pen, "penalty_high_db": pen_hi,
                      "papr": pap, "floor_db": floors, "trials": trials, "runtime_s": el}


# ----------------------------------------------------------------------
# E6  time-domain validation of the two model assumptions
# ----------------------------------------------------------------------
def e6_timedomain(cfg, res):
    banner("E6  TIME-DOMAIN CHECK OF THE DOPPLER AND CYCLIC-PREFIX ASSUMPTIONS")
    rng = np.random.default_rng(11)
    X, _ = generate_tx_grid(cfg.M, cfg.N, "qpsk", rng=rng)
    eps = np.linspace(0.0, 0.30, 16)
    sir_ici = []
    for e in eps:
        v = e * cfg.wavelength * cfg.delta_f / 2
        p = target_paths(cfg, [Target("t", 30.0, v, snr_db=0.0)])
        Y = propagate_td(cfg, X, p, rng, noise_var=0)
        Hd = diagonal_channel(cfg, p)
        I = Y / X - Hd
        sir_ici.append(10 * np.log10(np.mean(np.abs(Hd) ** 2) / max(np.mean(np.abs(I) ** 2), 1e-30)))
    sir_ici = np.array(sir_ici)
    sir_ici[0] = np.nan
    th_ici = sir_ici_db(eps)
    for e, s, t in zip(eps, sir_ici, th_ici):
        if e > 0:
            print(f"  f_D/df = {100*e:5.1f} %   SIR_ICI sim {s:6.2f} dB   theory {t:6.2f} dB")
    Rs = np.arange(40, 201, 10.0)
    sir_isi, est = [], []
    for R in Rs:
        p = target_paths(cfg, [Target("t", R, 0.0, snr_db=0.0)])
        Y = propagate_td(cfg, X, p, rng, noise_var=0)
        Hd = diagonal_channel(cfg, p)
        I = Y / X - Hd
        sir_isi.append(10 * np.log10(np.mean(np.abs(Hd) ** 2) / max(np.mean(np.abs(I) ** 2), 1e-30)))
        (Rh, vh), _, _ = det.fast_estimate(cfg, Y / X, "hann", r_max=250.0)
        est.append(Rh)
    tau = 2 * Rs / C_LIGHT
    rho = np.clip((tau - cfg.T_cp) / cfg.T, 0, 1)
    with np.errstate(divide="ignore"):
        th_isi = 10 * np.log10((1 - rho) ** 2 / (1 - (1 - rho) ** 2))
    sir_isi = np.array(sir_isi)
    for R, s, t, r in zip(Rs, sir_isi, th_isi, est):
        print(f"  R = {R:5.0f} m   SIR_ISI sim {s:7.2f} dB   theory {t:7.2f} dB   "
              f"estimated R = {r:8.3f} m")
    plot_isi = np.where(np.isfinite(th_isi), sir_isi, np.nan)
    viz.fig_timedomain(eps, sir_ici, th_ici, REQ_77GHZ.ici_budget, Rs,
                       plot_isi, np.where(np.isfinite(th_isi), th_isi, np.nan), cfg.max_range_cp, FIG)
    res["timedomain"] = {"eps": eps.tolist(), "sir_ici": sir_ici.tolist(),
                         "sir_ici_theory": th_ici.tolist(), "R": Rs.tolist(),
                         "sir_isi": sir_isi.tolist(), "sir_isi_theory": th_isi.tolist(),
                         "R_est": est, "sir_at_eta": float(sir_ici_db(REQ_77GHZ.ici_budget))}


# ----------------------------------------------------------------------
# E7  communication data rate
# ----------------------------------------------------------------------
def _rate(args):
    B, N, Ncp, seeds = args
    cfg = WaveformConfig("rate", REQ_77GHZ.fc, B, N, 32, Ncp / B)
    return float(np.mean([comms.measured_rate(cfg, 20.0, 30.0, s)[0] for s in seeds]))


def e7_rate(d, cfg, res):
    banner("E7  COMMUNICATION: ACHIEVABLE DATA RATE")
    B = d["B"]
    Ns = [5000, 4000, 3200, 2500, 2000, 1600, 1250, 1000, 800, 625, 500]
    df = B / np.array(Ns)
    seeds = range(3)
    r_cp = pmap(_rate, [(B, N, d["N_cp"], seeds) for N in Ns])
    r_q = pmap(_rate, [(B, N, N // 4, seeds) for N in Ns])
    print("  V2V tapped delay line, excess delay up to 400 ns, link SNR 20 dB, "
          "relative speed 30 m/s")
    for f, a, b in zip(df, r_cp, r_q):
        print(f"  df = {f/1e3:7.1f} kHz   rate (T_cp = {d['T_cp']*1e9:.0f} ns) = "
              f"{a/1e9:6.3f} Gbit/s   rate (T_cp = T/4) = {b/1e9:6.3f} Gbit/s")
    Ncps = np.arange(0, 501, 25)
    r_t = pmap(_rate, [(B, d["N"], int(n), seeds) for n in Ncps])
    Tcp = Ncps / B
    for t, r in zip(Tcp, r_t):
        print(f"  T_cp = {t*1e9:5.0f} ns  (R_max = {C_LIGHT*t/2:6.1f} m)   "
              f"rate = {r/1e9:6.3f} Gbit/s")
    sel = Ns.index(d["N"])
    gain = r_cp[sel] / r_q[sel]
    k_req = int(np.argmin(np.abs(Ncps - d["N_cp"])))
    print(f"  at the chosen df: rate {r_cp[sel]/1e9:.3f} Gbit/s with the derived CP "
          f"vs {r_q[sel]/1e9:.3f} with T/4 ({100*(gain-1):.1f} % more)")
    marks = [("NR normal CP", 0.07 * d["T"], "C1"), ("delay spread", 400e-9, "0.4"),
             ("C2 (75 m)", d["T_cp"], "g"), ("$T/4$", d["T"] / 4, "C3")]
    viz.fig_rate(df, np.array(r_cp), np.array(r_q), d["df_min"], d["delta_f"],
                 Tcp, np.array(r_t), marks, FIG)
    res["rate"] = {"df": df.tolist(), "rate_cp": r_cp, "rate_quarter": r_q,
                   "Tcp": Tcp.tolist(), "rate_tcp": r_t,
                   "gain_vs_quarter": gain, "rate_selected": r_cp[sel]}


# ----------------------------------------------------------------------
# E8  band comparison
# ----------------------------------------------------------------------
def e8_bands(cfg, res):
    banner("E8  77 GHz AGAINST 5.9 GHz IEEE 802.11p")
    pair = [Target("A", 30.0, 12.0, snr_db=0.0), Target("B", 34.0, 12.0, snr_db=0.0)]
    maps, out = {}, []
    for c, lab in ((cfg, "77 GHz, 500 MHz"), (CFG_59GHZ, "5.9 GHz, 10 MHz")):
        rng = np.random.default_rng(3)
        X, _ = generate_tx_grid(c.M, c.N, "qpsk", rng=rng)
        Y, _ = propagate_fd(c, X, pair, rng)
        Rp, rp, vp, _ = rx.range_doppler_map(c, Y, X, "hann", 8, 2)
        R0, r0, v0, _ = rx.range_doppler_map(c, Y, X, "hann", 1, 1)
        dts = det.detect_scene(c, R0, r0, v0, Rp, rp, vp, det.CACFAR(pfa=1e-6))
        ok = all(any(abs(x["range_m"] - t.R) < 1.0 for x in dts) for t in pair)
        maps[lab] = (rx.to_db(Rp), rp, vp, c, pair)
        print(f"  {lab:<17} dR = {c.range_resolution:6.2f} m  dv = "
              f"{c.velocity_resolution:6.2f} m/s  R_cp = {c.max_range_cp:6.1f} m  "
              f"resolved: {ok}")
        out.append({"band": lab, "dR": c.range_resolution, "dv": c.velocity_resolution,
                    "R_cp": c.max_range_cp, "resolved": ok})
    viz.fig_bands(maps, FIG)
    res["bands"] = out


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="100 trials")
    a = ap.parse_args()
    trials = 100 if a.quick else a.trials
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    sys.stdout = Tee(os.path.join(RES, "run_log.txt"))
    t0 = time.time()
    print("=" * 88)
    print("MONOSTATIC OFDM-ISAC RADAR, FINAL REPORT SIMULATION SUITE".center(88))
    print("Gurijala Yatheendra Reddy (26210053), Venkata Sai Ram (26210177)".center(88))
    print(f"Monte Carlo trials per point: {trials}, CPU cores: {cpu_count()}".center(88))
    print("=" * 88)
    res = {"trials": trials}
    d, cfg = e0_design(res)
    e1_scene(cfg, res)
    e2_windows(cfg, res)
    e6_timedomain(cfg, res)
    e7_rate(d, cfg, res)
    e8_bands(cfg, res)
    e3_cfar(cfg, res, max(100, trials // 2))
    e4_crlb(cfg, res, trials)
    e5_payload(cfg, res, trials)
    e9_window_efficiency(cfg, res, trials)
    res["total_runtime_s"] = time.time() - t0
    res["mc_compute_s"] = sum(COMPUTE_TIME.values())
    with open(os.path.join(RES, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist()
                  if hasattr(o, "tolist") else str(o))
    banner(f"ALL EXPERIMENTS COMPLETE: wall time {time.time()-t0:.0f} s, Monte Carlo "
           f"compute time {sum(COMPUTE_TIME.values()):.0f} s\n(cached Monte Carlo jobs in "
           f"results/cache/ are reused; delete that folder to recompute)")
    print("  figures: figures/    numbers: results/results.json    log: results/run_log.txt")


if __name__ == "__main__":
    main()
