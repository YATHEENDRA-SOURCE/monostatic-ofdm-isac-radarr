"""
visualisation.py
----------------
All figures of the final report, sized for an IEEE two-column page
(single column = 3.5 in).  File names follow the report's figure numbers.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = 299_792_458.0
COL = 3.5
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.0,
    "savefig.dpi": 300, "figure.dpi": 100, "font.family": "serif",
    "mathtext.fontset": "dejavuserif", "axes.titlepad": 3,
})


def _save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    # vector copy for the report (the style guide asks for PDF figures)
    fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  [figure] figures/{name}")
    return path


# Fig. 1 ---------------------------------------------------------------
def fig_design(req, d, outdir, cp_ratio_fn):
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 1.85))
    fig.subplots_adjust(wspace=0.42)

    B = np.logspace(np.log10(50e6), np.log10(2e9), 300)
    ax[0].loglog(B / 1e6, C / (2 * B), color="C0")
    ax[0].axhline(req.dR_max, color="C3", ls="--", lw=0.8)
    ax[0].fill_between(B / 1e6, C / (2 * B), req.dR_max,
                       where=C / (2 * B) <= req.dR_max, color="g", alpha=0.15)
    ax[0].plot(d["B"] / 1e6, d["achieved"]["dR"], "o", color="g", ms=4)
    ax[0].set_xlabel("bandwidth $B$ (MHz)")
    ax[0].set_ylabel(r"$\Delta R$ (m)")
    ax[0].set_title(r"(a) C1: $\Delta R=c/2B$")

    R = np.linspace(10, 160, 300)
    for v, ls in ((15, ":"), (30, "-"), (45, "--")):
        ax[1].plot(R, 100 * cp_ratio_fn(R, v, req.fc, req.ici_budget),
                   color="C0", ls=ls, label=f"$v_{{\\max}}$ = {v} m/s")
    ax[1].axhline(7.0, color="C1", lw=0.8)
    ax[1].text(158, 3.2, "5G NR normal CP", ha="right", color="C1", fontsize=6,
               bbox=dict(fc="w", ec="none", pad=0.5))
    ax[1].axhline(25.0, color="C3", lw=0.8)
    ax[1].text(158, 21.2, "$T/4$ (progress report)", ha="right", color="C3",
               fontsize=6, bbox=dict(fc="w", ec="none", pad=0.5))
    ax[1].plot(req.R_max, 100 * d["achieved"]["cp_ratio"], "o", color="g", ms=4)
    ax[1].set_ylim(0, 45)
    ax[1].set_xlabel(r"required range $R_{\max}$ (m)")
    ax[1].set_ylabel(r"minimum $T_{\rm CP}/T$ (%)")
    ax[1].set_title("(b) C2, C3: minimum CP ratio")
    ax[1].legend(loc="upper left", handlelength=1.6)

    M = np.arange(16, 1025)
    dv = req.wavelength / (2 * M * d["T_sym"])
    ax[2].loglog(M, dv, color="C0")
    ax[2].axhline(req.dv_max, color="C3", ls="--", lw=0.8)
    ax[2].fill_between(M, dv, req.dv_max, where=dv <= req.dv_max,
                       color="g", alpha=0.15)
    ax[2].plot(d["M"], d["achieved"]["dv"], "o", color="g", ms=4)
    ax[2].set_xlabel("symbols per frame $M$")
    ax[2].set_ylabel(r"$\Delta v$ (m/s)")
    ax[2].set_title(r"(c) C4: $\Delta v=\lambda/2MT_{\rm sym}$")
    return _save(fig, outdir, "fig01_design.png")


# Fig. 2 ---------------------------------------------------------------
def fig_grids(X, D, H, outdir):
    fig, ax = plt.subplots(1, 3, figsize=(COL, 1.25), sharey=True)
    sub = (slice(0, 48), slice(0, 96))
    for a, Z, t in zip(ax, (X, D, H), ("(a) $\\arg X$", "(b) $\\arg D$",
                                       "(c) $\\arg H$")):
        a.imshow(np.angle(Z[sub]), aspect="auto", cmap="twilight",
                 interpolation="nearest")
        a.set_title(t)
        a.set_xlabel("subcarrier $n$")
        a.grid(False)
    ax[0].set_ylabel("symbol $m$")
    return _save(fig, outdir, "fig02_grids.png")


# Fig. 3 ---------------------------------------------------------------
def fig_scene(pdb, r_ax, v_ax, targets, dets, cfg, outdir):
    fig, ax = plt.subplots(figsize=(COL, 2.15))
    rm = r_ax <= cfg.max_range_cp
    vm = np.abs(v_ax) <= 30
    mesh = ax.pcolormesh(r_ax[rm], v_ax[vm], pdb[np.ix_(vm, rm)], cmap="turbo",
                         vmin=-70, vmax=0, shading="auto", rasterized=True)
    cb = fig.colorbar(mesh, ax=ax, pad=0.02)
    cb.set_label("power (dB)")
    ax.axhline(0, color="w", ls="--", lw=0.6, alpha=0.6)
    offs = [(6, -14), (6, 6), (-30, 9), (-26, -16)]
    for t, o in zip(targets, offs):
        ax.plot(t.R, t.v, "o", mfc="none", mec="w", ms=8, mew=1.0)
        ax.annotate(t.name, (t.R, t.v), xytext=o, textcoords="offset points",
                    color="w", fontsize=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="k", alpha=0.6, lw=0))
    for d in dets:
        ax.plot(d["range_m"], d["velocity_mps"], "x", color="k", ms=4, mew=1.0)
    ax.set_xlabel("range $R$ (m)")
    ax.set_ylabel("radial velocity $v$ (m/s)")
    ax.grid(False)
    return _save(fig, outdir, "fig03_scene_rdm.png")


# Fig. 4 ---------------------------------------------------------------
def fig_windows(cuts, r_ax, outdir):
    fig, ax = plt.subplots(figsize=(COL, 1.8))
    for (lab, c), col in zip(cuts.items(), ("C0", "C1", "C2", "C3")):
        ax.plot(r_ax, c, color=col, label=lab, lw=0.7)
    ax.set_xlim(20, 40)
    ax.set_ylim(-110, 3)
    ax.set_xlabel("range $R$ (m)")
    ax.set_ylabel("normalised power (dB)")
    ax.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0),
              frameon=False, handlelength=1.5)
    return _save(fig, outdir, "fig05_windows.png")


# Fig. 5 ---------------------------------------------------------------
def fig_cfar(snr, pd, pfa_design, pfa_meas, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(COL, 1.75))
    fig.subplots_adjust(wspace=0.48)
    for (lab, curve), st in zip(pd.items(), ("o-", "s--", "^-", "v--")):
        ax[0].plot(snr, curve, st, ms=2.5, label=lab)
    ax[0].set_xlabel("per-element SNR $\\gamma$ (dB)")
    ax[0].set_ylabel("$P_d$")
    ax[0].set_title("(a) detection probability")
    ax[0].legend(loc="lower right", fontsize=5.5)
    ax[1].loglog(pfa_design, pfa_design, "k:", lw=0.8, label="design")
    ax[1].loglog(pfa_design, pfa_meas, "o-", ms=3, label="measured")
    ax[1].set_xlabel("design $P_{fa}$")
    ax[1].set_ylabel("measured $P_{fa}$")
    ax[1].set_title("(b) false-alarm rate")
    ax[1].legend(loc="upper left")
    return _save(fig, outdir, "fig06_cfar.png")


# Fig. 6 ---------------------------------------------------------------
def fig_crlb(snr, mc, bound, pred, cfg, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(COL, 2.35))
    fig.subplots_adjust(wspace=0.42, bottom=0.36)
    for k, (key, unit, title) in enumerate((("R", "m", "(a) range"),
                                            ("v", "m/s", "(b) velocity"))):
        a = ax[k]
        a.semilogy(snr, mc["nointerp"][key], color="0.6", lw=0.8,
                   label="no refinement (grid)")
        a.semilogy(snr, mc["single"][key], "--", color="0.45", lw=0.8,
                   label="Hann, one parabolic step")
        a.semilogy(snr, mc["hann"][key], "o-", ms=2.5, color="C0", label="Hann, measured")
        a.semilogy(snr, pred[key], ":", color="C3", lw=1.2, label="Hann, predicted (Prop. 2)")
        a.semilogy(snr, mc["rect"][key], "s-", ms=2.5, color="C2", label="rectangular, measured")
        a.semilogy(snr, bound[key], "k--", lw=0.9, label="CRLB")
        a.set_xlabel("SNR $\\gamma$ (dB)")
        a.set_ylabel(f"RMSE ({unit})")
        a.set_title(title)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=6, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.2)
    return _save(fig, outdir, "fig07_crlb.png")


# Fig. 7 ---------------------------------------------------------------
def fig_payload(snr, curves, bound, outdir):
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    for (lab, y), st in zip(curves.items(), ("o-", "s-", "^--", "v-")):
        ax.semilogy(snr, y, st, ms=2.5, label=lab)
    ax.semilogy(snr, bound, "k--", lw=0.9, label="CRLB")
    ax.set_xlabel("per-element SNR $\\gamma$ (dB)")
    ax.set_ylabel("range RMSE (m)")
    ax.legend(loc="lower left", fontsize=6)
    return _save(fig, outdir, "fig08_payload.png")


# Fig. 8 ---------------------------------------------------------------
def fig_timedomain(eps, sir_ici, sir_ici_th, eta, R, sir_isi, sir_isi_th,
                   R_cp, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(COL, 1.8))
    fig.subplots_adjust(wspace=0.42)
    ax[0].plot(100 * eps, sir_ici_th, "k-", lw=0.9, label="theory")
    ax[0].plot(100 * eps, sir_ici, "o", ms=2.8, color="C0", label="time-domain sim.")
    ax[0].axvline(100 * eta, color="C3", ls="--", lw=0.8)
    ax[0].axhline(20, color="0.5", ls=":", lw=0.8)
    ax[0].text(100 * eta + 0.7, 38, "$\\eta$", color="C3")
    ax[0].set_ylim(0, 60)
    ax[0].set_xlabel("$f_D/\\Delta f$ (%)")
    ax[0].set_ylabel("signal-to-ICI ratio (dB)")
    ax[0].set_title("(a) Doppler (assumption 1)")
    ax[0].legend(loc="upper right", fontsize=5.5)
    ax[1].axvspan(R.min(), R_cp, color="0.9", lw=0)
    ax[1].text((R.min() + R_cp) / 2, 30, "no ISI", ha="center", fontsize=6,
               color="0.35")
    ax[1].plot(R, sir_isi_th, "k-", lw=0.9, label="theory")
    ax[1].plot(R, sir_isi, "o", ms=2.8, color="C0", label="time-domain sim.")
    ax[1].axvline(R_cp, color="C3", ls="--", lw=0.8)
    ax[1].text(R_cp + 3, 52, "$cT_{\\rm CP}/2$", color="C3", fontsize=6)
    ax[1].set_ylim(0, 60)
    ax[1].set_xlabel("target range $R$ (m)")
    ax[1].set_ylabel("signal-to-ISI ratio (dB)")
    ax[1].set_title("(b) delay (assumption 2)")
    return _save(fig, outdir, "fig09_timedomain.png")


# Fig. 9 ---------------------------------------------------------------
def fig_rate(df, rate_cp, rate_q, df_min, df_sel, Tcp, rate_tcp, marks, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(COL, 2.3))
    fig.subplots_adjust(wspace=0.45, bottom=0.33, top=0.84)
    ax[0].axvspan(df.min() / 1e3, df_min / 1e3, color="0.88", lw=0)
    ax[0].plot(df / 1e3, rate_cp / 1e9, "o-", ms=2.5, label="$T_{\\rm CP}$ from C2")
    ax[0].plot(df / 1e3, rate_q / 1e9, "s--", ms=2.5, label="$T_{\\rm CP}=T/4$")
    ax[0].axvline(df_sel / 1e3, color="g", ls=":", lw=1)
    ax[0].text(np.sqrt(df.min() * df_min) / 1e3, 2.86, "violates C3", ha="center",
               fontsize=5.5, color="0.3")
    ax[0].set_ylim(2.05, 2.92)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("$\\Delta f$ (kHz)")
    ax[0].set_ylabel("data rate (Gbit/s)")
    ax[0].set_title("(a) rate vs. $\\Delta f$", pad=20)
    ax[0].legend(loc="lower center", fontsize=5.5, bbox_to_anchor=(0.5, -0.62),
                 frameon=False)
    ax[1].plot(Tcp * 1e9, rate_tcp / 1e9, "o-", ms=2.5, color="C0")
    hs = []
    for (lab, t, col), ls in zip(marks, ("-", "--", "-.", ":")):
        hs.append(ax[1].axvline(t * 1e9, color=col, ls=ls, lw=0.9, label=lab))
    ax[1].set_ylim(2.05, 2.92)
    sec = ax[1].secondary_xaxis("top", functions=(lambda t: C * t * 1e-9 / 2,
                                                  lambda r: 2 * r / C * 1e9))
    sec.set_xlabel("$R_{\\max}=cT_{\\rm CP}/2$ (m)", fontsize=6.5)
    sec.tick_params(labelsize=6)
    ax[1].set_xlabel("$T_{\\rm CP}$ (ns)")
    ax[1].set_title("(b) rate vs. CP", pad=20)
    ax[1].legend(handles=hs, loc="lower center", fontsize=5.5, ncol=2,
                 bbox_to_anchor=(0.5, -0.62), frameon=False, handlelength=1.6)
    return _save(fig, outdir, "fig10_rate.png")


# Fig. 10 --------------------------------------------------------------
def fig_bands(maps, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(COL, 1.7), sharey=True)
    for a, (lab, (pdb, r_ax, v_ax, cfg, tg)) in zip(ax, maps.items()):
        rm = r_ax <= 60
        vm = np.abs(v_ax) <= 30
        a.pcolormesh(r_ax[rm], v_ax[vm], pdb[np.ix_(vm, rm)], cmap="turbo",
                     vmin=-50, vmax=0, shading="nearest", rasterized=True)
        for t in tg:
            a.plot(t.R, t.v, "o", mfc="none", mec="w", ms=5, mew=0.8)
        a.set_title(lab)
        a.set_xlabel("range $R$ (m)")
        a.grid(False)
    ax[0].set_ylabel("$v$ (m/s)")
    return _save(fig, outdir, "fig04_bands.png")


# Report figure: minimum CP ratio (single column) ---------------------
def fig_cp_ratio(req, d, outdir, cp_ratio_fn):
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    R = np.linspace(10, 160, 300)
    for vv, ls in ((15, ":"), (30, "-"), (45, "--")):
        ax.plot(R, 100 * cp_ratio_fn(R, vv, req.fc, req.ici_budget), color="C0", ls=ls,
                label=f"$v_{{\\max}}$ = {vv} m/s")
    ax.axhline(7.03, color="C1", lw=0.9)
    ax.text(158, 3.0, "5G NR normal CP", ha="right", color="C1", fontsize=7,
            bbox=dict(fc="w", ec="none", pad=0.5))
    ax.axhline(25.0, color="C3", lw=0.9)
    ax.text(158, 21.0, "$T/4$ CP (IEEE 802.11p)", ha="right", color="C3", fontsize=7,
            bbox=dict(fc="w", ec="none", pad=0.5))
    ax.plot(req.R_max, 100 * d["achieved"]["cp_ratio"], "o", color="g", ms=4.5,
            label="this design")
    ax.set_ylim(0, 45)
    ax.set_xlabel("Maximum range, $R_{\\max}$ (m)")
    ax.set_ylabel("Minimum CP ratio, $T_{\\rm CP}/T$ (%)")
    ax.legend(loc="upper left", handlelength=1.8)
    return _save(fig, outdir, "fig_cp_ratio.png")


# Report figure: measured vs predicted efficiency loss for four windows -
def fig_window_eff(names, pred, meas_R, meas_v, outdir):
    fig, ax = plt.subplots(figsize=(COL, 1.8))
    x = np.arange(len(names))
    ax.bar(x - 0.27, pred, 0.25, color="0.75", label="predicted (Prop. 2)")
    ax.bar(x, meas_R, 0.25, color="C0", label="measured, range")
    ax.bar(x + 0.27, meas_v, 0.25, color="C2", label="measured, velocity")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Loss w.r.t. CRLB (dB)")
    ax.legend(loc="upper left", fontsize=7)
    return _save(fig, outdir, "fig_window_eff.png")
