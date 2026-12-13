"""
live_simulator.py
-----------------
Interactive real-time simulator for the OFDM-ISAC radar of the final report.

Every frame runs the same pipeline as run_simulation.py: a random QPSK grid
is generated, the delay and Doppler phases are applied, noise is added, the
data symbols are divided out, the grid is windowed, a 2D FFT is taken, CA-CFAR
detects the targets and each detection is refined to sub-bin accuracy.  Move
a slider and the whole chain re-runs.

The waveform is the one derived in the report (B = 500 MHz, N = 1600,
T_cp = 502 ns).  Only the number of symbols is reduced (M = 88 instead of 176)
so that a frame computes fast enough to feel interactive; this doubles the
velocity cell to about 6 m/s.  N and T_cp are unchanged, so the range
resolution and the cyclic-prefix range limit are the same as in the report.

If the machine has no display or no tkinter, the script reports that and
renders an animation instead of failing.

Usage
-----
    python live_simulator.py              # interactive sliders
    python live_simulator.py --animate    # render an animation to GIF
"""

import os
import sys
import argparse

import numpy as np
import matplotlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))


def build_config(interactive_grid=True):
    """The derived waveform, with M halved for interactive speed."""
    from waveform_design import REQ_77GHZ, design_waveform
    from waveform_config import WaveformConfig
    d = design_waveform(REQ_77GHZ, verbose=False)
    M = d["M"] // 2 if interactive_grid else d["M"]
    return WaveformConfig(f"77 GHz (M = {M})", REQ_77GHZ.fc, d["B"], d["N"], M,
                          d["T_cp"])


# ----------------------------------------------------------------------
# The physics + processing for one frame.  Shared by both modes.
# ----------------------------------------------------------------------

def compute_frame(cfg, scene, snr_db, window="hann", seed=None):
    from ofdm_transmitter import generate_tx_grid
    from channel_model import propagate_fd
    import radar_receiver as rx
    import detection as det

    for t in scene:
        t._snr_db = snr_db + getattr(t, "rel_db", 0.0)
    rng = np.random.default_rng(seed)
    X, _ = generate_tx_grid(cfg.M, cfg.N, "qpsk", rng=rng)
    Y, _ = propagate_fd(cfg, X, scene, rng)
    RDMp, rp, vp, D = rx.range_doppler_map(cfg, Y, X, window, 2, 2)
    RDM0, r0, v0, _ = rx.range_doppler_map(cfg, Y, X, window, 1, 1)
    Dw = D * rx.make_2d_window(cfg.M, cfg.N, window)
    dets = det.detect_scene(cfg, RDM0, r0, v0, RDMp, rp, vp,
                            det.CACFAR(pfa=1e-6), Dw=Dw)
    rows, false = det.match(scene, dets, cfg)
    return rx.to_db(RDMp), rp, vp, rows, len(false)


# ----------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------

COLOURS = ["#e63946", "#4895ef", "#2a9d8f"]


def draw_road(ax, scene, cfg):
    """Bird's-eye view of the road with the ego radar at the origin."""
    ax.clear()
    max_r = cfg.max_range_cp

    ax.add_patch(matplotlib.patches.Rectangle(
        (0, -6), max_r, 12, color="#1b1f27", zorder=0))
    for y in (-2.0, 2.0):
        ax.plot([0, max_r], [y, y], ls=(0, (10, 10)), color="#4a5160", lw=1)
    ax.plot([0, max_r], [6, 6], color="#2d6a4f", lw=4)
    ax.plot([0, max_r], [-6, -6], color="#2d6a4f", lw=4)

    # Ego radar
    ax.add_patch(matplotlib.patches.Rectangle(
        (-2.5, -1.1), 3.0, 2.2, color="#f1faee", zorder=5))
    ax.text(0.5, -3.4, "ego radar\n(Tx/Rx)", color="#f1faee",
            fontsize=7.5, ha="left")

    # Beam
    ax.add_patch(matplotlib.patches.Polygon(
        [(0, 0), (max_r, 5.5), (max_r, -5.5)],
        color="#e63946", alpha=0.07, zorder=1))

    lanes = [-3.6, 3.4, 5.4]
    for i, t in enumerate(scene):
        y = lanes[i % len(lanes)]
        col = COLOURS[i % len(COLOURS)]
        if abs(t.v) < 0.05:
            ax.plot(t.R, y, marker="^", ms=13, color="#2a9d8f", zorder=6)
        else:
            ax.add_patch(matplotlib.patches.Rectangle(
                (t.R - 1.6, y - 1.0), 3.2, 2.0, color=col, zorder=6))
            ax.arrow(t.R, y, np.clip(t.v * 0.25, -6, 6), 0,
                     head_width=0.7, head_length=0.9,
                     color="#90e0ef" if t.v > 0 else "#ffb703", zorder=7)
        ax.text(t.R, y + 1.6, f"{t.name}\n{t.R:.1f} m, {t.v:+.1f} m/s",
                color="white", fontsize=7, ha="center", clip_on=True)

    ax.set_xlim(-4, max_r)
    ax.set_ylim(-7.5, 10.5)
    ax.set_yticks([])
    ax.set_xlabel("down-range distance (m)")
    ax.set_title("Road scene (ground truth; the receiver never sees these numbers)",
                 fontsize=9, pad=8)
    ax.grid(False)


def draw_rdm(ax, cbar_ax, power_db, r_ax, v_ax, scene, cfg, fig):
    ax.clear()
    r_mask = r_ax <= cfg.max_range_cp
    v_mask = np.abs(v_ax) <= 30
    mesh = ax.pcolormesh(r_ax[r_mask], v_ax[v_mask],
                         power_db[np.ix_(v_mask, r_mask)],
                         cmap="turbo", vmin=-45, vmax=0, shading="auto")
    ax.axhline(0, color="white", ls="--", lw=0.7, alpha=0.5)
    for i, t in enumerate(scene):
        ax.plot(t.R, t.v, "o", mfc="none", mec="white", mew=1.4, ms=12)
    ax.set_xlabel("range R (m)")
    ax.set_ylabel("radial velocity v (m/s)")
    ax.set_title("Live Range-Doppler Map (2D FFT of this frame)", fontsize=9)
    ax.grid(color="white", alpha=0.12, ls=":")
    if cbar_ax is not None and not getattr(fig, "_cbar_done", False):
        fig.colorbar(mesh, cax=cbar_ax, label="power (dB)")
        fig._cbar_done = True
    return mesh


def draw_table(ax, rows):
    ax.clear()
    ax.axis("off")
    ax.set_title("Detector output vs ground truth", fontsize=9, loc="left")

    header = f"{'target':<16}{'true R,v':<20}{'estimated R,v':<22}{'error':<20}"
    ax.text(0.0, 0.90, header, family="monospace", fontsize=8.5,
            transform=ax.transAxes, weight="bold")
    ax.plot([0, 1], [0.84, 0.84], transform=ax.transAxes,
            color="grey", lw=0.8)

    y = 0.70
    for i, r in enumerate(rows):
        col = COLOURS[i % len(COLOURS)]
        t_s = f"{r['R']:.1f} m {r['v']:+.1f} m/s"
        if not r["detected"]:
            line = f"{r['name'][:15]:<16}{t_s:<20}{'NOT DETECTED':<22}"
        else:
            e_s = f"{r['R_hat']:.3f} m {r['v_hat']:+.2f} m/s"
            er_s = f"{100*abs(r['err_R']):.2f} cm  {abs(r['err_v']):.3f} m/s"
            line = f"{r['name'][:15]:<16}{t_s:<20}{e_s:<22}{er_s:<20}"
        ax.text(0.0, y, line, family="monospace", fontsize=8.5,
                transform=ax.transAxes, color=col)
        y -= 0.16


# ----------------------------------------------------------------------
# Interactive mode
# ----------------------------------------------------------------------

def _pick_interactive_backend():
    """
    Find a working interactive matplotlib backend.

    A machine without tkinter installed, or one with no display attached,
    cannot open a window.  Rather than dying with a traceback we detect that
    here and let the caller fall back to rendering an animation instead.

    Returns the backend name, or None if no interactive backend works.
    """
    for backend in ("TkAgg", "QtAgg", "Qt5Agg", "MacOSX", "WXAgg"):
        try:
            matplotlib.use(backend, force=True)
            import matplotlib.pyplot as _plt
            # matplotlib.use() is lazy, so it succeeds even when the backend
            # cannot actually open a window.  Force the issue by creating and
            # closing a real figure.
            _fig = _plt.figure()
            _plt.close(_fig)
            return backend
        except Exception:
            continue
    return None


def run_interactive():
    backend = _pick_interactive_backend()
    if backend is None:
        print("=" * 72)
        print("No interactive matplotlib backend is available on this machine.")
        print("This usually means tkinter is not installed, or there is no")
        print("display attached (for example over SSH).")
        print()
        print("Falling back to animation mode, which needs no display.")
        print("To get the interactive sliders instead, install tkinter:")
        print("    Ubuntu/Debian : sudo apt install python3-tk")
        print("    Windows/macOS : reinstall Python with the tcl/tk option")
        print("=" * 72)
        print()
        return run_animation()

    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, RadioButtons
    from channel_model import Target

    cfg = build_config(interactive_grid=True)
    scene = [
        Target("Lead car", 35.0, 15.0, snr_db=0.0),
        Target("Oncoming car", 18.5, -8.0, snr_db=0.0),
        Target("Stationary obj.", 50.0, 0.0, snr_db=0.0),
    ]
    state = {"snr": -10.0, "window": "hann", "seed": 0}

    fig = plt.figure(figsize=(14.5, 8.4))
    fig.patch.set_facecolor("#0f1116")
    fig.suptitle("Monostatic OFDM-ISAC radar, live simulator "
                 "(runs the full report pipeline every frame)",
                 color="white", fontsize=12)

    ax_road = fig.add_axes([0.05, 0.60, 0.44, 0.30])
    ax_rdm = fig.add_axes([0.56, 0.46, 0.36, 0.44])
    ax_cbar = fig.add_axes([0.935, 0.46, 0.012, 0.44])
    ax_tab = fig.add_axes([0.05, 0.40, 0.44, 0.16])

    for a in (ax_road, ax_rdm, ax_tab):
        a.set_facecolor("#0f1116")
        a.tick_params(colors="white", labelsize=8)
        for s in a.spines.values():
            s.set_color("#3a3f4b")
        a.xaxis.label.set_color("white")
        a.yaxis.label.set_color("white")
        a.title.set_color("white")
    ax_cbar.tick_params(colors="white", labelsize=7)

    sliders = {}
    y0 = 0.30
    for i, t in enumerate(scene):
        ax_r = fig.add_axes([0.09, y0 - i * 0.075, 0.34, 0.022],
                            facecolor="#20242e")
        ax_v = fig.add_axes([0.09, y0 - i * 0.075 - 0.032, 0.34, 0.022],
                            facecolor="#20242e")
        sr = Slider(ax_r, f"{t.name} R", 5.0, cfg.max_range_cp - 2,
                    valinit=t.R, color=COLOURS[i % 3])
        sv = Slider(ax_v, f"{t.name} v", -25.0, 25.0,
                    valinit=t.v, color=COLOURS[i % 3])
        for s in (sr, sv):
            s.label.set_color("white")
            s.label.set_fontsize(8)
            s.valtext.set_color("white")
            s.valtext.set_fontsize(8)
        sliders[i] = (sr, sv)

    ax_snr = fig.add_axes([0.56, 0.30, 0.30, 0.022], facecolor="#20242e")
    s_snr = Slider(ax_snr, "per-element SNR (dB)", -45.0, 10.0,
                   valinit=-10.0, color="#ffb703")
    s_snr.label.set_color("white")
    s_snr.valtext.set_color("white")

    ax_win = fig.add_axes([0.56, 0.06, 0.14, 0.19], facecolor="#20242e")
    r_win = RadioButtons(ax_win, ("hann", "rect", "hamming", "blackman"),
                         active=0)
    for lbl in r_win.labels:
        lbl.set_color("white")
        lbl.set_fontsize(9)
    ax_win.set_title("window", color="white", fontsize=9)

    info = fig.text(0.74, 0.22, "", color="#adb5bd", fontsize=8.5,
                    family="monospace", va="top")

    def redraw(_=None):
        for i, t in enumerate(scene):
            t.R = sliders[i][0].val
            t.v = sliders[i][1].val
        state["snr"] = s_snr.val
        state["window"] = r_win.value_selected
        state["seed"] += 1

        pdb, r_ax, v_ax, rows, n_false = compute_frame(
            cfg, scene, state["snr"], state["window"], seed=state["seed"])

        draw_road(ax_road, scene, cfg)
        draw_rdm(ax_rdm, ax_cbar, pdb, r_ax, v_ax, scene, cfg, fig)
        draw_table(ax_tab, rows)

        info.set_text(
            f"grid       : {cfg.M} x {cfg.N}\n"
            f"dR         : {cfg.range_resolution:.2f} m\n"
            f"dv         : {cfg.velocity_resolution:.2f} m/s\n"
            f"max range  : {cfg.max_range_cp:.1f} m (CP limit)\n"
            f"window     : {state['window']}\n"
            f"SNR        : {state['snr']:.0f} dB per element\n"
            f"CFAR false : {n_false}"
        )
        fig.canvas.draw_idle()

    for sr, sv in sliders.values():
        sr.on_changed(redraw)
        sv.on_changed(redraw)
    s_snr.on_changed(redraw)
    r_win.on_clicked(redraw)

    redraw()
    plt.show()


# ----------------------------------------------------------------------
# Animation mode: writes a GIF, useful for slides and for machines
# without an interactive matplotlib backend
# ----------------------------------------------------------------------

def run_animation(outfile=None, n_frames=90, fps=12):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from channel_model import Target

    cfg = build_config(interactive_grid=True)
    outfile = outfile or os.path.join(HERE, "figures", "live_simulation.gif")

    # Motion is defined analytically so that velocity is exactly the
    # derivative of range.  Bouncing targets off the edges would make the
    # reported velocity inconsistent with the observed motion, which is
    # which would make the displayed scene physically inconsistent.
    #
    #     R(t) = R0 + A sin(2 pi t / P)
    #     v(t) = dR/dt = A (2 pi / P) cos(2 pi t / P)
    #
    # The three range bands (12-28 m, 35-55 m, 68 m) never come within one
    # resolution cell of each other, so the scene stays unambiguous for the
    # whole animation.  Two targets closer than dR = 0.30 m would legitimately
    # merge into a single peak, which is correct but harder to read in a demo.
    tracks = [
        {"name": "Oncoming car",    "R0": 20.0, "A": 8.0,  "P": 6.5, "rel": 3.0},
        {"name": "Lead car",        "R0": 45.0, "A": 10.0, "P": 9.0, "rel": 0.0},
        {"name": "Stationary obj.", "R0": 68.0, "A": 0.0,  "P": 1.0, "rel": -6.0},
    ]
    scene = []
    for t in tracks:
        tg = Target(t["name"], t["R0"], 0.0, snr_db=0.0)
        tg.rel_db = t["rel"]
        scene.append(tg)
    dt = 0.12  # seconds of simulated time per frame

    fig = plt.figure(figsize=(13.5, 7.4))
    fig.patch.set_facecolor("#0f1116")
    fig.suptitle("Monostatic OFDM-ISAC radar tracking a moving scene "
                 "(each frame is a full OFDM frame, processed end to end)",
                 color="white", fontsize=11)

    ax_road = fig.add_axes([0.05, 0.58, 0.42, 0.30])
    ax_rdm = fig.add_axes([0.56, 0.12, 0.35, 0.76])
    ax_cbar = fig.add_axes([0.925, 0.12, 0.012, 0.76])
    ax_tab = fig.add_axes([0.05, 0.10, 0.42, 0.34])

    for a in (ax_road, ax_rdm, ax_tab):
        a.set_facecolor("#0f1116")
        a.tick_params(colors="white", labelsize=8)
        for s in a.spines.values():
            s.set_color("#3a3f4b")
        a.xaxis.label.set_color("white")
        a.yaxis.label.set_color("white")
        a.title.set_color("white")
    ax_cbar.tick_params(colors="white", labelsize=7)

    def update(frame):
        t_now = frame * dt
        for tgt, tr in zip(scene, tracks):
            w = 2.0 * np.pi / tr["P"]
            tgt.R = tr["R0"] + tr["A"] * np.sin(w * t_now)
            tgt.v = tr["A"] * w * np.cos(w * t_now)

        pdb, r_ax, v_ax, rows, _ = compute_frame(cfg, scene, -10.0, "hann",
                                                 seed=frame)
        draw_road(ax_road, scene, cfg)
        draw_rdm(ax_rdm, ax_cbar, pdb, r_ax, v_ax, scene, cfg, fig)
        draw_table(ax_tab, rows)
        ax_tab.text(0.0, 0.02, f"t = {frame*dt:5.2f} s     "
                               f"SNR = -10 dB per element     Hann window, CA-CFAR",
                    transform=ax_tab.transAxes, color="#adb5bd",
                    fontsize=8, family="monospace")
        return []

    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    anim.save(outfile, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    print(f"[animation] written to {outfile}")
    return outfile


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--animate", action="store_true",
                    help="render an animation to GIF instead of opening sliders")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.animate:
        run_animation(args.out, n_frames=args.frames)
    else:
        run_interactive()
