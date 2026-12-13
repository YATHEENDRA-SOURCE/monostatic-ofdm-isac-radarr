"""
check_setup.py
--------------
Run this first.  Verifies Python, the packages and every module, and runs a
small end-to-end detection, in a few seconds.

    python check_setup.py
"""

import os
import sys
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
problems = []


def check(label, fn, required=True):
    try:
        detail = fn()
        print(f"  [ OK ]  {label}" + (f":  {detail}" if detail else ""))
    except Exception as exc:
        print(f"  [{'FAIL' if required else 'WARN'}]  {label}\n"
              f"          {type(exc).__name__}: {exc}")
        if required:
            problems.append(label)


def main():
    print("=" * 72)
    print("OFDM-ISAC RADAR, SETUP CHECK".center(72))
    print("=" * 72)

    print("\nPython and packages:")
    check(f"Python {sys.version.split()[0]} (3.10 or newer)",
          lambda: None if sys.version_info >= (3, 10) else 1 / 0)
    check("numpy", lambda: importlib.import_module("numpy").__version__)
    check("matplotlib", lambda: importlib.import_module("matplotlib").__version__)
    check("pillow (only for the GIF animation)",
          lambda: importlib.import_module("PIL").__version__, required=False)

    print("\nProject modules:")
    for m in ("waveform_config", "waveform_design", "ofdm_transmitter",
              "channel_model", "radar_receiver", "detection", "crlb", "comms",
              "visualisation"):
        check(f"src/{m}.py", lambda m=m: importlib.import_module(m) and None)

    print("\nFunctional checks:")

    def design():
        from waveform_design import REQ_77GHZ, design_waveform
        d = design_waveform(REQ_77GHZ, verbose=False)
        assert d["feasible"]
        assert (d["N"], d["M"], d["N_cp"]) == (1600, 176, 251)
        return (f"B = {d['B']/1e6:.0f} MHz, N = {d['N']}, M = {d['M']}, "
                f"T_cp = {d['T_cp']*1e9:.0f} ns")
    check("waveform derivation reproduces the report", design)

    def pipeline():
        import numpy as np
        from waveform_design import REQ_77GHZ, design_waveform
        from waveform_config import WaveformConfig
        from ofdm_transmitter import generate_tx_grid
        from channel_model import Target, propagate_fd
        import detection as det
        d = design_waveform(REQ_77GHZ, verbose=False)
        cfg = WaveformConfig("check", 77e9, d["B"], d["N"], 64, d["T_cp"])
        rng = np.random.default_rng(0)
        X, _ = generate_tx_grid(cfg.M, cfg.N, "qpsk", rng=rng)
        Y, _ = propagate_fd(cfg, X, [Target("t", 20.0, 10.0, snr_db=-10)], rng)
        (R, v), _, _ = det.fast_estimate(cfg, Y / X, "hann")
        assert abs(R - 20.0) < 0.05 and abs(v - 10.0) < 0.5, (R, v)
        return f"target at 20.000 m, 10.00 m/s recovered at {R:.3f} m, {v:.2f} m/s"
    check("end-to-end pipeline recovers a known target", pipeline)

    def timedomain():
        import numpy as np
        from waveform_design import REQ_77GHZ, design_waveform
        from waveform_config import WaveformConfig
        from ofdm_transmitter import generate_tx_grid
        from channel_model import propagate_td, propagate_fd, Target, target_paths
        d = design_waveform(REQ_77GHZ, verbose=False)
        cfg = WaveformConfig("check", 77e9, d["B"], d["N"], 16, d["T_cp"])
        rng = np.random.default_rng(1)
        X, _ = generate_tx_grid(cfg.M, cfg.N, "qpsk", rng=rng)
        t = [Target("t", 40.0, 0.0, snr_db=0.0)]
        a = propagate_td(cfg, X, target_paths(cfg, t), rng, noise_var=0)
        b, _ = propagate_fd(cfg, X, t, rng, noise=False)
        err = np.linalg.norm(a - b) / np.linalg.norm(b)
        assert err < 1e-9, err
        return f"time- and frequency-domain models agree (rel. error {err:.1e})"
    check("time-domain model matches the frequency-domain model", timedomain)

    def gui():
        import matplotlib
        for b in ("TkAgg", "QtAgg", "MacOSX"):
            try:
                matplotlib.use(b, force=True)
                import matplotlib.pyplot as p
                p.close(p.figure())
                return f"{b} available, live_simulator.py will open sliders"
            except Exception:
                continue
        raise RuntimeError("no interactive backend; live_simulator.py "
                           "will render a GIF instead")
    check("interactive backend", gui, required=False)

    for dd in ("figures", "results"):
        os.makedirs(os.path.join(HERE, dd), exist_ok=True)

    print("\n" + "=" * 72)
    if problems:
        print("PROBLEMS FOUND:".center(72))
        for p in problems:
            print("   -", p)
        print("\n  Install packages with:  python -m pip install -r requirements.txt")
        return 1
    print("ALL CHECKS PASSED".center(72))
    print("=" * 72)
    print("\n  python run_simulation.py           full study (1000 trials)")
    print("  python run_simulation.py --quick   fast check (100 trials)")
    print("  python live_simulator.py           real-time demonstrator\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
