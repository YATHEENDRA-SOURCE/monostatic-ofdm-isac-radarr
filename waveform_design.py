"""
waveform_design.py
------------------
Derives the OFDM parameters from a stated sensing requirement.

    requirement -> constraints C1..C5 -> parameters -> verification

C1  range resolution        B    >= c / (2 dR)
C2  echo inside the CP      T_cp >= 2 R_max / c      (only needed because the
                                                       receiver uses OFDM
                                                       demodulation, i.e. one
                                                       FFT per symbol)
C3  ICI budget              df   >= f_D,max / eta
C4  velocity resolution     M    >= lambda / (2 dv T_sym)
C5  unambiguous velocity    T_sym <= lambda / (4 v_max)

C3 is the only lower limit on df.  Every increase of df beyond it raises the
CP overhead T_cp*df/(1 + T_cp*df) and lowers the data rate, so the rate-optimal
choice is the smallest df that satisfies C3.  At that point the CP-to-symbol
ratio is fixed by the range-velocity product:

        T_cp / T  =  4 R_max v_max f_c / (c^2 eta).

The ICI budget eta is not a free guess.  For a Doppler shift that is a
fraction eps of the subcarrier spacing, the signal-to-ICI ratio is
sinc^2(eps) / (1 - sinc^2(eps)), approximately 3 / (pi eps)^2 [Moose 1994,
Pollet et al. 1995].  Requiring the ICI to stay 20 dB below the useful signal
(so that it is below the thermal noise of a link at up to 20 dB SNR) gives
eps <= 0.055, rounded down to eta = 5 %.
"""

import numpy as np

C_LIGHT = 299_792_458.0


def sir_ici_db(eps):
    """Signal-to-ICI ratio (dB) for a normalised frequency offset eps."""
    eps = np.asarray(eps, dtype=float)
    s2 = np.sinc(eps) ** 2              # numpy sinc is sin(pi x)/(pi x)
    with np.errstate(divide="ignore"):
        return 10 * np.log10(s2 / np.maximum(1 - s2, 1e-300))


def eta_from_sir(sir_min_db):
    """Largest eps whose signal-to-ICI ratio is at least sir_min_db."""
    lo, hi = 1e-6, 0.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sir_ici_db(mid) >= sir_min_db:
            lo = mid
        else:
            hi = mid
    return lo


class SensingRequirement:
    def __init__(self, R_min, R_max, v_max, dR_max, dv_max, fc,
                 sir_ici_min_db=20.0, name="forward-looking automotive"):
        self.name = name
        self.R_min, self.R_max = R_min, R_max
        self.v_max = v_max
        self.dR_max, self.dv_max = dR_max, dv_max
        self.fc = fc
        self.wavelength = C_LIGHT / fc
        self.sir_ici_min_db = sir_ici_min_db
        self.eta_exact = eta_from_sir(sir_ici_min_db)
        self.ici_budget = np.floor(self.eta_exact * 100) / 100   # 0.05

    def max_doppler(self):
        return 2.0 * self.v_max / self.wavelength

    def describe(self):
        return [
            ("Operating range", f"{self.R_min:.0f} to {self.R_max:.0f} m"),
            ("Radial speed", f"+/-{self.v_max:.0f} m/s ({self.v_max*3.6:.0f} km/h)"),
            ("Range resolution", f"<= {self.dR_max:.2f} m"),
            ("Velocity resolution", f"<= {self.dv_max:.2f} m/s"),
            ("Carrier", f"{self.fc/1e9:.0f} GHz"),
            ("ICI SIR floor", f">= {self.sir_ici_min_db:.0f} dB "
                              f"-> eta = {100*self.ici_budget:.0f} %"),
        ]


def min_cp_ratio(R_max, v_max, fc, eta):
    """CP-to-useful-symbol ratio at the rate-optimal df (closed form)."""
    return 4.0 * R_max * v_max * fc / (C_LIGHT ** 2 * eta)


def design_waveform(req, N_step=100, verbose=True):
    steps = []

    # C1
    B_min = C_LIGHT / (2 * req.dR_max)
    B = np.ceil(B_min / 50e6) * 50e6
    steps.append(("C1 range resolution", f"B >= {B_min/1e6:.1f} MHz",
                  f"B = {B/1e6:.0f} MHz"))
    fs = B

    # C2
    Tcp_min = 2 * req.R_max / C_LIGHT
    N_cp = int(np.ceil(Tcp_min * fs))
    T_cp = N_cp / fs
    steps.append(("C2 echo inside CP", f"T_cp >= {Tcp_min*1e9:.1f} ns",
                  f"T_cp = {N_cp} samples = {T_cp*1e9:.0f} ns"))

    # C3
    df_min = req.max_doppler() / req.ici_budget
    steps.append(("C3 ICI budget", f"df >= {df_min/1e3:.1f} kHz",
                  f"(eta = {100*req.ici_budget:.0f} %, f_D,max = "
                  f"{req.max_doppler()/1e3:.2f} kHz)"))

    # rate-optimal df: smallest df >= df_min, with N a multiple of N_step
    N = int(np.floor(B / df_min / N_step) * N_step)
    delta_f = B / N
    T = 1 / delta_f
    T_sym = T + T_cp
    steps.append(("df choice (max data rate)", f"N <= B/df_min = {B/df_min:.1f}",
                  f"N = {N}, df = {delta_f/1e3:.2f} kHz"))

    # C5
    Tsym_max = req.wavelength / (4 * req.v_max)
    steps.append(("C5 unambiguous velocity", f"T_sym <= {Tsym_max*1e6:.2f} us",
                  f"T_sym = {T_sym*1e6:.3f} us"))

    # C4
    M_min = req.wavelength / (2 * req.dv_max * T_sym)
    M = int(np.ceil(M_min / 16) * 16)
    steps.append(("C4 velocity resolution", f"M >= {M_min:.1f}",
                  f"M = {M}"))

    achieved = {
        "dR": C_LIGHT / (2 * B),
        "R_max_cp": C_LIGHT * T_cp / 2,
        "dv": req.wavelength / (2 * M * T_sym),
        "v_ua": req.wavelength / (4 * T_sym),
        "ici_ratio": req.max_doppler() / delta_f,
        "cp_ratio": T_cp / T,
        "cp_overhead": T_cp / T_sym,
        "T_frame": M * T_sym,
    }
    checks = [
        ("C1 range resolution (m)", achieved["dR"], "<=", req.dR_max),
        ("C2 range inside CP (m)", achieved["R_max_cp"], ">=", req.R_max),
        ("C3 ICI ratio", achieved["ici_ratio"], "<=", req.ici_budget),
        ("C4 velocity resolution (m/s)", achieved["dv"], "<=", req.dv_max),
        ("C5 unambiguous velocity (m/s)", achieved["v_ua"], ">=", req.v_max),
    ]
    ok = all((v <= l) if op == "<=" else (v >= l) for _, v, op, l in checks)

    if verbose:
        print("\n  Sensing requirement:")
        for a, b in req.describe():
            print(f"    {a:<22}: {b}")
        print(f"    (exact eta for {req.sir_ici_min_db:.0f} dB SIR = "
              f"{100*req.eta_exact:.2f} %)")
        print("\n  Derivation:")
        for a, b, c in steps:
            print(f"    {a:<28}{b:<30}{c}")
        print("\n  Verification:")
        for a, v, op, l in checks:
            good = (v <= l) if op == "<=" else (v >= l)
            print(f"    {a:<32}{v:10.4f} {op} {l:<9.4f} "
                  f"[{'PASS' if good else 'FAIL'}]")
        print(f"\n  CP ratio T_cp/T = {achieved['cp_ratio']:.4f} "
              f"(closed-form minimum {min_cp_ratio(req.R_max, req.v_max, req.fc, req.ici_budget):.4f}),"
              f" overhead {100*achieved['cp_overhead']:.1f} %")
        print(f"  All constraints satisfied: {ok}")

    return {"B": B, "N": N, "M": M, "delta_f": delta_f, "T": T,
            "T_cp": T_cp, "N_cp": N_cp, "T_sym": T_sym, "df_min": df_min,
            "achieved": achieved, "checks": checks, "steps": steps,
            "feasible": ok}


REQ_77GHZ = SensingRequirement(R_min=2.0, R_max=75.0, v_max=30.0,
                               dR_max=0.30, dv_max=3.0, fc=77e9,
                               sir_ici_min_db=20.0)
