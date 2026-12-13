"""
channel_model.py
----------------
The only module that knows the true target parameters.

Two forward models are provided.

1. propagate_fd: the frequency-domain model of the report, eq. (Y = X o H + W).
   It assumes the Doppler phase is constant within a symbol and that every
   echo arrives inside the cyclic prefix.  It is fast and is used for all
   detection and estimation experiments.

2. propagate_td: a sample-level time-domain simulation.  The OFDM signal is
   generated with its cyclic prefix, each path is delayed by its exact
   (fractional) delay and multiplied by a continuous Doppler phasor, the CP is
   removed and an FFT is taken per symbol.  It makes no assumption about
   Doppler or delay, so inter-carrier interference (ICI) and inter-symbol
   interference (ISI) appear naturally.  It is used to test the two
   assumptions of the frequency-domain model.

Noise is zero-mean circularly-symmetric complex Gaussian with unit variance
per resource element; target amplitudes are set from the radar equation, so
the per-element SNR of each target is |b_k|^2.
"""

import numpy as np

C_LIGHT = 299_792_458.0
K_BOLTZ = 1.380649e-23


class LinkBudget:
    """Monostatic radar equation, per resource element.

    gamma = Pt Gt Gr lambda^2 sigma / ((4 pi)^3 R^4 k T0 F B)

    The signal power on one subcarrier is Pr/N and the noise power in one
    subcarrier is k T0 F df, so the per-element SNR equals Pr / (k T0 F B).
    """

    def __init__(self, Pt_dbm=13.0, G_dbi=20.0, NF_db=12.0, T0=290.0):
        self.Pt_dbm, self.G_dbi, self.NF_db, self.T0 = Pt_dbm, G_dbi, NF_db, T0

    def snr(self, cfg, R, rcs):
        Pt = 10 ** (self.Pt_dbm / 10) * 1e-3
        G = 10 ** (self.G_dbi / 10)
        F = 10 ** (self.NF_db / 10)
        num = Pt * G * G * cfg.wavelength ** 2 * rcs
        den = (4 * np.pi) ** 3 * R ** 4 * K_BOLTZ * self.T0 * F * cfg.B
        return num / den

    def snr_db(self, cfg, R, rcs):
        return 10 * np.log10(self.snr(cfg, R, rcs))


BUDGET = LinkBudget()


class Target:
    """Point target. Give either an RCS (m^2, via the radar equation) or a
    per-element SNR in dB directly (used by the Monte Carlo sweeps)."""

    def __init__(self, name, R, v, rcs=None, snr_db=None):
        self.name, self.R, self.v = name, float(R), float(v)
        self.rcs, self._snr_db = rcs, snr_db

    def delay(self):
        return 2.0 * self.R / C_LIGHT

    def doppler(self, fc):
        return 2.0 * self.v * fc / C_LIGHT

    def snr_db(self, cfg, budget=BUDGET):
        if self._snr_db is not None:
            return self._snr_db
        return budget.snr_db(cfg, self.R, self.rcs)

    def amplitude(self, cfg, budget=BUDGET):
        return np.sqrt(10 ** (self.snr_db(cfg, budget) / 10))

    def __repr__(self):
        return f"Target({self.name!r}, R={self.R}, v={self.v})"


def cn(shape, rng, var=1.0):
    """Zero-mean circularly-symmetric complex Gaussian samples."""
    return np.sqrt(var / 2) * (rng.standard_normal(shape)
                               + 1j * rng.standard_normal(shape))


def build_channel_matrix(cfg, targets, budget=BUDGET):
    """H(m,n) = sum_k b_k e^{-j2pi fc tau_k} e^{-j2pi n df tau_k} e^{j2pi m Tsym fD_k}.

    Each term is an outer product of a slow-time and a fast-time phasor."""
    m = np.arange(cfg.M)
    n = np.arange(cfg.N)
    H = np.zeros((cfg.M, cfg.N), dtype=complex)
    for t in targets:
        tau, fD = t.delay(), t.doppler(cfg.fc)
        b = t.amplitude(cfg, budget) * np.exp(-2j * np.pi * cfg.fc * tau)
        H += b * np.outer(np.exp(2j * np.pi * m * cfg.T_sym * fD),
                          np.exp(-2j * np.pi * n * cfg.delta_f * tau))
    return H


def propagate_fd(cfg, X, targets, rng, budget=BUDGET, noise=True):
    H = build_channel_matrix(cfg, targets, budget)
    Y = X * H
    if noise:
        Y = Y + cn(Y.shape, rng)
    return Y, H


# ----------------------------------------------------------------------
# Time-domain model
# ----------------------------------------------------------------------

def _path_symbols(cfg, X, X_prev, a, tau, fD):
    """Received FFT-window samples (M x N) for one path, no noise.

    Sample i of symbol m is taken at t = m T_sym + T_cp + i Ts.  The delayed
    signal x(t - tau) belongs to symbol m if i Ts - tau >= -T_cp (it falls in
    the symbol or its CP), otherwise to symbol m-1 (ISI).  Both are evaluated
    exactly from the OFDM synthesis formula, so fractional delays need no
    interpolation.
    """
    M, N = X.shape
    n = np.arange(N)[None, :]
    i = np.arange(N)
    sq = np.sqrt(N)
    cur = np.fft.ifft(X * np.exp(-2j * np.pi * n * cfg.delta_f * tau), axis=1) * sq
    out = cur
    isi = i * cfg.Ts - tau < -cfg.T_cp - 1e-15
    if isi.any():
        Xp = np.vstack([X_prev[None, :], X[:-1]])
        prev = np.fft.ifft(Xp * np.exp(2j * np.pi * n * cfg.delta_f
                                       * (cfg.T_cp - tau)), axis=1) * sq
        out = np.where(isi[None, :], prev, cur)
    t = (np.arange(M)[:, None] * cfg.T_sym + cfg.T_cp + i[None, :] * cfg.Ts)
    return a * np.exp(-2j * np.pi * cfg.fc * tau) * out * np.exp(2j * np.pi * fD * t)


def propagate_td(cfg, X, paths, rng, noise_var=1.0, X_prev=None):
    """paths: iterable of (complex amplitude, delay s, Doppler Hz)."""
    if X_prev is None:
        X_prev = X[-1]
    r = np.zeros(X.shape, dtype=complex)
    for a, tau, fD in paths:
        r += _path_symbols(cfg, X, X_prev, a, tau, fD)
    if noise_var > 0:
        r = r + cn(r.shape, rng, noise_var)
    return np.fft.fft(r, axis=1) / np.sqrt(cfg.N)


def diagonal_channel(cfg, paths):
    """The part of each path that lands on its own subcarrier and symbol
    (the ICI- and ISI-free 'useful' channel), M x N.  Used to separate the
    useful signal from interference when measuring SINR."""
    M, N = cfg.M, cfg.N
    i = np.arange(N)
    n = np.arange(N)[None, :]
    m = np.arange(M)[:, None]
    Hd = np.zeros((M, N), dtype=complex)
    for a, tau, fD in paths:
        valid = (i * cfg.Ts - tau >= -cfg.T_cp - 1e-15)
        g = np.mean(valid * np.exp(2j * np.pi * fD * i * cfg.Ts))
        Hd += (a * g * np.exp(-2j * np.pi * cfg.fc * tau)
               * np.exp(-2j * np.pi * n * cfg.delta_f * tau)
               * np.exp(2j * np.pi * fD * (m * cfg.T_sym + cfg.T_cp)))
    return Hd


def target_paths(cfg, targets, budget=BUDGET):
    return [(t.amplitude(cfg, budget), t.delay(), t.doppler(cfg.fc)) for t in targets]


def validate_scenario(cfg, targets, verbose=True):
    issues = []
    for t in targets:
        if t.R > cfg.max_range_cp:
            issues.append(f"{t.name}: R = {t.R:.1f} m beyond the CP limit "
                          f"{cfg.max_range_cp:.1f} m (ISI)")
        if abs(t.v) > cfg.max_velocity:
            issues.append(f"{t.name}: |v| beyond +/-{cfg.max_velocity:.1f} m/s")
    eps = max((cfg.ici_ratio(t.v) for t in targets), default=0.0)
    if verbose:
        print(f"    largest f_D/df = {100*eps:.2f} %")
        for s in issues:
            print("    WARNING:", s)
        if not issues:
            print("    all targets inside the unambiguous limits")
    return issues, eps
