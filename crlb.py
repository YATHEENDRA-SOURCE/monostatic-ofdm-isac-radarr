"""
crlb.py
-------
Cramer-Rao lower bound (CRLB) for range and velocity, and the predicted
variance of the windowed periodogram-peak estimator used by the receiver.

CRLB. Each axis of the payload-free grid D is a complex sinusoid in white
Gaussian noise.  For L samples at spacing Ts and per-sample SNR g, any
UNBIASED estimator of the frequency obeys [Rife and Boorstyn 1974; Kay 1993]

        var(f_hat) >= 6 / ( g (2 pi)^2 Ts^2 L (L^2 - 1) ).

Along subcarriers the "frequency" is the delay tau (spacing df, L = N) and
along symbols it is f_D (spacing T_sym, L = M); the other axis adds a coherent
gain of M or N.  The bound depends only on the signal model, not on the
receiver, so it is the same for every window.

Windowed estimator. The receiver maximises the windowed 2D periodogram.  A
first-order expansion around the true parameter gives, for weights w_n on the
estimated axis and u_m on the other axis,

    var(omega_hat) = (1 / 2 g) * (sum u^2 / (sum u)^2)
                     * sum w^2 (n-c)^2 / (sum w (n-c)^2)^2,   c = centroid of w.

For w = u = 1 this equals the CRLB, so the rectangular-window periodogram is
asymptotically efficient.  For a Hann taper it is larger: the ratio is the
efficiency loss of the estimator, which is what the Monte Carlo study measures.
"""

import numpy as np
from radar_receiver import window_1d

C_LIGHT = 299_792_458.0


def _lin(snr_db):
    return 10 ** (np.asarray(snr_db, float) / 10)


def crlb_range(cfg, snr_db):
    g = _lin(snr_db)
    N, M = cfg.N, cfg.M
    var_tau = 6 / (g * M * (2 * np.pi) ** 2 * cfg.delta_f ** 2 * N * (N ** 2 - 1))
    return C_LIGHT / 2 * np.sqrt(var_tau)


def crlb_velocity(cfg, snr_db):
    g = _lin(snr_db)
    N, M = cfg.N, cfg.M
    var_fd = 6 / (g * N * (2 * np.pi) ** 2 * cfg.T_sym ** 2 * M * (M ** 2 - 1))
    return cfg.wavelength / 2 * np.sqrt(var_fd)


def _axis_factor(L, kind):
    w = window_1d(L, kind)
    n = np.arange(L)
    c = np.sum(w * n) / np.sum(w)
    return np.sum(w ** 2 * (n - c) ** 2) / np.sum(w * (n - c) ** 2) ** 2


def _gain_factor(L, kind):
    u = window_1d(L, kind)
    return np.sum(u ** 2) / np.sum(u) ** 2


def windowed_std(cfg, snr_db, kind):
    """Predicted std of (range, velocity) for the windowed estimator."""
    g = _lin(snr_db)
    var_wr = _gain_factor(cfg.M, kind) * _axis_factor(cfg.N, kind) / (2 * g)
    var_wv = _gain_factor(cfg.N, kind) * _axis_factor(cfg.M, kind) / (2 * g)
    sR = C_LIGHT / 2 * np.sqrt(var_wr) / (2 * np.pi * cfg.delta_f)
    sV = cfg.wavelength / 2 * np.sqrt(var_wv) / (2 * np.pi * cfg.T_sym)
    return sR, sV


def efficiency_loss_db(cfg, kind):
    """10 log10 of predicted variance over the CRLB, (range, velocity)."""
    sR, sV = windowed_std(cfg, 0.0, kind)
    return (20 * np.log10(sR / crlb_range(cfg, 0.0)),
            20 * np.log10(sV / crlb_velocity(cfg, 0.0)))
