"""
comms.py
--------
Communication side of the ISAC link: achievable data rate.

A second vehicle receives the same OFDM frame through a multipath channel
with Doppler.  The received grid is produced by the time-domain model
(channel_model.propagate_td), so ISI from echoes longer than the CP and ICI
from Doppler are included.  The useful signal on each resource element is
the ICI- and ISI-free diagonal channel; everything else is interference.

The measured SINR on subcarrier n, averaged over symbols, gives the
achievable rate under Gaussian signalling [Shannon 1948]

        R = (1 / T_sym) * sum_n log2(1 + SINR_n)      bit/s,

which counts the CP overhead through T_sym = T + T_cp.
"""

import numpy as np
from channel_model import propagate_td, diagonal_channel, cn
from ofdm_transmitter import generate_tx_grid

C_LIGHT = 299_792_458.0

# Tapped-delay-line vehicle-to-vehicle channel: excess delay (s), relative
# power (exponential decay, 100 ns), and the cosine of each path's Doppler
# angle.  Excess delays up to 400 ns are within the range reported for
# vehicular channels.
V2V_DELAYS = np.array([0.0, 60e-9, 150e-9, 270e-9, 400e-9])
V2V_POWERS = np.exp(-V2V_DELAYS / 100e-9)
V2V_COS = np.array([1.0, 0.6, -0.4, 0.8, -0.9])


def v2v_paths(cfg, snr_db, v_rel, rng):
    p = V2V_POWERS / V2V_POWERS.sum() * 10 ** (snr_db / 10)
    ph = np.exp(2j * np.pi * rng.random(len(p)))
    fD = v_rel / cfg.wavelength * V2V_COS          # one-way Doppler
    return [(np.sqrt(pk) * phk, d, f) for pk, phk, d, f in zip(p, ph, V2V_DELAYS, fD)]


def measured_rate(cfg, snr_db=20.0, v_rel=30.0, seed=0):
    rng = np.random.default_rng(seed)
    X, _ = generate_tx_grid(cfg.M, cfg.N, "qpsk", rng=rng)
    paths = v2v_paths(cfg, snr_db, v_rel, rng)
    Y = propagate_td(cfg, X, paths, rng, noise_var=1.0)
    S = X * diagonal_channel(cfg, paths)
    sinr = np.mean(np.abs(S) ** 2, axis=0) / np.mean(np.abs(Y - S) ** 2, axis=0)
    rate = np.sum(np.log2(1 + sinr)) / cfg.T_sym
    return rate, 10 * np.log10(np.mean(sinr))
