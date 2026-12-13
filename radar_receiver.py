"""
radar_receiver.py
-----------------
Received grid Y -> Range-Doppler Map (RDM).

    Y --payload removal--> D --2D window--> D_w --IFFT over n--> --FFT over m-->

Payload removal options (all need the transmitted grid X, which a monostatic
transceiver holds):

    'zf'    D = Y (/) X                    element-wise division (reciprocal
                                           filter); removes the data exactly,
                                           enhances noise on small |X|
    'mf'    D = Y o conj(X)                matched filter; no noise enhancement,
                                           leaves data-dependent self-noise when
                                           |X| is not constant
    'lmmse' D = Y o conj(X) / (|X|^2 + 1/gamma)
                                           per-element LMMSE estimate of H for a
                                           unit-power channel at SNR gamma; tends
                                           to 'mf' at low SNR and 'zf' at high SNR

For QPSK (|X| = 1) all three coincide up to a constant scale.
"""

import numpy as np

C_LIGHT = 299_792_458.0


def remove_payload(Y, X, method="zf", gamma=None):
    if method == "zf":
        return Y / X
    if method == "mf":
        return Y * np.conj(X)
    if method == "lmmse":
        return Y * np.conj(X) / (np.abs(X) ** 2 + 1.0 / gamma)
    raise ValueError(method)


def window_1d(L, kind):
    if kind in (None, "rect"):
        return np.ones(L)
    return {"hann": np.hanning, "hamming": np.hamming,
            "blackman": np.blackman}[kind](L)


def make_2d_window(M, N, kind="hann"):
    """W(m,n) = w_v(m) w_r(n),  m = 0..M-1, n = 0..N-1."""
    return np.outer(window_1d(M, kind), window_1d(N, kind))


def range_doppler_map(cfg, Y, X, window="hann", pad_r=2, pad_v=2,
                      method="zf", gamma=None):
    """Returns (RDM, range_axis_m, velocity_axis_mps, D)."""
    D = remove_payload(Y, X, method, gamma)
    Dw = D * make_2d_window(cfg.M, cfg.N, window)
    NF, MF = pad_r * cfg.N, pad_v * cfg.M
    rp = np.fft.ifft(Dw, n=NF, axis=1)
    RDM = np.fft.fftshift(np.fft.fft(rp, n=MF, axis=0), axes=0)
    r_ax = np.arange(NF) * C_LIGHT / (2 * NF * cfg.delta_f)
    v_ax = np.fft.fftshift(np.fft.fftfreq(MF, d=cfg.T_sym)) * cfg.wavelength / 2
    return RDM, r_ax, v_ax, D


def to_db(RDM, normalise=True):
    p = 20 * np.log10(np.abs(RDM) + 1e-15)
    return p - p.max() if normalise else p


def range_cut_metrics(cut_db, r_ax):
    """Peak-to-sidelobe ratio (dB) and -3 dB mainlobe width (m) of a range
    cut normalised to its peak.  The mainlobe is delimited by the first null
    on each side of the peak (first local minimum), so the exclusion region
    is set by each window's own mainlobe rather than by a fixed distance."""
    k = int(np.argmax(cut_db))
    c = cut_db - cut_db[k]

    def null(step):
        j = k
        while 0 < j + step < len(c) - 1 and c[j + step] < c[j]:
            j += step
        return j

    lo, hi = null(-1), null(1)
    side = np.r_[c[:lo], c[hi + 1:]]
    pslr = -side.max()

    def cross(step):
        j = k
        while c[j + step] > -3.0:
            j += step
        x0, x1, y0, y1 = r_ax[j], r_ax[j + step], c[j], c[j + step]
        return x0 + (-3.0 - y0) * (x1 - x0) / (y1 - y0)

    return pslr, cross(1) - cross(-1), r_ax[hi] - r_ax[k]
