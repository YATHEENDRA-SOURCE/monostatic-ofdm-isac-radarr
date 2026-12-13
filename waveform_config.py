"""
waveform_config.py
------------------
One OFDM waveform configuration and every radar limit derived from it.

The cyclic prefix is specified as an absolute duration (sized from the range
requirement in waveform_design.py) and rounded up to a whole number of samples
at the sampling rate f_s = B.  It is not assumed to be a fixed fraction of T.
"""

import numpy as np

C_LIGHT = 299_792_458.0  # speed of light, m/s


class WaveformConfig:
    def __init__(self, name, fc, B, N, M, T_cp):
        self.name = name
        self.fc = float(fc)
        self.B = float(B)
        self.N = int(N)
        self.M = int(M)

        self.fs = self.B                          # one sample per 1/B
        self.Ts = 1.0 / self.fs
        self.wavelength = C_LIGHT / self.fc
        self.delta_f = self.B / self.N
        self.T = 1.0 / self.delta_f               # useful symbol, = N*Ts
        self.N_cp = int(np.ceil(T_cp * self.fs - 1e-9))
        self.T_cp = self.N_cp * self.Ts
        self.T_sym = self.T + self.T_cp
        self.T_frame = self.M * self.T_sym

    # ---- radar limits -------------------------------------------------
    @property
    def cp_ratio(self):
        return self.T_cp / self.T

    @property
    def cp_overhead(self):
        """Fraction of air time spent on the cyclic prefix."""
        return self.T_cp / self.T_sym

    @property
    def range_resolution(self):
        return C_LIGHT / (2.0 * self.B)

    @property
    def max_range_cp(self):
        """Echoes beyond c T_cp / 2 leave the guard interval (ISI begins)."""
        return C_LIGHT * self.T_cp / 2.0

    @property
    def max_range_fft(self):
        return C_LIGHT / (2.0 * self.delta_f)

    @property
    def velocity_resolution(self):
        return self.wavelength / (2.0 * self.T_frame)

    @property
    def max_velocity(self):
        """Unambiguous radial velocity, +/- lambda / (4 T_sym)."""
        return self.wavelength / (4.0 * self.T_sym)

    def ici_ratio(self, v):
        return 2.0 * abs(v) / self.wavelength / self.delta_f

    def summary_rows(self):
        return [
            ("Carrier frequency f_c", f"{self.fc/1e9:.2f} GHz"),
            ("Wavelength lambda", f"{self.wavelength*1e3:.3f} mm"),
            ("Bandwidth B", f"{self.B/1e6:.1f} MHz"),
            ("Subcarriers N", f"{self.N}"),
            ("Symbols per frame M", f"{self.M}"),
            ("Subcarrier spacing df", f"{self.delta_f/1e3:.2f} kHz"),
            ("Useful symbol T", f"{self.T*1e6:.3f} us"),
            ("Cyclic prefix T_cp", f"{self.T_cp*1e6:.3f} us ({self.N_cp} samples, "
                                   f"T_cp/T = {self.cp_ratio:.3f})"),
            ("CP overhead T_cp/T_sym", f"{100*self.cp_overhead:.1f} %"),
            ("Symbol period T_sym", f"{self.T_sym*1e6:.3f} us"),
            ("Frame T_frame", f"{self.T_frame*1e3:.4f} ms"),
            ("Range resolution", f"{self.range_resolution:.3f} m"),
            ("Max range (CP)", f"{self.max_range_cp:.2f} m"),
            ("Velocity resolution", f"{self.velocity_resolution:.3f} m/s"),
            ("Unambiguous velocity", f"+/-{self.max_velocity:.1f} m/s"),
        ]

    def print_summary(self):
        print(f"\n  --- Waveform: {self.name} ---")
        for a, b in self.summary_rows():
            print(f"    {a:<26}: {b}")


# IEEE 802.11p, 10 MHz channel: 64-point FFT, 1.6 us guard interval.
# Idealised: all 64 subcarriers carry data (802.11p uses 52, 4 of them pilots).
CFG_59GHZ = WaveformConfig("5.9 GHz IEEE 802.11p (10 MHz)",
                           fc=5.9e9, B=10e6, N=64, M=256, T_cp=1.6e-6)
