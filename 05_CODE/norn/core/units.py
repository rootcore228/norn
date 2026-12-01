"""Physical and numeric unit conventions for Norn.

Every number that crosses a module boundary in Norn is stated in SI base units
unless the field name carries an explicit unit suffix.  This module is the single
place where those suffixes are documented and where conversions live, so that a
newspaper-style mix of "nJ" and "fJ" strings cannot creep into the code base.

Base units
----------
quantity        symbol   norn unit
--------------- -------- ---------
voltage         V        volt      (V)
current         I        ampere    (A)
conductance     G        siemens   (S)
resistance      R        ohm       (Ohm)
charge          Q        coulomb   (C)
time            t        second    (s)
energy          E        joule     (J)
power           P        watt      (W)
capacitance     C        farad     (F)
temperature     T        kelvin    (K)
frequency       f        hertz     (Hz)
data rate       BW       byte/s    (B/s)

Reported quantities
-------------------
Papers and datasheets talk in pJ, fJ/MAC, TOPS/W, GB/s.  Those are *presentation*
units.  Only the reporters in `norn.report` are allowed to convert; simulation and
analysis code must keep SI.  `pJ`, `fJ`, `nJ`, `ns`, `ps`, `mW`, `GHz`, `GB` are
provided here as plain float factors so conversion is arithmetic, not string
parsing.
"""

from __future__ import annotations

# --- presentation scale factors (multiply an SI value to express it in this unit)
PJ: float = 1e12  # 1 J -> 1e12 pJ
FJ: float = 1e15
NJ: float = 1e9
PS: float = 1e12
NS: float = 1e9
US: float = 1e6
MS: float = 1e3
MW: float = 1e3  # 1 W -> 1e3 mW
GHZ: float = 1e-9  # 1 Hz -> 1e-9 GHz
GB: float = 1e-9  # 1 B  -> 1e-9 GB
MB: float = 1e-6

# --- default technology point ---------------------------------------------------

#: Logic supply for the digital fabric and the analog periphery.
VDD_LOGIC: float = 0.80

#: Crossbar read supply (row driver full scale).  Analog CIM wants mV-scale
#: swings to stay in the linear regime of ReRAM devices, so the analog domain is
#: deliberately separate from the logic domain.
VDD_ANALOG: float = 0.20

#: Reference used for the differential (signed) representation.  A weight of
#: value 0.0 is encoded as G+ == G-; a positive weight drives G+ > G-.  See
#: `docs/mathematical_foundations.md` §Sign conventions.
V_REF_ANALOG: float = VDD_ANALOG / 2.0

#: Ambient temperature used by every noise model unless overridden.
T_AMBIENT: float = 300.0  # K

#: Boltzmann constant, exact by SI 2019 definition.
K_B: float = 1.380649e-23  # J/K

#: Elementary charge.
Q_E: float = 1.602176634e-19  # C

#: Thermal voltage kT/q at T_AMBIENT (about 25.85 mV).
V_THERMAL: float = K_B * T_AMBIENT / Q_E


def thermal_noise_psd(resistance_ohm: float, temperature_k: float = T_AMBIENT) -> float:
    """One-sided Johnson-Nyquist current noise PSD, A^2/Hz.

    S_i = 4 k T / R

    This is the physical origin of the noise floor in the crossbar solver; it is
    applied as a current source in parallel with each device conductance.
    """
    return 4.0 * K_B * temperature_k / resistance_ohm


def kt_cv_energy(capacitance_f: float, temperature_k: float = T_AMBIENT) -> float:
    """Landauer-adjacent kT*C energy scale of a node, J.

    Used only as a sanity floor for switching energy, not as a device model.
    """
    return K_B * temperature_k * capacitance_f
