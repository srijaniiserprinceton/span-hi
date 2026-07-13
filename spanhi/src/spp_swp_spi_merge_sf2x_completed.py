"""
Python conversion of `spp_swp_spi_merge_sf2x.pro`.

This version is intentionally verbose and heavily commented so each block can
be compared against the IDL source.

Main purpose
------------
Merge four SPAN-I SF2x/ST2x/AF2x/AT2x L1 CDF products, convert raw counts to
rates, reshape the data into the IDL physical layout, and attach energy/mass
calibration arrays loaded from ASCII files.

Expected final main arrays
--------------------------
rates   : shape (nt, 32, 64)   -> time, energy, mass/TOF channel
bin_fac : shape (nt, 32, 64)   -> time-expanded mass binning factor
e32     : shape (32, 64)       -> energy repeated across 64 mass/TOF channels
tof_lut : shape (32, 64)       -> time-of-flight lookup table
mqt_lut : shape (32, 64)       -> mass-per-charge lookup table, optional helper
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional
import os

import numpy as np
import matplotlib.pyplot as plt; plt.ion()
from matplotlib.colors import LogNorm
from datetime import datetime, timezone

try:
    import cdflib
except ImportError:  # lets the file be imported for testing without cdflib
    cdflib = None

from spanhi.src.span_sweep_table_loader import load_ascii_sweep_table


# -----------------------------------------------------------------------------
# Dataclass for the final Python equivalent of IDL `data_p2x = {...}`.
# -----------------------------------------------------------------------------

@dataclass
class SPI2XData:
    """Container matching the final IDL `data_p2x` structure."""

    rates: np.ndarray       # IDL: data_p2x.rates; shape (time, energy=32, mass/tof=64)
    time: np.ndarray        # IDL: data_p2x.time; chosen common sample time, normally dat20.TIME
    acc20: np.ndarray       # IDL: data_p2x.acc20; shape (512, n0)
    acc21: np.ndarray       # IDL: data_p2x.acc21; shape (512, n1)
    acc22: np.ndarray       # IDL: data_p2x.acc22; shape (512, n2)
    acc23: np.ndarray       # IDL: data_p2x.acc23; shape (512, n3)
    tof_lut: np.ndarray     # IDL: data_p2x.tof_lut; shape (32,64)
    e32: np.ndarray         # IDL: data_p2x.e32; shape (32,64)
    tof_eff: float          # IDL hard-coded 0.2
    geo_fac: float          # IDL geometric factor scalar
    bin_fac: np.ndarray     # IDL: data_p2x.bin_fac; shape (time,32,64)
    tim_fac: float          # IDL delta-t factor, 0.218/256
    nrg_id: int             # IDL: nrg_id[0]
    mas_id: int             # IDL: mas_id[0]
    mqt_lut: Optional[np.ndarray] = None  # Not stored by IDL, but useful for checking/debugging.


# -----------------------------------------------------------------------------
# Small utilities for CDF/dict compatibility.
# -----------------------------------------------------------------------------

def _get_var(dat: Any, name: str) -> np.ndarray:
    """Return a variable from either a cdflib.CDF object or a dict-like object.

    IDL uses structure tags such as `dat20.TIME`, `dat20.DATA`, and
    `dat20.NUM_ACCUM`.  In Python, depending on how you loaded the CDF, the same
    product may be represented as:

        dat.varget('TIME')     # cdflib.CDF
        dat['TIME']            # dict-like object

    This helper supports both.
    """

    # cdflib.CDF exposes variables through .varget().
    if hasattr(dat, "varget"):
        return np.asarray(dat.varget(name))

    # Some wrappers expose variables through dictionary indexing.
    try:
        return np.asarray(dat[name])
    except Exception:
        pass

    # Last resort: try lowercase keys, because some user-built dicts normalize names.
    try:
        return np.asarray(dat[name.lower()])
    except Exception as exc:
        raise KeyError(f"Could not find variable {name!r} in data product") from exc


def _value_locate(sorted_times: np.ndarray, sample_times: np.ndarray) -> np.ndarray:
    """Python equivalent of IDL `VALUE_LOCATE(t, samp)`.

    IDL `VALUE_LOCATE(t, samp)` returns, for each sample time, the index of the
    largest value in `t` that is <= the sample.  NumPy's equivalent is:

        np.searchsorted(t, samp, side='right') - 1

    We clip to valid bounds so Python never wraps -1 to the last element.
    """

    idx = np.searchsorted(sorted_times, sample_times, side="right") - 1
    return np.clip(idx, 0, len(sorted_times) - 1)


def _as_512_by_time(data: np.ndarray, n_time: int, label: str) -> np.ndarray:
    """Orient a CDF DATA array so it matches the IDL shape `(512, n_time)`.

    In the IDL code, later lines assume `datXX.DATA` behaves as:

        DATA[512, n_time]

    But cdflib commonly returns CDF variables as:

        DATA[n_time, 512]

    This function detects either orientation and returns `(512, n_time)`.
    """

    data = np.asarray(data, dtype=float)

    # Already in IDL orientation.
    if data.shape == (512, n_time):
        return data

    # Common cdflib/Python orientation: time first, spectral bin second.
    if data.shape == (n_time, 512):
        return data.T

    # If the dimensions are unusual but the total size is right, reshape using
    # Fortran order to mimic IDL memory interpretation. This is a guarded fallback.
    if data.size == 512 * n_time:
        return data.reshape((512, n_time), order="F")

    raise ValueError(
        f"{label} DATA has shape {data.shape}, but expected (512,{n_time}) "
        f"or ({n_time},512)."
    )


def _make_accum_512_by_time(num_accum: np.ndarray, n_time: int, label: str) -> np.ndarray:
    """Python equivalent of IDL `transpose(rebin(NUM_ACCUM, n_time, 512))`.

    IDL line:

        acc20 = transpose(rebin(dat20.NUM_ACCUM, n0, 512))

    Resulting IDL shape:

        (512, n_time)

    Each of the 512 spectral bins at a given time gets divided by the same packet
    accumulation count for that time.
    """

    num_accum = np.asarray(num_accum, dtype=float).reshape(-1)

    if num_accum.size != n_time:
        raise ValueError(
            f"{label} NUM_ACCUM has length {num_accum.size}, expected {n_time}."
        )

    # Shape: (512, n_time). Broadcasting would also work, but a real array is
    # useful for exact comparison with the IDL output structure.
    return np.repeat(num_accum[np.newaxis, :], 512, axis=0)


def _reshape_512_to_32_16_time(d: np.ndarray, n_time: int, label: str) -> np.ndarray:
    """Python equivalent of IDL `reform(d, 32, 16, nn)`.

    The 512 spectral bins are interpreted as:

        32 energy bins x 16 mass/TOF bins

    for every time sample. IDL is column-major, so NumPy must use order='F'.
    """

    if d.shape != (512, n_time):
        raise ValueError(f"{label} has shape {d.shape}; expected (512,{n_time}).")

    return d.reshape((32, 16, n_time), order="F")


def _expand_32x64_to_time(arr: np.ndarray, n_time: int) -> np.ndarray:
    """Python equivalent of IDL `transpose(rebin(arr,32,64,nn),[2,0,1])`.

    IDL starts from a `(32,64)` array, repeats it along a third time dimension,
    then transposes to `(time,32,64)`.
    """

    arr = np.asarray(arr, dtype=float)

    if arr.shape != (32, 64):
        raise ValueError(f"Expected array shape (32,64), got {arr.shape}.")

    return np.repeat(arr[np.newaxis, :, :], n_time, axis=0)


# -----------------------------------------------------------------------------
# File loaders.
# -----------------------------------------------------------------------------

def load_datvars(yyyymmdd: str, product: str = "sf") -> list[Any]:
    """Load the four L1 SF2x/ST2x/AF2x/AT2x CDF products for one day.

    This replaces the IDL block:

        IF keyword_set(sf) THEN ttype = ['sf20','sf21','sf22','sf23']
        ...
        spp_swp_spi_load, type=ttype, level='L1', /save

    Parameters
    ----------
    yyyymmdd:
        Date string, e.g. '20260120'.

    product:
        One of 'sf', 'st', 'af', or 'at'. For your current SF2x conversion,
        use the default 'sf'.
    """

    if cdflib is None:
        raise ImportError("cdflib is required to read CDF files.")

    product = product.lower()
    if product not in {"sf", "st", "af", "at"}:
        raise ValueError("product must be one of 'sf', 'st', 'af', or 'at'.")

    yyyy, mm = yyyymmdd[:4], yyyymmdd[4:6]
    psp_data_dir = os.getenv("PSP_DATA_DIR")

    if not psp_data_dir:
        raise EnvironmentError("Set PSP_DATA_DIR to the root of your PSP data tree.")

    paths = [
        Path(psp_data_dir)
        / "sweap" / "spi" / "L1" / f"spi_{product}2{x}" / yyyy / mm
        / f"psp_swp_spi_{product}2{x}_L1_{yyyymmdd}_v00.cdf"
        for x in range(4)
    ]

    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing CDF file(s):\n" + "\n".join(missing))

    return [cdflib.CDF(str(path)) for path in paths]


def load_ascii_array(path: str | Path, expected_shape: Optional[tuple[int, ...]] = None) -> np.ndarray:
    """Load a whitespace ASCII numeric table while ignoring comment lines."""

    arr = np.loadtxt(Path(path), comments="#", dtype=float)

    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(f"{path} has shape {arr.shape}; expected {expected_shape}.")

    return arr


def load_calibration_ascii(
    calibration_dir: str | Path,
    e32_file: str = "e32.txt",
    tof_lut_file: str = "tof_lut.txt",
    mqt_lut_file: str = "mqt_lut.txt",
    bin_fac_file: str = "bin_fac.txt",
) -> dict[str, np.ndarray]:
    """Load the ASCII calibration files that replace `COMMON spi_param, par, dict`.

    IDL gets these through:

        COMMON spi_param, par, dict
        spp_swp_spi_flight_par
        par.mas.mt, par.mas.mt_old, par.mas.mt_tof, par.mas.mt_bin, ...

    Your uploaded ASCII files provide the finished lookup tables directly.
    """

    calibration_dir = Path(calibration_dir)

    # `e32.txt` is a 1D vector with 32 energies.
    e32_1d = load_ascii_array(calibration_dir / e32_file, expected_shape=(32,))

    # These are already in the final convenient shape: energy x mass/TOF channel.
    tof_lut = load_ascii_array(calibration_dir / tof_lut_file, expected_shape=(32, 64))
    mqt_lut = load_ascii_array(calibration_dir / mqt_lut_file, expected_shape=(32, 64))
    bin_fac = load_ascii_array(calibration_dir / bin_fac_file, expected_shape=(32, 64))

    # IDL `e32 = rebin(e32,32,64)` repeats the 32-energy vector across 64 columns.
    e32 = np.repeat(e32_1d[:, np.newaxis], 64, axis=1)

    return {
        "e32_1d": e32_1d,
        "e32": e32,
        "tof_lut": tof_lut,
        "mqt_lut": mqt_lut,
        "bin_fac": bin_fac,
    }


# -----------------------------------------------------------------------------
# Main conversion logic.
# -----------------------------------------------------------------------------

def combine_products(dat20: Any, dat21: Any, dat22: Any, dat23: Any) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Merge the four 2x products into IDL-equivalent rates.

    This corresponds to the IDL section labeled:

        ;; --- Combine All Products (20+21+22+23) ---

    Returns
    -------
    rates:
        Shape `(nn, 32, 64)`, equivalent to final IDL `rates` after transpose.

    aux:
        Dictionary containing `samp`, `acc20` ... `acc23`, and intermediate arrays.
    """

    # IDL: t0 = dat20.time, etc.
    t0 = _get_var(dat20, "TIME")
    t1 = _get_var(dat21, "TIME")
    t2 = _get_var(dat22, "TIME")
    t3 = _get_var(dat23, "TIME")

    # IDL: n0 = n_elements(t0), etc.
    n0, n1, n2, n3 = len(t0), len(t1), len(t2), len(t3)

    # IDL: nn = n0 & samp = t0. dat20 is treated as the highest-rate timeline.
    nn = n0
    samp = t0

    # IDL: acc20 = transpose(rebin(dat20.NUM_ACCUM, n0, 512)), etc.
    acc20 = _make_accum_512_by_time(_get_var(dat20, "NUM_ACCUM"), n0, "dat20")
    acc21 = _make_accum_512_by_time(_get_var(dat21, "NUM_ACCUM"), n1, "dat21")
    acc22 = _make_accum_512_by_time(_get_var(dat22, "NUM_ACCUM"), n2, "dat22")
    acc23 = _make_accum_512_by_time(_get_var(dat23, "NUM_ACCUM"), n3, "dat23")

    # Orient DATA as IDL expects: (512, n_time).
    data20 = _as_512_by_time(_get_var(dat20, "DATA"), n0, "dat20")
    data21 = _as_512_by_time(_get_var(dat21, "DATA"), n1, "dat21")
    data22 = _as_512_by_time(_get_var(dat22, "DATA"), n2, "dat22")
    data23 = _as_512_by_time(_get_var(dat23, "DATA"), n3, "dat23")

    # IDL: dT = 0.218D / 256.D.
    dT = 0.218 / 256.0

    # IDL: r0 = dat20.DATA / acc20 / dT, etc.
    r0 = data20 / acc20 / dT
    r1 = data21 / acc21 / dT
    r2 = data22 / acc22 / dT
    r3 = data23 / acc23 / dT

    # IDL: d0 = r0[*, value_locate(t0, samp)], etc.
    d0 = r0[:, _value_locate(t0, samp)]
    d1 = r1[:, _value_locate(t1, samp)]
    d2 = r2[:, _value_locate(t2, samp)]
    d3 = r3[:, _value_locate(t3, samp)]

    # IDL: dd0 = reform(d0,32,16,nn), etc.
    dd0 = _reshape_512_to_32_16_time(d0, nn, "d0")
    dd1 = _reshape_512_to_32_16_time(d1, nn, "d1")
    dd2 = _reshape_512_to_32_16_time(d2, nn, "d2")
    dd3 = _reshape_512_to_32_16_time(d3, nn, "d3")

    # IDL: rates = [[dd0],[dd1],[dd2],[dd3]]
    # This combines the four 16-channel products into one 64-channel product.
    rates_energy_mass_time = np.concatenate([dd0, dd1, dd2, dd3], axis=1)  # (32,64,nn)

    # IDL: rates = transpose(rates,[2,0,1])
    rates = np.transpose(rates_energy_mass_time, (2, 0, 1))  # (nn,32,64)

    aux = {
        "samp": samp,
        "acc20": acc20,
        "acc21": acc21,
        "acc22": acc22,
        "acc23": acc23,
        "r0": r0,
        "r1": r1,
        "r2": r2,
        "r3": r3,
        "d0": d0,
        "d1": d1,
        "d2": d2,
        "d3": d3,
    }

    return rates, aux


def extract_ids(dat23: Any, default_nrg_id: int = 11, default_mas_id: int = 1) -> tuple[int, int]:
    """Extract `nrg_id` and `mas_id` from `dat23.MODE2`, matching IDL bit logic.

    IDL:

        nrg_id = ishft(dat23.mode2,-4) AND 'F'x
        mas_id = (ishft(dat23.mode2,-14) AND '1'x)[0]

    If MODE2 is absent, this function falls back to your uploaded table mode 11
    and modern mass mode 1.
    """

    try:
        mode2 = _get_var(dat23, "MODE2").astype(np.int64).reshape(-1)
    except Exception:
        return int(default_nrg_id), int(default_mas_id)

    if mode2.size == 0:
        return int(default_nrg_id), int(default_mas_id)

    nrg_id = int((mode2[0] >> 4) & 0xF)
    mas_id = int((mode2[0] >> 14) & 0x1)

    return nrg_id, mas_id


def merge_sf2x_to_l3(
    dat20: Any,
    dat21: Any,
    dat22: Any,
    dat23: Any,
    calibration_dir: str | Path = "/mnt/data",
    sweep_table_path: Optional[str | Path] = None,
    nrg_id_override: Optional[int] = None,
) -> SPI2XData:
    """Full Python equivalent of the core IDL `spp_swp_spi_merge_sf2x.pro`.

    This does not call TPLOT or SPICE. It returns the computational structure
    that the IDL stores as `data_p2x`.
    """

    # Merge the four SF2x products into rate data with shape (time,32,64).
    rates, aux = combine_products(dat20, dat21, dat22, dat23)

    # Number of output samples.
    nn = rates.shape[0]

    # IDL reads nrg_id and mas_id from dat23.mode2.
    nrg_id, mas_id = extract_ids(dat23)

    # Allow manual override if you know exactly which sweep table you want.
    if nrg_id_override is not None:
        nrg_id = int(nrg_id_override)

    # Choose the sweep table path. For your uploaded file this is mode 11.
    calibration_dir = Path(calibration_dir)
    if sweep_table_path is None:
        sweep_table_path = calibration_dir / f"psp_swp_spi_sweep_table_{nrg_id}.txt"
    else:
        sweep_table_path = Path(sweep_table_path)

    # IDL: psp_swp_spi_load_ascii_sweep_table, nrg_id[0], table
    # This preserves access to table.hem_dac, table.fsindex, etc. The direct
    # ASCII e32 file below is used for the final calibrated energy array, but
    # loading the table keeps the Python path comparable to the IDL path.
    table = load_ascii_sweep_table(sweep_table_path, emode=nrg_id)

    # Load ASCII calibration arrays replacing `par.mas.*` from `spp_swp_spi_flight_par`.
    cal = load_calibration_ascii(calibration_dir)

    # IDL originally derives e32 from table.hem_dac[table.fsindex], then rebin's
    # it to (32,64). Your `e32.txt` already provides the checked 32-bin energies,
    # so this uses that direct calibration product.
    e32 = cal["e32"]

    # IDL derives tof_lut from par.mas.mt_tof and mlut. Your `tof_lut.txt` is
    # already the final (32,64) table, so no further averaging is needed.
    tof_lut = cal["tof_lut"]

    # IDL stores only tof_lut, not m/q, but mqt_lut is helpful for validation.
    mqt_lut = cal["mqt_lut"]

    # IDL: bin_fac = transpose(rebin(bin_fac,32,64,nn),[2,0,1])
    bin_fac = _expand_32x64_to_time(cal["bin_fac"], nn)

    # IDL constants.
    geom_1125 = 0.000023
    geom_2250 = 0.000046
    geo_fac = 10.0 * geom_1125 + 6.0 * geom_2250
    tim_fac = 0.218 / 256.0

    # IDL final structure.
    return SPI2XData(
        rates=rates,
        time=aux["samp"],
        acc20=aux["acc20"],
        acc21=aux["acc21"],
        acc22=aux["acc22"],
        acc23=aux["acc23"],
        tof_lut=tof_lut,
        e32=e32,
        tof_eff=0.2,
        geo_fac=geo_fac,
        bin_fac=bin_fac,
        tim_fac=tim_fac,
        nrg_id=int(nrg_id),
        mas_id=int(mas_id),
        mqt_lut=mqt_lut,
    )


def rates_to_def(data: SPI2XData) -> np.ndarray:
    """IDL TPLOT helper: convert rates to differential energy flux-like quantity.

    IDL comment:

        Rates = Counts / dT / Packet_Accumulation
        DEF = Rates / Geometric Factor / Mass_Binning / TOF_Efficiency

    This function reproduces:

        data = data_p2x.rates / data_p2x.bin_fac / data_p2x.geo_fac / data_p2x.tof_eff
    """

    return (data.rates / data.bin_fac) / data.geo_fac / data.tof_eff


def merge_from_date(
    yyyymmdd: str,
    product: str = "sf",
    calibration_dir: str | Path = "/mnt/data",
    sweep_table_path: Optional[str | Path] = None,
    nrg_id_override: Optional[int] = None,
) -> SPI2XData:
    """Convenience wrapper: load CDFs for a day, then run `merge_sf2x_to_l3`."""

    dat20, dat21, dat22, dat23 = load_datvars(yyyymmdd, product=product)

    return merge_sf2x_to_l3(
        dat20,
        dat21,
        dat22,
        dat23,
        calibration_dir=calibration_dir,
        sweep_table_path=sweep_table_path,
        nrg_id_override=nrg_id_override,
    )

'''
def make_2D_plot(x, y, z, datetimestr, vmin=None, vmax=None, ax=None, fig=None):
    if(ax is None):
        fig, ax = plt.subplots(1, 1, figsize=(9, 6))

    # plt.tricontourf(
    #     E2D.flatten(),
    #     mqt.flatten(),
    #     np.log10(z).flatten(),
    #     vmin=np.log10(np.nanmin(z)),
    #     vmax=np.log10(np.nanmax(z)),
    #     cmap='nipy_spectral',
    #     levels=100
    #     )


    if(vmin is None):
        vmin = np.log10(np.nanmin(z))

    if(vmax is None):
        vmax = np.log10(np.nanmax(z))

    im = ax.pcolormesh(
        x,
        y,
        np.log10(z),
        vmin=vmin,
        vmax=vmax,
        cmap='nipy_spectral'
        )

    ax.set_ylim(0.1, 10)
    ax.set_yscale('log')
    ax.set_xscale('log')

    ax.set_xlabel("Energy / Charge [eV]")
    ax.set_ylabel("Mass / Charge [AMU/Q]", labelpad = 14.0)
    ax.set_title(f"SF2X - {datetimestr}")

    # plt.colorbar(label="cm-2 sr-1 s-1 eV/eV")
    fig.colorbar(im, ax=ax, orientation='vertical', fraction=0.05, pad=0.05, label="cm-2 sr-1 s-1 eV/eV")

    # common ion guide lines
    ion_lines = {
        "H+": 1.0,
        "3He++": 1.5,
        "He++": 2.0,
        "O6+": 16 / 6,
        "Si8+": 28 / 8,
        "Fe13+": 56 / 13,
        "Fe10+": 56 / 10,
        "Fe9+": 56 / 9,
        "Fe8+": 56 / 8,
    }

    for label, mq in ion_lines.items():
        ax.axhline(mq, linestyle=":", linewidth=1, color='white')
        ax.text(x.min() * 0.8, mq, label, ha="right", va="center", color="red")

    # plt.tight_layout()
    # plt.show()

    return ax
'''

def make_2D_plot(x, y, z, datetimestr, vmin=None, vmax=None,
                 ax=None, fig=None, add_colorbar=True, title=True):

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(9, 6))

    if fig is None:
        fig = ax.figure

    if vmin is None:
        vmin = np.log10(np.nanmin(z))
    if vmax is None:
        vmax = np.log10(np.nanmax(z))

    im = ax.pcolormesh(
        x, y, np.log10(z),
        vmin=vmin, vmax=vmax,
        cmap='nipy_spectral'
    )

    ax.set_ylim(0.1, 10)
    ax.set_yscale('log')
    ax.set_xscale('log')
    ax.set_xlabel("Velocity [km/s]")
    ax.set_ylabel("Mass / Charge [AMU/Q]", labelpad=20)

    if title:
        ax.set_title(f"SF2X - {datetimestr}")

    if add_colorbar:
        fig.colorbar(
            im, ax=ax, orientation='vertical',
            fraction=0.05, pad=0.05,
            label="cm-2 sr-1 s-1 eV/eV"
        )

    ion_lines = {
        "H+": 1.0,
        "3He++": 1.5,
        "He++": 2.0,
        "O6+": 16 / 6,
        "Si8+": 28 / 8,
        "Fe13+": 56 / 13,
        "Fe10+": 56 / 10,
        "Fe9+": 56 / 9,
        "Fe8+": 56 / 8,
    }

    for label, mq in ion_lines.items():
        ax.axhline(mq, linestyle=":", linewidth=1, color='white')
        ax.text(x.min() * 0.8, mq, label, ha="right", va="center", color="red")

    return ax, im


def plot_energy_mass_slice(data_p2x, it=0, tof_or_mqt = 'mqt', quantity="def"):
    """
    Plot SPAN-I SF2X Energy/Charge vs Mass/Charge for one time index.

    This reproduces the kind of plot in your screenshot:
        x = energy/charge [eV]
        y = mass/charge [AMU/Q]
        color = flux/DEF-like value
    """

    # x-axis: 32 energy bins
    e = np.asarray(data_p2x.e32, dtype=float)
    if e.ndim == 2:
        e = e[:, 0]
    e = np.squeeze(e)  # (32,)

    
    # y-axis: mass-per-charge LUT, 32 energy x 64 mass/tof bins
    mqt = np.asarray(data_p2x.mqt_lut, dtype=float)  # (32,64)
    mqt_min = np.nanmin(mqt[mqt>0])

    z = rates_to_def(data_p2x)

    # picking the interval index
    z = np.sum(z[it:it+8,:,:], axis=0)/8

    # avoid log-color problems
    z = np.where(z > 0, z, z[z>0].min())

    # make energy 2D to match mqt/z
    E2D = np.repeat(e[:, None], 64, axis=1)

    datetimestr = str(np.datetime64(datetime.fromtimestamp(data_p2x.time[tidx+4], tz=timezone.utc)))

    make_2D_plot(E2D, mqt, z, datetimestr)


def plot_adjacent_times(data_p2x, tidx=4964, eidx=17, winlen=8):
    z = rates_to_def(data_p2x)
    z = np.where(z <= 0, np.nan, z)

    # avoid log-color problems
    # z = np.where(z > 0, z, z[z>0].min())

    plt.figure()
    for i in range(winlen):
        plt.plot(data_p2x.mqt_lut[eidx], z[tidx+i, eidx], alpha=0.5, color='k')
    
    # plotting the mean over that window
    plt.plot(data_p2x.mqt_lut[eidx], np.nansum(z[tidx:tidx+winlen, eidx], axis=0)/winlen, color='r', ls='--')
    plt.xlim([0.5, 50])
    plt.yscale('log')
    plt.xscale('log')
    plt.xlabel("Mass / Charge [AMU/Q]")

if __name__ == "__main__":
    # Example usage. This requires PSP_DATA_DIR to point to your local PSP data tree.
    yyyymmdd = "20220602"

    data_p2x = merge_from_date(
        yyyymmdd,
        product="sf",
        calibration_dir=".",
        sweep_table_path="./psp_swp_spi_sweep_table_11.txt",
        nrg_id_override=11,
    )

    print("rates   ", data_p2x.rates.shape)
    print("time    ", data_p2x.time.shape)
    print("e32     ", data_p2x.e32.shape)
    print("tof_lut ", data_p2x.tof_lut.shape)
    print("bin_fac ", data_p2x.bin_fac.shape)
    print("geo_fac ", data_p2x.geo_fac)
    print("tim_fac ", data_p2x.tim_fac)
    print("nrg_id  ", data_p2x.nrg_id)
    print("mas_id  ", data_p2x.mas_id)

    tidx = 4387

    # for i in range(8):
    plot_energy_mass_slice(data_p2x, it=tidx)

    plot_adjacent_times(data_p2x, tidx=tidx, winlen=8, eidx=17)
