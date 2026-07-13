"""
Python translation of the PSP/SPAN-I sweep table loader logic.

This module replaces the IDL pair:

    psp_swp_spi_load_ascii_sweep_table.pro
    spp_swp_spanx_sweep_tables.pro

for the use case where you already have an ASCII sweep table such as:

    psp_swp_spi_sweep_table_11.txt

The ASCII file contains the actual 4096 DAC rows:

    HEM_DAC, DEF1_DAC, DEF2_DAC, SPOILER_DAC

The original IDL loader reads those rows, then calls spp_swp_spanx_sweep_tables
mainly to attach bookkeeping arrays such as fsindex, tsindex, timesort, and
///////////////////////////////////////////////////////////////
deflsort.  The exact IDL tsindex/fsindex functions are external routines not
included in your upload, so this Python version implements the physically
relevant full-sweep index used by your merge code and provides a conservative
placeholder tsindex.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional
import re
import numpy as np


@dataclass
class SweepParams:
    """Python equivalent of the IDL nested SWEEP_PARAMS structure."""

    emin: float                 # Minimum energy in eV, parsed from comments when available.
    emax: float                 # Maximum energy in eV, parsed from comments when available.
    k: float                    # SPAN-I k-factor; IDL default is 16.7.
    rmax: float                 # IDL sweep-table rmax parameter; usually 128 here as a count-like field in loader.
    vmax: float                 # IDL loader sets this to NaN for ASCII-loaded table.
    nen: int                    # Number of energy steps in the full table, usually 128.
    spfac: float                # Spoiler ratio/factor, parsed from comments when available.
    maxspen: float              # Spoiler max energy in eV, parsed from comments when available.
    hvgain: float               # Hemisphere gain, parsed from comments when available.
    spgain: float               # Spoiler gain, parsed from comments when available.
    fixgain: float              # Deflector gain, parsed from comments when available.
    valid: int                  # IDL uses VALID:1 for a successfully loaded ASCII table.


@dataclass
class SweepTable:
    """Python equivalent of the IDL `tbl = { ... }` structure."""

    emode: int                  # Energy/sweep mode requested by the caller.
    sensor: int                 # Sensor ID. IDL loader hard-codes SPAN-I as SENSOR:0.
    hem_dac: np.ndarray         # Shape (4096,). Hemisphere analyzer DAC values from the ASCII table.
    def1_dac: np.ndarray        # Shape (4096,). Deflector-1 DAC values from the ASCII table.
    def2_dac: np.ndarray        # Shape (4096,). Deflector-2 DAC values from the ASCII table.
    spl_dac: np.ndarray         # Shape (4096,). Spoiler DAC values from the ASCII table.
    fsindex: np.ndarray         # Shape (4, 256), IDL-style full-sweep index table.
    tsindex: np.ndarray         # Shape (256, 256), targeted-sweep index table placeholder.
    timesort: np.ndarray        # Shape (256,), IDL `indgen(8*32)`.
    deflsort: np.ndarray        # Shape (8, 32), IDL deflector sort pattern.
    sweep_params: SweepParams   # Nested sweep-parameter structure.
    valid: int                  # Convenience copy of sweep_params.valid.
    metadata: Dict[str, float]  # Parsed numeric metadata from comment lines.


def _parse_float_after_colon(line: str) -> Optional[float]:
    """Return the first floating-point number after ':' in a comment line."""

    # Split on the first colon because the header lines are formatted like
    # '# Energy Min: 20.0 [eV]'.
    if ':' not in line:
        return None

    # Keep only the text after the first colon.
    rhs = line.split(':', 1)[1]

    # Find the first integer/float/scientific-notation token in that substring.
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", rhs)

    # If no number is present, return None.
    if match is None:
        return None

    # Convert the matched string to a Python float.
    return float(match.group(0))


def parse_sweep_table_metadata(lines: list[str]) -> Dict[str, float]:
    """Parse useful numeric constants from the ASCII table comment header."""

    metadata: Dict[str, float] = {}

    # Map human-readable header labels to compact Python keys.
    key_map = {
        'Energy Min': 'energy_min_ev',
        'Energy Max': 'energy_max_ev',
        'Total Bins': 'total_bins',
        'Microsteps': 'microsteps',
        'Energy Steps': 'energy_steps',
        'Deflector Steps': 'deflector_steps',
        'Spoiler Ratio': 'spoiler_ratio',
        'Spoiler Max Energy': 'spoiler_max_energy_ev',
        'K-Factor': 'k_factor',
        'Hemisphere Gain': 'hemisphere_gain',
        'Deflector Gain': 'deflector_gain',
        'Spoiler Gain': 'spoiler_gain',
    }

    # Loop over every raw text line in the file.
    for line in lines:
        # Only comment/header lines carry metadata.
        if not line.lstrip().startswith('#'):
            continue

        # Test each known header label.
        for label, key in key_map.items():
            # If this line contains that label, parse the first number after ':'.
            if label in line:
                value = _parse_float_after_colon(line)
                if value is not None:
                    metadata[key] = value

    return metadata


def read_ascii_dacs(path: str | Path) -> tuple[np.ndarray, Dict[str, float]]:
    """Read the 4096 x 4 DAC table from the ASCII sweep-table file."""

    # Convert the input path to a pathlib.Path object.
    path = Path(path)

    # Read all lines so we can parse comments and data in one pass.
    lines = path.read_text().splitlines()

    # Parse numeric constants from the comment header.
    metadata = parse_sweep_table_metadata(lines)

    # Collect only data lines, matching the IDL test:
    #     strmid(array,0,1) NE '#'
    # In practice we also skip blank lines for safety.
    data_lines = [line for line in lines if line.strip() and not line.lstrip().startswith('#')]

    # Convert whitespace-separated integer columns into a 2D array.
    dacs = np.loadtxt(data_lines, dtype=np.int64)

    # The real table should be 4096 rows x 4 columns.
    if dacs.shape != (4096, 4):
        raise ValueError(f'Expected DAC table shape (4096, 4), got {dacs.shape}')

    return dacs, metadata


def make_deflsort() -> np.ndarray:
    """Reproduce the IDL deflector-sort bookkeeping array.

    IDL logic:

        defsort = indgen(8,2,16)
        for i = 0,15 do defsort[*,1,i] = reverse(defsort[*,1,i])
        defsort = reform(defsort,8,32)

    Meaning:
        - There are 32 deflector positions.
        - They are treated as 16 pairs of forward/backward 8-step sweeps.
        - The second sweep in each pair is reversed so that deflector values
          become regular rather than strictly time ordered.
    """

    # IDL's INDGEN fills arrays in column-major/Fortran order.
    arr = np.arange(8 * 2 * 16, dtype=np.int64).reshape((8, 2, 16), order='F')

    # Reverse the second 8-step deflector pass for each of the 16 groups.
    for i in range(16):
        arr[:, 1, i] = arr[::-1, 1, i]

    # Match IDL REFORM(defsort,8,32): reshape with Fortran order.
    return arr.reshape((8, 32), order='F')


def make_timesort() -> np.ndarray:
    """Reproduce IDL `timesort = indgen(8*32)`."""

    # IDL INDGEN(256) is just integers 0..255.
    return np.arange(8 * 32, dtype=np.int64)


def make_fsindex(n_energy_steps: int = 128,
                 n_deflector_steps: int = 32,
                 microsteps: int = 4) -> np.ndarray:
    """Construct the full-sweep index used by the merge code.

    The ASCII table has 4096 rows ordered approximately as:

        energy_0 deflector_0..31,
        energy_1 deflector_0..31,
        ...
        energy_127 deflector_0..31

    The SF2 products use 32 effective energy bins, while the full table has
    128 energy steps.  The header says Microsteps=4, so one 32-bin sweep is
    obtained by taking every 4th energy step:

        energy index: 0, 4, 8, ..., 124

    For each selected energy, we keep all 32 deflector rows.  That gives

        32 energies x 32 deflectors = 1024 indices

    The IDL table stores this as REFORM(fsindex,4,256), i.e. shape (4,256).
    In NumPy we use order='F' to preserve IDL memory order.
    """

    # Number of downsampled science energy bins, typically 128 / 4 = 32.
    n_science_energy = n_energy_steps // microsteps

    # Build a flat index list in the physical order used by the downstream code:
    # for each selected energy, include its 32 deflector samples.
    flat = []
    for e in range(0, n_energy_steps, microsteps):
        start = e * n_deflector_steps
        stop = start + n_deflector_steps
        flat.extend(range(start, stop))

    # Convert to a NumPy integer array.
    flat = np.asarray(flat, dtype=np.int64)

    # Sanity check: this should be 1024 entries for 32 x 32.
    expected = n_science_energy * n_deflector_steps
    if flat.size != expected:
        raise ValueError(f'Expected {expected} fsindex entries, got {flat.size}')

    # The IDL structure stores fsindex with shape (4,256), not as a flat vector.
    return flat.reshape((4, expected // 4), order='F')


def make_tsindex_from_fsindex(fsindex: np.ndarray) -> np.ndarray:
    """Create a conservative targeted-sweep index placeholder.

    The original IDL calls an external routine named spp_swp_sweepv_new_tslut_v2
    256 times, once for each possible targeted-sweep peak.  That external
    routine was not included in the uploaded files, so an exact tsindex cannot
    be reconstructed from the two .pro files alone.

    For the merge code you are working on, table.tsindex is not used in the
    energy/mass construction.  Still, we return a correctly shaped array
    (256,256) so the Python object mirrors the IDL structure.
    """

    # Flatten in IDL/Fortran order.
    fs_flat = np.asarray(fsindex, dtype=np.int64).reshape(-1, order='F')

    # Keep the first 256 entries as a simple base targeted pattern.
    base = fs_flat[:256]

    # Repeat that base pattern across 256 columns to get shape (256,256).
    return np.tile(base[:, None], (1, 256))


def load_ascii_sweep_table(path: str | Path, emode: int) -> SweepTable:
    """Python equivalent of `psp_swp_spi_load_ascii_sweep_table, emode, tbl`.

    Parameters
    ----------
    path:
        Path to `psp_swp_spi_sweep_table_<emode>.txt`.

    emode:
        Sweep-table / energy-mode ID.  In your uploaded example this is 11.

    Returns
    -------
    SweepTable
        A Python dataclass with fields corresponding to the IDL structure.
    """

    # Read the 4096 rows x 4 DAC columns from the ASCII file.
    dacs, metadata = read_ascii_dacs(path)

    # IDL uses dacs = lonarr(4,4096), then dacs[*,i] = row.
    # In Python loadtxt gives shape (4096,4), so columns map directly:
    hem_dacs = dacs[:, 0].copy()
    def1_dacs = dacs[:, 1].copy()
    def2_dacs = dacs[:, 2].copy()
    spl_dacs = dacs[:, 3].copy()

    # Pull constants from the header, falling back to the hard-coded IDL defaults.
    emin = float(metadata.get('energy_min_ev', 20.0))
    emax = float(metadata.get('energy_max_ev', 30000.0))
    k = float(metadata.get('k_factor', 16.7))
    nen = int(metadata.get('energy_steps', 128))
    microsteps = int(metadata.get('microsteps', 4))
    n_defl = int(metadata.get('deflector_steps', 32))
    spfac = float(metadata.get('spoiler_ratio', np.nan))
    maxspen = float(metadata.get('spoiler_max_energy_ev', np.nan))
    hvgain = float(metadata.get('hemisphere_gain', np.nan))
    spgain = float(metadata.get('spoiler_gain', np.nan))
    fixgain = float(metadata.get('deflector_gain', np.nan))

    # Build bookkeeping arrays equivalent to the useful parts of spp_swp_spanx_sweep_tables.
    fsindex = make_fsindex(n_energy_steps=nen,
                           n_deflector_steps=n_defl,
                           microsteps=microsteps)
    tsindex = make_tsindex_from_fsindex(fsindex)
    timesort = make_timesort()
    deflsort = make_deflsort()

    # Create the nested sweep-parameter object.
    sweep_params = SweepParams(
        emin=emin,
        emax=emax,
        k=k,
        rmax=nen,             # The ASCII loader put tmp.sweep_params.nen into RMAX.
        vmax=np.nan,          # The IDL ASCII loader sets VMAX to NaN.
        nen=nen,
        spfac=spfac,
        maxspen=maxspen,
        hvgain=hvgain,
        spgain=spgain,
        fixgain=fixgain,
        valid=1,
    )

    # Return the full table object.
    return SweepTable(
        emode=int(emode),
        sensor=0,
        hem_dac=hem_dacs,
        def1_dac=def1_dacs,
        def2_dac=def2_dacs,
        spl_dac=spl_dacs,
        fsindex=fsindex,
        tsindex=tsindex,
        timesort=timesort,
        deflsort=deflsort,
        sweep_params=sweep_params,
        valid=1,
        metadata=metadata,
    )


if __name__ == '__main__':
    ascii_filename = 'psp_swp_spi_sweep_table_11.txt'
    # Example for your uploaded file.
    table = load_ascii_sweep_table(ascii_filename, emode=11)

    # Print the main dimensions so you can compare against IDL SIZE outputs.
    print('hem_dac:', table.hem_dac.shape)
    print('def1_dac:', table.def1_dac.shape)
    print('def2_dac:', table.def2_dac.shape)
    print('spl_dac:', table.spl_dac.shape)
    print('fsindex:', table.fsindex.shape)
    print('tsindex:', table.tsindex.shape)
    print('timesort:', table.timesort.shape)
    print('deflsort:', table.deflsort.shape)

    # Reproduce the downstream energy calculation from spp_swp_spi_merge_sf2x.pro.
    e4096 = table.hem_dac.astype(float) / 0xFFFF * 4.0 * 1000.0 * table.sweep_params.k
    e32_flat = e4096[table.fsindex].reshape(4 * 256, order='F')
    e32 = e32_flat[np.arange(32) * 32]
    print('e32:', e32.shape, e32[:5], '...', e32[-5:])
