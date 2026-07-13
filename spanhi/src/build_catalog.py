import numpy as np

def slice_quality_for_population(model, data, x_idx, valid_mq_mask):
    z = data[x_idx, valid_mq_mask]
    m = model[x_idx, valid_mq_mask]

    if z.size == 0:
        return None

    positive = z[np.isfinite(z) & (z > 0)]
    floor = 0.05 * np.nanpercentile(positive, 10) if positive.size else 1e-30

    log_resid_mse = np.nanmean(
        (np.log10(z + floor) - np.log10(m + floor))**2
    )

    scale = np.nanmax(z) if np.nanmax(z) > 0 else 1.0
    lin_resid_mse = np.nanmean(((z - m) / scale)**2)

    fraction_explained = np.nansum(m) / np.nansum(z) if np.nansum(z) > 0 else np.nan

    return {
        "slice_log_resid_mse": float(log_resid_mse),
        "slice_lin_resid_mse": float(lin_resid_mse),
        "slice_fraction_explained_lin": float(fraction_explained),
        "n_valid_mq_bins": int(valid_mq_mask.sum())
    }

def foreground_contribution_mask_for_slice(
    data_profile,
    model_profile,
    foreground_frac_threshold
):
    return (
        np.isfinite(data_profile) &
        np.isfinite(model_profile) &
        (data_profile > 0) &
        (model_profile > foreground_frac_threshold * data_profile)
    )

def compose_background_catalog(
    datafull,
    fit_params,
    all_blob_labels,
    ion_blob_labels,
    ion_index_array,
    population_fit_function,
    xleft_idx,
    xright_idx,
    model_populations,
    invalid_val,
    foreground_frac_threshold=0.1,
    min_valid_bg_bins=3
):
    xfull, yfull, zfull, dt64 = datafull

    fit_rows = []
    slice_rows = []
    bg_profiles = []
    bg_valid_masks = []

    # full fitted foreground residual
    background = zfull - model_populations

    component_counter = {"proton": 0, "helium": 0}
    component_names = ["core", "beam", "extra"]

    for blob_label, ion in zip(ion_blob_labels, ion_index_array):

        popt, xscale, yscale, quality_2d = fit_params[blob_label]

        component_idx = component_counter[ion]
        component = component_names[min(component_idx, len(component_names) - 1)]
        component_counter[ion] += 1

        fit_id = len(fit_rows)

        fit_rows.append({
            "fit_id": fit_id,
            "time": dt64,
            "blob_label": int(blob_label),
            "ion": str(ion),
            "component": component,
            "logA_2d": float(popt[0]),
            "mux_2d": float(popt[1] * xscale),
            "muy_2d": float(popt[2] * yscale),
            "sigx_2d": float(popt[3] * xscale),
            "sigy_2d": float(popt[4] * yscale),
            "fit_success_2d": quality_2d["fit_success"],
            "parameter_at_bound_2d": quality_2d["parameter_at_bound"],
            "fraction_explained_2d": quality_2d["fraction_explained_lin"],
            "lin_resid_mse_2d": quality_2d["lin_resid_mse"],
            "log_resid_mse_2d": quality_2d["log_resid_mse"],
        })

        model_i = population_fit_function.model_function(
            xfull, yfull, xscale, yscale, popt
        )

        for x_idx in range(xleft_idx, xright_idx + 1):

            data_profile = zfull[x_idx, :]
            model_profile_i = model_i[x_idx, :]

            foreground_mask_i = foreground_contribution_mask_for_slice(
                                    data_profile=data_profile,
                                    model_profile=model_profile_i,
                                    foreground_frac_threshold=foreground_frac_threshold
                                )

            if foreground_mask_i.sum() < 3:
                continue

            else:
                slice_quality = slice_quality_for_population(
                    model=model_i,
                    data=zfull,
                    x_idx=x_idx,
                    valid_mq_mask=foreground_mask_i
                )

            foreground_mask_total = foreground_contribution_mask_for_slice(
                                    data_profile=data_profile,
                                    model_profile=model_populations[x_idx, :],
                                    foreground_frac_threshold=foreground_frac_threshold
                                )

            bg_profile = background[x_idx, :].copy()

            bg_valid_mask = (np.isfinite(bg_profile) &
                            (bg_profile > 0) &
                            (~foreground_mask_total) & 
                            (data_profile > invalid_val))

            if bg_valid_mask.sum() < min_valid_bg_bins:
                continue

            bg_profile_idx = len(bg_profiles)
            bg_profiles.append(bg_profile)
            bg_valid_masks.append(bg_valid_mask)

            slice_rows.append({
                "fit_id": fit_id,
                "time": dt64,
                "blob_label": int(blob_label),
                "ion": str(ion),
                "component": component,
                "energy_idx": int(x_idx),
                "x_value": float(xfull[x_idx, 0]),
                "bg_profile_idx": int(bg_profile_idx),
                "n_valid_bg_bins": int(bg_valid_mask.sum()),
                **slice_quality
            })

    return (
        fit_rows,
        slice_rows,
        np.asarray(bg_profiles),
        np.asarray(bg_valid_masks)
    )


from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class CatalogAccumulator:
    fit_rows: list = field(default_factory=list)
    population_slice_rows: list = field(default_factory=list)
    background_rows: list = field(default_factory=list)
    bg_profiles: list = field(default_factory=list)
    bg_valid_masks: list = field(default_factory=list)

    next_time_id: int = 0
    next_fit_id: int = 0
    next_population_slice_id: int = 0
    next_bg_profile_id: int = 0

def add_timestamp_to_catalog(
    catalog,
    fit_spectra,
    slice_spectra,
    bg_profiles,
    bg_valid_masks,
    center_tidx,
    averaging_start_tidx,
    averaging_stop_tidx
):
    """
    Append one averaged timestamp result to the cumulative catalog.

    Parameters
    ----------
    catalog : CatalogAccumulator

    fit_spectra : list[dict]
        One row per fitted 2D population.

    slice_spectra : list[dict]
        One row per population-energy contribution.

    bg_profiles : ndarray, shape (n_slice_rows, 64)
        Current output may contain duplicate backgrounds for different ions.

    bg_valid_masks : ndarray, shape (n_slice_rows, 64)

    center_tidx : int
        Center time index.

    averaging_start_tidx, averaging_stop_tidx : int
        Bounds used to produce the 16-timestamp average.
        Use Python convention: stop is exclusive.
    """

    if len(fit_spectra) == 0:
        return

    time_id = catalog.next_time_id
    catalog.next_time_id += 1

    timestamp = fit_spectra[0]["time"]

    # Map local fit IDs from this timestamp to globally unique fit IDs.
    local_to_global_fit_id = {}

    # ------------------------------------------------------------
    # A. Store each 2D population fit once
    # ------------------------------------------------------------
    for fit_row in fit_spectra:
        local_fit_id = int(fit_row["fit_id"])
        global_fit_id = catalog.next_fit_id
        catalog.next_fit_id += 1

        local_to_global_fit_id[local_fit_id] = global_fit_id

        new_row = fit_row.copy()
        new_row["fit_id"] = global_fit_id
        new_row["time_id"] = time_id
        new_row["center_tidx"] = int(center_tidx)
        new_row["averaging_start_tidx"] = int(averaging_start_tidx)
        new_row["averaging_stop_tidx"] = int(averaging_stop_tidx)
        new_row["n_averaged_timestamps"] = int(
            averaging_stop_tidx - averaging_start_tidx
        )

        catalog.fit_rows.append(new_row)

    # ------------------------------------------------------------
    # B. Store each unique timestamp-energy background only once
    # ------------------------------------------------------------
    # Maps energy_idx -> global bg_profile_id for this timestamp.
    energy_to_bg_id = {}

    for local_slice_idx, slice_row in enumerate(slice_spectra):
        energy_idx = int(slice_row["energy_idx"])

        if energy_idx in energy_to_bg_id:
            continue

        bg_profile_id = catalog.next_bg_profile_id
        catalog.next_bg_profile_id += 1

        energy_to_bg_id[energy_idx] = bg_profile_id

        catalog.bg_profiles.append(
            np.asarray(bg_profiles[local_slice_idx], dtype=np.float32).copy()
        )
        catalog.bg_valid_masks.append(
            np.asarray(bg_valid_masks[local_slice_idx], dtype=bool).copy()
        )

        catalog.background_rows.append({
            "bg_profile_id": bg_profile_id,
            "time_id": time_id,
            "time": timestamp,
            "center_tidx": int(center_tidx),
            "averaging_start_tidx": int(averaging_start_tidx),
            "averaging_stop_tidx": int(averaging_stop_tidx),
            "n_averaged_timestamps": int(
                averaging_stop_tidx - averaging_start_tidx
            ),
            "energy_idx": energy_idx,
            "x_value": float(slice_row["x_value"]),
            "n_valid_bg_bins": int(slice_row["n_valid_bg_bins"]),
        })

    # ------------------------------------------------------------
    # C. Store one row per population-energy contribution
    # ------------------------------------------------------------
    for slice_row in slice_spectra:
        local_fit_id = int(slice_row["fit_id"])
        energy_idx = int(slice_row["energy_idx"])

        new_row = slice_row.copy()

        # Remove old local profile index.
        new_row.pop("bg_profile_idx", None)

        new_row["population_slice_id"] = (
            catalog.next_population_slice_id
        )
        catalog.next_population_slice_id += 1

        new_row["fit_id"] = local_to_global_fit_id[local_fit_id]
        new_row["time_id"] = time_id
        new_row["bg_profile_id"] = energy_to_bg_id[energy_idx]
        new_row["center_tidx"] = int(center_tidx)

        catalog.population_slice_rows.append(new_row)