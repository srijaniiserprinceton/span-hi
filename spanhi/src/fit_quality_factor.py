import numpy as np

def compute_fit_quality(
    popt, xscale, yscale,
    xfull, yfull, zfull,
    label_mask,
    tapered_weight,
    population_function,
    lower=None,
    upper=None,
    result_success=True,
    n_params=5
):
    fit_model = population_function.model_function(
        xfull, yfull, xscale, yscale, popt
    )

    fit_region = label_mask & np.isfinite(zfull)

    z = zfull[fit_region]
    m = fit_model[fit_region]

    positive = z[np.isfinite(z) & (z > 0)]
    floor = 0.05 * np.nanpercentile(positive, 10) if positive.size else 1e-30

    log_resid = np.log10(z + floor) - np.log10(m + floor)

    scale = np.nanmax(z) if np.nanmax(z) > 0 else 1.0
    lin_resid = (z - m) / scale

    n = z.size
    dof = max(n - n_params, 1)

    fraction_explained_linear = np.sum(m) / np.sum(z)

    quality = {
        "fit_success": bool(result_success),
        "n_pixels_in_blob": int(np.sum(label_mask)),
        # "n_unique_energy_bins": int(np.unique(xfull[label_mask]).size),
        # "n_unique_mq_bins": int(np.unique(yfull[label_mask]).size),
        "log_resid_mse": float(np.nanmean(log_resid**2)),
        "lin_resid_mse": float(np.nanmean(lin_resid**2)),
        # "reduced_resid_mse": float(np.nansum(lin_resid**2) / dof),
        # "peak_snr_proxy": float(np.nanmax(z) / floor),
        "parameter_at_bound": False,
        "fraction_explained_lin": fraction_explained_linear,
    }

    if lower is not None and upper is not None:
        p = np.asarray(popt)
        lo = np.asarray(lower)
        hi = np.asarray(upper)

        tol = 1e-4
        at_lower = np.isclose(p, lo, rtol=tol, atol=tol)
        at_upper = np.isclose(p, hi, rtol=tol, atol=tol)

        quality["parameter_at_bound"] = bool(np.any(at_lower | at_upper))
        quality["params_at_lower"] = at_lower.tolist()
        quality["params_at_upper"] = at_upper.tolist()

    return quality

def slice_quality_for_population(model, data, x_idx, valid_mq_mask):
    z = data[x_idx, valid_mq_mask]
    m = model[x_idx, valid_mq_mask]

    positive = z[z > 0]
    floor = 0.05 * np.nanpercentile(positive, 10) if positive.size else 1e-30

    log_resid_mse = np.mean((np.log10(z + floor) - np.log10(m + floor))**2)

    scale = np.nanmax(z) if np.nanmax(z) > 0 else 1.0
    lin_resid_mse = np.mean(((z - m) / scale)**2)

    frac = np.sum(m) / np.sum(z) if np.sum(z) > 0 else np.nan

    return {
        "slice_log_resid_mse": log_resid_mse,
        "slice_lin_resid_mse": lin_resid_mse,
        "slice_fraction_explained_lin": frac,
        "n_valid_mq_bins": int(np.sum(valid_mq_mask))
    }