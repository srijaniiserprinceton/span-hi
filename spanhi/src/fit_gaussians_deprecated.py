import numpy as np
import spp_swp_spi_merge_sf2x_completed as spi_load

from scipy.optimize import least_sqares

def single_gaussian(x, y, logA, mux, muy, sigx, sigy):
    X = (x - mux) / sigx
    Y = (y - muy) / sigy

    return logA - 0.5 * (X**2 + Y**2)

def double_gaussian(x, y, model_params):
    core_params, beam_params = model_params[:5], model_params[5:]

    return np.exp(single_gaussian(x, y, *core_params)) + np.exp(single_gaussian(x, y, *beam_params))

def residual_function(data, x, y, model_params, eps=1e-6):
    model = double_gaussian(x, y, model_params)
    data_nanmin = np.nanmin(data)
    return np.log10(data + eps*data_nanmin) - np.log10(model + eps * data_nanmin)

def default_initializer(muy=1.0, x, y, z):
    logA1 = np.log10(np.nanmax(z))
    mux1 = x.min() + 0.3 * (x.max() - x.min())
    muy1 = muy * 1.0
    sigx1 = 0.2 * (x.max() - x.min())
    sigy1 = 0.5 * (y.max() - y.min())

    logA2 = np.log10(np.nanmax(z)) - 1
    mux2 = x.min() + 0.7 * (x.max() - x.min())
    muy2 = muy * 1.0
    sigx2 = 0.15 * (x.max() - x.min())
    sigy2 = 0.45 * (y.max() - y.min())

    return (logA1, mux1, muy1, sigx1, sigy1,
            logA2, mux2, muy2, sigx2, sigy2)

def default_lower_bound(p0, x, y):
    lower = [
    p0[0][0] - 6, x.min(), y.min(), 1e-3, 1e-3,
    p0[0][5] - 6, x.min(), y.min(), 1e-3, 1e-3
    ]   

    return lower

def default_upper_bound(p0):
    upper = [
    p0[0][0] + 6, x.max(), y.max(), x.max() - x.min(), y.max() - y.min(),
    p0[0][5] + 6, x.max(), y.max(), x.max() - x.min(), y.max() - y.min()
    ]

    return upper
    

def fit_populations_in_mqrange(xfull, yfull, zfull, mqmin=None, mqmax=1.5):
    if(mqmin is None):
        mqmin = 0.3     # THIS IS HARDCODED FOR NOW

    # choosing the range we want to fit the respective species (hydrogen and the alphas)
    mask = (yfull >= mqmin) * (yfull <= mqmax) * np.isfinite(xfull) * np.isfinite(yfull) * np.isfinite(zfull) * (zfull > 0)

    # cropping out only the window in m/q to be used in fitting populations
    x = xfull[mask]
    y = yfull[mask]
    z = zfull[mask]

    # initial guess
    p0 = default_initializer(muy=1.0)

    # bounds 
    lower = default_lower_bound(p0)
    upper = default_upper_bound(p0)

    result = least_squares(
        residual_function,
        p0,
        bounds=(lower, upper),
        args=(x, y, z),
        loss="soft_l1",   # robust against outliers
        f_scale=0.2,
        max_nfev=50000
    )

    popt = result.x
    print("Converged:", result.success)
    print(result.message)
    print(popt)

if __name__=='__main__':
    # Example usage. This requires PSP_DATA_DIR to point to your local PSP data tree.
    yyyymmdd = "20220602"

    data_p2x = spi_load.merge_from_date(
        yyyymmdd,
        product="sf",
        calibration_dir=".",
        sweep_table_path="./psp_swp_spi_sweep_table_11.txt",
        nrg_id_override=11,
    )

    tidx = 4587




