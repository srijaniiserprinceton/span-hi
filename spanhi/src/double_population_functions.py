import numpy as np

def single_gaussian(x, y, logA, mux, muy, sigx, sigy):
    X = (x - mux) / sigx
    Y = (y - muy) / sigy

    return 10**logA * np.exp(-0.5 * (X**2 + Y**2))

def model_function(x, y, model_params):
    core_params, beam_params = model_params[:5], model_params[5:]

    return single_gaussian(x, y, *core_params) + single_gaussian(x, y, *beam_params)

def residual_function(model_params, x, y, data):
    model = model_function(x, y, model_params)
    return np.log10(data + 1e-30) - np.log10(model + 1e-30)
    return data - model

def default_initializer(x, y, z, muy=1.0):
    logA1 = np.log10(np.nanmax(z))
    mux1 = x.min() + 0.3 * (x.max() - x.min())
    muy1 = muy * 1.15
    sigx1 = 0.2 * (x.max() - x.min())
    sigy1 = 0.5 * (y.max() - y.min())

    logA2 = np.log10(np.nanmax(z)) - 1
    mux2 = x.min() + 0.7 * (x.max() - x.min())
    muy2 = muy * 0.85
    sigx2 = 0.15 * (x.max() - x.min())
    sigy2 = 0.45 * (y.max() - y.min())

    const_background = np.nanmin(z[z>0])

    return (logA1, mux1, muy1, sigx1, sigy1,
            logA2, mux2, muy2, sigx2, sigy2)

def default_lower_bound(p0, x, y):
    lower = [
    p0[0] - 6, x.min(), y.min(), 1e-3, 1e-3,
    p0[5] - 6, x.min(), y.min(), 1e-3, 1e-3
    ]   

    return lower

def default_upper_bound(p0, x, y):
    upper = [
    p0[0] + 6, x.max(), y.max(), x.max() - x.min(), x.max() - x.min(),
    p0[5] + 6, x.max(), y.max(), x.max() - x.min(), x.max() - x.min()
    ]

    return upper