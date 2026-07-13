import numpy as np
 
def single_gaussian(x, y, xscale, yscale, logA, mux, muy, sigx, sigy):    
    X = (x - xscale * mux) / (xscale * sigx)
    Y = (y - yscale * muy) / (yscale * sigy)

    return 10**logA * np.exp(-0.5 * (X**2 + Y**2))

def model_function(x, y, xscale, yscale, model_params):
    return single_gaussian(x, y, xscale, yscale, *model_params)

# def residual_function(model_params, x, y, data, xscale, yscale):
#     model = model_function(x, y, xscale, yscale, model_params)
#     floor = 0.05 * np.nanpercentile(positive, 10)
#     return np.log10(data + floor) - np.log10(model + floor)

def residual_function_log(model_params, x, y, data, xscale, yscale, tapered_weight=1.0):
    model = model_function(x, y, xscale, yscale, model_params)

    positive = data[np.isfinite(data) & (data > 0)]
    floor = 0.05 * np.nanpercentile(positive, 10)

    r_log = np.log10(data + floor) - np.log10(model + floor)

    scale = np.nanmax(data)
    r_lin = (data - model) / scale

    return np.concatenate([
        tapered_weight * r_log,
        np.zeros_like(tapered_weight) * r_lin
    ])

def residual_function_lin(model_params, x, y, data, xscale, yscale, tapered_weight=1.0):
    model = model_function(x, y, xscale, yscale, model_params)

    positive = data[np.isfinite(data) & (data > 0)]
    floor = 0.05 * np.nanpercentile(positive, 10)

    r_log = np.log10(data + floor) - np.log10(model + floor)

    scale = np.nanmax(data)
    r_lin = (data - model) / scale

    return np.concatenate([
        np.zeros_like(tapered_weight) * r_log,
        tapered_weight * r_lin
    ])

def default_initializer(blob_x, blob_y, xscale, yscale, z, muy=1.0):
    logA1 = np.log10(np.nanmax(z))
    mux1 = (blob_x.min() + 0.3 * (blob_x.max() - blob_x.min())) / xscale
    muy1 = muy / yscale
    sigx1 = 0.2 * (blob_x.max() - blob_x.min()) / xscale
    sigy1 = 0.5 * (blob_y.max() - blob_y.min()) / yscale

    return (logA1, mux1, muy1, sigx1, sigy1)

def default_lower_bound(p0, blob_x, blob_y, xscale, yscale):
    return [p0[0] - 1, blob_x.min()/xscale, blob_y.min()/yscale, 1e-3/xscale, 1e-3/yscale]   

def default_upper_bound(p0, blob_x, blob_y, xscale, yscale):
    return [p0[0] + 1, blob_x.max()/xscale, blob_y.max()/yscale, 100 * (blob_x.max() - blob_x.min())/xscale, 100 * (blob_x.max() - blob_x.min())/yscale]