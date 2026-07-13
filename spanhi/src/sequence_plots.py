from scipy.ndimage import gaussian_filter, label, center_of_mass
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from skimage.measure import regionprops
import numpy as np
from skimage.measure import find_contours
from datetime import datetime, timezone

import spp_swp_spi_merge_sf2x_completed as spi_load
from fit_gaussians_from_blobs import get_fit_for_populations
import single_population_functions, double_population_functions
import blob_detection
import matplotlib.pyplot as plt; plt.ion()

if __name__=='__main__':
    # Example usage. This requires PSP_DATA_DIR to point to your local PSP data tree.
    yyyymmdd = "20220602"

    num_population_pcore = 'single'

    if(num_population_pcore == 'single'):
        population_fit_function = single_population_functions
    else:
        population_fit_function = double_population_functions

    data_p2x = spi_load.merge_from_date(
        yyyymmdd,
        product="sf",
        calibration_dir=".",
        sweep_table_path="./psp_swp_spi_sweep_table_11.txt",
        nrg_id_override=11,
    )

    tidx_center = 4652

    fig, ax = plt.subplots(4, 4, figsize=(10,20), sharex=True, sharey=True)

    for i, tidx in enumerate(range(tidx_center - 8, tidx_center + 8)):   
        row, col = i // 4, i % 4

        zfull = spi_load.rates_to_def(data_p2x)
        # picking the interval index
        z = np.sum(zfull[tidx - 8:tidx + 8,:,:], axis=0)/16
        # avoid log-color problems
        z = np.where(z > 0, z, z[z>0].min())
        zfull = z

        # constructing the fit distributions
        e = np.asarray(data_p2x.e32, dtype=float)
        if e.ndim == 2:
            e = e[:, 0]
        e = np.squeeze(e)  # (32,)
        m_p = 0.010438870    # eV/c^2 where c = 299792 km/s
        q_p = 1
        # constructing the velocity grid from the energy grid
        v = np.sqrt(2 * q_p * e / m_p)
        xfull = np.repeat(v[:, None], 64, axis=1)
        yfull = np.asarray(data_p2x.mqt_lut, dtype=float)  # (32,64)

        # trying different methods
        centers, dog, labels = blob_detection.dog_blob_candidates(zfull, percentile=85, sigma_small=1.0, sigma_large=3.0)

        contours = []
        for label_id in range(1, labels.max()+1):
            mask = (labels == label_id).astype('float')
            contours.append(find_contours(mask, 0.5))

        datetimestr = str(np.datetime64(datetime.fromtimestamp(data_p2x.time[tidx], tz=timezone.utc)))
        spi_load.make_2D_plot(xfull, yfull, zfull, datetimestr, vmin=np.log10(np.nanmin(z)), vmax=np.log10(np.nanmax(z)), ax=ax[row,col], fig=fig)

        for c in contours:
            ax[row,col].plot(
            xfull[c[0][:,0].astype(int), c[0][:,1].astype(int)],
            yfull[c[0][:,0].astype(int), c[0][:,1].astype(int)],
                'r'
            )  

    fig.suptitle(f"SF2X - {datetimestr}")

    # constructing the fit distributions
    e = np.asarray(data_p2x.e32, dtype=float)
    if e.ndim == 2:
        e = e[:, 0]
    e = np.squeeze(e)  # (32,)
    # xfull = np.repeat(e[:, None], 64, axis=1)
    m_p = 0.010438870    # eV/c^2 where c = 299792 km/s
    q_p = 1
    # constructing the velocity grid from the energy grid
    v = np.sqrt(2 * q_p * e / m_p)

    yfull = np.asarray(data_p2x.mqt_lut, dtype=float)  # (32,64

    # obtaining the blob labels
    __, __, all_blob_labels = blob_detection.dog_blob_candidates(zfull, percentile=85, sigma_small=1.0, sigma_large=3.0)

    # fit populations
    ion_keys = ['proton', 'helium']

    # now we fit
    fit_params, ion_blob_labels, ion_index_array = get_fit_for_populations(ion_keys, all_blob_labels, yfull, data_p2x, tidx_center, population_fit_function)

    # finding the variance as a function of timewindow around the 
    zfull_all_times = []
    tau_arr = np.arange(-100, 101)
    for tau in tau_arr:
        # perform the time average in the smaller moving time window
        zfull = spi_load.rates_to_def(data_p2x)
        # picking the interval index
        z = np.sum(zfull[tidx_center + tau - 8: tidx_center + tau + 8,:,:], axis=0)/16
        # avoid log-color problems
        z = np.where(z > 0, z, z[z>0].min())
        zfull = z

        zfull_all_times.append(zfull)

    zfull_all_times = np.asarray(zfull_all_times)

    # now using the range of the main proton population to find the range in x within which we evaluate the variance
    # for that, let's first find the label which has the maximum area (normally corresponds to the core)
    proton_blob_labels = ion_blob_labels[ion_index_array == 'proton']
    proton_core_label_idx = proton_blob_labels[np.argmax([np.sum(all_blob_labels == i) for i in proton_blob_labels])]

    # now finding the limits in x for the proton core population
    xleft = (fit_params[proton_core_label_idx][0][1] - 2 * fit_params[proton_core_label_idx][0][3]) * fit_params[proton_core_label_idx][1]
    xright = (fit_params[proton_core_label_idx][0][1] + 2 * fit_params[proton_core_label_idx][0][3]) * fit_params[proton_core_label_idx][1]


    fig, ax = plt.subplots(1, 1, figsize=(9,6))
    # making a plot of the center time index
    zfull = spi_load.rates_to_def(data_p2x)
    # picking the interval index
    z = np.sum(zfull[tidx_center - 8:tidx_center + 8,:,:], axis=0)/16
    # avoid log-color problems
    z = np.where(z > 0, z, z[z>0].min())
    zfull = z

    # constructing the fit distributions
    e = np.asarray(data_p2x.e32, dtype=float)
    if e.ndim == 2:
        e = e[:, 0]
    e = np.squeeze(e)  # (32,)
    m_p = 0.010438870    # eV/c^2 where c = 299792 km/s
    q_p = 1
    # constructing the velocity grid from the energy grid
    v = np.sqrt(2 * q_p * e / m_p)
    xfull = np.repeat(v[:, None], 64, axis=1)
    yfull = np.asarray(data_p2x.mqt_lut, dtype=float)  # (32,64)

    # trying different methods
    centers, dog, labels = blob_detection.dog_blob_candidates(zfull, percentile=85, sigma_small=1.0, sigma_large=3.0)

    contours = []
    for label_id in range(1, labels.max()+1):
        mask = (labels == label_id).astype('float')
        contours.append(find_contours(mask, 0.5))

    datetimestr = str(np.datetime64(datetime.fromtimestamp(data_p2x.time[tidx+4], tz=timezone.utc)))
    spi_load.make_2D_plot(xfull, yfull, zfull, datetimestr, vmin=np.log10(np.nanmin(z)), vmax=np.log10(np.nanmax(z)), ax=ax, fig=fig)

    for c in contours:
        ax.plot(
        xfull[c[0][:,0].astype(int), c[0][:,1].astype(int)],
        yfull[c[0][:,0].astype(int), c[0][:,1].astype(int)],
            'r'
        )  

    ax.axvline(xleft, color='w', ls='--')
    ax.axvline(xright, color='w', ls='--')

    # okay now we block out the proton and helium populations within the xrange 
    mask = (xfull >= xleft) * (xfull <= xright)
    for ion_blob_label in ion_blob_labels:
        mask[all_blob_labels == ion_blob_label] = False

    # we then scale to the tidx_center value
    positive = zfull[np.isfinite(zfull) & (zfull > 0)]
    floor = 0.05 * np.nanpercentile(positive, 10)

    # now we compute the variance and then plot it as a function of tau
    variance_in_mask = np.mean((np.log10(zfull_all_times + floor) - np.log10(zfull + floor))**2, axis=(1,2))
    plt.figure()
    plt.plot(tau_arr, variance_in_mask, '.k')
    plt.xlabel('Tau')
    plt.ylabel('Variance')