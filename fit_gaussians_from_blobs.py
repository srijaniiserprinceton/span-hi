import sys
from tqdm import tqdm
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import least_squares
from datetime import datetime, timezone
from skimage.measure import find_contours
import matplotlib.pyplot as plt; plt.ion()

from spanhi.src import spp_swp_spi_merge_sf2x_completed as spi_load
from spanhi.src import blob_detection, fit_quality_factor, build_catalog, background, summary_plotter
from spanhi.src import single_population_functions, double_population_functions

def fit_populations_in_mqrange(datafull, label_mask, tapered_weight, population_function, ion):
    xfull, yfull, zfull, dt64 = datafull

    mask = label_mask * (~np.isnan(zfull))

    # cropping out only the window in m/q to be used in fitting populations
    x = xfull[mask]
    y = yfull[mask]
    z = zfull[mask]

    # finding the average in the x and y dimensions for finding unscaled variables to iterate over
    xscale = x.max() - x.min()
    yscale = y.max() - y.min()

    # initial guess
    if(ion == 'proton'):
        p0 = population_function.default_initializer(x, y, xscale, yscale, z, muy=1.0)
    if(ion == 'helium'):
        p0 = population_function.default_initializer(x, y, xscale, yscale, z, muy=2.0)

    # bounds 
    lower = population_function.default_lower_bound(p0, x, y, xscale, yscale)
    upper = population_function.default_upper_bound(p0, x, y, xscale, yscale)

    # creating the x, y, z from the taper mask
    taper_mask = (tapered_weight > 0) * (~np.isnan(zfull))
    x = xfull[taper_mask]
    y = yfull[taper_mask]
    z = zfull[taper_mask]
    tapered_weight = tapered_weight[taper_mask]

    '''
    print("p0    =", p0)
    print("lower =", lower)
    print("upper =", upper)
    print(np.array(lower) >= np.array(upper))
    '''

    result = least_squares(
        population_function.residual_function_log,
        p0,
        bounds=(lower, upper),
        args=(x, y, z, xscale, yscale, tapered_weight),
        loss="soft_l1",   # robust against outliers
        f_scale=0.01,
        max_nfev=50000
    )

    p0 = result.x
    result = least_squares(
        population_function.residual_function_lin,
        p0,
        bounds=(lower, upper),
        args=(x, y, z, xscale, yscale, tapered_weight),
        loss="soft_l1",   # robust against outliers
        f_scale=0.01,
        max_nfev=50000
    )

    if result.success:
        popt = result.x
        quality = fit_quality_factor.compute_fit_quality(
            popt=popt,
            xscale=xscale,
            yscale=yscale,
            xfull=xfull,
            yfull=yfull,
            zfull=zfull,
            label_mask=label_mask,
            tapered_weight=tapered_weight,
            population_function=population_function,
            lower=lower,
            upper=upper,
            result_success=result.success,
            n_params=len(popt)
        )
    else:
        quality = None

    popt = result.x

    '''
    print("Converged:", result.success)
    print(result.message)
    print(popt)
    '''

    return popt, xscale, yscale, quality

def find_proton_blobs(blob_labels, yfull):
    label_values = np.unique(blob_labels)
    proton_labels = []

    for label in range(1, label_values.max()+1):
        '''
        print('Proton:', label)
        '''
        # getting the mask for the grids which belongs to a blob
        label_mask = blob_labels == label
        # getting the yvalues within the blob
        yvalues = yfull[label_mask]
        yvalues = yvalues[yvalues > 0.5]  # this is typically how far I see the proton blob upto

        if yvalues.size == 0:
            continue
        '''
        # checking if 1.0 (q/m of proton core) is within that blob
        if(np.product(np.unique(np.sign(yvalues - 1))) == -1):
            proton_labels.append(label)
        '''
        if yvalues.min() <= 1 <= yvalues.max():
            proton_labels.append(label)
        
    return proton_labels

def find_helium_blobs(blob_labels, yfull):
    label_values = np.unique(blob_labels)
    helium_labels = []

    for label in range(1, label_values.max()+1):
        '''
        print('Helium:', label)
        '''
        # getting the mask for the grids which belongs to a blob
        label_mask = blob_labels == label
        # getting the yvalues within the blob
        yvalues = yfull[label_mask]
        yvalues = yvalues[yvalues > 0.5]  # this is typically how far I see the proton blob upto

        if yvalues.size == 0:
            continue
        '''
        # checking if 1.0 (q/m of proton core) is within that blob
        if(np.product(np.unique(np.sign(yvalues - 2))) == -1):
            proton_labels.append(label)
        '''
        if yvalues.min() <= 2 <= yvalues.max():
            helium_labels.append(label)
        
    return helium_labels

def get_fit_for_populations(datafull, all_blob_labels, ion_blob_labels, ion_index_array, population_fit_function):
    # making a dictionary to store the fitting for each blob
    fit_params = {}

    # fitting the respective ion blobs that have been identified by the blob_detector
    for idx, blob_label in enumerate(ion_blob_labels):
        '''
        print(f'Fitting {ion_index_array[idx]}')
        '''
        # constructing the mask for this ion blob 
        blob_mask = all_blob_labels == blob_label
        # obtaining the tapered weight
        tapered_weight = get_blob_tapered_weight(blob_mask)
        # getting the fit params for the proton populations
        fit_params[blob_label] = fit_populations_in_mqrange(datafull, blob_mask, tapered_weight, population_fit_function, ion_index_array[idx])

    # returning the fit parameters
    return fit_params

def get_blob_tapered_weight(blob_mask, ntaper_cells=4):
    # finding how far zero pixel is from the mask (by inverting the mask)
    distance_outside = ndimage.distance_transform_edt(~blob_mask)

    # creating a taper which is ntaper cells wide
    # this makes the taper_factor go from 1 inside the blob smoothly to zero outside
    taper_factor = np.clip(1.0 - (distance_outside / ntaper_cells), 0.0, 1.0)

    # retaining the value of mask 1.0 when inside blob and taper_factor otherwise
    tapered_weight = np.where(blob_mask, 1.0, taper_factor)

    return tapered_weight

def run_one_timestamp(data_p2x, tidx_center, tidx_start, tidx_stop, plot_summary=False):
    # the datetime64 time
    dt64 = np.datetime64(datetime.fromtimestamp(data_p2x.time[tidx_center], tz=timezone.utc))

    Dtidx = tidx_stop - tidx_start

    #-----------constructing the DEF matrix from tthe data by averaging over a certain number of timestamps------------#
    zfull = spi_load.rates_to_def(data_p2x)
    # averaging around the time index of interest to get better count statistics
    z = np.sum(zfull[tidx_start:tidx_stop,:,:], axis=0) / Dtidx
    # avoid log-color problems
    invalid_val = z[z>0].min()
    z = np.where(z > 0, z, invalid_val)
    # z = np.where(z > 0, z, np.nan)
    zfull = z

    # setting the limits for plotting the colorbar
    vmin, vmax = np.log10(np.nanmin(zfull)), np.log10(np.nanmax(zfull))

    #----------------- constructing the xfull and yfull arrays for plotting and blob finder algorithms ----------------#
    e = np.asarray(data_p2x.e32, dtype=float)
    if e.ndim == 2:
        e = e[:, 0]
    e = np.squeeze(e)  # (32,)

    # making the velocity grid from energy grid for fitting and plotting
    m_p = 0.010438870    # eV/c^2 where c = 299792 km/s
    q_p = 1
    # constructing the velocity grid from the energy grid
    v = np.sqrt(2 * q_p * e / m_p)

    xfull = np.repeat(v[:, None], 64, axis=1)
    yfull = np.asarray(data_p2x.mqt_lut, dtype=float)  # (32,64)

    # making a tuple of the data
    datafull = (xfull, yfull, zfull, dt64)

    if(plot_summary):
        plt.figure()
        plt.pcolormesh(xfull, yfull, np.log10(zfull))
        plt.xscale('log')
        plt.ylim(0,10)

    # obtatining the blob labels and the tags for proton/helium core and beam
    all_blob_labels, ion_blob_labels, ion_index_array = blob_detection.generate_blobs(datafull, ion_keys, ion_mass_per_charge, ion_mass_per_charge_max)

    fit_params = get_fit_for_populations(datafull, all_blob_labels, ion_blob_labels, ion_index_array, population_fit_function)

    # storing the reconstructed model on the same grid
    model_populations = np.zeros_like(zfull)

    for k in fit_params.keys():
        # label_mask = all_blob_labels == k
        # blob_x = xfull[label_mask]
        # blob_y = yfull[label_mask]

        xscale, yscale = fit_params[k][1], fit_params[k][2]

        model_populations += population_fit_function.model_function(xfull, yfull, xscale, yscale, fit_params[k][0])

        '''
        print(f'Fit_params: {fit_params[k][0][0]}, {fit_params[k][0][1] * xscale}, {fit_params[k][0][2] * yscale}, {fit_params[k][0][3] * xscale}, {fit_params[k][0][4] * yscale}')
        '''

    if(plot_summary):
        ax, im = spi_load.make_2D_plot(xfull, yfull, model_populations, str(dt64), vmin=vmin, vmax=vmax)

        contours = {}
        for label_id in range(1, all_blob_labels.max()+1):
            mask = (all_blob_labels == label_id).astype('float')
            contours[label_id] = find_contours(mask, 0.5)

        for ion_blob_label in ion_blob_labels:
            c = contours[ion_blob_label]
            ax.plot(
            xfull[c[0][:,0].astype(int), c[0][:,1].astype(int)],
            yfull[c[0][:,0].astype(int), c[0][:,1].astype(int)],
                'r'
            )  

    # now we plot the slice on the centroid of the proton core
    proton_core_label_idx = ion_blob_labels[0]

    # computing the limits around the proton core centroid for catalog construction and 1D plotting
    xcenidx = np.argmin(np.abs(v - fit_params[proton_core_label_idx][0][1] * fit_params[proton_core_label_idx][1]))
    xcenidx_minus2sig = np.argmin(np.abs(v - (fit_params[proton_core_label_idx][0][1] - 2 * fit_params[proton_core_label_idx][0][3]) * fit_params[proton_core_label_idx][1]))
    xcenidx_plus2sig = np.argmin(np.abs(v - (fit_params[proton_core_label_idx][0][1] + 2 * fit_params[proton_core_label_idx][0][3]) * fit_params[proton_core_label_idx][1]))


    fit_spectra, slice_spectra, bg_profiles, bg_valid_masks = build_catalog.compose_background_catalog(
        datafull=datafull,
        fit_params=fit_params,
        all_blob_labels=all_blob_labels,
        ion_blob_labels=ion_blob_labels,
        ion_index_array=ion_index_array,
        population_fit_function=population_fit_function,
        xleft_idx=xcenidx_plus2sig,
        xright_idx=xcenidx_minus2sig,
        model_populations=model_populations,
        invalid_val=invalid_val
    )

    if(plot_summary):
        fig = summary_plotter.plot_summary_figure(
            datafull=datafull,
            all_blob_labels=all_blob_labels,
            ion_blob_labels=ion_blob_labels,
            ion_index_array=ion_index_array,
            fit_params=fit_params,
            population_fit_function=population_fit_function,
            model_populations=model_populations,
            slice_spectra=slice_spectra,
            bg_profiles=bg_profiles,
            bg_valid_masks=bg_valid_masks,
            invalid_val=invalid_val,
            vmin=vmin,
            vmax=vmax
        )

        # gathering which populations are there in the foreground
        foreground_ions = [slice_spectra[i]['ion'] for i in range(len(slice_spectra))]
        foreground_components = [slice_spectra[i]['component'] for i in range(len(slice_spectra))]

        # plotting the backgrounds from the catalog
        # plotting for proton
        if(('proton' in foreground_ions) and ('core' in foreground_components)):
            background.plot_background(datafull, slice_spectra, bg_profiles, bg_valid_masks, ion_blob_labels,
                                    ion_index_array, fit_params, population_fit_function.model_function, invalid_val,
                                    ion='proton', component='core')

        # plotting for helium
        if(('helium' in foreground_ions) and ('core' in foreground_components)):
            background.plot_background(datafull, slice_spectra, bg_profiles, bg_valid_masks, ion_blob_labels,
                                    ion_index_array, fit_params, population_fit_function.model_function, invalid_val,
                                    ion='helium', component='core')

        # plotting the unfiltered data
        ax, im = spi_load.make_2D_plot(xfull, yfull, zfull, str(dt64), vmin=np.log10(np.nanmin(zfull)), vmax=np.log10(np.nanmax(zfull)))
        ax.axvline(x=v[xcenidx], color='r', ls='-', label='Proton core centroid')
        ax.axvline(x=v[xcenidx_minus2sig], color='r', ls=':', label='xcen - 2sigma')
        ax.axvline(x=v[xcenidx_plus2sig], color='r', ls='--', label='xcen + 2sigma')
        ax.legend()

        fig, ax = plt.subplots(3, 1, figsize=(15,15), sharey=True)
        mask1 = zfull[xcenidx_minus2sig,:] > invalid_val
        ax[0].plot(yfull[xcenidx_minus2sig][mask1], np.log10(zfull[xcenidx_minus2sig,:][mask1]), 'k', label='SPAN-Hi')
        mask2 = zfull[xcenidx,:] > invalid_val
        ax[1].plot(yfull[xcenidx][mask2], np.log10(zfull[xcenidx,:][mask2]), 'k', label='SPAN-Hi')
        mask3 = zfull[xcenidx_plus2sig,:] > invalid_val
        ax[2].plot(yfull[xcenidx_plus2sig][mask3], np.log10(zfull[xcenidx_plus2sig,:][mask3]), 'k', label='SPAN-Hi')

        component = {'core': '-', 'beam': '--'}
        # plotting the total proton contribution
        for i, proton_idx in enumerate(ion_blob_labels[ion_index_array == 'proton']):
            xscale = fit_params[proton_idx][1]
            yscale = fit_params[proton_idx][2]
            ax[0].plot(yfull[xcenidx_minus2sig], np.log10(population_fit_function.model_function(xfull, yfull, xscale, yscale, fit_params[proton_idx][0])[xcenidx_minus2sig,:]),
                    'r', ls=component[list(component.keys())[i]], label='proton '+list(component.keys())[i])
            ax[1].plot(yfull[xcenidx], np.log10(population_fit_function.model_function(xfull, yfull, xscale, yscale, fit_params[proton_idx][0])[xcenidx,:]),
                    'r', ls=component[list(component.keys())[i]], label='proton '+list(component.keys())[i])
            ax[2].plot(yfull[xcenidx_plus2sig], np.log10(population_fit_function.model_function(xfull, yfull, xscale, yscale, fit_params[proton_idx][0])[xcenidx_plus2sig,:]),
                    'r', ls=component[list(component.keys())[i]], label='proton '+list(component.keys())[i])
        
        for i, helium_idx in enumerate(ion_blob_labels[ion_index_array == 'helium']):
            xscale = fit_params[helium_idx][1]
            yscale = fit_params[helium_idx][2]
            ax[0].plot(yfull[xcenidx_minus2sig], np.log10(population_fit_function.model_function(xfull, yfull, xscale, yscale, fit_params[helium_idx][0])[xcenidx_minus2sig,:]),
                    'b', ls=component[list(component.keys())[i]], label='helium '+list(component.keys())[i])
            ax[1].plot(yfull[xcenidx], np.log10(population_fit_function.model_function(xfull, yfull, xscale, yscale, fit_params[helium_idx][0])[xcenidx,:]),
                    'b', ls=component[list(component.keys())[i]], label='helium '+list(component.keys())[i])
            ax[2].plot(yfull[xcenidx_plus2sig], np.log10(population_fit_function.model_function(xfull, yfull, xscale, yscale, fit_params[helium_idx][0])[xcenidx_plus2sig,:]),
                    'b', ls=component[list(component.keys())[i]], label='helium '+list(component.keys())[i])

        
        # finding the stacked background within the +/- 2sigma region only
        # proton_contamination_mask = (xfull >= v[xcenidx_minus2sig]) * (xfull <= v[xcenidx_plus2sig])
        proton_contamination_mask = xfull <= v[xcenidx_plus2sig]

        # finding the stacked signal
        onesided_winlen = 6
        ntimes = 2 * onesided_winlen + 1
        z_stacked = np.zeros_like(zfull)


        # tidx_center = tidx
        zfull_ = spi_load.rates_to_def(data_p2x)
        for tidx in range(tidx_center - onesided_winlen, tidx_center + onesided_winlen + 1):
            # averaging over certain number of timestamps
            z = np.sum(zfull_[tidx - 8:tidx + 8,:,:], axis=0)/16
            # avoid log-color problems
            z = np.where(z > 0, z, z[z>0].min())
            z_stacked[proton_contamination_mask] += z[proton_contamination_mask]
        
        z_stacked = z_stacked / ntimes

        # removing the fit populations to get the residuals
        model_populations_in_proton_contamination_mask = model_populations * proton_contamination_mask
        background_in_proton_contamination_mask = z_stacked - model_populations_in_proton_contamination_mask

        # now adding a floor to the background to avoid log problems
        positive = background_in_proton_contamination_mask[np.isfinite(background_in_proton_contamination_mask) & (background_in_proton_contamination_mask > 0)]
        floor = 0.05 * np.nanpercentile(positive, 10)
        background_in_proton_contamination_mask = np.where(background_in_proton_contamination_mask > 0, background_in_proton_contamination_mask, floor)

        # overplotting the background
        ax[0].plot(yfull[xcenidx_minus2sig][mask1], np.log10(background_in_proton_contamination_mask[xcenidx_minus2sig,:][mask1]), 'g', ls='-', label='background')
        ax[1].plot(yfull[xcenidx][mask2], np.log10(background_in_proton_contamination_mask[xcenidx,:][mask2]), 'g', ls='-', label='background')
        ax[2].plot(yfull[xcenidx_plus2sig][mask3], np.log10(background_in_proton_contamination_mask[xcenidx_plus2sig,:][mask3]), 'g', ls='-', label='background')

        for i in range(len(ax)):
            ax[i].legend()
            ax[i].set_xlim([0.5, 10])
            ax[i].set_ylim([0,1+np.nanmax(np.log10(zfull))])

        # now plotting the spectra with the background removed
        zfull_background_removed = zfull - background_in_proton_contamination_mask
        # setting a floor to avoid log problems
        positive = zfull_background_removed[np.isfinite(zfull_background_removed) & (zfull_background_removed > 0)]
        floor = 0.05 * np.nanpercentile(positive, 10)
        zfull_background_removed = np.where(zfull_background_removed > 0, zfull_background_removed, floor)
        ax = spi_load.make_2D_plot(xfull, yfull, zfull_background_removed, str(dt64), vmin=vmin, vmax=vmax)

        return fit_spectra, slice_spectra, bg_profiles, bg_valid_masks

    else:
        return fit_spectra, slice_spectra, bg_profiles, bg_valid_masks


if __name__=='__main__':
    # Example usage. This requires PSP_DATA_DIR to point to your local PSP data tree.
    yyyymmdd = "20220602"

    # loading the data file
    data_p2x = spi_load.merge_from_date(
        yyyymmdd,
        product="sf",
        calibration_dir="./spanhi/datafiles_and_tables/",
        sweep_table_path="./spanhi/datafiles_and_tables/psp_swp_spi_sweep_table_11.txt",
        nrg_id_override=11,
    )

    num_population_pcore = 'single'
    # time index we are interested in
    first_tidx = 4282 #10
    last_tidx = 4282 + 1 #spi_load.rates_to_def(data_p2x).shape[0] - 10
    stride = 1
    plot_summary = True

    # the ions we are interested in fitting in the foreground to get the background
    # for now, we only use proton and helium, core and beam populations
    ion_keys = ['proton', 'helium']
    ion_mass_per_charge = [1.0, 2.0]
    ion_mass_per_charge_max = [1.5, 2.66]

    #------ selecting the number of populations to fit for each blob -----------#
    if(num_population_pcore == 'single'):
        population_fit_function = single_population_functions
    else:
        population_fit_function = double_population_functions


    # accumulating catalog over multiple times
    catalog = build_catalog.CatalogAccumulator()

    for tidx_center in tqdm(range(first_tidx, last_tidx, stride)):

        averaging_start_idx = tidx_center - 8
        averaging_stop_idx = tidx_center + 8

        # ---------------------------------------------------------
        # Run existing pipeline for this tidx_center:
        #
        # 1. average z
        # 2. detect blobs
        # 3. fit populations
        # 4. build model_populations
        # 5. compose background catalog
        # ---------------------------------------------------------

        fit_spectra, slice_spectra, bg_profiles, bg_valid_masks = (
            run_one_timestamp(data_p2x, tidx_center, averaging_start_idx, averaging_stop_idx, plot_summary=plot_summary)
        )

        build_catalog.add_timestamp_to_catalog(
            catalog=catalog,
            fit_spectra=fit_spectra,
            slice_spectra=slice_spectra,
            bg_profiles=bg_profiles,
            bg_valid_masks=bg_valid_masks,
            center_tidx=tidx_center,
            averaging_start_tidx=averaging_start_idx,
            averaging_stop_tidx=averaging_stop_idx
        )

    sys.exit()

    # saving the catalogs
    fit_table = pd.DataFrame(catalog.fit_rows)
    population_slice_table = pd.DataFrame(catalog.population_slice_rows)
    background_table = pd.DataFrame(catalog.background_rows)

    bg_profiles_all = np.asarray(catalog.bg_profiles, dtype=np.float32)

    bg_valid_masks_all = np.asarray(catalog.bg_valid_masks, dtype=bool)

    # reading them
    fit_table = pd.read_parquet("catalog_output/span_hi_fit_table.parquet")

    population_slice_table = pd.read_parquet("catalog_output/span_hi_population_slice_table.parquet")

    background_table = pd.read_parquet("catalog_output/span_hi_background_table.parquet")

    bg_profiles_all = np.load("catalog_output/span_hi_bg_profiles.npy")

    bg_valid_masks_all = np.load("catalog_output/span_hi_bg_valid_masks.npy")