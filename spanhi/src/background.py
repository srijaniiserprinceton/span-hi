import numpy as np
import matplotlib.pyplot as plt; plt.ion()

def background_valid_mask_for_slice(
    bg_profile,
    fg_profile,
    blob_foreground_mask=None,
    foreground_frac_threshold=None
):
    finite_positive_bg = np.isfinite(bg_profile) & (bg_profile > 0)

    if np.isfinite(fg_profile).any() and np.nanmax(fg_profile) > 0:
        model_foreground_mask = (
            fg_profile > foreground_frac_threshold * np.nanmax(fg_profile)
        )
    else:
        model_foreground_mask = np.zeros_like(fg_profile, dtype=bool)

    if blob_foreground_mask is None:
        blob_foreground_mask = np.zeros_like(fg_profile, dtype=bool)

    foreground_mask = model_foreground_mask | blob_foreground_mask

    return finite_positive_bg & (~foreground_mask)


def plot_background(datafull, slice_spectra, bg_profiles, bg_valid_masks, ion_blob_labels, ion_index_array, fit_params, model_function, invalid_val, ion='proton', component='core'):
    xfull, yfull, zfull, dt64 = datafull

    component_arr = ['core', 'beam']

    # making a list of the indices of background spectra to be plotted
    ion_component_idx = []

    for i in range(len(slice_spectra)):
        ion_i = slice_spectra[i]['ion']
        component_i = slice_spectra[i]['component']

        if((ion == ion_i) * (component == component_i)): ion_component_idx.append(i)

    # making as many subplots as the number of slices for that ion component
    fig, ax = plt.subplots(len(ion_component_idx), 1, figsize=(15, 15), sharex=True, sharey=True)

    for ax_idx, i in enumerate(ion_component_idx):
        xidx = slice_spectra[i]['energy_idx']
        nanmask = zfull[xidx,:] > invalid_val
        ax[ax_idx].plot(yfull[xidx][nanmask], np.log10(zfull[xidx][nanmask]), 'x-k')

        # plotting the modeled proton and helium components contribution
        # only the component corresponding to which we want the background is in solid color, others are in dashed colors
        for i1, proton_idx in enumerate(ion_blob_labels[ion_index_array == 'proton']):
            xscale = fit_params[proton_idx][1]
            yscale = fit_params[proton_idx][2]

            if((component_arr[i1] == component) and ion == 'proton'):
                ls = 'solid'
            else:
                ls = 'dashed'

            ax[ax_idx].plot(yfull[xidx], np.log10(model_function(xfull, yfull, xscale, yscale, fit_params[proton_idx][0])[xidx,:]),
                    'r', ls=ls, label='proton '+ component_arr[i1])
        
        for i2, helium_idx in enumerate(ion_blob_labels[ion_index_array == 'helium']):
            xscale = fit_params[helium_idx][1]
            yscale = fit_params[helium_idx][2]

            if((component_arr[i2] == component) and ion == 'helium'):
                ls = 'solid'
            else:
                ls = 'dashed'

            ax[ax_idx].plot(yfull[xidx], np.log10(model_function(xfull, yfull, xscale, yscale, fit_params[helium_idx][0])[xidx,:]),
                    'b', ls=ls, label='helium '+ component_arr[i2])

        # now plotting the background spectra with the mask imposed
        prof = bg_profiles[i].copy()
        prof[~bg_valid_masks[i]] = np.nan

        ax[ax_idx].plot(yfull[xidx, :], np.log10(prof), '.', ls='--', color='g')

        ax[ax_idx].legend()
        ax[ax_idx].set_xlim([0.5, 10])
        ax[ax_idx].set_ylim([0,1+np.nanmax(np.log10(zfull))])