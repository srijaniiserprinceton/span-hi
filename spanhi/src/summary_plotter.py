from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from skimage.measure import find_contours
import numpy as np
import matplotlib.pyplot as plt

from spanhi.src import spp_swp_spi_merge_sf2x_completed as spi_load

def plot_summary_figure(
    datafull,
    all_blob_labels,
    ion_blob_labels,
    ion_index_array,
    fit_params,
    population_fit_function,
    model_populations,
    slice_spectra,
    bg_profiles,
    bg_valid_masks,
    invalid_val,
    vmin=None,
    vmax=None
):
    xfull, yfull, zfull, dt64 = datafull

    plot_ion = "proton"
    plot_component = "core"

    plot_slice_indices = [
        i for i, row in enumerate(slice_spectra)
        if (row["ion"] == plot_ion and row["component"] == plot_component)
    ]

    n_slices = len(plot_slice_indices)
    n_slices = max(n_slices, 1)

    fig = plt.figure(figsize=(18, max(10, 1.8 * n_slices)))

    gs = GridSpec(
        2, 3,
        figure=fig,
        width_ratios=[1, 1, 1.6],
        height_ratios=[1, 1],
        wspace=0.35,
        hspace=0.28
    )

    ax_data = fig.add_subplot(gs[0, 0])
    ax_model = fig.add_subplot(gs[0, 1])
    ax_labels = fig.add_subplot(gs[1, 0])
    ax_removed = fig.add_subplot(gs[1, 1])

    gs_right = GridSpecFromSubplotSpec(
        n_slices, 1,
        subplot_spec=gs[:, 2],
        hspace=0.08
    )
    ax_slices = [fig.add_subplot(gs_right[i, 0]) for i in range(n_slices)]

    if vmin is None:
        vmin = np.log10(np.nanmin(zfull))
    if vmax is None:
        vmax = np.log10(np.nanmax(zfull))

    # -------------------------
    # 2D panel 1: data + blobs
    # -------------------------
    ax_data, im = spi_load.make_2D_plot(
        xfull, yfull, zfull, str(dt64),
        vmin=vmin, vmax=vmax,
        ax=ax_data, fig=fig,
        add_colorbar=True
    )
    ax_data.set_title("Data + identified blob masks")

    contours = {}
    for label_id in range(1, all_blob_labels.max() + 1):
        mask = (all_blob_labels == label_id).astype(float)
        contours[label_id] = find_contours(mask, 0.5)

    for ion_blob_label in ion_blob_labels:
        if ion_blob_label not in contours or len(contours[ion_blob_label]) == 0:
            continue
        c = contours[ion_blob_label][0]
        ax_data.plot(
            xfull[c[:, 0].astype(int), c[:, 1].astype(int)],
            yfull[c[:, 0].astype(int), c[:, 1].astype(int)],
            "r", lw=1.2
        )

    # -------------------------
    # 2D panel 2: model
    # -------------------------
    ax_model, _ = spi_load.make_2D_plot(
        xfull, yfull, model_populations, str(dt64),
        vmin=vmin, vmax=vmax,
        ax=ax_model, fig=fig,
        add_colorbar=True
    )
    ax_model.set_title("Fitted foreground model")

    # -------------------------
    # 2D panel 3: labels
    # -------------------------
    im_lab = ax_labels.pcolormesh(xfull, yfull, all_blob_labels, cmap="viridis")
    ax_labels.set_xscale("log")
    ax_labels.set_yscale("log")
    ax_labels.set_ylim(0.1, 10)
    ax_labels.set_xlabel("Velocity [km/s]")
    ax_labels.set_ylabel("Mass / Charge [AMU/Q]")
    ax_labels.set_title("Blob labels")
    fig.colorbar(im_lab, ax=ax_labels, fraction=0.05, pad=0.05)

    for ion_blob_label in ion_blob_labels:
        if ion_blob_label not in contours or len(contours[ion_blob_label]) == 0:
            continue
        c = contours[ion_blob_label][0]
        ax_labels.plot(
            xfull[c[:, 0].astype(int), c[:, 1].astype(int)],
            yfull[c[:, 0].astype(int), c[:, 1].astype(int)],
            "r", lw=1.2
        )

    # -------------------------
    # 2D panel 4: background removed
    # -------------------------
    background_total = np.zeros_like(zfull)

    for i, row in enumerate(slice_spectra):
        x_idx = row["energy_idx"]
        background_total[x_idx, :] = bg_profiles[i]

    z_removed = zfull - background_total
    positive = z_removed[np.isfinite(z_removed) & (z_removed > 0)]
    floor = 0.05 * np.nanpercentile(positive, 10) if positive.size else invalid_val
    z_removed = np.where(z_removed > 0, z_removed, floor)

    ax_removed, _ = spi_load.make_2D_plot(
        xfull, yfull, z_removed, str(dt64),
        vmin=vmin, vmax=vmax,
        ax=ax_removed, fig=fig,
        add_colorbar=True
    )
    ax_removed.set_title("Slice-wise Background removed")

    # -------------------------
    # Right column: all 1D slices
    # -------------------------
    component_style = {
        ("proton", "core"): ("r", "-"),
        ("proton", "beam"): ("r", "--"),
        ("helium", "core"): ("b", "-"),
        ("helium", "beam"): ("b", "--"),
    }

    component_counter = {"proton": 0, "helium": 0}
    component_names = ["core", "beam", "extra"]

    blob_component = {}
    for blob_label, ion in zip(ion_blob_labels, ion_index_array):
        comp_idx = component_counter[ion]
        component = component_names[min(comp_idx, len(component_names) - 1)]
        component_counter[ion] += 1
        blob_component[blob_label] = (ion, component)

    # cache individual models
    model_cache = {}
    for blob_label in ion_blob_labels:
        popt, xscale, yscale, _ = fit_params[blob_label]
        model_cache[blob_label] = population_fit_function.model_function(
            xfull, yfull, xscale, yscale, popt
        )

    for ax_idx, slice_i in enumerate(plot_slice_indices):
        row = slice_spectra[slice_i]
        a = ax_slices[ax_idx]
        x_idx = row["energy_idx"]

        a.text(
            0.98, 0.82,
            f"v = {xfull[x_idx, 0]:.1f} [km/s]",
            transform=a.transAxes,
            ha="right",
            va="top",
            fontsize=12
        )

        data_mask = zfull[x_idx, :] > invalid_val
        a.plot(
            yfull[x_idx, data_mask],
            np.log10(zfull[x_idx, data_mask]),
            "x-k",
            ms=4,
            label="SPAN-Hi"
        )

        for blob_label in ion_blob_labels:
            ion, component = blob_component[blob_label]
            color, ls = component_style.get((ion, component), ("gray", "--"))

            model_i = model_cache[blob_label]
            ok = model_i[x_idx, :] > 0

            a.plot(
                yfull[x_idx, ok],
                np.log10(model_i[x_idx, ok]),
                color=color,
                ls=ls,
                lw=1.2,
                label=f"{ion} {component}"
            )

        prof = bg_profiles[slice_i].copy()
        prof[~bg_valid_masks[slice_i]] = np.nan
        # ok = np.isfinite(prof) & (prof > 0)

        a.plot(
            yfull[x_idx,:],
            np.log10(prof),
            '.', 
            ls='--',
            color="g",
            ms=4,
            label="background"
        )

        a.set_xlim(1e-5, 10)
        a.set_ylim(0, 1 + np.nanmax(np.log10(zfull)))
        a.set_ylabel("log10 DEF")

        if ax_idx == 0:
            legend_handles, legend_labels = a.get_legend_handles_labels()

        if ax_idx != n_slices - 1:
            a.set_xticklabels([])
        else:
            a.set_xlabel("Mass / Charge [AMU/Q]")

    fig.legend(legend_handles,
              legend_labels,
              loc="upper right",
              bbox_to_anchor=(0.935, 0.985),
              ncol=len(legend_labels)//2,
              fontsize=10,
              frameon=True)  

    fig.suptitle(f"SPAN-Hi foreground/background summary: {dt64}", x=0.30, y=0.99, fontsize=16, fontweight='bold')
    
    fig.subplots_adjust(
        left=0.055,
        right=0.985,
        bottom=0.055,
        top=0.925,
        wspace=0.28,
        hspace=0.20
    )

    return fig