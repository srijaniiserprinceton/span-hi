from scipy.ndimage import gaussian_filter, label, center_of_mass, binary_opening, binary_closing
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from skimage.measure import regionprops
import numpy as np
from skimage.measure import find_contours
from datetime import datetime, timezone

from spanhi.src import spp_swp_spi_merge_sf2x_completed as spi_load
import matplotlib.pyplot as plt; plt.ion()

def dog_blob_candidates(z, sigma_small=1.0, sigma_large=3.0, percentile=90):
    positive = z[np.isfinite(z) & (z > 0)]
    floor = 0.05 * np.nanpercentile(positive, 10)

    S = np.log10(z + floor)

    smooth_small = gaussian_filter(S, sigma=sigma_small)
    smooth_large = gaussian_filter(S, sigma=sigma_large)

    dog = smooth_small - smooth_large

    thresh = np.nanpercentile(dog, percentile)

    blobs = dog > thresh

    labels, nlab = label(blobs)

    centers = []
    for k in range(1, nlab + 1):
        region = labels == k
        if region.sum() < 3:
            continue

        cy, cx = center_of_mass(dog, labels, k)
        centers.append((cy, cx, dog[region].max(), region.sum()))

    centers = sorted(centers, key=lambda v: v[2], reverse=True)

    return centers, dog, labels

def split_labels_by_ymax(labels, yfull, ymax=1.5):
    labels_new = labels.copy()
    next_label = labels_new.max() + 1

    for lab in range(1, labels.max() + 1):
        region = labels == lab

        if not region.any():
            continue

        above = region & (yfull > ymax)
        below = region & (yfull <= ymax)

        if above.any() and below.any():
            labels_new[above] = next_label
            labels_new[below] = lab
            next_label += 1

    return labels_new


def species_H_He_labels(all_blob_labels, xfull, yfull, ion_keys, ion_mass_per_charge, ion_mass_per_charge_max):
    ion_blob_labels = []
    ion_index_array = []

    # plt.figure()
    # plt.pcolormesh(xfull, yfull, all_blob_labels, cmap='tab20')
    # plt.colorbar()
    # plt.xscale('log')
    # plt.ylim(0,4)

    # finding the labels which correspond to protons
    for label_idx in np.arange(1, all_blob_labels.max() + 1):
        region = all_blob_labels == label_idx

        for ion_key_idx, ion_key in enumerate(ion_keys):
            # checking if the mask falls on either side of the target ion mass per charge
            if ((yfull[region].min() <= ion_mass_per_charge[ion_key_idx]) & (yfull[region].max() >= ion_mass_per_charge[ion_key_idx]) &\
                (yfull[region].max() <= ion_mass_per_charge_max[ion_key_idx])):
                # adding the label index to the list of ion blob labels
                ion_blob_labels.append(label_idx)
                # adding correponding index to label it as proton
                ion_index_array.append(ion_key)

    ion_blob_labels = np.array(ion_blob_labels)
    ion_index_array = np.array(ion_index_array)

    ion_blob_labels_arranged = np.zeros_like(ion_blob_labels)

    # clubbing protons together first and then helium
    num_protons = np.sum(ion_index_array == 'proton')
    ion_blob_labels_arranged[:num_protons] = ion_blob_labels[ion_index_array == 'proton']
    ion_blob_labels_arranged[num_protons:] = ion_blob_labels[ion_index_array == 'helium']
    ion_index_array[:num_protons] = 'proton'
    ion_index_array[num_protons:] = 'helium'

    ion_blob_labels = ion_blob_labels_arranged

    # arranging according to core and beam
    # we arrange the core and beam (beam is assumed to have a higher energy)
    pixel_area_arr = [np.sum(all_blob_labels == i) for i in ion_blob_labels]

    for ion in ion_keys:
        sort_idx = np.argsort(np.array(pixel_area_arr)[ion_index_array == ion])[::-1]
        ion_blob_labels[ion_index_array == ion] = ion_blob_labels[ion_index_array == ion][sort_idx]
        ion_index_array[ion_index_array == ion] = ion_index_array[ion_index_array == ion][sort_idx]

    # if any of the blobs occupy exactly one grid in x or y, we remove them from the list of blobs to be fitted
    for ion in ion_keys:
        for label_idx in ion_blob_labels[ion_index_array == ion]:
            region = all_blob_labels == label_idx
            if (np.unique(xfull[region]).size == 1) or (np.unique(yfull[region]).size == 1):
                # removing the label from the list of blobs to be fitted
                ion_index_array = ion_index_array[ion_blob_labels != label_idx]
                ion_blob_labels = ion_blob_labels[ion_blob_labels != label_idx]


    
    # removing helium labels whose rightmost end is not larger than the rightmost of the proton core blob
    # mainly to avoid fitting contaminant as helium blobs
    proton_core_label_idx = ion_blob_labels[np.where((ion_index_array == 'proton'))[0][0]]
    proton_core_rightmost = np.max(xfull[all_blob_labels ==proton_core_label_idx])

    for label_idx in ion_blob_labels[ion_index_array == 'helium']:
        region = all_blob_labels == label_idx
        if np.max(xfull[region]) <= proton_core_rightmost:
            # removing the label from the list of blobs to be fitted
            ion_index_array = ion_index_array[ion_blob_labels != label_idx]
            ion_blob_labels = ion_blob_labels[ion_blob_labels != label_idx]

    # removing all blobs which have a smaller xmax than the proton core blob xmax
    for label_idx in ion_blob_labels:
        region = all_blob_labels == label_idx
        if np.max(xfull[region]) < proton_core_rightmost:
            # removing the label from the list of blobs to be fitted
            ion_index_array = ion_index_array[ion_blob_labels != label_idx]
            ion_blob_labels = ion_blob_labels[ion_blob_labels != label_idx]

    return ion_blob_labels, ion_index_array


def split_labels_by_pinch_in_x(labels, zfull, xfull, ion_blob_labels, ion_index_array):
    first_proton_helium_label_idx = []
    first_proton_helium_label_idx.append(np.where(ion_index_array == 'proton')[0][0])
    if('helium' in ion_index_array):
        first_proton_helium_label_idx.append(np.where(ion_index_array == 'helium')[0][0])

    for label_idx in first_proton_helium_label_idx: 
        xunique_in_mask = np.sort(xfull[labels == ion_blob_labels[label_idx]])
        # calculating the number of pixels in the mask for each unique x value
        numpix_uniquex = [np.sum(xfull[labels == ion_blob_labels[label_idx]] == xunique_in_mask[i]) for i in range(len(xunique_in_mask))]

        # finding the peak value in x and splitting the blob only to the right
        xcen = xfull[labels == ion_blob_labels[label_idx]][np.argmax(zfull[labels == ion_blob_labels[label_idx]])]

        # splitting the single label into two around where the number of pixels in numpix_uniquex is less than 2. This is to separate the core and the beam populations
        split_idx = np.where(np.array(numpix_uniquex)[1:-1] < 2)[0] + 1

        # obtaining all the locations where the width in y is 1 cell
        split_x = np.asarray([xunique_in_mask[split_idx[i]] for i in range(len(split_idx))])
        pinch_to_right_of_xcen = split_x[split_x > xcen]

        if len(pinch_to_right_of_xcen) > 0:
            # choosing the first such occurence to the right of the peak in the blob
            split_x = pinch_to_right_of_xcen[0]

            # creating two new labels for the core and the beam populations
            core_mask = (labels == ion_blob_labels[label_idx]) & (xfull <= split_x)
            beam_mask = (labels == ion_blob_labels[label_idx]) & (xfull > split_x)

            # assigning new labels to the core and the beam populations
            labels[core_mask] = ion_blob_labels[label_idx]
            labels[beam_mask] = (labels.max() + 1)  # creates a new label index
    
    return labels

def generate_blobs(datafull, ion_keys, ion_mass_per_charge, ion_mass_per_charge_max,
                   percentile=85, sigma_small=1.0, sigma_large=3.0, plot=False):
    # unpacking the data tuple
    xfull, yfull, zfull, dt64 = datafull

    #-------- performing the difference of gaussians to find the candidate blobs for different populations ------------#
    centers, dog, labels = dog_blob_candidates(zfull, percentile=percentile, sigma_small=sigma_small, sigma_large=sigma_large)

    # making sure the proton blob is not merged with the super elongated contamination blob
    labels = split_labels_by_ymax(labels, yfull, ymax=1.50)
    labels = split_labels_by_ymax(labels, yfull, ymax=2.33)

    #------------------- plotting all labels before filtering out proton and helium blobs --------------------#
    contours = []
    for label_id in range(1, labels.max()+1):
        mask = (labels == label_id).astype('float')
        contours.append(find_contours(mask, 0.5))

    datetimestr = str(dt64)

    if(plot):
        ax, im = spi_load.make_2D_plot(xfull, yfull, zfull, datetimestr, vmin=np.log10(np.nanmin(zfull)), vmax=np.log10(np.nanmax(zfull)))

        for c in contours:
            ax.plot(
            xfull[c[0][:,0].astype(int), c[0][:,1].astype(int)],
            yfull[c[0][:,0].astype(int), c[0][:,1].astype(int)],
                'r'
            ) 

    #------------------- filtering out the proton and helium blobs from the detected blobs --------------------#
    ion_blob_labels, ion_index_array = species_H_He_labels(labels, xfull, yfull, ion_keys, ion_mass_per_charge, ion_mass_per_charge_max)

    #---------- splitting the proton and helium blobs into core and beam populations if they are merged together in the DOG detection method ---------#
    labels = split_labels_by_pinch_in_x(labels, zfull, xfull, ion_blob_labels, ion_index_array)

    # -------------------- relabelling the proton and helium blobs after splitting them into core and beam populations --------------------#
    ion_blob_labels, ion_index_array = species_H_He_labels(labels, xfull, yfull, ion_keys, ion_mass_per_charge, ion_mass_per_charge_max)

    # plotting all the blobs detected by the DOG method
    if(plot):
        plt.figure()
        plt.pcolormesh(xfull, yfull, labels)
        plt.colorbar()
        plt.xscale('log')
        plt.ylim(0.5,10)

        # plotting only the contours around the hydrogen and the helium blobs
        for ion_blob_label in ion_blob_labels:
            mask = (labels == ion_blob_label).astype('float')
            c = find_contours(mask, 0.5)
            plt.plot(
                xfull[c[0][:,0].astype(int), c[0][:,1].astype(int)],
                yfull[c[0][:,0].astype(int), c[0][:,1].astype(int)],
                'r'
            ) 

    return labels, ion_blob_labels, ion_index_array

if __name__=='__main__':
    # Example usage. This requires PSP_DATA_DIR to point to your local PSP data tree.
    yyyymmdd = "20220602"
    tidx = 4651

    # the ions we are interested in fitting in the foreground to get the background
    # for now, we only use proton and helium, core and beam populations
    ion_keys = ['proton', 'helium']
    ion_mass_per_charge = [1.0, 2.0]
    ion_mass_per_charge_max = [1.5, 2.66]

    # loading the data file
    data_p2x = spi_load.merge_from_date(
        yyyymmdd,
        product="sf",
        calibration_dir=".",
        sweep_table_path="./psp_swp_spi_sweep_table_11.txt",
        nrg_id_override=11,
    )

    # the datetime64 time
    dt64 = np.datetime64(datetime.fromtimestamp(data_p2x.time[tidx], tz=timezone.utc))

    #-----------constructing the DEF matrix from tthe data by averaging over a certain number of timestamps------------#
    zfull = spi_load.rates_to_def(data_p2x)
    # averaging around the time index of interest to get better count statistics
    z = np.sum(zfull[tidx - 8:tidx + 8,:,:], axis=0)/16
    # avoid log-color problems
    z = np.where(z > 0, z, z[z>0].min())
    zfull = z

    #----------------- constructing the xfull and yfull arrays for plotting and blob finder algorithms ----------------#
    e = np.asarray(data_p2x.e32, dtype=float)
    if e.ndim == 2:
        e = e[:, 0]
    e = np.squeeze(e)  # (32,)
    xfull = np.repeat(e[:, None], 64, axis=1)
    yfull = np.asarray(data_p2x.mqt_lut, dtype=float)  # (32,64)

    # making a tuple of the data
    datafull = (xfull, yfull, zfull, dt64)

    # obtatining the blob labels and the tags for proton/helium core and beam
    labels, ion_blob_labels, ion_index_array = generate_blobs(datafull, ion_keys, ion_mass_per_charge, ion_mass_per_charge_max, plot=True)