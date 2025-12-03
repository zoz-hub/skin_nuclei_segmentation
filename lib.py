# general imports
import os
from typing import Tuple
import numpy as np

# third party imports
from skimage.io import imread
from skimage.color import rgb2gray, rgb2lab
from skimage.filters import gaussian #, threshold_otsu
from skimage.segmentation import watershed
from skimage.morphology import diamond, remove_small_holes, remove_small_objects, binary_closing
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import active_contour
from skimage.measure import regionprops, find_contours

def image_to_array(
        path: str | os.PathLike
) -> Tuple[np.array, np.array, np.array, np.array]:
    """
    Reads the image and returns it in RGB, greyscale and LAB color codings
    """
    image = imread(fname=path, as_gray=False)
    return image, rgb2gray(image), rgb2lab(image)

def filter_out_small_regions(
        labels: np.array,
        threshold: int = 100
) -> np.array:
    """
    Filters out small label regions, for example after watershed segmentation
    """
    uniques, counts = np.unique(labels, return_counts=True)
    for unique, count in zip(uniques, counts):
        if count < threshold:
            labels[labels == unique] = 0
    return labels    

def classify_browness_to_color(
        value:float,
        red_threshold: int=40,
        orange_threshold: int=47,
        yellow_threshold: int=53,
) -> str:
    """
    Classify the euclidean distance from the reference brown by applying thresholds,
    and returns the contour plot colors.
    """
    if value < red_threshold:
        return 'red'
    elif value < orange_threshold:
        return 'orange'
    elif value < yellow_threshold:
        return 'yellow'
    else:
        return 'blue'
    
def preprocessing_greyscale_image(
        image: np.array,
        gaussian_sigma: float = 0.5,
        small_holes_treshold: int = 50,
        small_objects_treshold: int = 100
) -> np.array:
    """
    Preprocessing function on the image with Gaussian smoothing, binary transformation with thresholding,
    removing holes and small objects and applying binary closing.
    """

    print("Preprocessing image...")

    # Gaussian filter is applied on greyscale image
    smoothed_image = gaussian(image, sigma=gaussian_sigma)

    # threshold is applied, result: binary image
    threshold = 0.62 # using global treshold to detect blue objects more precisely
    #threshold = threshold_otsu(smoothed_image)
    binary_image = smoothed_image > threshold # computing global tresholded binary image
    binary_image= remove_small_holes(binary_image, small_holes_treshold) # removing small holes in binary image
    binary_image = remove_small_objects(binary_image, small_objects_treshold) # removing small objects in binary image
    binary_image = binary_closing(binary_image) # applying binary closing, smoothing boundaries

    print("Preprocessing finished!")
    return binary_image

def watershed_segmentation(
        binary_image: np.array,
        watershed_local_filter: int = 20,
        watershed_compactness: int = 10,
        watershed_region_threshold: int = 100
) ->Tuple[np.array, list]:
    """
    Applies watershed segmentation on the image and returns the watershed labels
    """

    print("Applying watershed segmentation...")

    # inverting binary image
    inverted_binary_image = np.invert(binary_image)

    # calculating distance distribution from background
    distance = ndi.distance_transform_edt(inverted_binary_image)

    # deriving local maxima of distance distribution
    coords = peak_local_max(
        distance,
        footprint=diamond(watershed_local_filter),
        labels=inverted_binary_image
    )

    # transforming distance local maxima to markers
    mask_maxima = np.zeros(distance.shape, dtype=bool) 
    mask_maxima[tuple(coords.T)] = True
    markers_maxima, _ = ndi.label(mask_maxima)

    # actual watershed segmentation computation
    watershed_labels = filter_out_small_regions(
        watershed(
            -distance,
            markers_maxima,
            mask=inverted_binary_image,
            compactness=watershed_compactness
        ),
        watershed_region_threshold
    )

    return (watershed_labels, regionprops(watershed_labels))

def calculate_single_contour(
        region: list,
        watershed_labels: np.array,
        image_lab: np.array,
        active_contour_max_iter = 100,
        reference_brown: Tuple[int,int,int] = (10, 27, 50)
) -> np.array:
    """
    Calculates the contour and mean browness on a single label region.
    Uses active contour algo to smooth out the contour,
    browness is defined as a squared euclidean distance (CIE76)
    in LAB color coding from a reference brown.
    """
    
    # rigid contour is computed to initialize active contour calculation
    contour = find_contours(
        watershed_labels == region.label,
        level=0.5
    )[0]

    # mean browness is calculated in the following
    # regions are filtered out by a mask
    label_mask = (watershed_labels == region.label).astype(int)

    # pixels in the filtered region are calculated separately
    # for the 3 channels of LAB color space
    single_region_images = []
    for lab_channel in range(3):
        single_region_images.append(
            np.ndarray.flatten(
                np.multiply(
                    label_mask, image_lab[:,:,lab_channel]
                )
            )
        )
    
    non_zero_L = np.nonzero(single_region_images[0])
    non_zero_pixels = []

    # only non-zero pixels are kept for the mean browness calculation
    for lab_channel in range(3):
        non_zero_pixels.append(
            single_region_images[lab_channel][non_zero_L]
        )

    pixel_length = non_zero_pixels[0].shape[0]

    # reference brown in LAB color coding
    brown_L = np.array([reference_brown[0]] * pixel_length)
    brown_a = np.array([reference_brown[1]] * pixel_length)
    brown_b = np.array([reference_brown[2]] * pixel_length)

    # CIE76 Euclidean distance in LAB space is calculated between each image pixel and the reference brown
    euclidean_sq_distance = np.square(non_zero_pixels[0] - brown_L) + np.square(non_zero_pixels[1] - brown_a) + np.square(non_zero_pixels[2] - brown_b)

    # mean value of the square euclidean distance is computed 
    mean_brownness = np.mean(euclidean_sq_distance)

    # active contour is computed
    return (
        active_contour(
            watershed_labels,
            contour,
            max_num_iter=active_contour_max_iter
        ),
        mean_brownness
    )