# general imports
import os
from tqdm import tqdm

# third party imports
import matplotlib.pyplot as plt

# local imports
from lib import (
    image_to_array,
    classify_browness_to_color,
    preprocessing_greyscale_image,
    watershed_segmentation,
    calculate_single_contour,
)

def segment_nuclei(
    input_path: str | os.PathLike,
    output_path: str | os.PathLike
) -> None:
    """
    Main function, segments nuclei with color coded contours

    Arguments:
        input_path:     path for the image to be segmented
        output_path:    path for segmented image

    Returns: 
        None
    """

    # preprocessing parameters
    gaussian_sigma = 0.5
    small_holes_treshold = 50
    small_objects_treshold = 200

    # watershed parameters
    watershed_local_filter = 20
    watershed_compactness = 10
    watershed_region_threshold = 100

    # contour parameter
    active_contour_max_iter = 20

    # reference brown in LAB color space
    reference_brown = (10, 27, 50)

    # thresholds for contour color codes (square Euclidean distance from reference bronw in LAB space), set by hand
    red_threshold = 3100
    orange_threshold = 4300
    yellow_threshold = 7500
    
    # Part 1: Reading image and transforming to greyscale and brown versions
    image, image_grey, image_lab = image_to_array(input_path)

    # Part 2: Preprocessing into binary image
    binary_image = preprocessing_greyscale_image(
        image_grey,
        gaussian_sigma,
        small_holes_treshold,
        small_objects_treshold
    )

    # Part 3: Watershed segmentation
    watershed_labels, watershed_regions = watershed_segmentation(
        binary_image,
        watershed_local_filter,
        watershed_compactness,
        watershed_region_threshold
    )

    del binary_image, image_grey

    print("Watershed segmentation finished!")

    # Plotting initial image
    plt.imshow(image, aspect='equal')

    # Part 4: Contour calculation
    print("Calculating contours...")

    # looping through all watershed regions
    for region in tqdm(watershed_regions):
        contour, mean_brownness = calculate_single_contour(
            region,
            watershed_labels,
            image_lab,
            active_contour_max_iter,
            reference_brown
        )
            
        # plotting contour
        plt.plot(
            contour[:, 1],
            contour[:, 0],
            linewidth=2,
            color = classify_browness_to_color(
                mean_brownness,
                red_threshold,
                orange_threshold,
                yellow_threshold
            )
        )
    
    print("Contour calculation finished!")

    plt.axis('off')
    plt.savefig(output_path, bbox_inches='tight')


segment_nuclei(
    input_path=r"measurement_images\src_mixed.jpg",
    output_path=r"output\contoured_image_mixed.jpg"
)