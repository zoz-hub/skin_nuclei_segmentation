Performs segmentation and classification of skin cell nuclei in microscopic images using color-based features.

Use venv to install dependencies
```
pip install -r requirements.txt
```

Run segmentation and classification by
```
python nuclei_segmentation.py
```
but do not forget to update input/ouput file paths within `nuclei_segmentation.py`:
```
segment_nuclei(
    input_path=r"measurement_images\src_mixed.jpg",
    output_path=r"output\contoured_image_mixed.jpg"
)
```