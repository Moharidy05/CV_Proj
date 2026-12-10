# D-a-safe detector validation subsets

These manifests partition the 1,830 images in `splits/part_c_detection_val.csv` after excluding every image in `splits/part_d_bird_fewshot_val.csv`. All original columns are retained so every row can be traced to its source manifest.

## Subset use

- `checkpoint_selection.csv` (597 images): choose the D-a-safe detector checkpoint. Do not use these rows for crop-threshold selection or final reporting.
- `crop_threshold_calibration.csv` (613 images): choose the crop-score threshold only after checkpoint selection. Do not use these rows for checkpoint selection or final reporting.
- `final_detector_test.csv` (620 images): final detector evaluation only, after the checkpoint and crop threshold are fixed. Do not inspect its labels or results for model selection, threshold tuning, or other design decisions.

The subsets are image-disjoint, represent all 156 eligible species in every subset, and contain no D-a few-shot validation images. The D-a few-shot train/validation split remains unchanged.

## Reproducibility

The approved per-species allocation was regenerated with seed `42` using NumPy `default_rng`. Eligible rows are grouped by `subclass` in sorted order. Within each species, row indices are shuffled using the same seeded generator, then assigned in order to checkpoint selection, calibration, and final test with these counts:

| Images in species | Selection / calibration / final test |
|---:|:---|
| 8 | 2 / 3 / 3 |
| 9 | 3 / 3 / 3 |
| 10 | 3 / 3 / 4 |
| 11 | 3 / 4 / 4 |
| 12 | 4 / 4 / 4 |

To reproduce, read the two source CSVs named above, remove from the Part C validation rows every `image_path` present in the D-a validation CSV, group the remaining rows by sorted `subclass`, and apply the seeded shuffle and allocation table. Preserve all source columns when writing the three CSVs.
