# Straightening workflow

Straighten images and their matching canal segmentations from a MIDS dataset. The workflow calculates a centerline from each segmentation, resamples the image and label map together, and saves both under `derivatives/straightened` by default. The inputs must share physical space.

Run the workflow with a YAML configuration file:

```bash
uv run spinemira-straighten --config src/spinemira/workflows/straighten/example.yaml
```

Or provide options directly. Select the segmentation derivative and canal label that match your dataset:

```bash
uv run spinemira-straighten \
  --dataset-root ./examples/spider_dataset \
  --image-query '`source` == "raw" and `vp` == "sag"' \
  --label-map-query '`pipeline` == "sct_canal_t2"' \
  --spinal-canal-label 1
```

The following options can be adjusted:

- smoothing_mm: Gaussian smoothing of the segmented spinal canal.
- centerline_smoothing_mm: Smoothing of the centerline of the spinal canal.
- level_smoothing_mm: Smoothing of the centerline of the spinal canal used for identifying spinal levels.

## Normalizing z-axis distances

By providing a segmentation which includes the intervertebral discs, it is possible to normalize the length in the longitudinal direction. If the labels of the discs are specified and z-axis target locations, then the distance between levels will be scaled. See ![example.yaml](./example.yaml) for how this can be configured.

Target z-indexes along the spinal canal is calculated by finding the points along the spinal canal which are orthogonal to the centroid of the discs.
