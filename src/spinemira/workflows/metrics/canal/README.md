# Spinal Canal Metrics Workflow

The spinal canal metics workflow computes metrics of the spinal canal. Currently the workflow supports the following metrics:

- Cross sectional area
- Convex area
- Solidity (cross sectional area / convex area)
- Widths in the left-to-right and anterior-to-posterior directions
- Eccentricity

The workflow requires straightened segmentation of the spinal canals. See the [straightening workflow](../../straighten/).

These metrics are similar to those computed by SpineReport [^1]

## Run workflow

Run the workflow with a YAML configuration file:

Or provide options directly:

```
uv run spinemira-canal-metrics  --dataset-root ./examples/spider_dataset/ --label-map-query '`pipeline` == "straightened" and `additional_suffixes` == "dseg"' --canal-label 100 --output-derivative-name canal_metrics
```

## Show plots

The workflow can display graphs of metrics for a single spine by passing the option `--plot` to `spinemira-canal-metrics` with a path to an output JSON-file.

## References

[^1]: N. Molinier et al., “SpineReport: Automated 3D Quantification and Reporting of Lumbar Spine Degeneration on MRI,” 2026, arXiv. doi: 10.48550/ARXIV.2606.10021.
