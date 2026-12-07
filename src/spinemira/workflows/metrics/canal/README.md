# Spinal canal metrics

This workflow calculates canal area, convex area, solidity, LR and AP widths, and eccentricity from a straightened segmentation. See the [straightening workflow](../../straighten/). The metrics are similar to those in SpineReport [^1].

## Calculate metrics

Use [example.yaml](example.yaml) or pass options directly:

```bash
spinemira-canal-metrics --dataset-root ./examples/spider_dataset/ --label-map-query '`pipeline` == "straightened" and `additional_suffixes` == "dseg"' --canal-label 100 --output-derivative-name canal_metrics
```

Per-level minima use nonempty slices in each level window. A level is included when its center is within the segmentation's longitudinal extent, even if its window is only partly covered. Adjacent levels do not share their midpoint slice; the last included level keeps its outer boundary.

Set `--extreme-level-trim 0.1` to move the outer boundary of the first and last included levels toward their centers by 10% of their requested window widths. A level is omitted if trimming reaches its center. The default is zero; values must be in [0, 0.5). Slice metrics and normalization are unchanged. Use `--overwrite` to recalculate existing outputs.

## Plot metrics

```bash
spinemira-canal-metrics --plot 'baseline.json;followup.json' --plot-per-level --plot-relative --plot-output differences.png
```

One file shows measurements. Multiple files show differences from the first; add `--plot-relative` for percentages. Use `--plot-per-level` for per-level minima, or omit it for plots along z. Omit `--plot-output` to display the figure.

Z-position comparisons align shared disc levels by interpolation, or use physical z positions when fewer than two levels are shared. They do not extrapolate. Per-level comparisons match level names. Missing values and percentage changes from zero are shown as gaps. Series labels use differing filename entities, or paths when needed.

## References

[^1]: N. Molinier et al., “SpineReport: Automated 3D Quantification and Reporting of Lumbar Spine Degeneration on MRI,” 2026, arXiv. doi: 10.48550/ARXIV.2606.10021.
