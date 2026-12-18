# Complete spine workflow

This workflow segments and straightens spine images, normalizes intensities, and calculates disc and canal metrics. It uses the SCT canal segmentation in place of TotalSpineSeg labels 1 and 2; the combined segmentation uses label 2 for the canal.

Install TotalSpineSeg and its model data, plus Spinal Cord Toolbox and its `sc_canal_t2` model (intended for T2-weighted images). Start with [example.yaml](example.yaml), then run:

```bash
python -m spinemira.workflows.complete --config config.yaml
```

## Configuration

See [example.yaml](example.yaml) for segmentation, straightening, normalization, metrics, and report settings.

- Set `straightening.disc_spacing_mm` to a positive distance between disc levels. L5–S1 is at 0 mm, and each image must contain at least two configured disc labels.
- To use histogram matching, provide a straightened reference image and matching segmentation in `normalization.references` for each image suffix. Other images use scale normalization, which can be adjusted under `normalization.scale`.
- Set `extreme_level_trim` (or `--extreme-level-trim`) to trim the outer ends of the first and last canal levels. For example, `0.1` trims 10% of each requested window width. The default is `0`; values must be in `[0, 0.5)`. A level is omitted if trimming reaches its center. See the [canal metrics documentation](../metrics/canal/README.md).
- Map CSV columns to JSON pointers with `collect_metrics.columns`. Collection includes all raw images by default; use `collect_metrics.raw_query` to restrict them. Missing derivatives leave empty fields. See the [collector documentation](../metrics/collect/README.md).

Existing processing outputs are reused. Set `overwrite: true` or pass `--overwrite` after changing parameters or upstream results. The collected CSV is refreshed on each dataset run.

## Single image

```bash
python -m spinemira.workflows.complete --config config.yaml --image /path/to/sub-01_T2w.nii.gz --output-directory /path/to/results
```

Results and a PDF report are saved in the output directory; no CSV is collected. Dataset settings are not required. The filename suffix selects the normalization reference.

## Reports

Dataset reports are saved under `derivatives/reports`. By default, `report.group_keys: [sub, suffix]` groups sessions of the same subject and suffix. Set different entity keys to change grouping; they must include `sub` and be present on every selected image. For example, `[sub, ses, suffix]` creates a report for each session.

Reports show original and straightened images, with and without segmentation, and canal measurements along physical z. Set `report.sort_order` to control image and series order:

```yaml
report:
  group_keys: [sub]
  sort_order:
    suffix: [T2w, T1w]
```

Listed values come first; remaining values are ordered by path. Multiple sort keys are applied in order. Omit `suffix` from `group_keys` to compare suffixes in one report.

Relative canal plots show percentage changes from the first sorted series. Optionally, set `report.reference_match_keys`, such as `{suffix: T2w, ses: "0"}`, to require specific values for that reference. If it does not match, relative plots have no data. Comparisons use shared level coordinates when at least two are available, otherwise physical z; zero reference values are omitted.

In dataset mode, add tables or plots of collected metadata using JSON pointers:

```yaml
report:
  table_columns:
    Age: /participant/age
    Disc measurement: /disc_metrics/sidecar/statistics/DISC_L2_L3/mean
  plot_mappings:
    Disc regions:
      "1": /disc_metrics/sidecar/delta_mu/region_1
      "2": /disc_metrics/sidecar/delta_mu/region_2
```

These use the collector's derivative queries and require `participants.tsv`. Missing table values are blank; missing or nonnumeric plot values leave gaps. Choose scalar fields for readable tables.

Grouped reports refresh when their task runs, though Pydra may reuse cached tasks unless rerun is requested. Older report files are not removed when grouping or selection changes. Single-image reports are reused unless overwrite is enabled. To customize pages, extend the figure builders and page list in `report.py`.
