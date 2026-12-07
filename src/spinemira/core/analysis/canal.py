from typing import TypedDict

import numpy as np
import SimpleITK as sitk

from spinemira.core.segmentation.utils import get_convex_mask


class SpinalCanalLevelMetrics(TypedDict):
    min_area: float
    min_rel_area: float | None
    min_lr: float
    min_lr_rel: float | None
    min_ap: float
    min_ap_rel: float | None


class SpinalCanalMetrics(TypedDict):
    z_position: list[float]
    area: list[float]
    convex_area: list[float]
    solidity: list[float | None]
    lr: list[float]
    ap: list[float]
    eccentricity: list[float | None]
    level_coordinates: dict[str, float] | None
    per_level_metrics: dict[str, SpinalCanalLevelMetrics] | None


def calc_spinal_canal_metrics_longitudinal_axis(
    mask: sitk.Image,
    canal_label: int | list[int] | None = None,
    level_coordinates: dict[str, float] | None = None,
    level_range_for_normalization: tuple[str, str] | None = None,
    extreme_level_trim: float = 0.0,
) -> SpinalCanalMetrics:
    """Calculate per-slice canal metrics after orienting the image to LPS.

    This method requires the input mask of the spinal canal to be straightened such as the canal follows the
    superior to inferior axis.

    Parameters
    ----------
    mask : sitk.Image
        Mask of spinal canal
    canal_label : int | list[int] | None, optional
        Label or labels of canal in mask. By default non-zero values in the mask.
    level_coordinates : dict[str, float] | None, optional
        Dictionary mapping disc to z-coordinates.
    level_range_for_normalization : tuple[str, str] | None, optional
        Names of the two levels bounding the reference range, inclusive. By default, all nonempty slices are used.
        Empty slices are excluded from the reference median. Relative metrics are None when no nonempty reference
        slices are available.

        A level is included when its center is within the longitudinal extent of the segmentation. Its minimum uses
        only nonempty slices in the level window, including when that window is only partly covered.
    extreme_level_trim : float, optional
        Fraction of the requested level window width to remove from the outer end of each extreme included level,
        toward its center. Must be in [0, 0.5). Defaults to zero.

    Returns
    -------
    SpinalCanalMetrics
        Dictionary with canal metrics
    """
    if not 0 <= extreme_level_trim < 0.5:
        raise ValueError("extreme_level_trim must be in [0, 0.5)")

    mask_lps = sitk.DICOMOrient(mask, "LPS")
    mask_arr = sitk.GetArrayViewFromImage(mask_lps)
    if canal_label is not None:
        mask_arr = np.isin(mask_arr, canal_label).astype(np.uint8)

    spacing = mask_lps.GetSpacing()
    direction = np.asarray(mask_lps.GetDirection()).reshape(3, 3)
    # Columns map x and y image indices to physical displacement in LPS.
    in_plane = direction[:, :2] * np.asarray(spacing[:2])
    voxel_extent = np.abs(in_plane[:2]).sum(axis=1)
    in_slice_voxel_area = spacing[0] * spacing[1]

    z_position: list[float] = []
    area: list[float] = []
    convex_area: list[float] = []
    solidity: list[float | None] = []
    lr: list[float] = []
    ap: list[float] = []
    eccentricity: list[float | None] = []

    shape_statistics = sitk.LabelShapeStatisticsImageFilter()

    for z_index, mask_slice in enumerate(mask_arr):
        points_yx = np.argwhere(mask_slice > 0)
        z_area = float(len(points_yx)) * in_slice_voxel_area

        if len(points_yx):
            binary_slice = sitk.GetImageFromArray((mask_slice > 0).astype(np.uint8))
            binary_slice.SetSpacing(spacing[:2])
            shape_statistics.Execute(binary_slice)
            z_ellipsoid_diameter = tuple(
                shape_statistics.GetEquivalentEllipsoidDiameter(1)
            )

            if z_ellipsoid_diameter[1] > 0:
                z_eccentricity = float(
                    np.sqrt(
                        max(
                            0.0,
                            1
                            - (z_ellipsoid_diameter[0] / z_ellipsoid_diameter[1]) ** 2,
                        )
                    )
                )
            else:
                z_eccentricity = None

            convex_mask = get_convex_mask(sitk.GetImageFromArray(mask_slice))
            z_convex_area = (
                float(np.count_nonzero(sitk.GetArrayViewFromImage(convex_mask)))
                * in_slice_voxel_area
            )
            z_solidity = z_area / z_convex_area
            physical_xy = points_yx[:, ::-1] @ in_plane[:2].T
            widths = np.ptp(physical_xy, axis=0) + voxel_extent
            z_lr, z_ap = float(widths[0]), float(widths[1])
        else:
            z_convex_area = 0.0
            z_solidity = None
            z_eccentricity = None
            z_lr = z_ap = 0.0

        area.append(z_area)
        convex_area.append(z_convex_area)
        solidity.append(z_solidity)
        lr.append(z_lr)
        ap.append(z_ap)
        eccentricity.append(z_eccentricity)
        z_position.append(mask_lps.TransformIndexToPhysicalPoint((0, 0, z_index))[2])

    positions = np.asarray(z_position)
    nonempty = np.asarray(area) > 0

    # Image coverage extends half a slice beyond the first and last centers.
    half_slice = abs(float(direction[2, 2] * spacing[2])) / 2
    image_low = float(np.min(positions)) - half_slice
    image_high = float(np.max(positions)) + half_slice

    if level_range_for_normalization is not None:
        if level_coordinates is None:
            raise ValueError(
                "level_coordinates are required for normalization by level"
            )
        try:
            bounds = [
                level_coordinates[level] for level in level_range_for_normalization
            ]
        except KeyError as exc:
            raise ValueError(f"Unknown normalization level: {exc.args[0]}") from exc

        if max(bounds) < image_low or min(bounds) > image_high:
            reference_bounds = None
        else:
            indices = sorted(int(np.argmin(np.abs(positions - p))) for p in bounds)
            reference_bounds = (indices[0], indices[1] + 1)
    else:
        reference_bounds = (0, len(z_position))

    reference_mask = np.zeros(len(positions), dtype=bool)
    if reference_bounds is not None:
        start, stop = reference_bounds
        reference_mask[start:stop] = nonempty[start:stop]
    medians = [
        float(np.median(np.asarray(values)[reference_mask]))
        if reference_mask.any()
        else None
        for values in (area, lr, ap)
    ]
    median_area, median_lr, median_ap = medians

    def relative(value: float, median: float | None) -> float | None:
        return value / median if median is not None and median > 0 else None

    per_level_metrics: dict[str, SpinalCanalLevelMetrics] | None = None

    # Calculate per level metrics
    if level_coordinates is not None:
        per_level_metrics = {}
        sorted_levels = sorted(level_coordinates.items(), key=lambda item: item[1])

        mean_level_spacing = (
            float(np.mean(np.diff([position for _, position in sorted_levels])))
            if len(sorted_levels) > 1
            else None
        )

        segmented_positions = positions[nonempty]
        included_centers = []

        if len(segmented_positions) > 0:
            segment_low = float(segmented_positions.min()) - half_slice
            segment_high = float(segmented_positions.max()) + half_slice

            included_centers = [
                name
                for name, position in sorted_levels
                if segment_low <= position <= segment_high
            ]

        included_names = set(included_centers)
        for i, (level_label, level_position) in enumerate(sorted_levels):
            if level_label not in included_names:
                continue

            if mean_level_spacing is None:
                start_position, stop_position = image_low, image_high
            else:
                start_position = (
                    level_position - mean_level_spacing / 2
                    if i == 0
                    else (level_position + sorted_levels[i - 1][1]) / 2
                )
                stop_position = (
                    level_position + mean_level_spacing / 2
                    if i == len(sorted_levels) - 1
                    else (level_position + sorted_levels[i + 1][1]) / 2
                )
            # Trim only the outer ends of the first and last included levels.
            # When there is one included level, both ends are trimmed.
            is_first_level = level_label == included_centers[0]
            is_last_level = level_label == included_centers[-1]

            if extreme_level_trim and (is_first_level or is_last_level):
                trim = (stop_position - start_position) * extreme_level_trim
                if is_first_level:
                    start_position += trim
                if is_last_level:
                    stop_position -= trim
                if (is_first_level and start_position >= level_position) or (
                    is_last_level and stop_position <= level_position
                ):
                    continue

            # Adjacent included levels share a boundary; assign it to the
            # higher level. The last included level also keeps its outer edge.
            upper_bound = (
                positions <= stop_position
                if is_last_level
                else positions < stop_position
            )
            level_mask = nonempty & (positions >= start_position) & upper_bound
            if not level_mask.any():
                continue

            min_area, min_lr, min_ap = (
                float(np.min(np.asarray(values)[level_mask]))
                for values in (area, lr, ap)
            )
            per_level_metrics[level_label] = SpinalCanalLevelMetrics(
                min_area=min_area,
                min_rel_area=relative(min_area, median_area),
                min_lr=min_lr,
                min_lr_rel=relative(min_lr, median_lr),
                min_ap=min_ap,
                min_ap_rel=relative(min_ap, median_ap),
            )

    return SpinalCanalMetrics(
        z_position=z_position,
        area=area,
        convex_area=convex_area,
        solidity=solidity,
        lr=lr,
        ap=ap,
        eccentricity=eccentricity,
        level_coordinates=level_coordinates,
        per_level_metrics=per_level_metrics,
    )
