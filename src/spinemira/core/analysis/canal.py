from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import SimpleITK as sitk

from spinemira.core.segmentation.utils import get_convex_mask


@dataclass
class SpinalCanalMetrics(TypedDict):
    z_position: list[float]
    area: list[float]
    convex_area: list[float]
    solidity: list[float | None]
    lr: list[float]
    ap: list[float]
    eccentricity: list[tuple[float, float]]


def calc_spinal_canal_metrics_longitudinal_axis(
    mask: sitk.Image, canal_label: int | list[int] | None = None
) -> SpinalCanalMetrics:
    """Calculate per-slice canal metrics after orienting the image to LPS.

    Widths are the extents of the segmented voxel footprints projected onto
    the physical LPS left-right and anterior-posterior axes, including voxel
    boundaries. Area is measured in the image slice plane. For oblique images,
    slices remain oblique and z_position is the physical z coordinate at the
    slice's (0, 0) index; the image is not resampled to axial planes.

    canal_label selects one or more labels. If None, all positive voxels are
    included. Empty slices have zero area, widths and ellipsoid diameters, and undefined solidity
    (None). Ellipsoid diameters are the two principal-axis diameters in the
    slice plane, in the order returned by SimpleITK.
    """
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
    eccentricity: list[tuple[float, float]] = []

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

            try:
                z_eccentricity = np.sqrt(
                    1 - (z_ellipsoid_diameter[0] ** 2) / (z_ellipsoid_diameter[1] ** 2)
                )
            except ZeroDivisionError:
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

    return SpinalCanalMetrics(
        z_position=z_position,
        area=area,
        convex_area=convex_area,
        solidity=solidity,
        lr=lr,
        ap=ap,
        eccentricity=eccentricity,
    )
