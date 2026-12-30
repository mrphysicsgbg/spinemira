from importlib.metadata import version
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from fileformats.generic import File
from fileformats.medimage import NiftiGz, NiftiGzX
from pydra.compose import python, workflow
import spinemira
from spinemira.tasks.mids import (
    index,
    initialize_derivative,
    query_mids,
)
from spinemira.tasks.segmentation import (
    _resolve_output_paths,
)


from spinemira.core.segmentation.labels import TotalSpineSegLabels
from spinemira.io.mids import Layout, resolve_derivative
from spinemira.tasks.segmentation import is_totalspineseg_available, run_totalspineseg
from spinemira.tasks.utils import split_batches

logger = logging.getLogger(__name__)


@python.define(
    outputs=[
        "sagittal",
        "axial",
        "sources",
        "sagittal_labels",
        "axial_labels",
    ]
)
def select_related_images(
    dataset_root: Path,
    mids_index: File,
    image_query: str,
    sagittal_query: str,
    axial_query: str,
    derivative: Path,
):
    """Select sagittal and axial images and group them by subject.

    Parameters
    ----------
    dataset_root : Path
        Root of the dataset.
    mids_index : File
        Saved MIDS index.
    image_query : str
        Query selecting images to consider.
    sagittal_query : str
        Query selecting sagittal images from the selected images.
    axial_query : str
        Query selecting axial images from the selected images.
    derivative : Path
        Root of the output derivative.

    Returns
    -------
    tuple of list of list of Path
        Subject-grouped sagittal images, axial images, sagittal sources for
        each axial image, sagittal output paths, and axial output paths.

    Raises
    ------
    ValueError
        If the sagittal and axial queries select the same image.
    """
    layout = Layout(dataset_root, include_derivatives=True)
    layout.load_index(Path(mids_index))
    selected = layout.query(image_query)
    selected = selected[~selected["is_sidecar"]]
    sagittal = selected.query(sagittal_query)
    axial = selected.query(axial_query)
    if set(sagittal.path) & set(axial.path):
        raise ValueError("Sagittal and axial queries must select different images")

    groups: dict[str, dict[str, list[Path]]] = {}
    for _, row in sagittal.iterrows():
        group = groups.setdefault(row["sub"], {"sag": [], "ax": [], "sources": []})
        group["sag"].append(Path(row["path"]))
    for _, row in axial.iterrows():
        candidates = sagittal[sagittal["sub"].eq(row["sub"])]
        if "ses" in selected.columns:
            candidates = candidates[
                candidates["ses"].isna()
                if pd.isna(row.get("ses"))
                else candidates["ses"].eq(row["ses"])
            ]
        if "suffix" in candidates.columns and pd.notna(row.get("suffix")):
            same_weight = candidates[candidates["suffix"].eq(row["suffix"])]
            if not same_weight.empty:
                candidates = same_weight
        if len(candidates) != 1:
            logger.warning(
                "Skipping %s: expected one sagittal image after weight matching, found %d",
                row["path"],
                len(candidates),
            )
            continue
        group = groups[row["sub"]]
        group["ax"].append(Path(row["path"]))
        group["sources"].append(Path(candidates.iloc[0]["path"]))

    def dest(paths, suffix):
        return [
            resolve_derivative(p, derivative_folder=derivative, suffix=suffix)
            for p in paths
        ]

    return (
        [group["sag"] for group in groups.values()],
        [group["ax"] for group in groups.values()],
        [group["sources"] for group in groups.values()],
        [dest(group["sag"], "dseg") for group in groups.values()],
        [dest(group["ax"], "dseg") for group in groups.values()],
    )


@python.define(outputs=["localizers"])
def select_localizers(
    sagittal: list[Path], labels: list[NiftiGz], sources: list[Path]
) -> list[NiftiGz]:
    """Match each axial source image to its sagittal segmentation.

    Parameters
    ----------
    sagittal : list of Path
        Sagittal image paths.
    labels : list of NiftiGz
        Segmentations corresponding to the sagittal images.
    sources : list of Path
        Sagittal source image for each axial image.

    Returns
    -------
    list of NiftiGz
        Localizer segmentations in axial image order.

    Raises
    ------
    RuntimeError
        If a sagittal segmentation is missing.
    """
    if len(sagittal) != len(labels) or any(label is None for label in labels):
        raise RuntimeError("Sagittal segmentation failed")
    mapping = dict(zip(sagittal, labels, strict=True))
    return [mapping[source] for source in sources]


@python.define(outputs=["label_map"])
def totalspineseg_localizer(label_map: NiftiGz) -> NiftiGz:
    """Keep only TotalSpineSeg labels in a localizer segmentation.

    Parameters
    ----------
    label_map : NiftiGz
        Segmentation used as a localizer.

    Returns
    -------
    NiftiGz
        Segmentation with other labels set to zero.
    """
    image = sitk.ReadImage(str(label_map))
    values = sitk.GetArrayFromImage(image)
    values[~np.isin(values, [member.value for member in TotalSpineSegLabels])] = 0
    filtered = sitk.GetImageFromArray(values)
    filtered.CopyInformation(image)
    path = Path.cwd() / "totalspineseg_localizer.nii.gz"
    sitk.WriteImage(filtered, str(path))
    return NiftiGz(path)


@python.define(outputs=["label_maps"])
def combine_results(
    sagittal_labels: list[NiftiGzX],
    axial_labels: list[NiftiGzX],
):
    """Combine sagittal and axial segmentation results.

    Parameters
    ----------
    sagittal_labels : list of NiftiGzX
        Sagittal segmentations and their sidecars.
    axial_labels : list of NiftiGzX
        Axial segmentations and their sidecars.

    Returns
    -------
    list of NiftiGzX
        Sagittal results followed by axial results.
    """
    return sagittal_labels + axial_labels


@python.define(outputs=["label_maps"])
def flatten_results(groups: list[list[NiftiGzX]]) -> list[NiftiGzX]:
    """Flatten subject-grouped segmentation results.

    Parameters
    ----------
    groups : list of list of NiftiGzX
        Segmentation results grouped by subject.

    Returns
    -------
    list of NiftiGzX
        Segmentation results in group order.
    """
    return [label for group in groups for label in group]


@workflow.define(outputs=["label_map"])
def totalspineseg_workflow(
    image: list[NiftiGz] | NiftiGz,
    output_label_map: Path | list[Path],
    data_dir: Path,
    device: str = "cpu",
    executable: str = "totalspineseg",
    quiet: bool = False,
    overwrite: bool = False,
    localizer: list[NiftiGz] | NiftiGz | None = None,
    no_stalling: bool = True,
):
    """Segment one image or a list and publish label maps with sidecars.

    Parameters
    ----------
    image : NiftiGz or list of NiftiGz
        Image or images to segment. List input filenames must be unique.
    output_label_map : Path or list of Path
        Destination or destinations corresponding to the input images.
    data_dir : Path
        Directory containing TotalSpineSeg model data.
    device : str, optional
        Inference device, by default "cpu".
    executable : str, optional
        TotalSpineSeg executable or path, by default "totalspineseg".
    quiet : bool, optional
        Suppress TotalSpineSeg output, by default False.
    overwrite : bool, optional
        Replace existing outputs, by default False.
    localizer : NiftiGz or list of NiftiGz or None, optional
        Aligned localizer segmentation or segmentations, by default None.
    no_stalling : bool, optional
        Pass ``--no-stalling`` to TotalSpineSeg, by default True.

    Returns
    -------
    NiftiGzX or list of NiftiGzX
        Published segmentations and sidecars, matching the input shape.
    """
    segmented = workflow.add(
        run_totalspineseg(
            image=image,
            output_label_map=output_label_map,
            data_dir=data_dir,
            device=device,
            executable=executable,
            quiet=quiet,
            overwrite=overwrite,
            localizer=localizer,
            no_stalling=no_stalling,
        ),
        name="run_segmentation",
    )
    return segmented.label_map


@workflow.define(outputs=["label_map"])
def totalspineseglocalizer_workflow(
    sagittal: list[Path],
    axial: list[Path],
    sources: list[Path],
    sagittal_labels: list[Path],
    axial_labels: list[Path],
    data_dir: Path,
    device: str = "cpu",
    executable: str = "totalspineseg",
    quiet: bool = False,
    overwrite: bool = False,
    no_stalling: bool = True,
    batch_size: int = 1,
):
    """Segment sagittal scans first and use them to localize axial scans.

    Parameters
    ----------
    sagittal : list of Path
        Sagittal image paths.
    axial : list of Path
        Axial image paths.
    sources : list of Path
        Sagittal source image for each axial image.
    sagittal_labels : list of Path
        Output paths for sagittal segmentations.
    axial_labels : list of Path
        Output paths for axial segmentations.
    data_dir : Path
        Directory containing TotalSpineSeg model data.
    device : str, optional
        Inference device, by default "cpu".
    executable : str, optional
        TotalSpineSeg executable or path, by default "totalspineseg".
    quiet : bool, optional
        Suppress TotalSpineSeg output, by default False.
    overwrite : bool, optional
        Replace existing outputs, by default False.
    no_stalling : bool, optional
        Pass ``--no-stalling`` to TotalSpineSeg, by default True.
    batch_size : int, optional
        Maximum number of images per invocation, by default 1.

    Returns
    -------
    list of NiftiGzX
        Sagittal and axial segmentations with sidecars.
    """
    options = dict(
        data_dir=data_dir,
        device=device,
        executable=executable,
        quiet=quiet,
        overwrite=overwrite,
        no_stalling=no_stalling,
    )
    sag_images = workflow.add(
        split_batches(items=sagittal, batch_size=batch_size),
        name="batch_sagittal_images",
    )
    sag_paths = workflow.add(
        split_batches(items=sagittal_labels, batch_size=batch_size),
        name="batch_sagittal_destinations",
    )
    sag_batched = workflow.add(
        totalspineseg_workflow(**options)
        .split(
            ("image", "output_label_map"),
            image=sag_images.batches,
            output_label_map=sag_paths.batches,
        )
        .combine("image"),
        name="segment_sagittal",
    )
    sag = workflow.add(
        flatten_results(groups=sag_batched.label_map), name="flatten_sagittal"
    )
    localizers = workflow.add(
        select_localizers(sagittal=sagittal, labels=sag.label_maps, sources=sources),
        name="select_localizers",
    )
    filtered = workflow.add(
        totalspineseg_localizer()
        .split("label_map", label_map=localizers.localizers)
        .combine("label_map"),
        name="filter_localizers",
    )
    ax_images = workflow.add(
        split_batches(items=axial, batch_size=batch_size), name="batch_axial_images"
    )
    ax_paths = workflow.add(
        split_batches(items=axial_labels, batch_size=batch_size),
        name="batch_axial_destinations",
    )
    ax_locs = workflow.add(
        split_batches(
            items=filtered.label_map, batch_size=batch_size, identities=axial_labels
        ),
        name="batch_axial_localizers",
    )
    ax_batched = workflow.add(
        totalspineseg_workflow(**options)
        .split(
            ("image", "output_label_map", "localizer"),
            image=ax_images.batches,
            output_label_map=ax_paths.batches,
            localizer=ax_locs.batches,
        )
        .combine("image"),
        name="segment_axial",
    )
    ax = workflow.add(
        flatten_results(groups=ax_batched.label_map), name="flatten_axial"
    )
    result = workflow.add(
        combine_results(sagittal_labels=sag.label_maps, axial_labels=ax.label_maps),
        name="combine_results",
    )
    return result.label_maps


@workflow.define(outputs=["label_map"])
def segment_dataset_workflow(
    dataset_root: Path,
    image_query: str,
    totalspineseg_data_dir: Path,
    output_derivative_name: str = "totalspineseg",
    device: str = "cpu",
    totalspineseg_executable: str = "totalspineseg",
    totalspineseg_quiet: bool = False,
    overwrite: bool = False,
    sagittal_first: bool = False,
    sagittal_query: str = '`vp` == "sag"',
    axial_query: str = '`vp` == "ax"',
    no_stalling: bool = True,
    batch_size: int = 1,
):
    """Segment a dataset, optionally using sagittal scans as axial localizers.

    Parameters
    ----------
    dataset_root : Path
        Root directory of the dataset.
    image_query : str
        Query selecting images to segment.
    totalspineseg_data_dir : Path
        Directory containing TotalSpineSeg model data.
    output_derivative_name : str, optional
        Name of the output derivative, by default "totalspineseg".
    device : str, optional
        Inference device, by default "cpu".
    totalspineseg_executable : str, optional
        TotalSpineSeg executable or path, by default "totalspineseg".
    totalspineseg_quiet : bool, optional
        Suppress TotalSpineSeg output, by default False.
    overwrite : bool, optional
        Replace existing outputs, by default False.
    sagittal_first : bool, optional
        Use sagittal segmentations as axial localizers, by default False.
    sagittal_query : str, optional
        Query selecting sagittal images, by default ``'`vp` == "sag"'``.
    axial_query : str, optional
        Query selecting axial images, by default ``'`vp` == "ax"'``.
    no_stalling : bool, optional
        Pass ``--no-stalling`` to TotalSpineSeg, by default True.
    batch_size : int, optional
        Maximum number of images per invocation, by default 1.

    Returns
    -------
    list of NiftiGzX
        Published segmentations and their sidecars.

    Raises
    ------
    FileNotFoundError
        If the TotalSpineSeg executable is unavailable.
    """
    if not is_totalspineseg_available(totalspineseg_executable):
        raise FileNotFoundError(
            f"Segmentation executable not available: {totalspineseg_executable}"
        )
    pipeline_name = "TotalSpineSeg - spinemira"
    mids = workflow.add(
        index(dataset_root=dataset_root, include_derivative=True, load_sidecars=True),
        name="index_mids",
    )
    derivative = workflow.add(
        initialize_derivative(
            dataset_root=dataset_root,
            derivative_name=output_derivative_name,
            pipeline_name=pipeline_name,
            pipeline_version=version(spinemira.__package__),
        ),
        name="initialize_derivative",
    )
    if sagittal_first:
        related = workflow.add(
            select_related_images(
                dataset_root=dataset_root,
                mids_index=mids.file,
                image_query=image_query,
                sagittal_query=sagittal_query,
                axial_query=axial_query,
                derivative=derivative.path,
            ),
            name="select_related_images",
        )
        segmented = workflow.add(
            totalspineseglocalizer_workflow(
                data_dir=totalspineseg_data_dir,
                device=device,
                executable=totalspineseg_executable,
                quiet=totalspineseg_quiet,
                overwrite=overwrite,
                no_stalling=no_stalling,
                batch_size=batch_size,
            )
            .split(
                ("sagittal", "axial", "sources", "sagittal_labels", "axial_labels"),
                sagittal=related.sagittal,
                axial=related.axial,
                sources=related.sources,
                sagittal_labels=related.sagittal_labels,
                axial_labels=related.axial_labels,
            )
            .combine("sagittal"),
            name="segment_subjects",
        )
        result = workflow.add(
            flatten_results(groups=segmented.label_map), name="flatten_results"
        )
        return result.label_maps
    images = workflow.add(
        query_mids(dataset_root=dataset_root, query=image_query, mids_index=mids.file),
        name="query_dataset",
    )
    destinations = workflow.add(
        _resolve_output_paths(files=images.files, derivative_folder=derivative.path),
        name="resolve_destinations",
    )
    image_batches = workflow.add(
        split_batches(
            items=images.files,
            batch_size=batch_size,
            identities=destinations.label_maps,
        ),
        name="batch_images",
    )
    destination_batches = workflow.add(
        split_batches(items=destinations.label_maps, batch_size=batch_size),
        name="batch_destinations",
    )
    result = workflow.add(
        totalspineseg_workflow(
            data_dir=totalspineseg_data_dir,
            device=device,
            executable=totalspineseg_executable,
            quiet=totalspineseg_quiet,
            overwrite=overwrite,
            no_stalling=no_stalling,
        )
        .split(
            ("image", "output_label_map"),
            image=image_batches.batches,
            output_label_map=destination_batches.batches,
        )
        .combine("image"),
        name="segment_images",
    )
    flattened = workflow.add(
        flatten_results(groups=result.label_map), name="flatten_batches"
    )
    return flattened.label_maps
