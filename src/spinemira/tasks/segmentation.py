import json
import shutil
from pathlib import Path

import SimpleITK as sitk
from fileformats.core import FileSet
from fileformats.medimage import NiftiGz, NiftiGzX
import numpy as np
from pydra.compose import python

from spinemira.core.segmentation import segmentation as core_segmentation
from spinemira.core.segmentation import utils as core_utils
from spinemira.core.segmentation.labels import TotalSpineSegLabels
from spinemira.core.segmentation.segmentation import (
    is_muscle_map_segment_available as is_muscle_map_segment_available,
    is_sct_deepseg_available as is_sct_deepseg_available,
    is_totalspineseg_available as is_totalspineseg_available,
)
from spinemira.io.mids import get_stem, resolve_derivative


@python.define(outputs=["file"])
def split_label_along_principal_axis(
    label_map: NiftiGz,
    n_parts: int,
    target_direction: tuple[int, int, int],
    plane_normal: tuple[int, int, int],
) -> NiftiGz:
    """
    Split the non-zero region of a 3D label map into n equal-length parts along the principal inertia axis closest to target_direction.

    This function is a Pydra task wrapper for the core function `split_label_along_principal_axis`
    from `spinemira.core.segmentation.utils`. It splits a label map into multiple parts along the principal
    inertia axis that best aligns with the target direction.

    Parameters
    ----------
    label_map : NiftiGz
        Input label map file (NIfTI format, gzipped). All non-zero voxels are treated as one region.
    n_parts : int
        Number of sections to split the label map into.
    target_direction : tuple[int, int, int]
        Direction in physical SimpleITK coordinates, i.e. (x, y, z).

        For a standard LPS-oriented SimpleITK image:
            Left -> Right      = [-1,  0,  0]
            Right -> Left      = [ 1,  0,  0]
            Posterior -> Anterior = [0, -1,  0]
            Anterior -> Posterior = [0,  1,  0]
            Inferior -> Superior = [0,  0,  1]
            Superior -> Inferior = [0,  0, -1]
    plane_normal : tuple[int, int, int]
        Vector (3,) defining the normal of a plane in physical SimpleITK coordinates, i.e. (x, y, z).
        If specified, then the principal axis to perform the split along will be calculated in the plane.

    Returns
    -------
    NiftiGz
        Label map file with the divided segmentation (NIfTI format, gzipped).
        Integer image with:
            0 = background
            1 ... n_parts = sections

    See Also
    --------
    spinemira.core.segmentation.utils.split_label_along_principal_axis : Core implementation
    """

    # Load label map
    label_map_sitk = sitk.ReadImage(label_map.fspath)

    # Split label map
    splitted_sitk, _ = core_utils.split_label_along_principal_axis(
        label_map=label_map_sitk,
        n_parts=n_parts,
        target_direction=target_direction,
        plane_normal=plane_normal,
    )

    # Save result
    output_path = Path.cwd() / "label_map_splitted.nii.gz"
    sitk.WriteImage(splitted_sitk, output_path)

    return NiftiGz(output_path)


@python.define(outputs=["label_map"])
def run_totalspineseg(
    image: list[NiftiGz] | NiftiGz,
    data_dir: Path,
    device: str = "cpu",
    localizer: list[NiftiGz] | NiftiGz | None = None,
    iso: bool = False,
    no_stalling: bool = False,
    max_workers: int | None = None,
    max_workers_nnunet: int | None = None,
    quiet: bool = False,
    executable: str = "totalspineseg",
    output_label_map: Path | list[Path] | None = None,
    overwrite: bool = False,
) -> list[NiftiGzX] | NiftiGzX:
    """Segment images and return label maps with JSON sidecars.

    Existing published maps and sidecars are reused unless ``overwrite``
    is set. A list is processed in one TotalSpineSeg invocation.

    Parameters
    ----------
    image : NiftiGz or list of NiftiGz
        Image or images to segment. List input filenames must be unique.
    data_dir : Path
        Directory containing TotalSpineSeg model data.
    device : str, optional
        Inference device, by default "cpu".
    localizer : NiftiGz or list of NiftiGz or None, optional
        Aligned localizer segmentation or segmentations matching the input
        shape and order, by default None.
    iso : bool, optional
        Keep the isotropic model output instead of resampling it to the input,
        by default False.
    no_stalling : bool, optional
        Pass ``--no-stalling`` to TotalSpineSeg, by default False.
    max_workers : int or None, optional
        Maximum number of parallel processing workers, by default None.
    max_workers_nnunet : int or None, optional
        Maximum number of nnUNet workers, by default None.
    quiet : bool, optional
        Suppress TotalSpineSeg output, by default False.
    executable : str, optional
        TotalSpineSeg executable or path, by default "totalspineseg". The
        default uses ``TOTALSPINESEG_EXECUTABLE`` when it is set.
    output_label_map : Path or list of Path or None, optional
        Output destination or destinations matching the input shape and
        order. If None, outputs are stored in the task directory.
    overwrite : bool, optional
        Replace existing output maps and sidecars, by default False.

    Returns
    -------
    NiftiGzX or list of NiftiGzX
        Label maps and JSON sidecars, matching the input shape and order.

    Raises
    ------
    ValueError
        If input, localizer, and output shapes or lengths do not match, or
        list input filenames are repeated.
    subprocess.CalledProcessError
        If a TotalSpineSeg invocation fails.
    FileNotFoundError
        If an expected label map is missing.
    """
    is_list = isinstance(image, list)
    images = image if isinstance(image, list) else [image]
    localizers = (
        localizer
        if isinstance(localizer, list)
        else ([localizer] if localizer is not None else None)
    )

    destinations = (
        output_label_map
        if isinstance(output_label_map, list)
        else ([output_label_map] if output_label_map is not None else None)
    )

    def nifti_path(value):
        if isinstance(value, Path):
            return value
        return next(path for path in value.fspaths if str(path).endswith(".nii.gz"))

    pending = list(range(len(images)))
    if destinations is not None and not overwrite:
        pending = [
            i
            for i in pending
            if not (
                Path(destinations[i]).is_file()
                and Path(destinations[i])
                .with_name(get_stem(destinations[i]) + ".json")
                .is_file()
            )
        ]
    paths = [nifti_path(images[i]) for i in pending]
    loc_paths = (
        [nifti_path(localizers[i]) for i in pending] if localizers is not None else None
    )

    core_images = paths if is_list else (paths[0] if paths else [])
    core_localizers = loc_paths if is_list else (loc_paths[0] if loc_paths else None)

    label_map = core_segmentation.run_totalspineseg(
        image=core_images,
        data_dir=data_dir,
        device=device,
        localizer=core_localizers,
        iso=iso,
        no_stalling=no_stalling,
        max_workers=max_workers,
        max_workers_nnunet=max_workers_nnunet,
        quiet=quiet,
        executable=executable,
    )
    generated = label_map if isinstance(label_map, list) else [label_map]

    if destinations is None:
        destinations = generated
    else:
        for i, source in zip(pending, generated, strict=True):
            dest = Path(destinations[i])
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)

    metadata = label_metadata("TotalSpineSeg", TotalSpineSegLabels)
    results = []
    pending_set = set(pending)
    for i, destination in enumerate(destinations):
        path = Path(destination)
        sidecar = path.with_name(get_stem(path) + ".json")
        if i in pending_set:
            values = sorted(
                int(value)
                for value in np.unique(
                    sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
                )
                if value != 0
            )
            sidecar.write_text(
                json.dumps(
                    {
                        "Labels": {
                            str(value): metadata.get(value, []) for value in values
                        }
                    },
                    indent=2,
                )
                + "\n"
            )
        results.append(NiftiGzX(path, sidecar))
    return results if is_list else results[0]


@python.define(outputs=["label_map"])
def run_muscle_map(
    image: NiftiGz,
    region: str = "wholebody",
    model: str | None = None,
    model_version: str | None = None,
    use_gpu: bool = True,
    overlap: int = 90,
    chunk_size: int | str = "auto",
    suffix: str = "dseg",
    executable: str = "mm_segment",
) -> NiftiGz:
    """Run MuscleMap segmentation on a single image.

    Parameters
    ----------
    image : NiftiGz
        Input image file to segment.
    region : str, optional
        Anatomical region: wholebody, abdomen, pelvis, thigh, or leg.
        Defaults to wholebody.
    model : str | None, optional
        Alternative model to use. Defaults to the CLI's model selection.
    model_version : str | None, optional
        Model version, e.g. "1.3". None selects the latest available version.
    use_gpu : bool, optional
        Whether to use a GPU if available. Defaults to True.
    overlap : int, optional
        Percent spatial overlap during sliding window inference. Defaults to 90.
    chunk_size : int | str, optional
        Axial slices per chunk, or "auto" to size from available memory.
    suffix : str, optional
        Output filename suffix without a leading underscore. Defaults to dseg.
    executable : str, optional
        Executable name or path. The default uses MUSCLEMAP_EXECUTABLE
        when set, otherwise "mm_segment" on PATH.

    Returns
    -------
    NiftiGz
        Segmentation label map in the task's working directory.

    Raises
    ------
    subprocess.CalledProcessError
        If MuscleMap exits with a non-zero status.
    FileNotFoundError
        If MuscleMap does not generate the expected label map.
    """
    label_map = core_segmentation.run_muscle_map(
        image=Path(image.fspath),
        region=region,
        model=model,
        model_version=model_version,
        use_gpu=use_gpu,
        overlap=overlap,
        chunk_size=chunk_size,
        suffix=suffix,
        executable=executable,
    )
    return NiftiGz(label_map)


@python.define(outputs=["file"])
def attach_sidecar_data(
    label_map: NiftiGz, labels: dict[int, list[dict[str, str]]]
) -> NiftiGzX:
    values = sorted(
        int(v)
        for v in np.unique(sitk.GetArrayFromImage(sitk.ReadImage(str(label_map))))
        if v != 0
    )
    sidecar_labels = {str(value): labels.get(value, []) for value in values}
    sidecar = Path.cwd() / "dseg.json"
    sidecar.write_text(json.dumps({"Labels": sidecar_labels}, indent=2) + "\n")
    return NiftiGzX(label_map.fspath, sidecar)


@python.define(outputs=["label_maps"])
def _resolve_output_paths(
    files: list[FileSet],
    derivative_folder: Path,
) -> list[Path]:
    """Resolve destinations together to preserve paths for identical images.

    FileSet hashes are based on contents, so resolving each file in a separate
    cached task can reuse another subject's destination for identical images.
    """
    label_maps = []
    for file in files:
        images = [path for path in file.fspaths if NiftiGz.matches(path)]
        if len(images) != 1:
            raise ValueError(f"Expected one NIfTI image in {file}, found {len(images)}")
        label_maps.append(
            resolve_derivative(
                original=images[0],
                derivative_folder=derivative_folder,
                suffix="dseg",
            )
        )
    return label_maps


def label_metadata(source, enum):
    """Build sidecar label metadata for a segmentation tool."""
    return {member.value: [{"source": source, "name": member.name}] for member in enum}


@python.define(outputs=["label_map"])
def run_sct_deepseg(
    image: NiftiGz,
    model: str = "sc_canal_t2",
    executable: str = "sct_deepseg",
) -> NiftiGz:
    """Run an installed SCT deepseg model producing one NIfTI segmentation."""
    return NiftiGz(
        core_segmentation.run_sct_deepseg(
            image=Path(image.fspath),
            model=model,
            executable=executable,
        )
    )
