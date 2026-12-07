import json
from pathlib import Path

from fileformats.application import Json
from fileformats.medimage import NiftiGz
from pydra.compose import python

from spinemira.core.io import load_label_map
from spinemira.core.analysis.canal import calc_spinal_canal_metrics_longitudinal_axis


@python.define(outputs=["json"])
def calc_spinal_canal_metrics(
    label_map: NiftiGz,
    canal_label: int | list[int] | None,
    level_coordinates: dict[str, float] | None = None,
    extreme_level_trim: float = 0.0,
) -> Json:
    label_map_sitk = load_label_map(label_map.fspath)

    metrics = calc_spinal_canal_metrics_longitudinal_axis(
        label_map_sitk,
        canal_label=canal_label,
        level_coordinates=level_coordinates,
        extreme_level_trim=extreme_level_trim,
    )

    result_file = Path.cwd() / "spinal_canal_metrics.json"
    result_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return Json(result_file)
