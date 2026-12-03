from pathlib import Path

import pytest
from ome_zarr_converters_tools import ConverterOptions, MosaicGrouping, PerFovGrouping
from ome_zarr_converters_tools.pipelines._filters import FovNameFilter

from faim_fractal_converters.convert_visiview_companion_init_task import (
    SanitizingOptions,
    convert_visiview_companion_init_task,
)


@pytest.fixture
def companion_ome_file():
    return (
        Path(__file__).parent.parent
        / "data"
        / "20260624_4pos_2simCh_3planes_5timepoints"
        / "20260624_4pos_2simch_3planes_5time_1.companion.ome"
    )


@pytest.mark.parametrize(
    "grouping, num_images",
    [
        (PerFovGrouping(), 4),
        (MosaicGrouping(), 1),
    ],
)
def test_convert_visiview_init_task(companion_ome_file, grouping, num_images):
    parallelization_list = convert_visiview_companion_init_task(
        zarr_dir="/tmp/test_visiview.zarr",
        input_options={
            "mode": "list",
            "file_list": [str(companion_ome_file)],
        },
        sanitizing_options=SanitizingOptions(
            channel_mapping={0: "Conf488Brightfield", 1: "ConfBrightfield488"},
        ),
        converter_options=ConverterOptions(
            grouping=grouping,
        ),
    )
    assert parallelization_list is not None
    assert len(parallelization_list["parallelization_list"]) == num_images


def test_convert_visiview_init_task_partial(companion_ome_file):
    parallelization_list = convert_visiview_companion_init_task(
        zarr_dir="/tmp/test_visiview.zarr",
        input_options={
            "mode": "list",
            "file_list": [str(companion_ome_file)],
        },
        sanitizing_options=SanitizingOptions(
            channel_mapping={1: "ConfBrightfield488"},
        ),
        converter_options=ConverterOptions(
            grouping=PerFovGrouping(),
        ),
        filters=[
            FovNameFilter(
                regex="s[24]",
            )
        ],
    )
    assert parallelization_list is not None
    assert len(parallelization_list["parallelization_list"]) == 2
