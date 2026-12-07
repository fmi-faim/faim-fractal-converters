from pathlib import Path

import pytest
from ome_zarr_converters_tools import ConverterOptions, PerFovGrouping

from faim_fractal_converters.convert_visiview_compressed_tif_init_task import (
    convert_visiview_compressed_tif_init_task,
)


@pytest.fixture
def nd_file():
    return (
        Path(__file__).parent.parent
        / "data"
        / "legacy_compressed_tif"
        / "test_1.nd.backup"
    )


def test_convert_visiview_compressed_tif_init_task(nd_file):
    parallelization_list = convert_visiview_compressed_tif_init_task(
        zarr_dir="/tmp/test_visiview_nd.zarr",
        input_options={
            "mode": "list",
            "file_list": [str(nd_file)],
        },
        pixel_size=0.65,
        converter_options=ConverterOptions(
            grouping=PerFovGrouping(),
        ),
    )

    assert parallelization_list is not None
    assert len(parallelization_list["parallelization_list"]) == 2
