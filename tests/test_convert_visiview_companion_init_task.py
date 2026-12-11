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


@pytest.mark.parametrize(
    "skip_z, expected_length_z, expected_start_z_offset",
    [
        (0, 3.0, 0.0),  # No skipping: all 3 z-planes, start_z unchanged
        (1, 2.0, 1.0),  # Skip first plane: 2 planes, start_z shifted by z_spacing
    ],
)
def test_convert_visiview_init_task_skip_first_z_slices(
    companion_ome_file, skip_z, expected_length_z, expected_start_z_offset
):
    """Test that skip_first_z_slices correctly adjusts z-coordinates.

    The test data has 3 z-planes with z_spacing=1.0 and first plane at z=74.0.
    When skip_first_z_slices=0: all 3 planes are kept, start_z=74.0, length_z=3.0
    When skip_first_z_slices=1: 2 planes are kept, start_z=75.0, length_z=2.0
    """
    import json

    parallelization_list = convert_visiview_companion_init_task(
        zarr_dir="/tmp/test_visiview.zarr",
        input_options={
            "mode": "list",
            "file_list": [str(companion_ome_file)],
        },
        skip_first_z_slices=skip_z,
        sanitizing_options=SanitizingOptions(
            channel_mapping={0: "Conf488Brightfield", 1: "ConfBrightfield488"},
        ),
        converter_options=ConverterOptions(
            grouping=PerFovGrouping(),
        ),
    )

    assert parallelization_list is not None
    # With PerFovGrouping, we expect 4 images (one per FOV s1-s4)
    images = parallelization_list["parallelization_list"]
    assert len(images) == 4

    # Check the first image's z-extent
    first_image = images[0]
    assert "init_args" in first_image, "Image should have init_args"
    assert "tiled_image_json_str" in first_image["init_args"]

    # Parse the tiled image JSON to get the regions with z-coordinates
    tiled_image_json = json.loads(first_image["init_args"]["tiled_image_json_str"])
    regions = tiled_image_json.get("regions", [])
    assert len(regions) > 0, "Should have at least one region"

    # Check the first region's z-extent
    first_region = regions[0]
    roi = first_region.get("roi", {})
    slices = roi.get("slices", [])

    # Find the z slice
    z_slice = next((s for s in slices if s["axis_name"] == "z"), None)
    assert z_slice is not None, "Should have a z slice"

    # Verify z-coordinates
    assert z_slice["length"] == expected_length_z, (
        f"Expected length_z={expected_length_z}, got {z_slice['length']}"
    )
    expected_start_z = 74.0 + expected_start_z_offset
    assert z_slice["start"] == pytest.approx(expected_start_z), (
        f"Expected start_z={expected_start_z}, got {z_slice['start']}"
    )

    # Also verify skip_z parameter is correctly set in image_loader
    image_loader = first_region.get("image_loader", {})
    assert image_loader.get("skip_z") == skip_z, (
        f"Expected skip_z={skip_z}, got {image_loader.get('skip_z')}"
    )
