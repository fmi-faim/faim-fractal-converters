from pathlib import Path
from typing import Any

from loguru import logger
from metamorph_mda_parser.nd import ImageFile, NdInfo
from ome_zarr_converters_tools import (
    AcquisitionDetails,
    ChannelInfo,
    ConverterOptions,
    DefaultImageLoader,
    ImplementedFilters,
    OverwriteMode,
    SingleImage,
    Tile,
    setup_images_for_conversion,
    tiles_aggregation_pipeline,
)
from pydantic import validate_call
from tifffile import TiffFile

from faim_fractal_converters._models import DefaultConverterOptions, Loading


def _generate_channel_info_list(nd_info):
    return [
        ChannelInfo(
            channel_label=wave_name,
            wavelength_id=None,
            color=None,
        )
        for wave_name in nd_info.wave_names
    ]


def _get_xy_pixel_size(tile: ImageFile) -> float:
    with TiffFile(tile.path) as stk:
        return stk.stk_metadata["XCalibration"]


def tile_list_from_single_nd(
    nd_path: Path,
    pixel_size: float,
) -> list[Tile]:
    nd_info = NdInfo.from_path(
        nd_path, fix_decimal_comma=True, remove_suffix=".nd.backup"
    )
    tile_files = nd_info.get_tiles()
    tiles: list[Tile] = []
    logger.info(f"The file ({nd_path.name}) defines {len(tile_files)} images...")

    collection = SingleImage(image_path=nd_path.name.removesuffix(".nd.backup"))
    # TODO get pixel size from compressed tif?
    acquisition_details = AcquisitionDetails(
        start_t_space="pixel",
        xy_pixel_size=pixel_size or None,
        z_spacing=nd_info.z_step_size,
        channels=_generate_channel_info_list(nd_info),
    )

    for tile_file in tile_files:
        compressed_tif_path = tile_file.path.with_suffix(".tif")
        position_index = tile_file.position
        if not compressed_tif_path.exists():
            logger.info(f"Skipping missing tile: {compressed_tif_path}")
            continue
        with TiffFile(compressed_tif_path) as tif:
            shape = tif.pages[0].shape
        tiles.append(
            Tile(
                fov_name=f"s{position_index}",
                start_x=position_index * shape[-1] * pixel_size,
                start_y=0.0,
                start_z=0,
                start_c=tile_file.channel,
                start_t=tile_file.time,
                length_x=shape[1],
                length_y=shape[0],
                length_z=nd_info.n_z_steps,
                length_c=1,
                length_t=1,
                attributes={},
                collection=collection,
                image_loader=DefaultImageLoader(
                    file_path=compressed_tif_path.as_posix(),
                ),
                acquisition_details=acquisition_details,
            )
        )

    return tiles


@validate_call
def convert_visiview_compressed_tif_init_task(
    *,
    zarr_dir: str,
    input_options: Loading,
    pixel_size: float,
    converter_options: ConverterOptions = DefaultConverterOptions,
    filters: list[ImplementedFilters] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Initialization task for legacy converted .nd.backup and compressed .tif files."""
    converter_options = ConverterOptions.model_validate(converter_options)

    if input_options.mode == "folder":
        input_folder_path = Path(input_options.folder_path)
        if not input_folder_path.exists():
            raise FileNotFoundError(f"Input folder not found: {input_folder_path}")
        nd_file_list = sorted(input_folder_path.glob(input_options.glob_pattern))
    else:
        nd_file_list = [Path(file_path) for file_path in input_options.file_list]

    if not nd_file_list:
        raise ValueError(
            f"No matching files found in {input_folder_path} "
            f"with pattern {input_options.glob_pattern}"
            if input_options.mode == "folder"
            else "No input files provided in the list"
        )

    for nd_file_path in nd_file_list:
        if not nd_file_path.exists():
            raise FileNotFoundError(f"ND file not found: {nd_file_path}")

    tiles = []
    for nd_file_path in nd_file_list:
        logger.info(f"Generating tile list for {nd_file_path.name}")
        tiles.extend(
            tile_list_from_single_nd(
                nd_path=nd_file_path,
                pixel_size=pixel_size,
            )
        )

    logger.info(f"Aggregating {len(tiles)} tiles ...")
    tiled_images = tiles_aggregation_pipeline(
        tiles=tiles,
        converter_options=converter_options,
        filters=filters,
    )

    parallelization_list = setup_images_for_conversion(
        tiled_images=tiled_images,
        zarr_dir=zarr_dir,
        converter_options=converter_options,
        collection_type="SingleImage",
        overwrite_mode=OverwriteMode.OVERWRITE,
    )

    return {"parallelization_list": parallelization_list}


if __name__ == "__main__":
    from fractal_task_tools.task_wrapper import run_fractal_task

    run_fractal_task(
        task_function=convert_visiview_compressed_tif_init_task,
        skip_logging_configuration=True,
    )
