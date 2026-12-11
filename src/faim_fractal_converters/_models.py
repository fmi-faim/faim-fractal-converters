from typing import Annotated, Literal

from ome_zarr_converters_tools import (
    ConverterOptions,
    FovBasedChunking,
    NamedLevels,
    OmeZarrOptions,
    PerFovGrouping,
    UserFacingModel,
)
from pydantic import Field

DefaultConverterOptions = ConverterOptions(
    grouping=PerFovGrouping(),
    omezarr_options=OmeZarrOptions(
        levels=NamedLevels(level_names=["scale0", "scale1", "scale2", "scale3"]),
        chunks=FovBasedChunking(
            z_chunk=32,
            t_chunk=16,
        ),
    ),
)


class FolderLoading(UserFacingModel):
    """Load files from folder."""

    mode: Literal["folder"] = "folder"
    folder_path: str
    glob_pattern: str


class ListLoading(UserFacingModel):
    """Load a list of specified files."""

    mode: Literal["list"] = "list"
    file_list: list[str]


Loading = Annotated[
    FolderLoading | ListLoading,
    Field(discriminator="mode"),
]
