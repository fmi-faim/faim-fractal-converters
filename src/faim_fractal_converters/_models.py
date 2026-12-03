from typing import Annotated, Literal

from ome_zarr_converters_tools import (
    ConverterOptions,
    PerFovGrouping,
)
from pydantic import BaseModel, Field

DefaultConverterOptions = ConverterOptions(
    grouping=PerFovGrouping(),
)


class FolderLoading(BaseModel):
    """Load files from folder."""

    mode: Literal["folder"] = "folder"
    folder_path: str
    glob_pattern: str


class ListLoading(BaseModel):
    """Load a list of specified files."""

    mode: Literal["list"] = "list"
    file_list: list[str]


Loading = Annotated[
    FolderLoading | ListLoading,
    Field(discriminator="mode"),
]
