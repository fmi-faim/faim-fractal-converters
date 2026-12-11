"""Image loaders for cropping and transforming image data during conversion."""

from ome_zarr_converters_tools import DefaultImageLoader


class SkipZImageLoader(DefaultImageLoader):
    """Load a z-stack, dropping the first `skip_z` planes.

    This loader crops z-planes from the beginning of a z-stack during data loading.
    Use this in conjunction with adjusting the tile's `start_z` and `length_z`
    parameters to maintain correct physical z coordinates in the output.

    Parameters
    ----------
    file_path : str | PathLike
        Path to the image file to load.
    skip_z : int, optional
        Number of z-planes to skip from the beginning. Default is 0.
    """

    skip_z: int = 0

    def load_data(self, resource=None):
        """Load data from the resource, skipping the first skip_z planes.

        Parameters
        ----------
        resource : Any, optional
            The resource to load from. If None, uses the internal file path.

        Returns
        -------
        array-like
            The loaded image data with the first `skip_z` z-planes removed.
        """
        return super().load_data(resource)[self.skip_z :]
