from typing import Literal, Optional, Tuple, Callable

import numpy as np
import scipy
from pydantic import ConfigDict
from skimage.measure import block_reduce
from skimage.filters import threshold_triangle
import slac_measurements
import warnings


class ImageProcessor(slac_measurements.BaseModel):
    """
    Image Processing class that allows for background subtraction and roi cropping
    ------------------------
    Arguments:
    background_image: np.ndarray (optional image that will be used in
        background subtraction if passed),
    pool_size : int, optional
        Size of the pooling window. If None, no pooling is applied.
    median_filter_size : int, optional
        Size of the median filter. If None, no median filter is applied.
    threshold : float, "mean_image" or "all_images", optional
        Threshold subtracted from the images after median filtering. A number is
        used as is. "mean_image" (or None) uses the triangle method on the mean
        image; "all_images" uses it on the positive pixel values of all images together.
    threshold_multiplier : float, optional
        Multiplier for the threshold value. Default is 1.0.
    n_stds : float or tuple of float, optional
        Number of standard deviations for cropping, either one value or (x, y).
        Default is 8.
    center : bool, optional
        If True, center images using the image fitter. Default is False.
    crop : bool, optional
        If True, crop images using fitted centroid and RMS size. Default is False.
    min_blob_size : int, optional
        Remove connected regions with fewer pixels than this after thresholding.
        If None, nothing is removed.
    ------------------------
    Methods:
    subtract_background: takes a raw image and does pixel intensity subtraction
    process: takes raw image and calls subtract_background then processes the images
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    background_image: Optional[np.ndarray] = None
    pool_size: Optional[int] = None
    median_filter_size: Optional[int] = None
    threshold: float | Literal["mean_image", "all_images"] | None = None
    threshold_multiplier: float = 1.0
    n_stds: float | tuple[float, float] = 8
    center: bool = False
    crop: bool = False
    min_blob_size: Optional[int] = None

    def subtract_background(self, raw_image: np.ndarray) -> np.ndarray:
        """Subtract background pixel intensity from a raw image"""
        if self.background_image is not None:
            image = raw_image - self.background_image
        else:
            image = raw_image

        # clip images to make sure values are positive
        return np.clip(image, 0, None)

    def process(
        self, raw_images: np.ndarray, return_offsets: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Process raw images by subtracting background and applying filters/cropping
        as specified in the class parameters.

        Parameters
        ----------
        raw_images : np.ndarray
            Batch of raw images to be processed.
        return_offsets : bool, optional
            If True, also return the offsets of the image with respect to the original images. Default is False.

        Returns
        -------
        np.ndarray
            Processed images
        np.ndarray
            If specified, offsets in (x, y) order of the image with respect to the original images.

        """
        processed_images, offsets = process_images(
            self.subtract_background(raw_images),
            pool_size=self.pool_size,
            median_filter_size=self.median_filter_size,
            threshold=self.threshold,
            threshold_multiplier=self.threshold_multiplier,
            n_stds=self.n_stds,
            center=self.center,
            crop=self.crop,
            min_blob_size=self.min_blob_size,
        )
        if return_offsets:
            return processed_images, offsets
        return processed_images


def compute_blob_stats(image):
    """
    Compute the RMS size and centroid of a blob in a 2D image using intensity-weighted averages.

    Parameters
    ----------
    image : np.ndarray
        2D array representing the image. Indexed as image[x, y].

    Returns
    -------
    dict
        Dictionary containing:
        - 'x_center': x-coordinate of the centroid
        - 'y_center': y-coordinate of the centroid
        - 'x_rms': RMS size along the x-axis
        - 'y_rms': RMS size along the y-axis
    """
    if image.ndim != 2:
        raise ValueError("Input image must be a 2D array")

    # Get coordinate grids
    x_indices, y_indices = np.indices(image.shape)

    # Flatten everything
    x = x_indices.ravel()
    y = y_indices.ravel()
    weights = image.ravel()

    # Total intensity
    total_weight = np.sum(weights)
    if total_weight == 0:
        raise ValueError(
            "Total image intensity is zero — can't compute centroid or RMS size."
        )

    # Weighted centroid
    x_center = np.sum(x * weights) / total_weight
    y_center = np.sum(y * weights) / total_weight

    # Weighted RMS size
    x_rms = np.sqrt(np.sum(weights * (x - x_center) ** 2) / total_weight)
    y_rms = np.sqrt(np.sum(weights * (y - y_center) ** 2) / total_weight)

    return {"x_center": x_center, "y_center": y_center, "x_rms": x_rms, "y_rms": y_rms}


def image_center(images: np.ndarray) -> np.ndarray:
    """Return the center pixel of the images in (x, y) order."""
    return np.array(images.shape[-2:]) // 2


def calc_image_centroids(
    images: np.ndarray, image_fitter: Callable = compute_blob_stats
) -> np.ndarray:
    """
    Calculate centroids for a batch of images using the provided image_fitter function.

    Parameters
    ----------
    images : np.ndarray
        Batch of images with shape (..., x size, y size).
    image_fitter : Callable, optional
        Function that returns a dictonary of statistics for a single image.

    Returns
    -------
    np.ndarray
        Array of centroids with shape (..., 2), in (x, y) order.
    """

    batch_shape = images.shape[:-2]
    flattened_images = images.reshape((-1,) + images.shape[-2:])
    flattened_centroids = np.zeros((flattened_images.shape[0], 2))

    for i in range(flattened_images.shape[0]):
        stats = image_fitter(flattened_images[i])
        flattened_centroids[i] = [stats["x_center"], stats["y_center"]]

    return flattened_centroids.reshape(batch_shape + (2,))


def center_images(
    images: np.ndarray,
    image_centroids: np.ndarray,
) -> np.ndarray:
    """
    Centers a batch of images based on provided centroid coordinates.

    Each image in the batch is shifted such that its centroid aligns with the center of the image.

    Parameters
    ----------
    images : np.ndarray
        Batch of images with shape (..., x size, y size).
    image_centroids : np.ndarray
        Array of centroid coordinates for each image, shape (..., 2), in (x, y) order.

    Returns
    -------
    np.ndarray
        Batch of centered images with the same shape as the input.
    """

    center_location = image_center(images)

    # Flatten batch dimensions
    flattened_images = images.reshape((-1,) + images.shape[-2:])
    flattened_centroids = image_centroids.reshape((flattened_images.shape[0], 2))
    centered_images = np.zeros_like(flattened_images)

    for i in range(flattened_images.shape[0]):
        shift = center_location - flattened_centroids[i]
        centered_images[i] = scipy.ndimage.shift(
            flattened_images[i],
            shift,
            order=1,  # Linear interpolation to avoid artifacts
        )

    # Reshape back to original shape
    centered_images = centered_images.reshape(images.shape)

    return centered_images


def calc_crop_ranges(
    images,
    n_stds: float | tuple[float, float] = 8,
    image_fitter=compute_blob_stats,
    filter_size: int = 5,
    symmetric: bool = False,
) -> np.ndarray:
    """
    Calculate crop ranges for a batch of images based on the centroid and RMS size of the mean image.

    Parameters
    ----------
    images : np.ndarray
        Batch of images with shape (..., x size, y size).
    n_stds : float or tuple of float, optional
        Number of standard deviations (RMS size) to include in the crop range, either
        one value or (x, y). Default is 8.
    image_fitter : Callable, optional
        Function to compute centroid and RMS size from an image. Default is compute_blob_stats.
    symmetric : bool, optional
        If True, shrink both sides equally when the range would extend past the image,
        so the centroid pixel stays in the middle of the crop. Use for centered images.
        If False, only the side past the image is clipped. Default is False.

    Returns
    -------
    np.ndarray
        Array of shape (2, 2) containing crop ranges for each axis:
        [[start_x, end_x], [start_y, end_y]], with the end excluded as in Python slices.
    """

    batch_shape = images.shape[:-2]
    batch_dims = tuple(range(len(batch_shape)))

    test_images = np.copy(images)
    total_image = np.mean(test_images, axis=batch_dims)

    # apply a strong median filter to remove noise
    total_image = scipy.ndimage.median_filter(total_image, size=filter_size)

    # apply a threshold to remove background noise
    threshold = threshold_triangle(total_image)

    total_image[total_image < threshold] = 0

    stats = image_fitter(total_image)
    centroid = np.array([stats["x_center"], stats["y_center"]])
    centroid = np.rint(centroid).astype(int)
    rms_size = np.array([stats["x_rms"], stats["y_rms"]])
    delta = np.rint(n_stds * rms_size).astype(int)
    if symmetric:
        delta = np.minimum(
            delta, np.minimum(centroid, np.array(images.shape[-2:]) - 1 - centroid)
        )

    crop_ranges = np.array(
        [
            centroid - delta,
            centroid + delta + 1,  # end is excluded in slices
        ]
    )
    crop_ranges = crop_ranges.T

    return crop_ranges


def crop_images(
    images: np.ndarray,
    crop_ranges: np.ndarray,
) -> np.ndarray:
    """
    Crops a batch of images according to specified crop ranges.

    Parameters
    ----------
    images : np.ndarray
        A batch of images to be cropped. The shape should be (..., x size, y size).
    crop_ranges : np.ndarray
        An array specifying the crop ranges for x,y. Should be of shape (2, 2),
        where crop_ranges[0] is [start_x, end_x] and crop_ranges[1] is [start_y, end_y],
        with the end excluded as in Python slices.

    Returns
    -------
    np.ndarray
        The cropped images as a numpy array with the same batch dimensions as the input.
    """
    if crop_ranges.shape != (2, 2):
        raise ValueError("crop_ranges must be of shape (2, 2)")

    if images.ndim < 2:
        raise ValueError("images must have at least 2 dimensions (x, y)")

    x_start, x_end = np.clip(crop_ranges[0], 0, images.shape[-2])
    y_start, y_end = np.clip(crop_ranges[1], 0, images.shape[-1])

    cropped_images = images[..., x_start:x_end, y_start:y_end]

    return cropped_images


def pool_images(images: np.ndarray, pool_size) -> np.ndarray:
    """
    Pools (downsamples) the input images by applying mean pooling over non-overlapping blocks.

    Parameters
    ----------
    images : np.ndarray
        Input array of images. The last two dimensions are assumed to be spatial (x, y).
    pool_size : Optional[int], optional
        Size of the pooling window along each spatial dimension. If None, no pooling is applied.

    Returns
    -------
    np.ndarray
        Array of pooled images with reduced spatial dimensions.
    """

    batch_shape = images.shape[:-2]
    block_size = (1,) * len(batch_shape) + (pool_size,) * 2
    pooled_images = block_reduce(images, block_size=block_size, func=np.mean)
    return pooled_images


def all_images_triangle_threshold(images: np.ndarray) -> float:
    """Triangle threshold from the positive pixel values of all images together."""
    # remove counts of zero intensity due to clipping pile up
    values = images[images > 0]
    if values.size == 0:
        return 0.0
    # one histogram bin per possible pixel value (values sit on a grid set by the
    # background averaging), capped in case the values are nearly continuous
    grid = np.unique(np.round(values, 6))
    if grid.size < 2:  # all pixels have the same value, so there's no histogram to fit
        return float(grid[0])
    step = np.diff(grid).min()
    nbins = min(int(round((grid[-1] - grid[0]) / step)) + 1, 4096)
    return threshold_triangle(values, nbins=nbins)


def remove_small_blobs(image: np.ndarray, min_size: int = 50) -> np.ndarray:
    """Zero out connected regions of nonzero pixels smaller than min_size pixels in a 2D image."""
    labels, n = scipy.ndimage.label(image > 0)
    if n == 0:
        return image
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_size
    keep[0] = False  # background
    return np.where(keep[labels], image, 0)


def process_images(
    images: np.ndarray,
    image_fitter: Callable = compute_blob_stats,
    pool_size: Optional[int] = None,
    median_filter_size: Optional[int] = None,
    threshold: float | Literal["mean_image", "all_images"] | None = None,
    threshold_multiplier: float = 1.0,
    n_stds: float | tuple[float, float] = 8,
    center: bool = False,
    crop: bool = False,
    image_centroids: Optional[np.ndarray] = None,
    crop_ranges: Optional[np.ndarray] = None,
    min_blob_size: Optional[int] = None,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Process a batch of images for use in projection fitting.

    Applies a series of processing steps to a batch of images:
    - Median filtering (optional)
    - Thresholding (using a provided value or the triangle method)
    - Small blob removal (optional)
    - Centering (optional, using an image fitter function)
    - Cropping (optional, based on fitted centroid and RMS size)

    Parameters
    ----------
    images : np.ndarray
        Batch of images with shape (..., x size, y size).
    image_fitter : Callable, optional
        Function that fits an image and returns a dictionary of statistics in pixel coordinates.
    pool_size : int, optional
        Size of the pooling window. If None, no pooling is applied.
    median_filter_size : int, optional
        Size of the median filter. If None, no median filter is applied.
    threshold : float, "mean_image" or "all_images", optional
        Threshold subtracted from the images after median filtering. A number is
        used as is. "mean_image" (or None) uses the triangle method on the mean
        image; "all_images" uses it on the positive pixel values of all images together.
    threshold_multiplier : float, optional
        Multiplier for the threshold value. Default is 1.0.
    n_stds : float or tuple of float, optional
        Number of standard deviations for cropping, either one value or (x, y).
        Default is 8.
    center : bool, optional
        If True, center images using the image fitter. Default is False.
    crop : bool, optional
        If True, crop images using fitted centroid and RMS size. Default is False.
    image_centroids : np.ndarray, optional
        Precomputed centroids for centering, in (x, y) order. If None, computed internally.
    crop_ranges : np.ndarray, optional
        Precomputed crop ranges, [[start_x, end_x], [start_y, end_y]]. If None, computed internally.
    min_blob_size : int, optional
        Remove connected regions with fewer pixels than this after thresholding.
        If None, nothing is removed.

    Returns
    -------
    np.ndarray
        Processed images
    np.ndarray
        Offsets in (x, y) order. Adding them to a position in the processed image
        gives the position in the original image. Both are in processed pixels,
        i.e. pooled pixels if pool_size is set.
    """

    batch_shape = images.shape[:-2]
    batch_dims = tuple(range(len(batch_shape)))

    # median filter
    if median_filter_size is not None:
        images = scipy.ndimage.median_filter(
            images,
            size=median_filter_size,
            axes=[-2, -1],
        )

    # apply threshold if provided -- otherwise calculate threshold using triangle method
    if threshold is None:
        threshold = "mean_image"
    if isinstance(threshold, str):
        if threshold == "mean_image":
            threshold = threshold_triangle(np.mean(images, axis=batch_dims))
        elif threshold == "all_images":
            threshold = all_images_triangle_threshold(images)
        else:
            raise ValueError(
                f"Unknown threshold {threshold!r}; use a number, 'mean_image' or 'all_images'"
            )
    images = np.clip(images - threshold_multiplier * threshold, 0, None)

    # remove small blobs
    if min_blob_size is not None:
        flat_images = images.reshape(-1, *images.shape[-2:])
        images = np.array(
            [remove_small_blobs(image, min_blob_size) for image in flat_images]
        ).reshape(images.shape)

    # center the images
    centered = False
    if center:
        try:
            if image_centroids is None:
                image_centroids = calc_image_centroids(
                    images, image_fitter=image_fitter
                )
            centered_images = center_images(images, image_centroids)
            centered = True
        except ValueError as e:
            warnings.warn(f"Could not center images: {e}")
            centered_images = images
    else:
        centered_images = images

    # crop the images
    cropped = False
    if crop:
        try:
            if crop_ranges is None:
                crop_ranges = calc_crop_ranges(
                    centered_images,
                    n_stds=n_stds,
                    image_fitter=image_fitter,
                    symmetric=centered,
                )

            cropped_images = crop_images(
                centered_images,
                crop_ranges=crop_ranges,
            )

            if np.any(np.array(cropped_images.shape) == 0):
                warnings.warn("Cropping tried to create zero sized array. Reverting")
                cropped_images = centered_images
            else:
                cropped = True
        except ValueError as e:
            warnings.warn(f"Could not crop images: {e}")
            cropped_images = centered_images

    else:
        cropped_images = centered_images

    if pool_size is not None:
        pooled_images = pool_images(cropped_images, pool_size=pool_size)
    else:
        pooled_images = cropped_images

    # offsets map processed pixel positions back to the original image
    if len(batch_shape) == 0:
        batch_shape = (1,)

    offsets = np.zeros((*batch_shape, 2))
    if centered:
        offsets += image_centroids - image_center(images)
    if cropped:
        offsets += np.clip(crop_ranges[:, 0], 0, None)
    if pool_size is not None:
        # convert to pooled pixels: pooled pixel k is centered on original pixel
        # k * pool_size + (pool_size - 1) / 2
        offsets = (offsets + (pool_size - 1) / 2) / pool_size

    return pooled_images, offsets
