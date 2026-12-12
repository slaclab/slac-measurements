import numpy as np
import pytest

from slac_measurements.image.processing import (
    ImageProcessor,
    all_images_triangle_threshold,
    calc_crop_ranges,
    calc_image_centroids,
    center_images,
    compute_blob_stats,
    crop_images,
    process_images,
)

NX, NY = 100, 200
X0, Y0 = 30.0, 140.0


def make_image(x0=X0, y0=Y0, sigma_x=3.0, sigma_y=6.0):
    x, y = np.indices((NX, NY))
    return np.exp(-0.5 * (((x - x0) / sigma_x) ** 2 + ((y - y0) / sigma_y) ** 2))


def centroid_xy(image):
    stats = compute_blob_stats(image)
    return np.array([stats["x_center"], stats["y_center"]])


def test_calc_image_centroids_is_xy():
    images = np.stack([make_image(), make_image()])
    centroids = calc_image_centroids(images)
    assert centroids.shape == (2, 2)
    assert np.allclose(centroids, [X0, Y0], atol=1e-3)


def test_center_images_moves_beam_to_center():
    image = make_image()
    centered = center_images(image, calc_image_centroids(image))
    assert np.allclose(centroid_xy(centered), [NX // 2, NY // 2], atol=0.1)


def test_crop_ranges_and_crop_images_are_xy():
    image = make_image()
    crop_ranges = calc_crop_ranges(image, n_stds=2)
    x_range, y_range = crop_ranges
    assert x_range[0] < X0 < x_range[1]
    assert y_range[0] < Y0 < y_range[1]

    cropped = crop_images(image, crop_ranges)
    assert cropped.shape == (x_range[1] - x_range[0], y_range[1] - y_range[0])


def test_crop_images_does_not_modify_input():
    image = make_image()
    crop_ranges = np.array([[-5, 50], [100, 300]])
    original = crop_ranges.copy()
    cropped = crop_images(image, crop_ranges)
    assert cropped.shape == (50, NY - 100)
    assert np.array_equal(crop_ranges, original)


@pytest.mark.parametrize("center, crop", [(True, False), (False, True), (True, True)])
def test_offsets_recover_original_centroid(center, crop):
    image = make_image()
    processed, offsets = process_images(image, threshold=0, center=center, crop=crop)
    recovered = centroid_xy(processed) + offsets.ravel()
    assert np.allclose(recovered, [X0, Y0], atol=0.1)


def noisy_image(seed=0):
    rng = np.random.default_rng(seed)
    return 100 * make_image() + rng.normal(0, 3, (NX, NY))


def test_all_images_threshold_removes_noise():
    images = np.stack([noisy_image(seed) for seed in range(10)])
    all_images, _ = process_images(images, threshold="all_images")
    mean_image, _ = process_images(images, threshold="mean_image")
    # beam is at (30, 140); the far corner holds only noise
    all_images_noise = np.mean(all_images[:, 70:, :60] > 0)
    assert all_images_noise < 0.01
    assert all_images_noise < np.mean(mean_image[:, 70:, :60] > 0)


def test_min_blob_size_removes_hot_spot():
    image = noisy_image()
    image[80:82, 20:22] += 500  # small hot spot away from the beam
    processed, _ = process_images(image[None], threshold=20, min_blob_size=10)
    assert np.all(processed[0, 80:82, 20:22] == 0)
    assert processed[0, int(X0), int(Y0)] > 0


def test_all_images_threshold_same_with_and_without_clipping():
    images = np.stack([noisy_image(seed) for seed in range(10)])
    assert all_images_triangle_threshold(images) == all_images_triangle_threshold(
        np.clip(images, 0, None)
    )


def test_unknown_threshold_raises():
    with pytest.raises(ValueError):
        process_images(make_image(), threshold="not_a_method")


@pytest.mark.parametrize("pool_size", [2, 3])
def test_offsets_with_pooling_are_in_pooled_pixels(pool_size):
    image = make_image()
    processed, offsets = process_images(
        image, threshold=0, center=True, crop=True, pool_size=pool_size
    )
    recovered = centroid_xy(processed) + offsets.ravel()
    assert np.allclose(recovered * pool_size, [X0, Y0], atol=0.1)


def test_per_image_threshold_array():
    images = np.stack([make_image(), make_image()])
    thresholds = np.array([0.1, 0.5])[:, None, None]
    processed, _ = process_images(images, threshold=thresholds)
    assert np.isclose(processed[0].max(), 0.9, atol=1e-3)
    assert np.isclose(processed[1].max(), 0.5, atol=1e-3)


def test_centered_crop_has_beam_in_middle_pixel():
    processed, _ = process_images(make_image(), threshold=0, center=True, crop=True)
    middle = (np.array(processed.shape) - 1) / 2
    assert np.all(np.array(processed.shape) % 2 == 1)
    assert np.allclose(centroid_xy(processed), middle, atol=0.1)


def test_uncentered_crop_near_edge_is_only_clipped():
    image = make_image(x0=12, sigma_x=5)
    crop_ranges = calc_crop_ranges(image, n_stds=8)
    # only the side past the image edge is clipped; the far side keeps its full 8 RMS
    assert crop_ranges[0][1] >= 12 + 8 * 5


def test_process_accepts_list():
    images = [make_image(), make_image()]  # screen_profile passes a list
    processed = ImageProcessor().process(images)
    assert processed.shape == (2, NX, NY)


def test_n_stds_per_axis():
    def crop_shape(n_stds):
        processed, _ = process_images(
            make_image(), threshold=0, center=True, crop=True, n_stds=n_stds
        )
        return processed.shape

    assert crop_shape((4, 8)) == (crop_shape(4)[0], crop_shape(8)[1])
    assert ImageProcessor(n_stds=(4, 8)).n_stds == (4, 8)
