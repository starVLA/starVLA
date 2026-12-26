import numpy as np
from PIL import Image

from deployment.model_server.tools.image_tools import resize_with_pad


def test_resize_preserves_grayscale_channel_and_batch_dimensions():
    images = np.arange(16, dtype=np.uint8).reshape(2, 1, 2, 4, 1)
    result = resize_with_pad(images, 8, 8, method=Image.Resampling.NEAREST)
    expected = np.zeros((2, 1, 8, 8, 1), dtype=np.uint8)
    expected[:, :, 2:6] = images.repeat(2, axis=2).repeat(2, axis=3)
    np.testing.assert_array_equal(result, expected)


def test_single_grayscale_image_matches_each_rgb_channel():
    gray = np.arange(24, dtype=np.uint8).reshape(6, 4, 1)
    rgb = gray.repeat(3, axis=-1)
    result = resize_with_pad(gray, 3, 5)
    assert result.shape == (3, 5, 1)
    np.testing.assert_array_equal(result.repeat(3, axis=-1), resize_with_pad(rgb, 3, 5))
