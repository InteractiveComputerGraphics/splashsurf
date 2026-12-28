import numpy as np
import pysplashsurf
import pytest


def particle_block(dtype):
    axis = np.arange(8) * 0.05
    return np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3).astype(dtype)


def reconstruct(particles, attribute):
    mesh_with_data, _ = pysplashsurf.reconstruction_pipeline(
        particles,
        attributes_to_interpolate={"attribute": attribute},
        particle_radius=0.025,
        smoothing_length=2.0,
        cube_size=1.0,
    )
    return mesh_with_data.point_attributes["attribute"]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_supported_shapes(dtype):
    particles = particle_block(dtype)
    n = len(particles)

    vectors = reconstruct(particles, np.tile(np.array([1, 2, 3], dtype=dtype), (n, 1)))
    assert vectors.shape[1] == 3
    assert np.allclose(vectors, [1, 2, 3], atol=1e-4)

    for shape in ((n,), (n, 1)):
        scalars = reconstruct(particles, np.full(shape, 2, dtype=dtype))
        assert scalars.ndim == 1
        assert np.allclose(scalars, 2, atol=1e-4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("width", [2, 4, 6])
def test_unsupported_width(dtype, width):
    particles = particle_block(dtype)
    with pytest.raises(ValueError, match="'attribute' has the shape"):
        reconstruct(particles, np.ones((len(particles), width), dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("attribute_dtype", [np.uint64, np.int64, np.int32, np.float32, np.float64])
def test_unsupported_data_type(dtype, attribute_dtype):
    if attribute_dtype == dtype:
        pytest.skip("supported")
    particles = particle_block(dtype)
    with pytest.raises(TypeError, match=f"'attribute' cannot be interpolated.*{np.dtype(dtype).name}"):
        reconstruct(particles, np.arange(len(particles), dtype=attribute_dtype))


def test_no_array():
    particles = particle_block(np.float32)
    with pytest.raises(TypeError, match="'attribute' cannot be interpolated"):
        reconstruct(particles, [1.0] * len(particles))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_wrong_length(dtype):
    particles = particle_block(dtype)
    n = len(particles)
    for shape in ((n - 1,), (n + 1, 3)):
        with pytest.raises(ValueError, match="values but there are"):
            reconstruct(particles, np.ones(shape, dtype=dtype))
