import numpy as np
import pytest

from sensor_noise_sim.noise_models import (add_gaussian_noise,
                                           add_marine_snow,
                                           apply_depth_noise,
                                           apply_imu_noise,
                                           apply_sonar_noise,
                                           gamma_speckle_field,
                                           greenblue_colormap,
                                           new_imu_noise_state,
                                           rayleigh_clutter,
                                           turbidity_blur)


def test_gamma_speckle_is_unit_mean():
    rng = np.random.default_rng(1)
    field = gamma_speckle_field((512, 512), looks=4.0, rng=rng)
    assert field.mean() == pytest.approx(1.0, abs=0.03)
    # Gamma(L, 1/L) has variance 1/L.
    assert field.var() == pytest.approx(1.0 / 4.0, rel=0.10)
    assert np.all(field >= 0.0)


def test_single_look_speckle_is_exponential():
    rng = np.random.default_rng(2)
    field = gamma_speckle_field((512, 512), looks=1.0, rng=rng)
    assert field.mean() == pytest.approx(1.0, abs=0.05)
    # Exponential(1) has variance 1.
    assert field.var() == pytest.approx(1.0, rel=0.12)


def test_correlated_speckle_has_unit_mean():
    rng = np.random.default_rng(3)
    field = gamma_speckle_field(
        (256, 256), looks=2.0, correlation_px=2.0, rng=rng)
    assert field.mean() == pytest.approx(1.0, abs=0.15)
    assert np.all(field >= 0.0)


def test_rayleigh_clutter_statistics():
    rng = np.random.default_rng(4)
    sigma = 0.05
    clutter = rayleigh_clutter((512, 512), sigma, rng=rng)
    expected_mean = sigma * np.sqrt(np.pi / 2.0)
    assert clutter.mean() == pytest.approx(expected_mean, rel=0.08)
    assert np.all(clutter >= 0.0)


def test_apply_sonar_noise_output_format():
    rng = np.random.default_rng(5)
    image = np.full((64, 80), 120, dtype=np.uint8)
    noisy = apply_sonar_noise(
        image, speckle_looks=1.0, rayleigh_sigma=0.02, rng=rng)
    assert noisy.shape == image.shape
    assert noisy.dtype == np.uint8
    # Speckle + clutter must change and spread the flat image.
    assert noisy.mean() != image.mean()
    assert noisy.std() > 0.0


def test_apply_sonar_noise_zero_amounts_is_identity():
    rng = np.random.default_rng(6)
    image = np.arange(32 * 32, dtype=np.uint8).reshape(32, 32)
    noisy = apply_sonar_noise(
        image, speckle_amount=0.0, rayleigh_amount=0.0, rng=rng)
    np.testing.assert_array_equal(noisy, image)


def test_apply_sonar_noise_rejects_non_uint8():
    with pytest.raises(TypeError):
        apply_sonar_noise(np.zeros((4, 4), dtype=np.float32))


def test_gaussian_noise_statistics():
    rng = np.random.default_rng(7)
    image = np.full((256, 256, 3), 128, dtype=np.uint8)
    noisy = add_gaussian_noise(image, sigma=10.0, rng=rng)
    assert noisy.shape == image.shape
    assert noisy.dtype == np.uint8
    assert noisy.mean() == pytest.approx(128.0, abs=1.0)
    assert noisy.std() == pytest.approx(10.0, rel=0.10)


def test_gaussian_noise_zero_sigma_is_identity():
    rng = np.random.default_rng(8)
    image = np.random.default_rng(0).integers(
        0, 256, size=(16, 16, 3), dtype=np.uint8)
    noisy = add_gaussian_noise(image, sigma=0.0, rng=rng)
    np.testing.assert_array_equal(noisy, image)


def test_gaussian_noise_clips_into_range():
    rng = np.random.default_rng(9)
    image = np.zeros((8, 8), dtype=np.uint8)
    noisy = add_gaussian_noise(image, sigma=100.0, rng=rng)
    assert noisy.min() >= 0 and noisy.max() <= 255


def test_greenblue_colormap_shape_and_range():
    image = np.arange(256, dtype=np.uint8).reshape(16, 16)
    rgb = greenblue_colormap(image)
    assert rgb.shape == (16, 16, 3)
    assert rgb.dtype == np.uint8


def test_turbidity_blur_zero_is_identity():
    rng = np.random.default_rng(10)
    image = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
    np.testing.assert_array_equal(turbidity_blur(image, 0.0), image)


def test_turbidity_blur_reduces_variance():
    checker = np.indices((64, 64)).sum(axis=0) % 2 * 255
    image = checker.astype(np.uint8)
    blurred = turbidity_blur(image, 1.5)
    assert blurred.shape == image.shape
    assert blurred.std() < image.std()


def test_marine_snow_zero_count_is_identity():
    image = np.full((16, 16, 3), 20, dtype=np.uint8)
    np.testing.assert_array_equal(add_marine_snow(image, count=0), image)


def test_marine_snow_adds_bright_particles():
    rng = np.random.default_rng(11)
    image = np.full((64, 64), 10, dtype=np.uint8)
    snowy = add_marine_snow(image, count=20, radius_px=1.0,
                            brightness=100.0, rng=rng)
    assert snowy.shape == image.shape
    assert snowy.max() > image.max()
    assert snowy.mean() > image.mean()


def test_depth_noise_keeps_invalid_pixels():
    rng = np.random.default_rng(12)
    depth = np.full((32, 32), 3.0, dtype=np.float32)
    depth[:8, :] = 0.0
    depth[8:12, :] = np.nan
    noisy = apply_depth_noise(
        depth, dropout_probability=0.0, range_dropout_probability=0.0,
        outlier_probability=0.0, rng=rng)
    assert np.all(noisy[:8, :] == 0.0)
    assert np.all(np.isnan(noisy[8:12, :]))
    assert np.all(np.isfinite(noisy[12:, :]))
    assert noisy[12:, :].std() > 0.0


def test_depth_noise_range_dependent_dropout():
    rng = np.random.default_rng(13)
    depth = np.full((100, 100), 6.0, dtype=np.float32)
    noisy = apply_depth_noise(
        depth, base_sigma_m=0.0, relative_sigma=0.0,
        dropout_probability=0.0, range_dropout_probability=0.5,
        outlier_probability=0.0, range_m=6.0, rng=rng)
    dropout_fraction = np.mean(noisy == 0.0)
    assert 0.35 < dropout_fraction < 0.65


def test_depth_noise_outliers_increase_range():
    rng = np.random.default_rng(14)
    depth = np.full((50, 50), 2.0, dtype=np.float32)
    noisy = apply_depth_noise(
        depth, base_sigma_m=0.0, relative_sigma=0.0,
        dropout_probability=0.0, range_dropout_probability=0.0,
        outlier_probability=1.0, outlier_scale=2.0, rng=rng)
    assert np.all(noisy >= 3.0)
    assert np.all(noisy <= 6.0)


def test_depth_noise_rejects_1d_input():
    with pytest.raises(ValueError):
        apply_depth_noise(np.zeros(8, dtype=np.float32))


def test_imu_white_noise_statistics():
    rng = np.random.default_rng(15)
    accel_samples = []
    gyro_samples = []
    for _ in range(1000):
        accel, gyro = apply_imu_noise(
            np.zeros(3), np.zeros(3), 0.005,
            state=new_imu_noise_state(), accel_sigma=0.02,
            gyro_sigma=0.002, accel_bias_rw=0.0, gyro_bias_rw=0.0,
            rng=rng)
        accel_samples.append(accel)
        gyro_samples.append(gyro)
    accel_samples = np.array(accel_samples)
    gyro_samples = np.array(gyro_samples)
    assert accel_samples.shape == (1000, 3)
    assert accel_samples.mean() == pytest.approx(0.0, abs=0.004)
    assert accel_samples.std() == pytest.approx(0.02, rel=0.10)
    assert gyro_samples.std() == pytest.approx(0.002, rel=0.10)


def test_imu_bias_random_walk_accumulates():
    rng = np.random.default_rng(16)
    state = new_imu_noise_state()
    for _ in range(1000):
        apply_imu_noise(np.zeros(3), np.zeros(3), 0.005, state=state,
                        accel_sigma=0.0, gyro_sigma=0.0,
                        accel_bias_rw=0.01, gyro_bias_rw=0.001, rng=rng)
    assert np.linalg.norm(state['accel_bias']) > 0.0
    assert np.linalg.norm(state['gyro_bias']) > 0.0


def test_imu_vibration_is_periodic_and_nonzero():
    rng = np.random.default_rng(17)
    state = new_imu_noise_state()
    magnitudes = []
    for _ in range(200):
        accel, _ = apply_imu_noise(
            np.zeros(3), np.zeros(3), 0.005, state=state,
            accel_sigma=0.0, gyro_sigma=0.0, accel_bias_rw=0.0,
            gyro_bias_rw=0.0, vibration_accel=1.0,
            vibration_frequency_hz=40.0, rng=rng)
        magnitudes.append(np.linalg.norm(accel))
    magnitudes = np.array(magnitudes)
    assert magnitudes.max() > 0.5
    assert magnitudes.std() > 0.1
