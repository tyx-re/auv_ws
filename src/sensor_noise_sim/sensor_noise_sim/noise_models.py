"""Signal models for simulated underwater sensor degradation.

The functions in this module are pure NumPy (OpenCV is optional and only used
for spatially correlated speckle) so they can be unit-tested without ROS.

Sonar images
------------
Stonefish publishes the sonar raster as an 8-bit *linear* intensity image
(``mono8``): the shaders accumulate acoustic intensity and clamp it to
[0, 1] before uploading it, so ``value / 255`` is a good proxy for received
acoustic intensity.  Two effects are modelled here:

* Speckle -- when a resolution cell contains many independent scatterers the
  echo amplitude is Rayleigh distributed and the intensity follows an
  exponential distribution.  Averaging ``L`` independent looks turns that
  into a Gamma(shape=L, scale=1/L) distribution with mean 1 and standard
  deviation ``1/sqrt(L)``.  It is multiplicative: ``I' = I * S``.
  ``L = 1`` is fully developed (single-look) speckle.
* Rayleigh clutter -- volume reverberation / ambient noise received together
  with the target return.  Its *amplitude* is Rayleigh distributed, so it is
  an additive non-negative term: ``I' = I + R`` with ``R ~ Rayleigh(sigma)``.

Optical images
--------------
Additive Gaussian read/dark-current noise, optionally with a
signal-dependent (shot-noise-like) term whose standard deviation grows as
``sqrt(signal)``.

All intensities are handled in normalised [0, 1] units internally for sonar
and in 8-bit levels for the optical model; the public "apply" helpers take and
return ``uint8`` arrays so they can be used directly on ROS images.
"""

import numpy as np

try:  # OpenCV is only needed for spatially correlated speckle.
    import cv2
except ImportError:  # pragma: no cover - depends on the host installation
    cv2 = None


def gamma_speckle_field(shape, looks=1.0, correlation_px=0.0, rng=None):
    """Return a multiplicative speckle field with unit mean.

    Parameters
    ----------
    shape:
        Output shape (normally ``(height, width)``).
    looks:
        Number of independent looks ``L >= 1``.  The field has mean 1 and
        standard deviation ``1/sqrt(L)``.  ``L = 1`` gives the exponential
        intensity distribution of fully developed speckle.
    correlation_px:
        Standard deviation in pixels of the Gaussian correlation kernel.
        ``0`` produces pixel-independent speckle.  When non-zero, correlated
        complex Gaussian fields are generated and squared so that each look
        still follows the exponential intensity distribution.
    rng:
        ``numpy.random.Generator``; a fresh one is used when omitted.
    """
    if rng is None:
        rng = np.random.default_rng()
    looks = max(float(looks), 1.0)

    if correlation_px <= 0.0 or cv2 is None:
        # Exact Gamma(shape=L, scale=1/L): mean 1, variance 1/L.
        return rng.gamma(shape=looks, scale=1.0 / looks,
                         size=shape).astype(np.float32)

    # Single-look case: the squared magnitude of a circular complex Gaussian
    # field is exponentially distributed.  Correlating the real and imaginary
    # parts before squaring preserves that distribution while introducing a
    # finite speckle grain size.  Averaging L such fields gives the L-look
    # Gamma intensity distribution.
    n_looks = max(1, int(round(looks)))
    accumulator = np.zeros(shape, dtype=np.float64)
    for _ in range(n_looks):
        real = rng.standard_normal(shape).astype(np.float32)
        imag = rng.standard_normal(shape).astype(np.float32)
        ksize = int(max(3, round(6.0 * correlation_px)))
        if ksize % 2 == 0:
            ksize += 1
        real = cv2.GaussianBlur(real, (ksize, ksize), correlation_px,
                                correlation_px)
        imag = cv2.GaussianBlur(imag, (ksize, ksize), correlation_px,
                                correlation_px)
        real -= real.mean()
        imag -= imag.mean()
        real_std = real.std()
        imag_std = imag.std()
        if real_std > 0.0:
            real /= real_std
        if imag_std > 0.0:
            imag /= imag_std
        # E[(r^2 + i^2)/2] = 1 for unit-variance independent Gaussians.
        accumulator += (real.astype(np.float64) ** 2
                        + imag.astype(np.float64) ** 2) * 0.5
    return (accumulator / n_looks).astype(np.float32)


def rayleigh_clutter(shape, sigma, rng=None):
    """Return additive Rayleigh-distributed clutter with scale ``sigma``.

    The mean is ``sigma * sqrt(pi / 2)`` and every sample is non-negative,
    matching the envelope of reverberation with no dominant target.
    """
    if rng is None:
        rng = np.random.default_rng()
    return rng.rayleigh(scale=float(sigma), size=shape).astype(np.float32)


def apply_sonar_noise(image, speckle_looks=4.0, speckle_amount=1.0,
                      speckle_correlation_px=0.0, rayleigh_sigma=0.03,
                      rayleigh_amount=1.0, rng=None):
    """Degrade an 8-bit sonar intensity image.

    Parameters are in normalised intensity units (0..1), i.e. the same scale
    as ``image / 255``.  ``*_amount`` values in [0, 1] blend the effect in,
    which is useful for keeping a scene recognisable while tuning.

    Returns a new ``uint8`` array with the same shape and dtype as the input.
    """
    if rng is None:
        rng = np.random.default_rng()
    source = np.asarray(image)
    if source.dtype != np.uint8:
        raise TypeError(f'expected a uint8 image, got {source.dtype}')

    x = source.astype(np.float32) / 255.0

    if speckle_amount > 0.0:
        speckle = gamma_speckle_field(
            x.shape, looks=speckle_looks,
            correlation_px=speckle_correlation_px, rng=rng)
        # Blend in the multiplicative factor: amount=0 -> factor 1.
        x *= 1.0 - speckle_amount + speckle_amount * speckle

    if rayleigh_amount > 0.0 and rayleigh_sigma > 0.0:
        x += rayleigh_amount * rayleigh_clutter(
            x.shape, rayleigh_sigma, rng=rng)

    np.clip(x, 0.0, 1.0, out=x)
    return np.rint(x * 255.0).astype(np.uint8)


def add_gaussian_noise(image, sigma=6.0, signal_dependent_sigma=0.0,
                       rng=None):
    """Add Gaussian noise to an 8-bit optical image.

    ``sigma`` is the standard deviation in 8-bit levels.  The optional
    ``signal_dependent_sigma`` adds a term with standard deviation
    ``signal_dependent_sigma * sqrt(signal)``, which approximates shot noise
    and is disabled by default.

    Works on mono and multi-channel arrays (any trailing channel dimension).
    """
    if rng is None:
        rng = np.random.default_rng()
    source = np.asarray(image)
    if source.dtype != np.uint8:
        raise TypeError(f'expected a uint8 image, got {source.dtype}')

    x = source.astype(np.float32)
    if sigma > 0.0:
        # Draw in float32 directly: these frames are 2.7 M samples each at
        # 30 Hz, so avoiding a float64 temporary is worth it.
        x += rng.standard_normal(x.shape, dtype=np.float32) * float(sigma)
    if signal_dependent_sigma > 0.0:
        magnitude = np.sqrt(np.maximum(x, 0.0))
        x += (rng.standard_normal(x.shape, dtype=np.float32)
              * float(signal_dependent_sigma) * magnitude)

    np.clip(x, 0.0, 255.0, out=x)
    return np.rint(x).astype(np.uint8)


def turbidity_blur(image, sigma_px=0.0):
    """Blur an 8-bit image with a Gaussian PSF of ``sigma_px`` pixels.

    Underwater scattering (turbidity) acts like a low-pass filter on the
    acquired image.  Stonefish already renders some scattering, so this is
    disabled by default and intended for extra turbidity or a murkier look.
    """
    source = np.asarray(image)
    if sigma_px <= 0.0 or cv2 is None:
        return source.copy()
    blurred = cv2.GaussianBlur(
        source.astype(np.float32), (0, 0), float(sigma_px), float(sigma_px))
    return np.clip(np.rint(blurred), 0.0, 255.0).astype(np.uint8)


def add_marine_snow(image, count=0, radius_px=1.2, brightness=70.0,
                    rng=None):
    """Add drifting suspended particles ("marine snow") to an image.

    ``count`` particles are drawn per frame at random positions.  Each one
    is a small Gaussian blob of the given radius; the peak brightness is
    ``brightness`` 8-bit levels.  The effect is purely additive and applied
    equally to every channel, so it also works on mono images.
    """
    source = np.asarray(image)
    if count <= 0:
        return source.copy()
    if rng is None:
        rng = np.random.default_rng()

    height, width = source.shape[:2]
    impulses = np.zeros((height, width), dtype=np.float32)
    rows = rng.integers(0, height, int(count))
    cols = rng.integers(0, width, int(count))
    amplitudes = (rng.uniform(0.3, 1.0, int(count))
                  * float(brightness)).astype(np.float32)
    np.add.at(impulses, (rows, cols), amplitudes)

    if radius_px > 0.0 and cv2 is not None:
        impulses = cv2.GaussianBlur(impulses, (0, 0), float(radius_px),
                                    float(radius_px))
        # Blurring an impulse lowers its peak; restore the requested peak
        # brightness so faint particles do not disappear.
        impulses *= 2.0 * np.pi * float(radius_px) ** 2

    x = source.astype(np.float32)
    if source.ndim == 3:
        x += impulses[:, :, None]
    else:
        x += impulses
    np.clip(x, 0.0, 255.0, out=x)
    return np.rint(x).astype(np.uint8)


def apply_depth_noise(depth_m, base_sigma_m=0.01, relative_sigma=0.01,
                      dropout_probability=0.01,
                      range_dropout_probability=0.10,
                      outlier_probability=0.005, outlier_scale=2.0,
                      range_m=6.0, rng=None):
    """Degrade a float32 depth map given in metres.

    Real underwater IR/stereo depth (as used by the D456) gets worse with
    range: the noise grows, returns drop out, and multi-path/flying pixels
    produce occasional outliers.  Pixels that are already invalid (``0`` or
    non-finite) stay invalid.

    Parameters
    ----------
    base_sigma_m:
        Range-independent noise standard deviation [m].
    relative_sigma:
        Extra standard deviation as a fraction of the measured range.
    dropout_probability:
        Per-pixel probability of a missed return, independent of range.
    range_dropout_probability:
        Additional dropout probability at ``range_m``, growing with range^2.
    outlier_probability:
        Per-pixel probability of a multi-path outlier.
    outlier_scale:
        Outliers are multiplied by U(1 + scale/2, 1 + scale).
    range_m:
        Range at which ``range_dropout_probability`` applies.
    """
    if rng is None:
        rng = np.random.default_rng()
    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f'expected a 2-D depth map, got shape {depth.shape}')

    out = depth.copy()
    valid = np.isfinite(out) & (out > 0.0)
    if not np.any(valid):
        return out

    measured = out[valid]
    sigma = (float(base_sigma_m)
             + float(relative_sigma) * measured)
    measured = measured + (rng.standard_normal(
        measured.shape, dtype=np.float32) * sigma)

    normalized = np.clip(measured / max(float(range_m), 1e-6), 0.0, 1.0)
    dropout_p = (float(dropout_probability)
                 + float(range_dropout_probability) * normalized ** 2)
    dropped = rng.random(measured.shape, dtype=np.float32) < dropout_p
    measured[dropped] = 0.0

    if outlier_probability > 0.0 and outlier_scale > 0.0:
        outlier_p = float(outlier_probability)
        candidates = (~dropped) & (
            rng.random(measured.shape, dtype=np.float32) < outlier_p)
        factors = rng.uniform(1.0 + 0.5 * float(outlier_scale),
                              1.0 + float(outlier_scale),
                              size=measured.shape).astype(np.float32)
        measured[candidates] *= factors[candidates]

    measured = np.maximum(measured, 0.0)
    out[valid] = measured
    return out


def new_imu_noise_state():
    """Return the mutable bias state for :func:`apply_imu_noise`."""
    return {'accel_bias': np.zeros(3, dtype=np.float64),
            'gyro_bias': np.zeros(3, dtype=np.float64),
            'vibration_phase': 0.0}


def apply_imu_noise(accel, gyro, dt, state=None, accel_sigma=0.02,
                    gyro_sigma=0.002, accel_bias_rw=0.001,
                    gyro_bias_rw=0.0001, vibration_accel=0.0,
                    vibration_frequency_hz=40.0, rng=None):
    """Add white noise, bias random walk and optional vibration to an IMU.

    ``accel`` and ``gyro`` are 3-element arrays [m/s^2] and [rad/s].
    ``accel_bias_rw`` / ``gyro_bias_rw`` are the bias random-walk
    coefficients in units per sqrt(second).  ``vibration_accel`` adds a
    sinusoidal thruster vibration of the given amplitude [m/s^2].

    Returns ``(accel_noisy, gyro_noisy)`` as float32 arrays.
    """
    if rng is None:
        rng = np.random.default_rng()
    if state is None:
        state = new_imu_noise_state()
    dt = max(float(dt), 1e-6)

    # Bias random walk (continuous-time coefficient integrated over dt).
    state['accel_bias'] += (rng.standard_normal(3) * float(accel_bias_rw)
                            * np.sqrt(dt))
    state['gyro_bias'] += (rng.standard_normal(3) * float(gyro_bias_rw)
                           * np.sqrt(dt))

    accel_noisy = np.asarray(accel, dtype=np.float32).copy()
    gyro_noisy = np.asarray(gyro, dtype=np.float32).copy()
    accel_noisy += rng.standard_normal(3, dtype=np.float32) * float(
        accel_sigma)
    gyro_noisy += rng.standard_normal(3, dtype=np.float32) * float(
        gyro_sigma)
    accel_noisy += state['accel_bias'].astype(np.float32)
    gyro_noisy += state['gyro_bias'].astype(np.float32)

    if vibration_accel > 0.0:
        phase = state['vibration_phase']
        state['vibration_phase'] += (
            2.0 * np.pi * float(vibration_frequency_hz) * dt)
        vibration = float(vibration_accel) * np.array(
            [np.sin(phase), np.sin(1.3 * phase + 0.7),
             np.sin(0.7 * phase + 2.1)], dtype=np.float32)
        accel_noisy += vibration

    return accel_noisy, gyro_noisy


def greenblue_colormap(image):
    """Map an 8-bit mono image to the ``greenblue`` RGB look of Stonefish.

    This mirrors the Green-blue branch of Stonefish's ``colorMapping.glsl`` so
    the noisy display next to the original sonar display is visually
    consistent.  Returns an ``(H, W, 3)`` uint8 RGB array.
    """
    source = np.asarray(image)
    if source.dtype != np.uint8:
        raise TypeError(f'expected a uint8 image, got {source.dtype}')

    value = source.astype(np.float32) / 255.0
    red = np.clip(np.cos((value - 1.0) * 2.0), 0.0, 1.0) * 0.9
    green = np.clip(np.cos((value - 1.0) * 1.57), 0.0, 1.0)
    blue = np.clip(np.cos((value - 0.3) * 8.0) * 0.5 + 0.5, 0.0, 1.0) * 0.5
    rgb = np.stack((red, green, blue), axis=-1)
    return np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
