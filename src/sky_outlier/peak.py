"""Sky position of the heatmap peak, and the reasons not to query a catalogue there."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sky_outlier.ingest import (
    CutoutRecord,
    _parse_fits_header_cards,
    _to_rgb_flux,
    compute_masked_fraction,
    read_fits_primary_hdu,
)
from sky_outlier.verify import AbstentionReason


@dataclass(frozen=True, slots=True)
class PeakPosition:
    """Highest-scoring patch of a cutout, on the image and on the sky."""

    ra_deg: float
    dec_deg: float
    x_frac: float
    y_frac: float
    snr: float
    skip_reason: AbstentionReason | None = None


def _wcs_cards(record: CutoutRecord) -> tuple[float, ...]:
    """Return (CRVAL1, CRVAL2, CRPIX1, CRPIX2, CD1_1, CD1_2, CD2_1, CD2_2) of a raw cutout.

    A FITS without WCS keywords is read with the Legacy Surveys cutout convention: centred on
    the requested position, RA growing to the left, Dec growing with the row index.
    """
    headers, _ = _parse_fits_header_cards(record.raw_path.read_bytes())
    keys = ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2")
    if all(key in headers for key in keys):
        return tuple(float(headers[key]) for key in keys)
    centre = (int(headers["NAXIS1"]) + 1) / 2.0
    step = record.pixscale_arcsec / 3600.0
    return (record.ra_deg, record.dec_deg, centre, centre, -step, 0.0, 0.0, step)


def pixel_to_sky(record: CutoutRecord, x: float, y: float) -> tuple[float, float]:
    """Gnomonic (TAN) deprojection of a FITS pixel coordinate (1-based) to ICRS degrees.

    Preprocessing keeps the FITS row order, so row ``r`` of the PNG is FITS ``y = r + 1``.
    """
    ra0, dec0, crpix1, crpix2, cd11, cd12, cd21, cd22 = _wcs_cards(record)
    dx, dy = x - crpix1, y - crpix2
    xi = math.radians(cd11 * dx + cd12 * dy)
    eta = math.radians(cd21 * dx + cd22 * dy)
    d0 = math.radians(dec0)
    denom = math.cos(d0) - eta * math.sin(d0)
    ra = (ra0 + math.degrees(math.atan2(xi, denom))) % 360.0
    dec = math.degrees(math.atan2(math.sin(d0) + eta * math.cos(d0), math.hypot(xi, denom)))
    return ra, dec


_SMOOTHING_FWHM_ARCSEC = 1.3  # about the DR10 seeing


def _smooth(image: NDArray[np.float64], sigma_px: float) -> NDArray[np.float64]:
    """Separable Gaussian filter with reflected borders."""
    half = max(1, math.ceil(3.0 * sigma_px))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_px) ** 2)
    kernel /= kernel.sum()
    out = np.pad(image, half, mode="reflect")
    for axis in (0, 1):
        out = np.apply_along_axis(np.convolve, axis, out, kernel, "valid")
    return np.asarray(out, dtype=np.float64)


def peak_signal_to_noise(
    flux: NDArray[np.float32],
    valid: NDArray[np.bool_],
    centre_px: tuple[float, float],
    radius_px: float,
    *,
    sigma_px: float,
) -> float:
    """Significance of the brightest smoothed pixel inside the search cone.

    ``flux`` is the raw (H, W, bands) cutout. The bands are averaged and smoothed to the seeing;
    the background level and its scatter (MAD) come from the valid pixels of an annulus from
    ``radius_px`` to ``2.5 * radius_px``. Measuring the scatter on the smoothed image accounts
    for correlated noise. Returns 0 when nothing can be measured.
    """
    detection = np.where(valid, np.nan_to_num(flux.mean(axis=-1), posinf=0.0, neginf=0.0), 0.0)
    height, width = detection.shape
    px, py = centre_px
    yy, xx = np.ogrid[0:height, 0:width]
    distance2 = (xx + 0.5 - px) ** 2 + (yy + 0.5 - py) ** 2
    cone = (distance2 <= radius_px**2) & valid
    ring = (distance2 > radius_px**2) & (distance2 <= (2.5 * radius_px) ** 2) & valid
    if not cone.any() or not ring.any():
        return 0.0
    filled = np.where(valid, detection, float(np.median(detection[ring])))
    smoothed = _smooth(filled.astype(np.float64), sigma_px)
    background = float(np.median(smoothed[ring]))
    scatter = 1.4826 * float(np.median(np.abs(smoothed[ring] - background)))
    excess = float(smoothed[cone].max()) - background
    if excess <= 0.0:
        return 0.0
    return min(excess / max(scatter, 1e-9), 1e6)


def locate_peak(
    record: CutoutRecord,
    patch_scores: Sequence[float],
    grid_size: tuple[int, int],
    *,
    search_radius_arcsec: float = 5.0,
    max_masked_fraction: float = 0.15,
    min_snr: float = 5.0,
) -> PeakPosition:
    """Locate the highest-scoring patch and decide whether a catalogue query makes sense.

    ``peak_masked``: more than ``max_masked_fraction`` of the pixels inside the search cone are
    masked. ``peak_near_edge``: the search cone around the peak leaves the cutout.
    ``low_snr_peak``: nothing in that cone stands ``min_snr`` above the local background.
    """
    grid_h, grid_w = grid_size
    row, col = divmod(int(np.argmax(np.asarray(patch_scores))), grid_w)
    x_frac, y_frac = (col + 0.5) / grid_w, (row + 0.5) / grid_h

    rgb = _to_rgb_flux(read_fits_primary_hdu(record.raw_path))
    height, width = rgb.shape[:2]
    px, py = x_frac * width, y_frac * height
    ra, dec = pixel_to_sky(record, px + 0.5, py + 0.5)

    scale = record.pixscale_arcsec * record.size_px / width  # arcsec per raw pixel
    radius_px = search_radius_arcsec / scale
    yy, xx = np.ogrid[0:height, 0:width]
    cone = (xx + 0.5 - px) ** 2 + (yy + 0.5 - py) ** 2 <= radius_px**2
    valid, _ = compute_masked_fraction(rgb)

    sigma_px = _SMOOTHING_FWHM_ARCSEC / 2.3548 / scale
    snr = peak_signal_to_noise(rgb, valid, (px, py), radius_px, sigma_px=sigma_px)

    skip: AbstentionReason | None = None
    if cone.any() and float(1.0 - valid[cone].mean()) > max_masked_fraction:
        skip = "peak_masked"
    elif min(px, width - px, py, height - py) < radius_px:
        skip = "peak_near_edge"
    elif snr < min_snr:
        skip = "low_snr_peak"
    return PeakPosition(ra, dec, x_frac, y_frac, snr, skip)
