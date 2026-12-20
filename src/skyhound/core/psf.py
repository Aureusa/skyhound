"""Point-spread functions: the result type, FWHM measurement and saving.

Every PSF this package returns is a 2-D image on the survey's native pixel grid (unless
``oversampling`` > 1 says otherwise), normalised to sum 1, with its peak in the central
pixel of an odd-sized array, so it can be used directly as a convolution kernel for mock
images. The FITS header and the provenance sidecar say where it came from:

- ``kind = "survey model"``: the survey's own PSF model (e.g. Euclid MER PSF grids),
- ``kind = "library"``: a published PSF library (e.g. STScI's empirical HST/JWST PSFs),
- ``kind = "empirical"``: estimated here from isolated stars in an image of the field.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits

from skyhound.core.errors import DataQualityError, InvalidQueryError
from skyhound.core.output import output_path
from skyhound.core.provenance import Provenance, write_provenance

PSF_KINDS = ("survey model", "library", "empirical")
DEFAULT_PSF_SIZE_PX = 51
MAX_PSF_SIZE_PX = 401
CORE_RADIUS_FWHM = 3.5
"""The PSF core checked for masked pixels: within this many FWHM of the peak ..."""
CORE_LEVEL = 1e-3
"""... and where the brightest pixel at that radius is at least this fraction of the peak
(so the edge of a model that legitimately stops is not counted as a hole)."""
CENTROID_NOTE_PX = 0.25
"""Report the centroid offset in the notes when it is larger than this (pixels)."""


@dataclass(frozen=True)
class PSFResult:
    """A PSF image saved to disk (FITS, sum = 1, peak in the central pixel)."""

    path: Path
    shape: tuple[int, int]
    pixel_scale_arcsec: float
    fwhm_arcsec: float | None
    kind: str
    source: str
    band: str | None = None
    position: tuple[float, float] | None = None
    oversampling: int = 1
    archive: str | None = None
    provenance_path: Path | None = None
    notes: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "path": str(self.path),
            "shape": list(self.shape),
            "band": self.band,
            "pixel_scale_arcsec": round(self.pixel_scale_arcsec, 5),
            "fwhm_arcsec": None if self.fwhm_arcsec is None else round(self.fwhm_arcsec, 4),
            "kind": self.kind,
            "source": self.source,
            "normalisation": "sum = 1, peak in the central pixel",
        }
        if self.oversampling != 1:
            out["oversampling"] = self.oversampling
        if self.position:
            out["position_deg"] = [round(v, 7) for v in self.position]
        if self.archive:
            out["archive"] = self.archive
        if self.provenance_path:
            out["provenance"] = str(self.provenance_path)
        if self.notes:
            out["notes"] = list(self.notes)
        out.update(self.extra)
        return out


def odd_size(size_px: int | None, default: int = DEFAULT_PSF_SIZE_PX) -> int:
    """Validated odd PSF side length in pixels."""
    n = default if size_px is None else int(size_px)
    if not 3 <= n <= MAX_PSF_SIZE_PX:
        raise InvalidQueryError(f"size_px must be between 3 and {MAX_PSF_SIZE_PX}, got {n}.")
    return n if n % 2 else n + 1


def centre_crop(image: np.ndarray, size: int) -> np.ndarray:
    """Odd ``size`` x ``size`` window centred on the brightest pixel, zero-padded if needed."""
    image = np.nan_to_num(np.asarray(image, dtype=np.float64))
    cy, cx = (int(v) for v in np.unravel_index(int(np.argmax(image)), image.shape))
    half = size // 2
    out = np.zeros((size, size))
    y0, x0 = cy - half, cx - half
    ys = slice(max(y0, 0), min(y0 + size, image.shape[0]))
    xs = slice(max(x0, 0), min(x0 + size, image.shape[1]))
    out[ys.start - y0 : ys.stop - y0, xs.start - x0 : xs.stop - x0] = image[ys, xs]
    return out


def measure_fwhm(image: np.ndarray, pixel_scale_arcsec: float) -> float | None:
    """FWHM in arcsec from a 2-D Gaussian fit to the core (geometric mean of the axes).

    Returns None if the fit fails. Undersampled PSFs (FWHM < 2 px, e.g. Euclid VIS) are fit
    on the pixel values, which is adequate for reporting, not for precision work.
    """
    from scipy.optimize import curve_fit

    data = np.nan_to_num(np.asarray(image, dtype=np.float64))
    if data.ndim != 2 or not np.any(data > 0):
        return None
    cy, cx = (int(v) for v in np.unravel_index(int(np.argmax(data)), data.shape))
    half = min(10, cy, cx, data.shape[0] - 1 - cy, data.shape[1] - 1 - cx)
    if half < 2:
        return None
    core = data[cy - half : cy + half + 1, cx - half : cx + half + 1]
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]

    def gauss(
        xy: tuple[np.ndarray, np.ndarray],
        amp: float,
        x0: float,
        y0: float,
        sx: float,
        sy: float,
        bg: float,
    ) -> np.ndarray:
        x, y = xy
        model: np.ndarray = (
            amp * np.exp(-((x - x0) ** 2 / (2 * sx**2) + (y - y0) ** 2 / (2 * sy**2))) + bg
        )
        return model

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            popt, _ = curve_fit(
                gauss,
                (xx.ravel(), yy.ravel()),
                core.ravel(),
                p0=(core.max(), 0.0, 0.0, 1.0, 1.0, 0.0),
                maxfev=5000,
            )
    except (RuntimeError, ValueError):
        return None
    sx, sy = abs(popt[3]), abs(popt[4])
    if not (0.1 < sx < half * 2 and 0.1 < sy < half * 2):
        return None
    return float(2.3548 * np.sqrt(sx * sy) * pixel_scale_arcsec)


@dataclass(frozen=True)
class PSFChecks:
    """Quality numbers of a PSF image (pixels unless noted)."""

    core_radius_px: float
    core_bad_px: int  # NaN / inf / <= 0 pixels inside the core
    centroid_dx_px: float  # flux-weighted centroid minus the central pixel
    centroid_dy_px: float
    support_inner_px: float | None  # radius of the nearest pixel that is exactly 0
    support_outer_px: float | None  # radius of the farthest non-zero pixel
    window_half_px: int
    wing_holes_px: int = 0  # NaN / 0 pixels outside the core, enclosed by the model
    wing_hole_flux: float = 0.0  # their estimated flux (azimuthal median), fraction of total


def check_psf(image: np.ndarray, fwhm_px: float | None) -> PSFChecks:
    """Masked pixels in the core, centroid offset and model support of a PSF image.

    The core is the disc of ``CORE_RADIUS_FWHM`` x FWHM (at least 3 px) around the
    brightest pixel, clipped to the image, restricted to radii where the PSF is still
    bright somewhere (ring maximum >= ``CORE_LEVEL`` x peak): any NaN, zero or negative
    pixel there is "bad" (catches cut-off and masked stamps). Outside the core, NaN or zero
    pixels enclosed by non-zero ones are "wing holes" (a model's support edge is not one).
    ``support_*`` are set only if the image is exactly zero somewhere outside the core,
    i.e. the model stops before the window edge.
    """
    from scipy.ndimage import binary_fill_holes

    raw = np.asarray(image, dtype=np.float64)
    data = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    cy, cx = (int(v) for v in np.unravel_index(int(np.argmax(data)), data.shape))
    yy, xx = np.indices(data.shape)
    r = np.hypot(yy - cy, xx - cx)
    half = int(min(cy, cx, data.shape[0] - 1 - cy, data.shape[1] - 1 - cx))
    core_r = min(max(3.0, CORE_RADIUS_FWHM * (fwhm_px or 0.0)), max(half, 1))
    ring = np.rint(r).astype(int)
    peak = float(data[cy, cx])
    ring_max = np.zeros(int(ring.max()) + 1)
    np.maximum.at(ring_max, ring.ravel(), data.ravel())
    core = (r <= core_r) & (ring_max[ring] >= CORE_LEVEL * peak)
    bad = int(np.sum(core & ~(np.isfinite(raw) & (raw > 0))))
    total = float(data.sum())
    cyc = float((data * yy).sum()) / total - cy if total > 0 else 0.0
    cxc = float((data * xx).sum()) / total - cx if total > 0 else 0.0
    zero = (raw == 0) & ~core
    inner = float(r[zero].min()) if zero.any() else None
    nonzero = data != 0
    outer = float(r[nonzero].max()) if inner is not None and nonzero.any() else None
    model = np.isfinite(raw) & (raw != 0)
    holes = binary_fill_holes(model) & ~model & ~core
    hole_flux = 0.0
    if holes.any() and total > 0:
        for rad in np.unique(ring[holes]):
            same = model & (ring == rad)
            if same.any():
                hole_flux += float(np.median(data[same])) * int(np.sum(holes & (ring == rad)))
        hole_flux /= float(total)
    return PSFChecks(core_r, bad, cxc, cyc, inner, outer, half, int(holes.sum()), hole_flux)


def _quality_notes(
    checks: PSFChecks, kind: str, source: str, scale: float, raw_sum: float
) -> list[str]:
    """Refuse a model/library PSF with a damaged core; describe centroid and support."""
    notes: list[str] = []
    if checks.core_bad_px:
        msg = (
            f"The {source} PSF has {checks.core_bad_px} masked, zero or non-finite pixels "
            f'within {checks.core_radius_px * scale:.2f}" of its peak'
        )
        if kind != "empirical":
            raise DataQualityError(
                f"{msg}: the model is damaged at this position (a hole or cut-off in the "
                "archive's PSF product). Use a nearby position or method='empirical'."
            )
        notes.append(f"{msg}; treat the core with care.")
    if checks.wing_holes_px:
        notes.append(
            f"{checks.wing_holes_px} pixels in the wings are masked or zero inside the model "
            f"(about {100 * checks.wing_hole_flux:.3f} % of the flux is missing there)."
        )
    off = float(np.hypot(checks.centroid_dx_px, checks.centroid_dy_px))
    if off > CENTROID_NOTE_PX:
        notes.append(
            f'The PSF centroid is {off:.2f} px ({off * scale:.3f}") from the central pixel '
            "(header CENTDX/CENTDY): convolving with it as is shifts the image by that "
            "much. Recentre it (e.g. scipy.ndimage.shift) if astrometry matters."
        )
    if checks.support_inner_px is not None and checks.support_outer_px is not None:
        notes.append(
            f'The model is zero beyond r = {checks.support_inner_px * scale:.2f}"-'
            f'{checks.support_outer_px * scale:.2f}" (header SUPPIN/SUPPOUT), inside the '
            f'{(2 * checks.window_half_px + 1) * scale:.1f}" window; its sum before '
            f"normalisation was {raw_sum:.3f} (RAWSUM). Wings beyond the model are missing."
        )
    return notes


def save_psf(
    image: np.ndarray,
    *,
    archive: str,
    citation: str,
    pixel_scale_arcsec: float,
    kind: str,
    source: str,
    band: str | None,
    coord: SkyCoord | None,
    size_px: int | None,
    query: Mapping[str, Any],
    service_url: str | None = None,
    release: str | None = None,
    notes: Sequence[str] = (),
    extra: Mapping[str, Any] | None = None,
    oversampling: int = 1,
    reported_fwhm_arcsec: float | None = None,
    header_cards: Mapping[str, tuple[Any, str]] | None = None,
    out_dir: str | Path | None = None,
) -> PSFResult:
    """Crop to an odd size around the peak, normalise to sum 1, check, write FITS +
    provenance. Raises ``DataQualityError`` for a model or library PSF with masked pixels
    in its core (see ``check_psf``); ``header_cards`` are extra FITS cards (value, comment)."""
    if kind not in PSF_KINDS:
        raise ValueError(f"kind must be one of {PSF_KINDS}")
    size = odd_size(size_px, default=min(image.shape[0], image.shape[1]) | 1)
    psf = centre_crop(image, size)
    total = float(psf.sum())
    if not np.isfinite(total) or total <= 0:
        raise InvalidQueryError(f"The {source} PSF is empty or not finite; nothing saved.")
    psf = psf / total
    effective_scale = pixel_scale_arcsec / oversampling
    fwhm = measure_fwhm(psf, effective_scale)
    fwhm_px = None if fwhm is None else fwhm / effective_scale
    # Masked pixels: on the image as given (centre_crop turns NaN into 0); centroid and
    # support: on the PSF as saved.
    shape = check_psf(psf, fwhm_px)
    given = check_psf(image, fwhm_px)
    checks = PSFChecks(
        shape.core_radius_px,
        given.core_bad_px,
        shape.centroid_dx_px,
        shape.centroid_dy_px,
        shape.support_inner_px,
        shape.support_outer_px,
        shape.window_half_px,
        given.wing_holes_px,
        given.wing_hole_flux,
    )
    notes = [*notes, *_quality_notes(checks, kind, source, effective_scale, total)]

    params = {**dict(query), "size_px": size}
    dest = output_path(
        archive, f"psf_{band or 'image'}", params, ".fits", coord=coord, out_dir=out_dir
    )
    header = fits.Header()
    header["PSFKIND"] = (kind, "survey model / library / empirical")
    header["PSFSRC"] = source[:68]
    header["BAND"] = (band or "", "band / filter")
    header["PIXSCALE"] = (effective_scale, "arcsec per PSF pixel")
    header["OVERSAMP"] = (oversampling, "PSF pixels per native survey pixel")
    header["NORMSUM"] = (1.0, "PSF normalised to sum 1")
    header["RAWSUM"] = (total, "sum before normalisation (inside this window)")
    if fwhm is not None:
        header["FWHM"] = (round(fwhm, 5), "arcsec, 2-D Gaussian fit")
    if reported_fwhm_arcsec is not None:
        header["FWHMSRC"] = (round(reported_fwhm_arcsec, 5), "arcsec, as reported by the source")
    if coord is not None:
        header["RA"] = (float(coord.icrs.ra.deg), "requested position, deg")
        header["DEC"] = (float(coord.icrs.dec.deg), "requested position, deg")
    header["CENTDX"] = (round(checks.centroid_dx_px, 4), "px, flux centroid - central pixel (x)")
    header["CENTDY"] = (round(checks.centroid_dy_px, 4), "px, flux centroid - central pixel (y)")
    if checks.support_inner_px is not None and checks.support_outer_px is not None:
        header["SUPPIN"] = (
            round(checks.support_inner_px * effective_scale, 3),
            "arcsec, model is 0 from this radius",
        )
        header["SUPPOUT"] = (
            round(checks.support_outer_px * effective_scale, 3),
            "arcsec, last non-zero radius",
        )
    for key, (value, comment) in (header_cards or {}).items():
        header[key] = (value, comment)
    fits.PrimaryHDU(psf.astype(np.float32), header=header).writeto(dest, overwrite=True)

    prov = Provenance(
        archive=archive,
        query={"psf": True, **params},
        service_url=service_url,
        release=release,
        citation=citation,
        extra={"psf": {"kind": kind, "source": source}, **dict(extra or {})},
    )
    if notes:
        prov.extra["notes"] = list(notes)
    prov.extra["checks"] = {
        "centroid_offset_px": [round(checks.centroid_dx_px, 4), round(checks.centroid_dy_px, 4)],
        "core_radius_arcsec": round(checks.core_radius_px * effective_scale, 3),
        "core_bad_pixels": checks.core_bad_px,
        "wing_hole_pixels": checks.wing_holes_px,
        "wing_hole_flux_fraction": round(checks.wing_hole_flux, 6),
    }
    more: dict[str, Any] = {}
    if reported_fwhm_arcsec is not None:
        more["reported_fwhm_arcsec"] = round(reported_fwhm_arcsec, 4)
    return PSFResult(
        path=dest,
        shape=(size, size),
        pixel_scale_arcsec=effective_scale,
        fwhm_arcsec=fwhm,
        kind=kind,
        source=source,
        band=band,
        position=(float(coord.icrs.ra.deg), float(coord.icrs.dec.deg)) if coord else None,
        oversampling=oversampling,
        archive=archive,
        provenance_path=write_provenance(dest, prov),
        notes=tuple(notes),
        extra=more,
    )
