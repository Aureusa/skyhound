"""Sky coverage: which part of the sky an archive's data spans.

Every archive declares a ``Coverage``. ``coverage.check(coord, radius_arcsec)`` answers
whether a position (or a cone around it) is inside, partly inside, or outside the
footprint, so tools can say "this target is outside the Euclid Q1 area" before
running a query that would return nothing.

Kinds of coverage:

- ``AllSky``: the whole sky (Gaia, SIMBAD, DSS, ...).
- ``DecRange``: a declination band (e.g. Pan-STARRS 3pi: Dec > -30).
- ``MOCCoverage``: an IVOA Multi-Order Coverage map, from a file, a URL, or the CDS
  MOCServer by HiPS / VizieR ID. Downloaded once and cached.
- ``PointedCoverage``: archives of pointed observations (HST, JWST, ...) with no
  single footprint; the answer is always "unknown, search the archive".
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from astropy import units as u
from astropy.coordinates import Latitude, Longitude, SkyCoord

from skyhound.core.cache import Cache
from skyhound.core.errors import ArchiveUnavailableError

MOCSERVER_URL = "https://alasky.cds.unistra.fr/MocServer/query"


class CoverageStatus(StrEnum):
    INSIDE = "inside"
    """The position (and the whole cone, if a radius was given) is covered."""
    PARTIAL = "partial"
    """The cone overlaps the footprint edge: some, not all, of it is covered."""
    OUTSIDE = "outside"
    """Not covered: a query here will return nothing."""
    UNKNOWN = "unknown"
    """The archive has no fixed footprint, or the footprint could not be loaded."""


@dataclass(frozen=True)
class CoverageCheck:
    """The answer to 'does this archive cover this position?'."""

    status: CoverageStatus
    message: str
    ra_deg: float
    dec_deg: float
    radius_arcsec: float = 0.0
    archive: str | None = None

    @property
    def covered(self) -> bool | None:
        """True if inside or partial, False if outside, None if unknown."""
        if self.status is CoverageStatus.UNKNOWN:
            return None
        return self.status is not CoverageStatus.OUTSIDE

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": self.status.value,
            "covered": self.covered,
            "ra_deg": round(self.ra_deg, 7),
            "dec_deg": round(self.dec_deg, 7),
            "radius_arcsec": self.radius_arcsec,
            "message": self.message,
        }
        if self.archive:
            out["archive"] = self.archive
        return out


def _where(coord: SkyCoord, radius_arcsec: float) -> str:
    pos = f"(RA, Dec) = ({coord.ra.deg:.5f}, {coord.dec.deg:+.5f}) deg"
    return f"{pos} with radius {radius_arcsec:g} arcsec" if radius_arcsec > 0 else pos


class Coverage(ABC):
    """The sky footprint of an archive or survey."""

    def __init__(self, description: str) -> None:
        self.description = description
        """Human-readable footprint, e.g. 'Euclid Q1: EDF-N, EDF-S, EDF-F, LDN 1641'."""

    def check(self, coord: SkyCoord, radius_arcsec: float = 0.0) -> CoverageCheck:
        """Classify ``coord`` (plus a cone of ``radius_arcsec``) against the footprint."""
        if radius_arcsec < 0 or not math.isfinite(radius_arcsec):
            raise ValueError(f"radius_arcsec must be finite and >= 0, got {radius_arcsec}")
        icrs = coord.icrs
        status = self._status(icrs, float(radius_arcsec))
        where = _where(icrs, radius_arcsec)
        messages = {
            CoverageStatus.INSIDE: f"{where} is inside the footprint ({self.description}).",
            CoverageStatus.PARTIAL: (
                f"{where} is only partly inside the footprint ({self.description}); "
                "results near the edge will be incomplete."
            ),
            CoverageStatus.OUTSIDE: (
                f"{where} is outside the footprint ({self.description}). "
                "A query here will return nothing; use another archive "
                "(list_archives shows each archive's coverage)."
            ),
            CoverageStatus.UNKNOWN: self._unknown_message(where),
        }
        return CoverageCheck(
            status, messages[status], float(icrs.ra.deg), float(icrs.dec.deg), radius_arcsec
        )

    @abstractmethod
    def _status(self, coord: SkyCoord, radius_arcsec: float) -> CoverageStatus: ...

    def _unknown_message(self, where: str) -> str:
        return f"Coverage of {where} is unknown ({self.description})."

    @property
    def sky_fraction(self) -> float | None:
        """Fraction of the sky covered, if known without a download."""
        return None

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.kind, "description": self.description}
        if self.sky_fraction is not None:
            out["sky_fraction"] = round(self.sky_fraction, 6)
        return out

    @property
    def kind(self) -> str:
        return type(self).__name__.removesuffix("Coverage").lower() or "coverage"


class AllSky(Coverage):
    """Covers the whole sky."""

    def __init__(self, description: str = "all sky") -> None:
        super().__init__(description)

    def _status(self, coord: SkyCoord, radius_arcsec: float) -> CoverageStatus:
        return CoverageStatus.INSIDE

    @property
    def sky_fraction(self) -> float:
        return 1.0

    @property
    def kind(self) -> str:
        return "all_sky"


class DecRange(Coverage):
    """A declination band ``min_dec_deg <= Dec <= max_dec_deg`` (ICRS)."""

    def __init__(
        self, min_dec_deg: float = -90.0, max_dec_deg: float = 90.0, description: str = ""
    ) -> None:
        if not -90 <= min_dec_deg < max_dec_deg <= 90:
            raise ValueError(f"invalid Dec range [{min_dec_deg}, {max_dec_deg}]")
        self.min_dec_deg = min_dec_deg
        self.max_dec_deg = max_dec_deg
        super().__init__(description or f"{min_dec_deg:+g} <= Dec <= {max_dec_deg:+g} deg")

    def _status(self, coord: SkyCoord, radius_arcsec: float) -> CoverageStatus:
        dec = float(coord.dec.deg)
        r = radius_arcsec / 3600.0
        if dec - r >= self.min_dec_deg and dec + r <= self.max_dec_deg:
            return CoverageStatus.INSIDE
        if dec + r < self.min_dec_deg or dec - r > self.max_dec_deg:
            return CoverageStatus.OUTSIDE
        return CoverageStatus.PARTIAL

    @property
    def sky_fraction(self) -> float:
        lo, hi = math.radians(self.min_dec_deg), math.radians(self.max_dec_deg)
        return (math.sin(hi) - math.sin(lo)) / 2.0

    @property
    def kind(self) -> str:
        return "dec_range"


class PointedCoverage(Coverage):
    """Pointed observations (HST, JWST, ...): no single footprint to test against."""

    def __init__(self, description: str = "pointed observations") -> None:
        super().__init__(description)

    def _status(self, coord: SkyCoord, radius_arcsec: float) -> CoverageStatus:
        return CoverageStatus.UNKNOWN

    def _unknown_message(self, where: str) -> str:
        return (
            f"This archive holds {self.description}, so there is no fixed footprint. "
            f"Search the archive at {where} to see whether any observations exist."
        )

    @property
    def kind(self) -> str:
        return "pointed"


Downloader = Callable[[str], Path]
"""Downloads a URL to a temporary local file and returns its path."""


def _astropy_download(url: str) -> Path:
    from astropy.utils.data import download_file

    return Path(download_file(url, cache=False, timeout=60, show_progress=False))


_MAX_CONE_ORDER = 18
"""Finest HEALPix order (0.8 arcsec cells) for cones compared with a MOC. Some MOCServer
maps are order 29 (Gaia DR3), where a 1 degree cone would take many seconds to build."""


def _read_spatial_moc(path: Path) -> Any:
    """Read a FITS MOC as a spatial ``mocpy.MOC``, flattening a space-frequency one.

    The CDS MOCServer serves SF-MOCs for many datasets. Spatial MOCs may have no MOCDIM.
    """
    from astropy.io import fits
    from mocpy import MOC, SFMOC, FrequencyMOC

    if str(fits.getheader(path, 1).get("MOCDIM", "")).strip() != "FREQUENCY.SPACE":
        return MOC.from_fits(path)
    all_frequencies = FrequencyMOC.from_str("0/0-1")
    return MOC.from_sfmoc_frequency_fold(all_frequencies, SFMOC.from_fits(path))


class MOCCoverage(Coverage):
    """Footprint given by an IVOA MOC (FITS), loaded lazily and cached on disk.

    Give exactly one of ``path`` (local FITS file) or ``url``. Use
    ``MOCCoverage.from_mocserver("CDS/P/Euclid/Q1/VIS", ...)`` for anything the CDS
    MOCServer knows (HiPS surveys, VizieR catalogues).
    """

    def __init__(
        self,
        description: str,
        *,
        path: str | Path | None = None,
        url: str | None = None,
        downloader: Downloader = _astropy_download,
        cache: Cache | None = None,
    ) -> None:
        if (path is None) == (url is None):
            raise ValueError("give exactly one of path or url")
        super().__init__(description)
        self._path = Path(path) if path is not None else None
        self._url = url
        self._downloader = downloader
        self._cache = cache
        self._moc: Any = None

    @classmethod
    def from_mocserver(
        cls,
        dataset_id: str,
        description: str,
        *,
        order: int | None = None,
        **kwargs: Any,
    ) -> MOCCoverage:
        """MOC of a CDS dataset, e.g. 'CDS/P/Euclid/Q1/VIS' or 'CDS/I/355/gaiadr3'."""
        params: dict[str, Any] = {"ID": dataset_id, "get": "moc", "fmt": "fits"}
        if order is not None:
            params["order"] = order
        return cls(description, url=f"{MOCSERVER_URL}?{urlencode(params)}", **kwargs)

    @property
    def source(self) -> str:
        return str(self._path or self._url)

    def _local_file(self) -> Path:
        if self._path is not None:
            return self._path
        assert self._url is not None
        cache = self._cache or Cache()
        key = {"url": self._url}
        hit = cache.get("moc", key, ".fits")
        if hit is not None:
            return hit
        try:
            tmp = self._downloader(self._url)
        except Exception as exc:
            raise ArchiveUnavailableError(
                f"Could not download the coverage map from {self._url} "
                f"({type(exc).__name__}: {exc}). Try again later."
            ) from exc
        return cache.put("moc", key, tmp, ".fits", move=True)

    def load(self) -> Any:
        """The ``mocpy.MOC`` (downloaded and cached on first use)."""
        if self._moc is None:
            path = self._local_file()
            try:
                self._moc = _read_spatial_moc(path)
            except Exception as exc:
                raise ArchiveUnavailableError(
                    f"Could not read the coverage map from {self.source} "
                    f"(local file {path}; {type(exc).__name__}: {exc})."
                ) from exc
        return self._moc

    @property
    def is_loaded(self) -> bool:
        return self._moc is not None

    @property
    def sky_fraction(self) -> float | None:
        # Only report it if already loaded: describe() must not trigger downloads.
        return float(self.load().sky_fraction) if self.is_loaded else None

    def _status(self, coord: SkyCoord, radius_arcsec: float) -> CoverageStatus:
        from mocpy import MOC

        try:
            moc = self.load()
        except ArchiveUnavailableError:
            return CoverageStatus.UNKNOWN
        if moc.empty():
            # e.g. the MOCServer answers an unknown ID with a valid but empty MOC
            self._empty = True
            return CoverageStatus.UNKNOWN
        ra, dec = float(coord.ra.deg), float(coord.dec.deg)
        if radius_arcsec == 0:
            inside = moc.contains_lonlat(Longitude([ra] * u.deg), Latitude([dec] * u.deg))[0]
            return CoverageStatus.INSIDE if bool(inside) else CoverageStatus.OUTSIDE
        # The cone MOC over-covers the cone slightly (whole cells at its order),
        # so INSIDE is conservative and PARTIAL can fire within ~1 cell of the edge.
        cone = MOC.from_cone(
            Longitude(ra * u.deg),
            Latitude(dec * u.deg),
            radius=radius_arcsec * u.arcsec,
            max_depth=min(moc.max_order, _MAX_CONE_ORDER),
        )
        # Compare areas rather than testing cone.difference(moc).empty(): with mocpy 0.21
        # the difference came back empty for a cone wholly outside the Euclid Q1 MOC.
        overlap = cone.intersection(moc)
        if overlap.empty():
            return CoverageStatus.OUTSIDE
        if overlap.sky_fraction >= cone.sky_fraction * (1 - 1e-9):
            return CoverageStatus.INSIDE
        return CoverageStatus.PARTIAL

    def _unknown_message(self, where: str) -> str:
        if getattr(self, "_empty", False):
            return (
                f"The coverage map for {self.description} ({self.source}) is empty, so "
                f"coverage of {where} is unknown. Check the dataset ID."
            )
        return (
            f"Could not load the coverage map for {self.description} from {self.source}, "
            f"so coverage of {where} is unknown. Try again later or just run the query."
        )

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out["moc"] = self.source
        return out

    @property
    def kind(self) -> str:
        return "moc"


def mocserver_record(
    dataset_id: str, *, cache: Cache | None = None, timeout: float = 30.0
) -> dict[str, Any] | None:
    """Properties of a CDS dataset (HiPS survey or VizieR table), or None if unknown.

    E.g. ``hips_pixel_scale`` (deg), ``moc_sky_fraction``, ``dataproduct_type``,
    ``obs_title``, ``obs_copyright``, ``bib_reference``. Cached on disk.
    """
    import requests

    cache = cache or Cache()
    key = {"id": dataset_id}
    hit = cache.get_json("mocserver-record", key)
    if isinstance(hit, dict):
        return hit
    try:
        response = requests.get(
            MOCSERVER_URL,
            params={"ID": dataset_id, "get": "record", "fmt": "json"},
            timeout=timeout,
        )
        response.raise_for_status()
        records = response.json()
    except Exception as exc:
        raise ArchiveUnavailableError(
            f"Could not look up {dataset_id} at the CDS MOCServer "
            f"({type(exc).__name__}). Try again later."
        ) from exc
    record = records[0] if isinstance(records, list) and records else None
    if not isinstance(record, dict):
        return None
    cache.put_json("mocserver-record", key, record)
    return record
