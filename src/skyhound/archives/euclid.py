"""Euclid at the ESA Euclid Science Archive: DR1 (default) and Q1.

- Catalogues (cone search, ADQL) go through the archive's standard TAP service with
  pyvo. astroquery's ``Euclid.launch_job`` logs and swallows errors (returns ``None``),
  so it cannot tell a bad query from an outage.
- Cutouts and login use astroquery's ``Euclid`` client (cutout service).
- PSFs come from the MER PSF grid of the mosaic a cutout would use (``GRID_PSF`` in
  ``<schema>.aux_mosaic``): one 19200 x 19200 image per tile and band holding 160 x 160
  PSF stamps (120 px apart, 0.1"/px), plus a table of stamp centres and FWHMs. The file is
  1.5 GB, so only the rows around the nearest stamp are read (HTTP range requests on the
  data service, ~8 MB per PSF).

Releases (verified against the archive's TAP_SCHEMA, 2026-11-30):

- DR1 (DR1-Foundation, released 2026-11-12), schema ``dr1``. The MER catalogue is split:
  ``mer_catalogue_wide_survey`` (the Wide Survey, ~888 M rows) is used for cone
  searches; ``mer_catalogue_{wide_mode,deep_mode,deep_survey,deep_visits}`` hold the
  Deep and calibration fields in other processing modes (query them with ADQL).
- Q1 (2025), schema ``q1``, catalogue ``q1.mer_catalogue``.

astroquery's default table for the public environment, ``catalogue.mer_catalogue``,
no longer exists, so tables are always named explicitly here.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord

from skyhound.archives._common import finish_image
from skyhound.archives.base import Capability
from skyhound.archives.clients.remote_fits import RemoteFITS
from skyhound.archives.registry import register
from skyhound.archives.tap import ServiceFactory, TapArchive, TapEndpoint
from skyhound.core.auth import AuthMethod, Credentials
from skyhound.core.coverage import Coverage, MOCCoverage
from skyhound.core.errors import (
    ArchiveUnavailableError,
    AuthenticationFailedError,
    DataQualityError,
    InvalidQueryError,
    short_message,
)
from skyhound.core.limits import DEFAULT_MAX_CUTOUT_ARCSEC
from skyhound.core.output import output_path
from skyhound.core.psf import PSFResult, odd_size, save_psf
from skyhound.core.results import ImageResult

TAP_URL = "https://eas.esac.esa.int/tap-server/tap"
DATA_URL = "https://eas.esac.esa.int/sas-dd/data"
MER_PIXEL_ARCSEC = 0.1
PSF_CELL_PX = 120
"""MER PSF grid: stamps are centred every 120 px; the largest PSF window inside a cell."""
MAX_EUCLID_PSF_PX = 119
DEFAULT_EUCLID_PSF_PX = 101
MAX_STAMP_OFFSET_ARCSEC = 30.0
"""Refuse a grid stamp farther than this (2.5 grid cells): on a complete grid the nearest
stamp is at most 8.5" away; farther means the tile's PSF grid has a hole (no data) there."""
PSF_FILTERS = {
    # band -> filter_name in mosaic_product: Euclid bands plus the external MER bands
    "VIS": "VIS",
    "NIR_Y": "NIR_Y",
    "NIR_J": "NIR_J",
    "NIR_H": "NIR_H",
    **{f"{prefix}_{b}": f"DECAM_{b.lower()}" for prefix in ("DES", "DECAM") for b in "GRIZ"},
}
CUTOUT_ATTEMPTS = 3
CUTOUT_RETRY_WAIT_S = 5.0
_CUTOUT_LOCK = threading.Lock()


def _cutout_takes_ids() -> bool:
    """astroquery < 0.4.12 sends ``instrument`` and ``id`` with a cutout request; 0.4.12
    deprecated both (the file path is enough), so pass them only to older versions."""
    try:
        import astroquery

        parts = tuple(int(p) for p in re.findall(r"\d+", astroquery.__version__)[:3])
    except Exception:
        return True
    return parts < (0, 4, 12)


CUTOUT_IDS = _cutout_takes_ids()
"""One cutout request at a time per process: the ESA cutout service returns other
requests' cutouts when called concurrently (7 of 40 wrong with 4 parallel requests, Nov
2026), and sometimes answers HTTP 200 with an empty body."""

BANDS: dict[str, tuple[str, str]] = {
    # band name -> (filter_name in mosaic_product, instrument for the cutout service)
    "VIS": ("VIS", "VIS"),
    "NIR_Y": ("NIR_Y", "NISP"),
    "NIR_J": ("NIR_J", "NISP"),
    "NIR_H": ("NIR_H", "NISP"),
}
BAND_ALIASES = {
    "Y": "NIR_Y",
    "J": "NIR_J",
    "H": "NIR_H",
    "IE": "VIS",
    "YE": "NIR_Y",
    "JE": "NIR_J",
    "HE": "NIR_H",
}


def normalise_band(band: str | None) -> str:
    key = (band or "VIS").strip().upper().replace("-", "_")
    key = BAND_ALIASES.get(key, key)
    if key not in BANDS:
        raise InvalidQueryError(
            f"Unknown Euclid band {band!r}. Use one of: {', '.join(BANDS)} "
            "(Y, J, H are accepted as short forms)."
        )
    return key


@dataclass(frozen=True)
class EuclidRelease:
    key: str
    label: str
    schema: str
    catalogue_table: str
    mosaic_table: str
    doi: str
    year: int
    other_catalogues: tuple[str, ...] = ()


DR1 = EuclidRelease(
    key="dr1",
    label="Euclid DR1",
    schema="dr1",
    catalogue_table="dr1.mer_catalogue_wide_survey",
    mosaic_table="dr1.mosaic_product",
    doi="https://doi.org/10.57780/esa-d079c51",
    year=2026,
    other_catalogues=(
        "dr1.mer_catalogue_wide_mode",
        "dr1.mer_catalogue_deep_mode",
        "dr1.mer_catalogue_deep_survey",
        "dr1.mer_catalogue_deep_visits",
    ),
)
Q1 = EuclidRelease(
    key="q1",
    label="Euclid Q1",
    schema="q1",
    catalogue_table="q1.mer_catalogue",
    mosaic_table="q1.mosaic_product",
    doi="https://doi.org/10.57780/esa-2853f3b",
    year=2025,
)


def stc_polygon(stc_s: str) -> SkyCoord:
    """Vertices of an ``stc_s`` string such as 'Polygon J2000 ra1 dec1 ra2 dec2 ...'."""
    values = [float(v) for v in str(stc_s).split("J2000", 1)[1].split()]
    return SkyCoord(np.array(values[0::2]) * u.deg, np.array(values[1::2]) * u.deg)


def polygon_contains(stc_s: str, coord: SkyCoord) -> bool:
    """Is ``coord`` inside the ``stc_s`` polygon? (MOC at ~13 arcsec resolution.)"""
    from mocpy import MOC

    moc = MOC.from_polygon_skycoord(stc_polygon(stc_s), max_depth=14)
    return bool(moc.contains_skycoords(coord.icrs)[0])


def build_footprint_moc(
    tables: tuple[str, ...],
    *,
    filter_name: str = "VIS",
    max_depth: int = 10,
    tap_url: str = TAP_URL,
) -> Path:
    """MOC of a release: the union of the outlines in ``tables`` (MER tiles and observation
    stacks), as a temp FITS file. Used for DR1 until a DR1 MOC is published. Takes a few
    seconds; the result is cached.

    Observation stacks matter: some areas have stacks but no MER tile (e.g. the core of
    M81, whose MER tile 102160785 is missing from DR1-Foundation).
    """
    import pyvo
    from mocpy import MOC

    service = pyvo.dal.TAPService(tap_url)
    polygons: list[SkyCoord] = []
    for table_name in tables:
        table = service.search(
            f"SELECT stc_s FROM {table_name} WHERE filter_name = '{filter_name}'",
            maxrec=1_000_000,
        ).to_table()
        polygons.extend(stc_polygon(stc) for stc in table["stc_s"])
    if not polygons:
        raise ArchiveUnavailableError(f"No outlines found in {', '.join(tables)}")
    mocs = MOC.from_polygons(polygons, max_depth=max_depth)
    moc = mocs[0].union(*mocs[1:]) if len(mocs) > 1 else mocs[0]
    fd, name = tempfile.mkstemp(suffix=".fits")
    os.close(fd)
    moc.save(name, format="fits", overwrite=True)
    return Path(name)


def _validate_cutout(path: Path, coord: SkyCoord, size_arcsec: float) -> str | None:
    """Why a downloaded cutout is unusable (empty, unreadable, wrong position), or None."""
    from skyhound.archives._common import check_centre

    if not path.exists() or path.stat().st_size == 0:
        return "empty response"
    try:
        result = ImageResult.from_fits(path)
    except Exception as exc:
        return f"unreadable FITS ({type(exc).__name__})"
    try:
        check_centre(result, coord, size_arcsec)
    except ArchiveUnavailableError:
        return "cutout of the wrong position"
    return None


class EuclidArchive(TapArchive):
    """Shared implementation; subclasses pick a release."""

    euclid_release: ClassVar[EuclidRelease]
    capabilities = frozenset(
        {Capability.CONE_SEARCH, Capability.CUTOUT, Capability.ADQL, Capability.PSF}
    )
    bands = tuple(BANDS)
    endpoints = (TapEndpoint("ESA Euclid Science Archive", TAP_URL),)
    ra_column = "right_ascension"
    dec_column = "declination"
    default_columns = (
        "object_id",
        "right_ascension",
        "declination",
        "flux_vis_psf",
        "fluxerr_vis_psf",
        "flux_y_templfit",
        "flux_j_templfit",
        "flux_h_templfit",
        "fluxerr_h_templfit",
        "point_like_prob",
        "spurious_flag",
        "det_quality_flag",
        "vis_det",
        "kron_radius",
        "ellipticity",
        "segmentation_area",
        "mumax_minus_mag",
    )
    max_cutout_arcsec: ClassVar[float] = DEFAULT_MAX_CUTOUT_ARCSEC
    extra_tables_share_columns = True  # verified: all DR1 MER tables have the 17 defaults

    @property
    def extra_tables(self) -> dict[str, tuple[str, str]]:  # type: ignore[override]
        return {t: ("right_ascension", "declination") for t in self.euclid_release.other_catalogues}

    auth_method = AuthMethod.PASSWORD
    auth_required = False
    auth_host = "eas.esac.esa.int"
    auth_signup_url = "https://eas.esac.esa.int/sas/"

    def __init__(
        self,
        *,
        client: Any = None,
        service_factory: ServiceFactory | None = None,
        coverage: Coverage | None = None,
    ) -> None:
        super().__init__(service_factory)
        self._client = client  # injected (tests): shared by all threads
        # astroquery clients are not thread-safe (parallel batch workers got each other's
        # cutouts), so each thread gets its own; a login is replayed on new clients.
        self._local = threading.local()
        self._credentials: Credentials | None = None
        self._coverage = coverage or self._default_coverage()
        self._psf_files: dict[str, tuple[RemoteFITS, Any]] = {}
        self._psf_lock = threading.Lock()  # guards the two dicts, not the downloads
        self._psf_file_locks: dict[str, threading.Lock] = {}

    # Release-specific bits

    @classmethod
    def _default_coverage(cls) -> Coverage:
        raise NotImplementedError

    @property
    def release(self) -> str:  # type: ignore[override]
        return self.euclid_release.label

    @property
    def cone_table(self) -> str:  # type: ignore[override]
        return self.euclid_release.catalogue_table

    def coverage(self) -> Coverage:
        return self._coverage

    def citation(self) -> str:
        r = self.euclid_release
        return (
            f"This work has made use of the {r.label} data from the Euclid mission of the "
            f"European Space Agency (ESA), {r.year}, {r.doi}. Please also cite the "
            f"{r.label} papers describing the data products used."
        )

    # astroquery client (cutouts, login)

    @property
    def client(self) -> Any:
        """This thread's astroquery Euclid client (created on first use)."""
        if self._client is not None:
            return self._client
        client = getattr(self._local, "client", None)
        if client is None:
            from astroquery.esa.euclid import EuclidClass

            client = EuclidClass(environment="PDR")
            if self._credentials is not None:
                client.login(user=self._credentials.username, password=self._credentials.password)
            self._local.client = client
        return client

    def _login(self, credentials: Credentials) -> None:
        # astroquery logs login failures instead of raising, so check the result.
        self.client.login(user=credentials.username, password=credentials.password)
        if getattr(self.client, "_TapPlus__isLoggedIn", True) is False:
            raise AuthenticationFailedError(
                f"Login to '{self.name}' as '{credentials.username}' was rejected by the "
                "ESA Euclid archive. If the password is wrong, a person should re-run "
                f"`skyhound login {self.name}` in a terminal."
            )

        self._credentials = credentials

    def _logout(self) -> None:
        self._credentials = None
        self.client.logout()

    # Cutouts

    def _candidates(
        self, table_name: str, id_column: str, coord: SkyCoord, filter_name: str, radius: float
    ) -> list[dict[str, Any]]:
        """Images in ``table_name`` whose outline contains ``coord``: nearest centre first,
        then the latest release and creation date."""
        icrs = coord.icrs
        ra, dec = float(icrs.ra.deg), float(icrs.dec.deg)
        adql = (
            f"SELECT TOP 20 {id_column} AS image_id, file_path, file_name, data_set_release, "
            "creation_date, stc_s, "
            f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra!r}, {dec!r})) AS dist "
            f"FROM {table_name} WHERE filter_name = '{filter_name}' "
            f"AND 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra!r}, {dec!r}, {radius})) "
            "ORDER BY dist ASC, data_set_release DESC, creation_date DESC"
        )
        table, _, _ = self.run_adql(adql, 20)
        rows = [
            {k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in table.colnames}
            for r in table
        ]
        return [r for r in rows if polygon_contains(str(r["stc_s"]), icrs)]

    def _find_image(
        self, coord: SkyCoord, filter_name: str, *, allow_stacks: bool = True
    ) -> tuple[dict[str, Any], list[str]]:
        """The image to cut from: a MER mosaic tile containing ``coord`` if there is one,
        otherwise (if ``allow_stacks``) an observation stack (e.g. the M81 core has stacks
        but no MER tile)."""
        release = self.euclid_release
        tiles = self._candidates(release.mosaic_table, "tile_index", coord, filter_name, 0.5)
        if tiles:
            return {**tiles[0], "kind": "MER mosaic"}, []
        stacks = self._candidates(
            f"{release.schema}.observation_stack", "observation_id", coord, filter_name, 0.8
        )
        if stacks and not allow_stacks:
            raise ArchiveUnavailableError(
                f"No {release.label} MER mosaic covers this position; only observation stack "
                f"{stacks[0]['image_id']} does (not MER-processed: per-detector sky levels, "
                "often over-subtracted around large galaxies). Pass allow_stacks=True to use it."
            )
        if stacks:
            note = (
                f"No {release.label} MER mosaic covers this position, so the cutout is from "
                f"observation stack {stacks[0]['image_id']} (single-observation stack, not "
                "background-subtracted or MER-processed)."
            )
            return {**stacks[0], "kind": "observation stack"}, [note]
        icrs = coord.icrs
        raise ArchiveUnavailableError(
            f"No {release.label} {filter_name} image covers ({icrs.ra.deg:.5f}, "
            f"{icrs.dec.deg:+.5f}): neither a MER mosaic nor an observation stack. Try "
            "another band or check_coverage."
        )

    def cutout(
        self,
        coord: SkyCoord,
        size_arcsec: float,
        *,
        band: str | None = None,
        out_dir: Path | None = None,
        allow_stacks: bool = True,
    ) -> ImageResult:
        """Square-ish cutout of side ``size_arcsec`` from the MER mosaic covering ``coord``.

        Where no MER mosaic exists, an observation stack is used if ``allow_stacks`` (the
        result notes say so); its background is per detector quadrant, not MER-modelled."""
        band_key = normalise_band(band)
        if not 0 < size_arcsec <= self.max_cutout_arcsec:
            raise InvalidQueryError(
                f"size_arcsec must be > 0 and <= {self.max_cutout_arcsec:g}, got {size_arcsec:g}."
            )
        notes = list(self._require_coverage(coord))
        self.ensure_login()
        filter_name, instrument = BANDS[band_key]
        tile, image_notes = self._find_image(coord, filter_name, allow_stacks=allow_stacks)
        notes.extend(image_notes)
        server_file = f"{tile['file_path']}/{tile['file_name']}"
        params = {
            "ra_deg": float(coord.icrs.ra.deg),
            "dec_deg": float(coord.icrs.dec.deg),
            "size_arcsec": float(size_arcsec),
            "band": band_key,
        }
        dest = output_path(
            self.name, f"cutout_{band_key}", params, ".fits", coord=coord, out_dir=out_dir
        )
        # A fresh directory per call: astroquery returns every file in the output
        # directory when the download is compressed.
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            good: Path | None = None
            problems: list[str] = []
            for attempt in range(CUTOUT_ATTEMPTS):
                # Transient failures seen in Nov 2026: HTTP 500 "CTYPE1 not found" on NISP
                # stacks (astroquery then returns None), empty HTTP 200 bodies, and cutouts
                # of the wrong position under concurrent requests. Validate, then retry.
                if attempt:
                    time.sleep(CUTOUT_RETRY_WAIT_S)
                try:
                    request: dict[str, Any] = {
                        "file_path": server_file,
                        "coordinate": coord.icrs,
                        "radius": (size_arcsec / 2) * u.arcsec,
                        "output_file": str(Path(tmp) / f"cutout{attempt}.fits"),
                    }
                    if CUTOUT_IDS:
                        request.update(instrument=instrument, id=str(tile["image_id"]))
                    with _CUTOUT_LOCK:
                        files = self.client.get_cutout(**request)
                except Exception as exc:
                    raise ArchiveUnavailableError(
                        f"Euclid cutout service failed ({type(exc).__name__}: "
                        f"{short_message(exc)}). Try again later or check archive_status."
                    ) from exc
                fits_files = [Path(f) for f in (files or []) if re.search(r"\.fits?$", str(f))]
                if not fits_files:
                    problems.append("no file")
                    continue
                problem = _validate_cutout(fits_files[0], coord, size_arcsec)
                if problem is None:
                    good = fits_files[0]
                    break
                problems.append(problem)
            if good is None:
                raise ArchiveUnavailableError(
                    f"The Euclid cutout service did not return a usable cutout in "
                    f"{CUTOUT_ATTEMPTS} attempts ({'; '.join(problems)}). Try again later or "
                    "check archive_status."
                )
            if len(problems):
                notes.append(f"Retried after: {'; '.join(problems)}.")
            shutil.move(str(good), dest)
        return finish_image(
            self,
            dest,
            band=band_key,
            query={
                "cutout_service": "astroquery.esa.euclid.get_cutout",
                **params,
                "file_path": server_file,
                "image_kind": tile["kind"],
                "image_id": tile["image_id"],
            },
            service_url=TAP_URL,
            release=self.release,
            notes=notes,
            extra={"image": {k: v for k, v in tile.items() if k != "stc_s"}},
            expected=(coord, size_arcsec),
        )

    # PSFs

    def _psf_filter(self, band: str | None) -> tuple[str, str]:
        """(band label, filter_name) for a PSF request; Euclid and external MER bands."""
        key = (band or "VIS").strip().upper().replace("-", "_")
        key = BAND_ALIASES.get(key, key)
        if key not in PSF_FILTERS:
            raise InvalidQueryError(
                f"Unknown band {band!r} for Euclid PSFs. Use VIS, NIR_Y, NIR_J, NIR_H (Y, J, H) "
                "or an external MER band where the tile has one: DES_G, DES_R, DES_I, DES_Z."
            )
        return key, PSF_FILTERS[key]

    def _psf_grid(self, coord: SkyCoord, filter_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """The MER mosaic covering ``coord`` and the PSF file made with it: the GRID_PSF
        (stamps on a regular grid) if there is one, else the CATALOG PSF (21 px stamps at
        catalogue source positions; external bands such as DES only have this one)."""
        schema = self.euclid_release.schema
        tile, _ = self._find_image(coord, filter_name, allow_stacks=False)
        adql = (
            "SELECT x.file_name, x.file_path, x.stype, m.mosaic_product_oid "
            f"FROM {schema}.mosaic_product AS m JOIN {schema}.aux_mosaic AS x "
            "ON x.mosaic_product_oid = m.mosaic_product_oid "
            f"WHERE m.file_name = '{tile['file_name']}' AND x.stype IN ('GRID_PSF', 'PSF') "
            "ORDER BY x.stype ASC"
        )
        table, _, _ = self.run_adql(adql, 5)
        if len(table) == 0:
            raise ArchiveUnavailableError(
                f"The {self.release} archive lists no PSF file for mosaic {tile['file_name']} "
                f"({filter_name}). Use method='empirical' to estimate the PSF from stars."
            )
        row = {
            k: (table[0][k].item() if hasattr(table[0][k], "item") else table[0][k])
            for k in table.colnames
        }
        return tile, row

    def _psf_reader(self, file_name: str) -> tuple[RemoteFITS, Any]:
        """Remote reader and stamp table for a PSF grid file (cached per archive object).
        One lock per file, so parallel batch workers read different tiles at once."""
        with self._psf_lock:
            if file_name in self._psf_files:
                return self._psf_files[file_name]
            file_lock = self._psf_file_locks.setdefault(file_name, threading.Lock())
        with file_lock:
            if file_name not in self._psf_files:
                url = (
                    f"{DATA_URL}?file_name={file_name}"
                    f"&release={self.euclid_release.schema}&RETRIEVAL_TYPE=FILE"
                )
                reader = RemoteFITS(url)
                try:
                    stamps = reader.table(2)
                    reader.hdu(1)
                except Exception as exc:
                    raise ArchiveUnavailableError(
                        f"Could not read the Euclid PSF grid {file_name} "
                        f"({type(exc).__name__}: {short_message(exc)}). Try again later."
                    ) from exc
                with self._psf_lock:
                    self._psf_files[file_name] = (reader, stamps)
            return self._psf_files[file_name]

    def psf(
        self,
        coord: SkyCoord,
        *,
        band: str | None = None,
        size_px: int | None = None,
        method: str = "auto",
        out_dir: Path | None = None,
    ) -> PSFResult:
        """PSF of the MER mosaic at ``coord`` (the PSF of our cutouts), from the survey's
        own PSF grid: the stamp nearest the position (stamps are 12" apart). ``size_px``
        odd, <= 119 (default 101 = 10.1"). ``method='empirical'`` estimates it from stars
        in a cutout instead."""
        if method == "empirical":
            return super().psf(coord, band=band, size_px=size_px, method=method, out_dir=out_dir)
        if method not in ("auto", "model"):
            raise InvalidQueryError("method must be 'auto', 'model' or 'empirical'.")
        size = odd_size(size_px, default=DEFAULT_EUCLID_PSF_PX)
        if size > MAX_EUCLID_PSF_PX:
            raise InvalidQueryError(
                f"Euclid PSF stamps are {PSF_CELL_PX} px apart; size_px must be <= "
                f"{MAX_EUCLID_PSF_PX}."
            )
        notes = list(self._require_coverage(coord))
        band_key, filter_name = self._psf_filter(band)
        tile, grid = self._psf_grid(coord, filter_name)
        reader, stamps = self._psf_reader(str(grid["file_name"]))
        from astropy.wcs import WCS

        catalog = str(grid.get("stype", "GRID_PSF")) == "PSF"
        if catalog:
            # Packed 21 px stamps at catalogue sources: nearest by sky position.
            stamp_px = int(reader.hdu(1).header.get("STMPSIZE", 21))
            ra = np.asarray(stamps["RA"], float)
            dec = np.asarray(stamps["Dec"], float)
            sep = coord.icrs.separation(SkyCoord(ra * u.deg, dec * u.deg)).arcsec
            i = int(np.argmin(sep))
            offset_arcsec = float(sep[i])
            cx = int(np.rint(float(stamps["x_center"][i]) - 1))
            cy = int(np.rint(float(stamps["y_center"][i]) - 1))
            half = stamp_px // 2
            where = f'catalogue-source stamp {offset_arcsec:.1f}" from the position'
            if offset_arcsec > MAX_STAMP_OFFSET_ARCSEC:
                notes.append(
                    f'The nearest catalogue PSF stamp is {offset_arcsec:.0f}" away: it may '
                    "not represent the PSF here."
                )
            stamp_xy = [float(stamps["x_center"][i]), float(stamps["y_center"][i])]
        else:
            wcs = WCS(reader.hdu(1).header)
            px, py = (float(v) for v in wcs.world_to_pixel(coord.icrs))
            # Stamp table: centres in 1-based FITS pixels.
            sx, sy = np.asarray(stamps["x"], float) - 1, np.asarray(stamps["y"], float) - 1
            i = int(np.argmin((sx - px) ** 2 + (sy - py) ** 2))
            cx, cy = int(np.rint(sx[i])), int(np.rint(sy[i]))
            offset_arcsec = float(np.hypot(sx[i] - px, sy[i] - py)) * MER_PIXEL_ARCSEC
            half = size // 2
            where = (
                f'grid stamp nearest the position ({offset_arcsec:.1f}" away; stamps are '
                f'{PSF_CELL_PX * MER_PIXEL_ARCSEC:g}" apart)'
            )
            stamp_xy = [float(stamps["x"][i]), float(stamps["y"][i])]
            if offset_arcsec > MAX_STAMP_OFFSET_ARCSEC:
                raise DataQualityError(
                    f"The nearest stamp of the {filter_name} PSF grid of {tile['file_name']} "
                    f'is {offset_arcsec:.0f}" from the position (stamps are '
                    f'{PSF_CELL_PX * MER_PIXEL_ARCSEC:g}" apart): the grid has a hole here, '
                    "usually because the tile has no data at this position. Use a nearby "
                    "position, or check the image with get_cutout."
                )
        try:
            image = reader.image_section(1, cy - half, cy + half + 1, cx - half, cx + half + 1)
        except Exception as exc:
            raise ArchiveUnavailableError(
                f"Could not read the PSF stamp from {grid['file_name']} "
                f"({type(exc).__name__}: {short_message(exc)}). Try again later."
            ) from exc
        peak = np.unravel_index(int(np.argmax(image)), image.shape)
        if max(abs(peak[0] - half), abs(peak[1] - half)) > 1:
            raise ArchiveUnavailableError(
                f"The PSF stamp read from {grid['file_name']} is not centred (peak at {peak}); "
                "the file layout may have changed. Use method='empirical'."
            )
        notes.append(f"MER PSF {where}, mosaic {tile['file_name']}.")
        kind_label = "catalogue PSF" if catalog else "PSF grid"
        if catalog and size_px is None:
            size = 2 * half + 1
        if catalog:
            notes.append(
                f"This mosaic has no PSF grid, only {2 * half + 1} px catalogue PSF stamps "
                f'({(2 * half + 1) * MER_PIXEL_ARCSEC:.1f}" across): wings beyond that are cut '
                "off. Use method='empirical' if the wings matter."
            )
            if size > 2 * half + 1:
                notes.append(f"Requested size_px={size} is zero-padded beyond the stamp.")
        return save_psf(
            image,
            archive=self.name,
            citation=self.citation(),
            pixel_scale_arcsec=MER_PIXEL_ARCSEC,
            kind="survey model",
            source=f"{self.release} MER {kind_label} ({filter_name})",
            band=band_key,
            coord=coord,
            size_px=size,
            query={
                "ra_deg": float(coord.icrs.ra.deg),
                "dec_deg": float(coord.icrs.dec.deg),
                "band": band_key,
                "psf_file": f"{grid['file_path']}/{grid['file_name']}",
                "stamp_xy_fits": stamp_xy,
            },
            service_url=DATA_URL,
            release=self.release,
            notes=notes,
            extra={
                "image": {"mosaic": tile["file_name"], "tile_index": tile["image_id"]},
                "stamp_offset_arcsec": round(offset_arcsec, 2),
            },
            reported_fwhm_arcsec=float(stamps["FWHM"][i]),
            header_cards={
                "TILEID": (int(tile["image_id"]), "MER tile index"),
                "STMPOFF": (round(offset_arcsec, 2), "arcsec, stamp centre - position"),
            },
            out_dir=out_dir,
        )


@register
class EuclidDR1(EuclidArchive):
    name = "euclid-dr1"
    title = "Euclid DR1 (ESA)"
    description = (
        "Euclid Data Release 1 (DR1-Foundation, 2026): VIS and NISP Y/J/H imaging and the "
        "MER catalogue of the Wide Survey (~2,000 deg2) plus the Euclid Deep Fields. Cone "
        "search uses dr1.mer_catalogue_wide_survey; Deep-field catalogues "
        "(dr1.mer_catalogue_deep_*) are available through ADQL."
    )
    euclid_release = DR1

    @classmethod
    def _default_coverage(cls) -> Coverage:
        return MOCCoverage(
            "Euclid DR1: Wide Survey plus Deep and calibration fields (union of the MER tile "
            "and VIS observation-stack outlines)",
            url=f"{TAP_URL}#footprint={DR1.mosaic_table}+dr1.observation_stack:VIS:depth10",
            downloader=lambda _url: build_footprint_moc(
                (DR1.mosaic_table, "dr1.observation_stack")
            ),
        )


@register
class EuclidQ1(EuclidArchive):
    name = "euclid-q1"
    title = "Euclid Q1 (ESA)"
    description = (
        "Euclid Quick Release Q1 (2025): Euclid Deep Fields North, South, Fornax and "
        "LDN 1641, about 63 deg2. Cone search uses q1.mer_catalogue."
    )
    euclid_release = Q1

    @classmethod
    def _default_coverage(cls) -> Coverage:
        return MOCCoverage.from_mocserver(
            "CDS/P/Euclid/Q1/VIS",
            "Euclid Q1: Euclid Deep Fields North, South, Fornax and LDN 1641",
        )
