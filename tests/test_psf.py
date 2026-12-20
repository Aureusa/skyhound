"""Offline tests for PSFs: core helpers, remote FITS sections, libraries, Euclid grid,
empirical PSFs from a synthetic star field, and PSF batches."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from skyhound.archives.clients import stdpsf
from skyhound.archives.clients.remote_fits import RangeNotSupportedError, RemoteFITS
from skyhound.core.errors import ArchiveUnavailableError, DataQualityError, InvalidQueryError
from skyhound.core.psf import centre_crop, check_psf, measure_fwhm, odd_size, save_psf


def gaussian(n: int, sigma: float, x0: float = 0.0, y0: float = 0.0) -> np.ndarray:
    half = n // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    return np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2))


# core.psf


def test_odd_size_and_limits() -> None:
    assert odd_size(None) == 51
    assert odd_size(24) == 25
    with pytest.raises(InvalidQueryError):
        odd_size(1)


def test_centre_crop_pads_and_centres() -> None:
    img = np.zeros((10, 10))
    img[2, 3] = 1.0
    out = centre_crop(img, 7)
    assert out.shape == (7, 7)
    assert out[3, 3] == 1.0


def test_measure_fwhm_of_gaussian() -> None:
    sigma = 2.0
    fwhm = measure_fwhm(gaussian(41, sigma), pixel_scale_arcsec=0.5)
    assert fwhm == pytest.approx(2.3548 * sigma * 0.5, rel=0.02)


def test_save_psf_normalises_and_writes(tmp_path: Path) -> None:
    result = save_psf(
        gaussian(31, 1.5) * 7.0,
        archive="test",
        citation="cite me",
        pixel_scale_arcsec=0.2,
        kind="survey model",
        source="unit test",
        band="r",
        coord=SkyCoord(10, 20, unit="deg"),
        size_px=21,
        query={"a": 1},
        out_dir=tmp_path,
    )
    data = fits.getdata(result.path)
    header = fits.getheader(result.path)
    assert data.shape == (21, 21)
    assert data.sum() == pytest.approx(1.0, abs=1e-5)
    assert np.unravel_index(data.argmax(), data.shape) == (10, 10)
    assert header["PSFKIND"] == "survey model" and header["PIXSCALE"] == 0.2
    assert result.provenance_path and result.provenance_path.exists()
    assert result.summary()["fwhm_arcsec"] == pytest.approx(2.3548 * 1.5 * 0.2, rel=0.03)


def _save(tmp_path: Path, image: np.ndarray, kind: str = "survey model") -> Any:
    return save_psf(
        image,
        archive="test",
        citation="c",
        pixel_scale_arcsec=0.1,
        kind=kind,
        source="unit test",
        band="r",
        coord=SkyCoord(10, 20, unit="deg"),
        size_px=None,
        query={"n": int(np.nansum(image) * 1e6)},
        out_dir=tmp_path,
    )


def test_model_psf_with_a_hole_in_the_core_is_refused(tmp_path: Path) -> None:
    img = gaussian(41, 2.0)
    img[19:21, 22:24] = 0.0  # masked pixels 2-3 px from the peak
    with pytest.raises(DataQualityError, match="damaged"):
        _save(tmp_path, img)
    half = gaussian(41, 2.0)
    half[:19] = 0.0  # cut-off stamp: the lower half is missing
    with pytest.raises(DataQualityError):
        _save(tmp_path, half)
    nan = gaussian(41, 2.0)
    nan[20, 18] = np.nan
    with pytest.raises(DataQualityError):
        _save(tmp_path, nan)
    # empirical PSFs are not refused, only flagged
    result = _save(tmp_path, img, kind="empirical")
    assert any("masked" in n for n in result.notes)


def test_wing_holes_centroid_and_support_are_reported(tmp_path: Path) -> None:
    img = gaussian(61, 2.0)
    img[30, 50] = 0.0  # a hole 20 px out, enclosed by the model
    checks = check_psf(img, 2.3548 * 2.0)
    assert checks.core_bad_px == 0 and checks.wing_holes_px == 1
    assert 0 < checks.wing_hole_flux < 1e-6
    result = _save(tmp_path, img)
    assert any("wings" in n for n in result.notes)

    shifted = gaussian(41, 3.0, x0=0.45, y0=0.0)
    result = _save(tmp_path, shifted)
    header = fits.getheader(result.path)
    assert header["CENTDX"] == pytest.approx(0.45, abs=0.02) and abs(header["CENTDY"]) < 0.02
    assert any("centroid" in n for n in result.notes)
    assert not any("centroid" in n for n in _save(tmp_path, gaussian(41, 3.0)).notes)

    yy, xx = np.mgrid[-30:31, -30:31]
    truncated = gaussian(61, 2.0) * (np.hypot(xx, yy) <= 14)  # model stops at r = 14 px
    result = _save(tmp_path, truncated)
    header = fits.getheader(result.path)
    assert header["SUPPIN"] == pytest.approx(1.5, abs=0.1)
    assert any("zero beyond" in n for n in result.notes)
    assert "SUPPIN" not in fits.getheader(_save(tmp_path, gaussian(41, 3.0)).path)


# Remote FITS via a fake HTTP session


class FakeResponse:
    def __init__(self, body: bytes, status: int, total: int) -> None:
        self.content, self.status_code = body, status
        self.headers = {"Content-Range": f"bytes 0-0/{total}"}

    def raise_for_status(self) -> None:
        pass

    def close(self) -> None:
        pass


class RangeSession:
    def __init__(self, blob: bytes, honour_range: bool = True) -> None:
        self.blob, self.honour, self.calls = blob, honour_range, 0

    def get(self, url: str, headers: dict[str, str], **_: Any) -> FakeResponse:
        self.calls += 1
        if not self.honour:
            return FakeResponse(self.blob, 200, len(self.blob))
        start, stop = (int(v) for v in headers["Range"].removeprefix("bytes=").split("-"))
        return FakeResponse(self.blob[start : stop + 1], 206, len(self.blob))


def grid_file(cell: int = 20, ncell: int = 4) -> bytes:
    """A small Euclid-like PSF grid: ncell x ncell Gaussian stamps, WCS, stamp table."""
    n = cell * ncell
    img = np.zeros((n, n), np.float32)
    rows = []
    for i in range(ncell):
        for j in range(ncell):
            cy, cx = cell // 2 + i * cell, cell // 2 + j * cell
            sigma = 1.0 + 0.1 * (i * ncell + j)
            stamp = gaussian(cell - 1, sigma)
            stamp /= stamp.sum()
            img[cy - cell // 2 + 1 : cy + cell // 2, cx - cell // 2 + 1 : cx + cell // 2] = stamp
            rows.append((cx + 1.0, cy + 1.0, 2.3548 * sigma * 0.1))
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [61.0, -48.0]
    wcs.wcs.crpix = [n / 2, n / 2]
    wcs.wcs.cd = [[-0.1 / 3600, 0], [0, 0.1 / 3600]]
    table = Table(rows=rows, names=("x", "y", "FWHM"), dtype=("f8", "f8", "f8"))
    hdul = fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(img, header=wcs.to_header(), name="PSF image"),
            fits.BinTableHDU(table, name="Stamps information"),
        ]
    )
    buf = io.BytesIO()
    hdul.writeto(buf)
    return buf.getvalue()


def test_remote_fits_reads_headers_sections_and_tables() -> None:
    blob = grid_file()
    local = fits.open(io.BytesIO(blob))
    remote = RemoteFITS("http://x/grid.fits", session=RangeSession(blob))  # type: ignore[arg-type]
    assert remote.hdu(1).header["NAXIS1"] == 80
    section = remote.image_section(1, 5, 15, 25, 35)
    np.testing.assert_allclose(section, local[1].data[5:15, 25:35])
    table = remote.table(2)
    assert len(table) == 16 and table["x"][0] == 11.0
    assert remote.total_size == len(blob)


class FlakySession(RangeSession):
    """Fails the first ``fail`` requests (dropped connection, or an HTTP status)."""

    def __init__(self, blob: bytes, fail: int, status: int | None = None) -> None:
        super().__init__(blob)
        self.fail, self.status = fail, status

    def get(self, url: str, headers: dict[str, str], **kw: Any) -> FakeResponse:
        if self.fail > 0:
            self.fail -= 1
            self.calls += 1
            if self.status is None:
                raise requests.ConnectionError("Remote end closed connection without response")
            resp = requests.Response()
            resp.status_code = self.status
            raise requests.HTTPError(f"{self.status}", response=resp)
        return super().get(url, headers, **kw)


def test_remote_fits_retries_transient_errors() -> None:
    blob = grid_file()
    session = FlakySession(blob, fail=2)
    remote = RemoteFITS("http://x", session=session, retry_wait_s=0)  # type: ignore[arg-type]
    assert remote.hdu(1).header["NAXIS1"] == 80
    remote = RemoteFITS(
        "http://x",
        session=FlakySession(blob, fail=1, status=503),  # type: ignore[arg-type]
        retry_wait_s=0,
    )
    assert remote.hdu(0) is not None
    with pytest.raises(requests.ConnectionError):
        RemoteFITS(
            "http://x",
            session=FlakySession(blob, fail=5),  # type: ignore[arg-type]
            retry_wait_s=0,
        ).hdu(0)
    with pytest.raises(requests.HTTPError):  # 404 is not retried
        RemoteFITS(
            "http://x",
            session=FlakySession(blob, fail=1, status=404),  # type: ignore[arg-type]
            retry_wait_s=0,
        ).hdu(0)


def test_remote_fits_refuses_servers_without_ranges() -> None:
    remote = RemoteFITS("http://x", session=RangeSession(grid_file(), honour_range=False))  # type: ignore[arg-type]
    with pytest.raises(RangeNotSupportedError):
        remote.hdu(0)


def test_euclid_psf_uses_nearest_grid_stamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skyhound.archives.euclid import EuclidDR1
    from skyhound.core.coverage import AllSky

    blob = grid_file()
    archive = EuclidDR1(coverage=AllSky())
    monkeypatch.setattr(EuclidDR1, "PSF_CELL", 20, raising=False)
    monkeypatch.setattr(
        archive,
        "_psf_grid",
        lambda coord, filt: (
            {"file_name": "mosaic.fits", "image_id": 1},
            {"file_name": "grid.fits", "file_path": "/data"},
        ),
    )
    reader = RemoteFITS("http://x/grid.fits", session=RangeSession(blob))  # type: ignore[arg-type]
    monkeypatch.setattr(archive, "_psf_reader", lambda name: (reader, reader.table(2)))
    wcs = WCS(fits.open(io.BytesIO(blob))[1].header)
    # Position on the stamp centred at 0-based pixel (30, 50): row i=2, column j=1.
    coord = wcs.pixel_to_world(31.0, 50.5)
    result = archive.psf(coord, band="VIS", size_px=15, out_dir=tmp_path)
    data = fits.getdata(result.path)
    assert data.shape == (15, 15) and data.sum() == pytest.approx(1.0, abs=1e-5)
    assert result.kind == "survey model"
    expected_sigma = 1.0 + 0.1 * (2 * 4 + 1)
    assert result.summary()["reported_fwhm_arcsec"] == pytest.approx(
        2.3548 * expected_sigma * 0.1, rel=1e-3
    )
    header = fits.getheader(result.path)
    assert header["TILEID"] == 1 and header["STMPOFF"] < 0.2
    with pytest.raises(InvalidQueryError):
        archive.psf(coord, band="VIS", size_px=151, out_dir=tmp_path)


def test_euclid_psf_refuses_a_far_stamp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A hole in the PSF grid (stamps missing from the table) must not give a PSF from
    elsewhere in the tile."""
    from skyhound.archives import euclid
    from skyhound.archives.euclid import EuclidDR1
    from skyhound.core.coverage import AllSky

    blob = grid_file()
    archive = EuclidDR1(coverage=AllSky())
    monkeypatch.setattr(
        archive,
        "_psf_grid",
        lambda coord, filt: (
            {"file_name": "mosaic.fits", "image_id": 1},
            {"file_name": "grid.fits", "file_path": "/data"},
        ),
    )
    reader = RemoteFITS("http://x/grid.fits", session=RangeSession(blob))  # type: ignore[arg-type]
    table = reader.table(2)
    keep = ~((table["x"] == 31.0) & (table["y"] == 51.0))  # drop the stamp at (30, 50)
    monkeypatch.setattr(archive, "_psf_reader", lambda name: (reader, table[keep]))
    monkeypatch.setattr(euclid, "MAX_STAMP_OFFSET_ARCSEC", 1.5)  # grid cells here are 2"
    coord = WCS(fits.open(io.BytesIO(blob))[1].header).pixel_to_world(30.0, 50.0)
    with pytest.raises(DataQualityError, match="hole"):
        archive.psf(coord, band="VIS", size_px=15, out_dir=tmp_path)


# HST / JWST library


def stdpsf_file(path: Path, empty_first: bool = False) -> Path:
    cube = np.stack([gaussian(101, 4.0 * (1 + k / 10)) for k in range(4)]).astype(np.float32)
    cube /= cube[:, 2::4, 2::4].sum(axis=(1, 2))[:, None, None]
    if empty_first:
        cube[0] = 0
    header = fits.Header()
    header["NXPSFS"], header["NYPSFS"] = 2, 2
    header["IPSFX01"], header["IPSFX02"] = 0, 4096
    header["JPSFY01"], header["JPSFY02"] = 0, 4096
    fits.PrimaryHDU(cube, header=header).writeto(path)
    return path


def test_library_native_psf_and_choice(tmp_path: Path) -> None:
    psf, _, _ = stdpsf.native_psf(stdpsf_file(tmp_path / "a.fits"))
    assert psf.shape == (25, 25) and psf.sum() == pytest.approx(1.0, rel=1e-3)
    assert np.unravel_index(psf.argmax(), psf.shape) == (12, 12)
    _, _, k2 = stdpsf.native_psf(stdpsf_file(tmp_path / "b.fits", empty_first=True), (0, 0))
    assert k2 != 0

    entries = [
        stdpsf.LibraryEntry("HST", "WFC3UV", None, "F814W", "u1"),
        stdpsf.LibraryEntry("HST", "ACSWFC", None, "F814W", "u2", "SM3"),
        stdpsf.LibraryEntry("HST", "ACSWFC", None, "F814W", "u3"),
        stdpsf.LibraryEntry("JWST", "NIRCAM", "NRCB1", "F200W", "u4"),
        stdpsf.LibraryEntry("JWST", "NIRCAM", "NRCA1", "F200W", "u5"),
    ]
    assert stdpsf.choose(entries, "HST", "F814W").url == "u3"
    assert stdpsf.choose(entries, "HST", "F814W", "WFC3UV").url == "u1"
    assert stdpsf.choose(entries, "JWST", "F200W").url == "u5"
    assert stdpsf.choose(entries, "JWST", "F200W", "NIRCAM", "NRCB1").url == "u4"
    with pytest.raises(LookupError, match="Available"):
        stdpsf.choose(entries, "HST", "F999W")


def test_mast_psf_band_syntax() -> None:
    from skyhound.archives.mast import parse_psf_band

    assert parse_psf_band("HST:F814W") == ("HST", None, None, "F814W")
    assert parse_psf_band("hst:wfc3ir:f160w") == ("HST", "WFC3IR", None, "F160W")
    assert parse_psf_band("JWST:F200W") == ("JWST", "NIRCAM", None, "F200W")
    assert parse_psf_band("JWST:NRCB1:F200W") == ("JWST", "NIRCAM", "NRCB1", "F200W")
    with pytest.raises(InvalidQueryError):
        parse_psf_band("TESS")


# Empirical PSF on a synthetic field


class FakeImageArchive:
    name = "fake-images"
    max_cutout_arcsec = 600.0
    release = "test"

    def __init__(self, path: Path) -> None:
        self.path = path

    def citation(self) -> str:
        return "fake"

    def cutout(self, coord: SkyCoord, size: float, *, band: str | None, out_dir: Path) -> Any:
        class R:
            path = self.path
            band = "r"
            notes: tuple[str, ...] = ()

        return R()


def star_field(tmp_path: Path, sigma_px: float, linear: bool = True) -> tuple[Path, Table]:
    rng = np.random.default_rng(1)
    n, scale = 600, 0.5
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.0, 2.0]
    wcs.wcs.crpix = [n / 2, n / 2]
    wcs.wcs.cd = [[-scale / 3600, 0], [0, scale / 3600]]
    img = rng.normal(0, 1.0, (n, n))
    yy, xx = np.mgrid[:n, :n]
    xs = rng.uniform(40, n - 40, 40)
    ys = rng.uniform(40, n - 40, 40)
    gmag = rng.uniform(15, 18, 40)
    for x, y, g in zip(xs, ys, gmag, strict=True):
        flux = 10 ** (-0.4 * (g - 25))
        box = (slice(int(y) - 15, int(y) + 16), slice(int(x) - 15, int(x) + 16))
        img[box] += (
            flux
            / (2 * np.pi * sigma_px**2)
            * np.exp(-((xx[box] - x) ** 2 + (yy[box] - y) ** 2) / (2 * sigma_px**2))
        )
    if not linear:
        img = np.log10(np.clip(img, 1, None))
    path = tmp_path / "field.fits"
    fits.PrimaryHDU(img.astype(np.float32), header=wcs.to_header()).writeto(path)
    world = wcs.pixel_to_world(xs, ys)
    stars = Table(
        {"ra": world.ra.deg, "dec": world.dec.deg, "phot_g_mean_mag": gmag, "ruwe": np.ones(40)}
    )
    return path, stars


def test_empirical_psf_recovers_fwhm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skyhound.core import psf_empirical

    sigma = 2.0
    path, stars = star_field(tmp_path, sigma)
    monkeypatch.setattr(psf_empirical, "gaia_stars", lambda coord, radius: stars)
    result = psf_empirical.empirical_psf(
        FakeImageArchive(path),  # type: ignore[arg-type]
        SkyCoord(150, 2, unit="deg"),
        band="r",
        out_dir=tmp_path,
    )
    assert result.kind == "empirical"
    assert result.extra["n_stars"] >= 8
    assert result.fwhm_arcsec == pytest.approx(2.3548 * sigma * 0.5, rel=0.1)


def test_empirical_psf_refuses_non_linear_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skyhound.core import psf_empirical

    path, stars = star_field(tmp_path, 2.0, linear=False)
    monkeypatch.setattr(psf_empirical, "gaia_stars", lambda coord, radius: stars)
    with pytest.raises(ArchiveUnavailableError, match="not linear"):
        psf_empirical.empirical_psf(
            FakeImageArchive(path),  # type: ignore[arg-type]
            SkyCoord(150, 2, unit="deg"),
            band="r",
            out_dir=tmp_path,
        )


def test_linearity_slope() -> None:
    from skyhound.core.psf_empirical import linearity_slope

    g = np.linspace(14, 19, 20)
    assert linearity_slope(10 ** (-0.4 * g), g) == pytest.approx(1.0)
    assert linearity_slope(np.log10(10 ** (-0.4 * g) * 1e9), g) < 0.5


# PSF batch


def test_psf_batch_writes_cubes_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skyhound.core import psf_batch

    calls: list[str] = []

    class FakePSFArchive:
        name = "fake"

        def psf(
            self,
            coord: SkyCoord,
            *,
            band: str | None,
            size_px: int | None,
            method: str,
            out_dir: Path,
        ) -> Any:
            calls.append(band or "")
            if band == "bad":
                raise ArchiveUnavailableError("no data")
            return save_psf(
                gaussian(21, 1.5),
                archive="fake",
                citation="c",
                pixel_scale_arcsec=0.1,
                kind="library",
                source="test",
                band=band,
                coord=coord,
                size_px=size_px,
                query={"band": band, "ra": coord.ra.deg},
                out_dir=out_dir,
            )

    monkeypatch.setattr(psf_batch, "get_archive", lambda name: FakePSFArchive())
    sources = tmp_path / "pos.csv"
    sources.write_text("id,ra,dec\na,10,20\nb,11,21\n")
    spec = psf_batch.PSFBatchSpec(
        surveys=["fake:VIS", "fake:bad"],
        sources=str(sources),
        size_px=15,
        name="t",
        out_dir=str(tmp_path),
    )
    seen: list[dict[str, Any]] = []
    summary = psf_batch.run_psf_batch(spec, progress=seen.append)
    assert summary.counts == {"ok": 2, "failed": 2}
    assert seen[-1]["done"] == 4 and seen[-1]["counts"] == {"ok": 2, "failed": 2}
    with open(summary.manifest) as fh:
        manifest = list(csv.DictReader(fh))
    # position-major order; failures keep their reason
    assert [(r["id"], r["band"]) for r in manifest] == [
        ("a", "VIS"),
        ("a", "bad"),
        ("b", "VIS"),
        ("b", "bad"),
    ]
    assert manifest[1]["error"] == "ArchiveUnavailableError: no data"
    assert len(summary.cubes) == 1
    with fits.open(summary.cubes[0]) as hdul:
        assert hdul[0].data.shape == (2, 15, 15)
        assert list(hdul["POSITIONS"].data["id"]) == ["a", "b"]
    n_calls = len(calls)
    psf_batch.run_psf_batch(spec)
    assert len(calls) == n_calls + 2  # only the failed ones are retried
    with pytest.raises(InvalidQueryError):
        psf_batch.PSFBatchSpec(surveys=["fake:VIS"])


def catalog_psf_file(stamp: int = 21, n: int = 3) -> bytes:
    """Packed catalogue PSF stamps (n x n) with sky positions, like MER CATALOG-PSF files."""
    img = np.zeros((stamp * n, stamp * n), np.float32)
    rows = []
    for i in range(n):
        for j in range(n):
            sigma = 1.0 + 0.2 * (i * n + j)
            g = gaussian(stamp, sigma)
            img[i * stamp : (i + 1) * stamp, j * stamp : (j + 1) * stamp] = g / g.sum()
            xc, yc = j * stamp + stamp // 2 + 1.0, i * stamp + stamp // 2 + 1.0
            rows.append((xc, yc, 0.0, 0.0, 61.0 + 0.01 * j, -48.0 + 0.01 * i, sigma))
    table = Table(rows=rows, names=("x_center", "y_center", "x", "y", "RA", "Dec", "FWHM"))
    header = fits.Header()
    header["STMPSIZE"] = stamp
    buf = io.BytesIO()
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(img, header=header, name="PSF image"),
            fits.BinTableHDU(table, name="Stamps information"),
        ]
    ).writeto(buf)
    return buf.getvalue()


def test_euclid_catalogue_psf_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skyhound.archives.euclid import EuclidDR1
    from skyhound.core.coverage import AllSky

    archive = EuclidDR1(coverage=AllSky())
    monkeypatch.setattr(
        archive,
        "_psf_grid",
        lambda coord, filt: (
            {"file_name": "mosaic.fits", "image_id": 1},
            {"file_name": "cat.fits", "file_path": "/data", "stype": "PSF"},
        ),
    )
    reader = RemoteFITS("http://x/cat.fits", session=RangeSession(catalog_psf_file()))  # type: ignore[arg-type]
    monkeypatch.setattr(archive, "_psf_reader", lambda name: (reader, reader.table(2)))
    result = archive.psf(SkyCoord(61.0101, -47.9899, unit="deg"), band="DES_R", out_dir=tmp_path)
    assert result.shape == (21, 21)
    assert result.summary()["reported_fwhm_arcsec"] == pytest.approx(1.0 + 0.2 * (1 * 3 + 1))
    assert "catalogue PSF" in result.source and any("cut" in n for n in result.notes)
