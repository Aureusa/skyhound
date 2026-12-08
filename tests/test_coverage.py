from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from astropy import units as u
from astropy.coordinates import Latitude, Longitude, SkyCoord
from mocpy import MOC, SFMOC

from skyhound.core.cache import Cache
from skyhound.core.coverage import (
    AllSky,
    CoverageStatus,
    DecRange,
    MOCCoverage,
    PointedCoverage,
)
from skyhound.core.errors import ArchiveUnavailableError


def sky(ra: float, dec: float) -> SkyCoord:
    return SkyCoord(ra * u.deg, dec * u.deg)


@pytest.fixture
def disc_moc(tmp_path: Path) -> Path:
    """A MOC covering a 1-degree-radius disc around (150, +2), saved as FITS."""
    moc = MOC.from_cone(Longitude(150 * u.deg), Latitude(2 * u.deg), radius=1 * u.deg, max_depth=12)
    path = tmp_path / "disc.fits"
    moc.save(path, format="fits")
    return path


@pytest.fixture
def disc_sfmoc(tmp_path: Path) -> Path:
    """A space-frequency MOC: discs around (150, +2) and (200, +2) in different bands."""
    discs = [
        MOC.from_cone(Longitude(ra * u.deg), Latitude(2 * u.deg), radius=1 * u.deg, max_depth=12)
        for ra in (150, 200)
    ]
    sfmoc = SFMOC.from_spatial_coverages(
        [1e9, 4e14] * u.Hz, [2e9, 6e14] * u.Hz, discs, max_order_frequency=20
    )
    path = tmp_path / "disc-sf.fits"
    sfmoc.save(path, format="fits")
    return path


# --- AllSky / DecRange / Pointed -------------------------------------------------


def test_all_sky() -> None:
    check = AllSky().check(sky(10, -80), radius_arcsec=60)
    assert check.status is CoverageStatus.INSIDE
    assert check.covered is True
    assert AllSky().describe() == {"type": "all_sky", "description": "all sky", "sky_fraction": 1.0}


@pytest.mark.parametrize(
    ("dec", "radius", "expected"),
    [
        (0, 0, CoverageStatus.INSIDE),
        (-29.99, 0, CoverageStatus.INSIDE),
        (-31, 0, CoverageStatus.OUTSIDE),
        (-30.0, 3600, CoverageStatus.PARTIAL),  # 1 deg cone straddles the edge
        (-29.0, 1800, CoverageStatus.INSIDE),
        (-31.6, 3600, CoverageStatus.OUTSIDE),
    ],
)
def test_dec_range(dec: float, radius: float, expected: CoverageStatus) -> None:
    coverage = DecRange(min_dec_deg=-30, description="Pan-STARRS 3pi (Dec > -30)")
    assert coverage.check(sky(100, dec), radius_arcsec=radius).status is expected


def test_dec_range_sky_fraction_and_validation() -> None:
    assert DecRange(-90, 90).sky_fraction == pytest.approx(1.0)
    assert DecRange(0, 90).sky_fraction == pytest.approx(0.5)
    assert DecRange(-30, 90).sky_fraction == pytest.approx(0.75)
    with pytest.raises(ValueError):
        DecRange(10, -10)


def test_pointed_is_unknown_with_advice() -> None:
    check = PointedCoverage("HST and JWST pointed observations").check(sky(10, 41))
    assert check.status is CoverageStatus.UNKNOWN
    assert check.covered is None
    assert "Search the archive" in check.message


def test_negative_radius_rejected() -> None:
    with pytest.raises(ValueError):
        AllSky().check(sky(0, 0), radius_arcsec=-1)


def test_outside_message_is_actionable() -> None:
    check = DecRange(0, 90, "northern sky").check(sky(10, -45))
    assert "outside the footprint (northern sky)" in check.message
    assert "list_archives" in check.message
    json.dumps(check.summary())


def test_galactic_input_is_converted() -> None:
    coord = sky(150, 2).galactic
    check = DecRange(0, 90).check(coord)
    assert check.ra_deg == pytest.approx(150)
    assert check.dec_deg == pytest.approx(2)


# --- MOC --------------------------------------------------------------------------


def test_moc_point_checks(disc_moc: Path) -> None:
    coverage = MOCCoverage("test disc", path=disc_moc)
    assert coverage.check(sky(150, 2)).status is CoverageStatus.INSIDE
    assert coverage.check(sky(150.5, 2.5)).status is CoverageStatus.INSIDE
    assert coverage.check(sky(160, 2)).status is CoverageStatus.OUTSIDE


def test_moc_cone_checks(disc_moc: Path) -> None:
    coverage = MOCCoverage("test disc", path=disc_moc)
    assert coverage.check(sky(150, 2), radius_arcsec=600).status is CoverageStatus.INSIDE
    assert coverage.check(sky(151, 2), radius_arcsec=600).status is CoverageStatus.PARTIAL
    assert coverage.check(sky(153, 2), radius_arcsec=600).status is CoverageStatus.OUTSIDE


@pytest.mark.parametrize("radius", [0, 600])
def test_sfmoc_is_flattened_over_frequency(disc_sfmoc: Path, radius: float) -> None:
    coverage = MOCCoverage("test discs", path=disc_sfmoc)
    assert coverage.check(sky(150, 2), radius_arcsec=radius).status is CoverageStatus.INSIDE
    assert coverage.check(sky(200, 2), radius_arcsec=radius).status is CoverageStatus.INSIDE
    assert coverage.check(sky(175, 2), radius_arcsec=radius).status is CoverageStatus.OUTSIDE


def test_cone_order_is_capped_for_very_fine_mocs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "fine.fits"
    MOC.from_str("0/0-11 29/").save(path, format="fits")  # all sky at order 29, like Gaia DR3
    coverage = MOCCoverage("all sky", path=path)
    assert coverage.load().max_order == 29
    depths: list[int] = []
    from_cone = MOC.from_cone

    def spy(*args: Any, max_depth: int, **kwargs: Any) -> MOC:
        depths.append(max_depth)
        return from_cone(*args, max_depth=min(max_depth, 18), **kwargs)

    monkeypatch.setattr(MOC, "from_cone", spy)
    assert coverage.check(sky(150, 2), radius_arcsec=3600).status is CoverageStatus.INSIDE
    assert depths == [18]


@pytest.mark.parametrize("content", [b"", b"<html>502 Bad Gateway</html>"])
def test_unreadable_moc_is_unknown(content: bytes, tmp_path: Path) -> None:
    path = tmp_path / "corrupt.fits"
    path.write_bytes(content)
    coverage = MOCCoverage("Euclid Q1", path=path)
    check = coverage.check(sky(150, 2))
    assert check.status is CoverageStatus.UNKNOWN
    assert "Could not load the coverage map for Euclid Q1" in check.message
    with pytest.raises(ArchiveUnavailableError, match=r"Could not read .*corrupt\.fits") as excinfo:
        coverage.load()
    assert excinfo.value.__cause__ is not None


def test_moc_sky_fraction_only_after_load(disc_moc: Path) -> None:
    coverage = MOCCoverage("test disc", path=disc_moc)
    assert coverage.sky_fraction is None
    assert "sky_fraction" not in coverage.describe()
    coverage.load()
    # 1 deg radius disc: pi deg^2 of 41253 deg^2.
    assert coverage.sky_fraction == pytest.approx(3.14159 / 41252.96, rel=0.02)
    assert coverage.describe()["moc"] == str(disc_moc)


def test_moc_url_downloaded_once_and_cached(disc_moc: Path, tmp_path: Path) -> None:
    calls: list[str] = []

    def fake_download(url: str) -> Path:
        calls.append(url)
        tmp = tmp_path / f"dl-{len(calls)}.fits"
        tmp.write_bytes(disc_moc.read_bytes())
        return tmp

    cache = Cache(tmp_path / "cache")
    url = "https://example.org/moc.fits"
    first = MOCCoverage("disc", url=url, downloader=fake_download, cache=cache)
    assert first.check(sky(150, 2)).status is CoverageStatus.INSIDE
    # A new object (e.g. a new process) reuses the cached file.
    second = MOCCoverage("disc", url=url, downloader=fake_download, cache=cache)
    assert second.check(sky(160, 2)).status is CoverageStatus.OUTSIDE
    assert calls == [url]


def test_moc_download_failure_gives_unknown(tmp_path: Path) -> None:
    def failing_download(url: str) -> Path:
        raise ConnectionError("503 Service Unavailable")

    coverage = MOCCoverage(
        "Euclid Q1",
        url="https://example.org/moc.fits",
        downloader=failing_download,
        cache=Cache(tmp_path),
    )
    check = coverage.check(sky(150, 2))
    assert check.status is CoverageStatus.UNKNOWN
    assert "Could not load the coverage map for Euclid Q1" in check.message


def test_mocserver_url() -> None:
    coverage = MOCCoverage.from_mocserver("CDS/P/Euclid/Q1/VIS", "Euclid Q1", order=8)
    assert coverage.source == (
        "https://alasky.cds.unistra.fr/MocServer/query"
        "?ID=CDS%2FP%2FEuclid%2FQ1%2FVIS&get=moc&fmt=fits&order=8"
    )


def test_moc_requires_one_source() -> None:
    with pytest.raises(ValueError):
        MOCCoverage("x")
    with pytest.raises(ValueError):
        MOCCoverage("x", path="a.fits", url="https://example.org")


@pytest.mark.remote
def test_live_euclid_q1_moc() -> None:
    coverage = MOCCoverage.from_mocserver("CDS/P/Euclid/Q1/VIS", "Euclid Q1 VIS")
    # Euclid Deep Field South centre is covered; M31 is not.
    assert coverage.check(sky(61.24, -48.42)).status is CoverageStatus.INSIDE
    assert coverage.check(sky(10.68, 41.27)).status is CoverageStatus.OUTSIDE


@pytest.mark.remote
def test_live_euclid_q1_moc_cone() -> None:
    coverage = MOCCoverage.from_mocserver("CDS/P/Euclid/Q1/VIS", "Euclid Q1 VIS")
    assert coverage.check(sky(61.24, -48.42), radius_arcsec=60).status is CoverageStatus.INSIDE
    assert coverage.check(sky(10.68, 41.27), radius_arcsec=60).status is CoverageStatus.OUTSIDE


def test_empty_moc_is_unknown_not_outside(tmp_path: Path) -> None:
    empty = MOC.new_empty(max_depth=10)
    path = tmp_path / "empty.fits"
    empty.save(path, format="fits")
    check = MOCCoverage("CDS/NOPE", path=path).check(sky(10, 10))
    assert check.status is CoverageStatus.UNKNOWN
    assert "is empty" in check.message
