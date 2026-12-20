"""Source lists, batch cutouts, jobs, quick-look, citations and table previews."""

from __future__ import annotations

import csv
import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

from fakes import write_cutout_fits
from skyhound.archives import Archive, ArchiveStatus, Capability, register, registry
from skyhound.archives._common import finish_image
from skyhound.core import jobs, sources
from skyhound.core.batch import BatchSpec, run_batch_cutouts
from skyhound.core.citations import collect_citations
from skyhound.core.coverage import Coverage, DecRange
from skyhound.core.errors import (
    CapabilityNotSupportedError,
    InvalidQueryError,
    NameResolutionError,
)
from skyhound.core.output import output_path
from skyhound.core.preview import preview_table
from skyhound.core.quicklook import load_image, render_mosaic, render_png, stretch
from skyhound.core.resolve import ResolvedObject
from skyhound.core.results import ImageResult
from skyhound.core.sources import read_sources, safe_filename


@pytest.fixture(autouse=True)
def output_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("SKYHOUND_OUTPUT", str(tmp_path / "out"))
    return tmp_path / "out"


def fake_resolver(name: str) -> ResolvedObject:
    known = {"M31": (10.6847, 41.269), "NGC 1300": (49.92, -19.41)}
    if name not in known:
        raise NameResolutionError(f"Could not resolve '{name}'")
    return ResolvedObject(name, name.upper(), *known[name], "SIMBAD")


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


# --- read_sources: text ------------------------------------------------------------------


def test_text_mixed_formats(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "targets.txt",
        """# my targets
10.6847 41.269
00:42:44.3 +41:16:09     # same, sexagesimal
00 42 44.3 +41 16 09
obj_7 150.1 2.2
NGC 1300
gal 121.17 -21.57
not a real object
10 95
""",
    )
    result = read_sources(path, resolver=fake_resolver)
    assert len(result) == 6
    assert list(result.table["id"][:4]) == ["2", "3", "4", "obj_7"]
    assert result.table["ra_deg"][3] == pytest.approx(150.1)
    assert result.table["ra_deg"][2] == pytest.approx(10.6846, abs=1e-3)  # not mis-read as id
    assert result.n_resolved == 1
    assert len(result.skipped) == 2
    assert result.summary()["n_skipped"] == 2


def test_text_with_header_is_a_table(tmp_path: Path) -> None:
    path = write(tmp_path, "cat.txt", "name ra dec\na 10.0 20.0\nb 11.0 21.0\n")
    result = read_sources(path)
    assert result.detected["ra"] == "ra"
    assert list(result.table["id"]) == ["a", "b"]


def test_empty_file(tmp_path: Path) -> None:
    with pytest.raises(InvalidQueryError, match="No sources"):
        read_sources(write(tmp_path, "e.txt", "# nothing\n\n"))


def test_missing_file() -> None:
    with pytest.raises(InvalidQueryError, match="not found"):
        read_sources("/no/such/file.txt")


# --- read_sources: tables ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("ra", "dec", "idname"),
    [
        ("ra", "dec", "id"),
        ("RA_ICRS", "DE_ICRS", "Source"),
        ("right_ascension", "declination", "object_id"),
        ("RAJ2000", "DEJ2000", "designation"),
        ("s_ra", "s_dec", "obs_id"),
    ],
)
def test_table_column_detection(tmp_path: Path, ra: str, dec: str, idname: str) -> None:
    path = tmp_path / "t.ecsv"
    Table({idname: ["x", "y"], ra: [10.0, 11.0], dec: [20.0, 21.0]}).write(path)
    result = read_sources(path)
    assert result.detected["ra"] == ra and result.detected["dec"] == dec
    assert list(result.table["id"]) == ["x", "y"]


def test_csv_bad_rows_skipped(tmp_path: Path) -> None:
    path = write(tmp_path, "t.csv", "ID,RA,DEC\na,10,20\nb,,21\nc,12,99\nd,13,23\n")
    result = read_sources(path)
    assert list(result.table["id"]) == ["a", "d"]
    assert len(result.skipped) == 2


def test_sexagesimal_string_columns(tmp_path: Path) -> None:
    path = write(tmp_path, "t.csv", "name,ra,dec\nm31,00:42:44.3,+41:16:09\n")
    result = read_sources(path)
    assert result.table["ra_deg"][0] == pytest.approx(10.6846, abs=1e-3)
    assert result.table["dec_deg"][0] == pytest.approx(41.269, abs=1e-3)


def test_units_are_respected(tmp_path: Path) -> None:
    path = tmp_path / "t.ecsv"
    table = Table({"ra": [0.7123], "dec": [41.269]})
    table["ra"].unit = u.hourangle
    table["dec"].unit = u.deg
    table.write(path)
    assert read_sources(path).table["ra_deg"][0] == pytest.approx(10.6845, abs=1e-3)


def test_galactic_columns(tmp_path: Path) -> None:
    gal = SkyCoord(10.6847 * u.deg, 41.269 * u.deg).galactic
    path = tmp_path / "t.fits"
    Table({"glon": [gal.l.deg], "glat": [gal.b.deg]}).write(path)
    result = read_sources(path)
    assert result.detected["frame"] == "galactic"
    assert result.table["ra_deg"][0] == pytest.approx(10.6847, abs=1e-6)


def test_names_only_table_is_resolved(tmp_path: Path) -> None:
    path = write(tmp_path, "t.csv", "name\nM31\nNGC 1300\nnope\n")
    result = read_sources(path, resolver=fake_resolver)
    assert len(result) == 2
    assert result.n_resolved == 2
    assert len(result.skipped) == 1


def test_half_a_coordinate_pair_asks_for_columns(tmp_path: Path) -> None:
    path = write(tmp_path, "t.csv", "name,RAdeg,DEdeg\nEDFS-015,61.18,-48.43\n")

    def must_not_resolve(name: str) -> ResolvedObject:
        raise AssertionError("must not resolve names")

    with pytest.raises(InvalidQueryError, match=r"no Dec column.*DEdeg"):
        read_sources(path, resolver=must_not_resolve)
    assert len(read_sources(path, ra_col="RAdeg", dec_col="DEdeg")) == 1


def test_explicit_columns_and_errors(tmp_path: Path) -> None:
    path = write(tmp_path, "t.csv", "x,alpha_deg,delta_deg\na,10,20\n")
    with pytest.raises(InvalidQueryError, match="No RA/Dec columns"):
        read_sources(path, resolve_names=False)
    result = read_sources(path, ra_col="alpha_deg", dec_col="delta_deg", id_col="x")
    assert list(result.table["id"]) == ["a"]
    with pytest.raises(InvalidQueryError, match="not found"):
        read_sources(path, ra_col="nope")


def test_reads_our_own_results(tmp_path: Path) -> None:
    from skyhound.core.results import TableResult

    table = Table(
        {"object_id": [1, 2], "right_ascension": [61.2, 61.3], "declination": [-48.4, -48.5]}
    )
    result = TableResult.from_table(table, tmp_path / "cone.ecsv")
    assert len(read_sources(result.path)) == 2


def test_url_is_downloaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local = write(tmp_path, "remote.csv", "ra,dec\n10,20\n")
    monkeypatch.setattr(sources, "_fetch", lambda url, cache: local)
    assert len(read_sources("https://example.org/list.csv")) == 1


def test_safe_filename() -> None:
    assert safe_filename("NGC 1300 / core") == "NGC_1300_core"
    assert safe_filename("../../etc") == "etc"
    assert safe_filename("") == "source"
    assert safe_filename("-612313085484188512") == "m612313085484188512"


# --- batch cutouts -----------------------------------------------------------------------


class CutoutArchive(Archive):
    """Northern-sky fake: Dec > 0 covered; Dec between 0 and 5 'fails'."""

    name = "fake-cutouts"
    capabilities = frozenset({Capability.CUTOUT})
    _coverage = DecRange(0, 90, "northern sky")
    calls = 0

    def status(self) -> ArchiveStatus:
        return ArchiveStatus(self.name, True)

    def citation(self) -> str:
        return "Cite the fake survey."

    def coverage(self) -> Coverage:
        return self._coverage

    def cutout(
        self,
        coord: SkyCoord,
        size_arcsec: float,
        *,
        band: str | None = None,
        out_dir: Path | None = None,
    ) -> ImageResult:
        type(self).calls += 1
        self._require_coverage(coord)
        if coord.dec.deg < 5:
            raise ConnectionError("server hiccup")
        path = output_path(
            self.name, "cutout", {"ra": coord.ra.deg}, ".fits", coord=coord, out_dir=out_dir
        )
        write_cutout_fits(path, coord.ra.deg, coord.dec.deg, n=16)
        return finish_image(self, path, band=band, query={"ra": coord.ra.deg}, release="F1")


class NoCutouts(CutoutArchive):
    name = "fake-nocutouts"
    capabilities = frozenset({Capability.CONE_SEARCH})


@pytest.fixture
def fake_archives() -> Iterator[None]:
    classes, instances = dict(registry._classes), dict(registry._instances)
    register(CutoutArchive)
    register(NoCutouts)
    CutoutArchive.calls = 0
    yield
    registry._classes.clear()
    registry._classes.update(classes)
    registry._instances.clear()
    registry._instances.update(instances)


@pytest.fixture
def source_file(tmp_path: Path) -> Path:
    return write(tmp_path, "src.csv", "id,ra,dec\na,10,20\nb,11,-30\nc,12,2\nd,13,40\nd,14,41\n")


def test_batch_statuses_manifest_and_resume(fake_archives: None, source_file: Path) -> None:
    spec = BatchSpec(
        sources=str(source_file),
        archive="fake-cutouts",
        size_arcsec=10,
        band="V",
        name="test-batch",
        workers=2,
    )
    progress: list[dict[str, Any]] = []
    summary = run_batch_cutouts(spec, progress=progress.append)
    assert summary.counts == {"ok": 3, "outside": 1, "failed": 1}
    assert CutoutArchive.calls == 4  # the southern source never hit the archive
    with open(summary.manifest) as fh:
        rows = list(csv.DictReader(fh))
    by_id = {r["id"]: r for r in rows}
    assert set(by_id) == {"a", "b", "c", "d", "d_2"}  # duplicate IDs made unique
    assert by_id["b"]["status"] == "outside"
    assert "server hiccup" in by_id["c"]["error"]
    assert (summary.batch_dir / "a.fits").exists()
    assert (summary.batch_dir / "a.fits.provenance.json").exists()
    assert (summary.batch_dir / "CITATION.txt").read_text().startswith("Cite the fake")
    assert not list(summary.batch_dir.glob(".work-*"))
    assert progress[-1]["done"] == 5
    assert any("Re-run" in n for n in summary.notes)

    CutoutArchive.calls = 0
    again = run_batch_cutouts(spec)
    assert again.counts == {"exists": 3, "outside": 1, "failed": 1}
    assert CutoutArchive.calls == 1  # only the failed one is retried


def test_batch_limits(fake_archives: None, source_file: Path) -> None:
    with pytest.raises(InvalidQueryError, match="max_objects=2"):
        run_batch_cutouts(
            BatchSpec(
                sources=str(source_file), archive="fake-cutouts", size_arcsec=10, max_objects=2
            )
        )
    with pytest.raises(CapabilityNotSupportedError):
        run_batch_cutouts(
            BatchSpec(sources=str(source_file), archive="fake-nocutouts", size_arcsec=10)
        )


def test_batch_name_is_stable(source_file: Path) -> None:
    a = BatchSpec(sources=str(source_file), archive="euclid-dr1", size_arcsec=10, band="VIS")
    b = BatchSpec(sources=str(source_file), archive="euclid-dr1", size_arcsec=10, band="VIS")
    assert a.batch_name() == b.batch_name()
    assert a.batch_name().startswith("euclid-dr1_VIS_10arcsec_")


# --- jobs ----------------------------------------------------------------------------------


def test_run_job_in_process(fake_archives: None, source_file: Path, tmp_path: Path) -> None:
    from dataclasses import asdict

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    spec = BatchSpec(sources=str(source_file), archive="fake-cutouts", size_arcsec=10)
    (job_dir / "spec.json").write_text(json.dumps({"kind": "batch-cutouts", "spec": asdict(spec)}))
    assert jobs.run_job(job_dir) == 0
    status = json.loads((job_dir / "status.json").read_text())
    assert status["state"] == "done"
    assert status["result"]["counts"]["ok"] == 3
    assert status["progress"]["done"] == 5


def test_run_job_failure_is_recorded(tmp_path: Path) -> None:
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    spec = {"sources": "/no/file.csv", "archive": "hips2fits", "size_arcsec": 10}
    (job_dir / "spec.json").write_text(json.dumps({"kind": "batch-cutouts", "spec": spec}))
    assert jobs.run_job(job_dir) == 1
    status = json.loads((job_dir / "status.json").read_text())
    assert status["state"] == "failed"
    assert "not found" in status["error"]


class FakePopen:
    def __init__(self, cmd: list[str], **kwargs: Any) -> None:
        self.cmd = cmd
        self.pid = 999_999_999  # not a running process


def test_start_local_job(monkeypatch: pytest.MonkeyPatch, source_file: Path) -> None:
    started: list[FakePopen] = []
    monkeypatch.setattr(
        jobs.subprocess,
        "Popen",
        lambda cmd, **kw: started.append(FakePopen(cmd, **kw)) or started[-1],
    )
    status = jobs.start_job(
        "batch-cutouts", {"sources": str(source_file), "archive": "gaia", "size_arcsec": 10}
    )
    assert status["state"] == "queued" and status["launcher"] == "local"
    assert started[0].cmd[-2] == "run-job"
    spec = json.loads((Path(status["job_dir"]) / "spec.json").read_text())["spec"]
    assert Path(spec["out_dir"]).is_absolute()
    # The fake pid is not alive, so the job is reported as failed, with a hint.
    assert jobs.job_status(status["job_id"])["state"] == "failed"
    assert [j["job_id"] for j in jobs.list_jobs()] == [status["job_id"]]


def test_start_slurm_job(monkeypatch: pytest.MonkeyPatch, source_file: Path) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[0] == "sbatch":
            return subprocess.CompletedProcess(cmd, 0, stdout="4242\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="RUNNING\n", stderr="")

    monkeypatch.setattr(jobs.subprocess, "run", fake_run)
    monkeypatch.setattr(jobs, "_node_local", lambda path: False)  # pytest tmp dirs are local
    monkeypatch.setenv("SKYHOUND_LAUNCHER", "slurm")
    monkeypatch.setenv("SKYHOUND_SLURM_ARGS", "-p cpu-short -t 01:00:00")
    status = jobs.start_job(
        "batch-cutouts", {"sources": str(source_file), "archive": "gaia", "size_arcsec": 10}
    )
    assert status["slurm_job_id"] == "4242"
    sbatch = calls[0]
    assert "-p" in sbatch and "cpu-short" in sbatch
    assert sbatch[-1].startswith("--wrap=") and "run-job" in sbatch[-1]
    assert jobs.job_status(status["job_id"])["scheduler_state"] == "RUNNING"
    cancelled = jobs.cancel_job(status["job_id"])
    assert cancelled["state"] == "cancelled"
    assert calls[-1][0] == "scancel"


def test_job_errors(source_file: Path) -> None:
    with pytest.raises(InvalidQueryError, match="Unknown launcher"):
        jobs.start_job(
            "batch-cutouts", {"sources": "x", "archive": "gaia", "size_arcsec": 1}, launcher="pbs"
        )
    with pytest.raises(InvalidQueryError, match="Unknown job kind"):
        jobs.start_job("other", {})
    with pytest.raises(InvalidQueryError, match="Unknown job"):
        jobs.job_status("nope")


# --- quick-look ----------------------------------------------------------------------------


def test_stretch() -> None:
    data = np.linspace(0, 100, 100).reshape(10, 10)
    data[0, 0] = np.nan
    for method in ("asinh", "linear", "log", "sqrt"):
        img = stretch(data, method)
        assert img.dtype == np.uint8
        assert img[0, 0] == 0
        assert img.max() == 255
    with pytest.raises(InvalidQueryError):
        stretch(data, "magic")
    assert stretch(np.full((3, 3), np.nan)).max() == 0


def test_render_png_and_mosaic(tmp_path: Path) -> None:
    from PIL import Image

    files = []
    for i in range(105):
        path = tmp_path / f"c{i:03d}.fits"
        write_cutout_fits(path, 10, 20, n=16)
        files.append(path)
    png = render_png(files[0])
    assert Image.open(png).size == (256, 256)
    bad = tmp_path / "bad.fits"
    bad.write_text("not fits")
    result = render_mosaic([*files, bad], tmp_path / "m.png", tile_px=32)
    assert len(result["pages"]) == 2  # 106 images, 100 per page
    assert result["n_images"] == 106
    assert result["unreadable"] == ["bad.fits: OSError"]
    assert "sampled" not in result
    sampled = render_mosaic(files, tmp_path / "s.png", sample=9, tile_px=32)
    assert sampled["n_images"] == 9 and "9 of the 105" in sampled["sampled"]
    assert Image.open(sampled["pages"][0]).size == (3 * 32, 3 * (32 + 14))


def test_render_mosaic_samples_only_above_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skyhound.core import quicklook

    files = []
    for i in range(7):
        path = tmp_path / f"c{i}.fits"
        write_cutout_fits(path, 10, 20, n=16)
        files.append(path)
    monkeypatch.setattr(quicklook, "MAX_MOSAIC_IMAGES", 5)
    result = quicklook.render_mosaic(files, tmp_path / "m.png", tile_px=32)
    assert result["n_images"] == 5 and "5 of the 7" in result["sampled"]


def test_load_image_from_tpf(tmp_path: Path) -> None:
    from astropy.io import fits

    cols = fits.ColDefs(
        [
            fits.Column(
                name="FLUX", format="9E", dim="(3,3)", array=np.ones((4, 3, 3), dtype=np.float32)
            )
        ]
    )
    path = tmp_path / "tpf.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(path)
    assert load_image(path).shape == (3, 3)


# --- citations and previews ------------------------------------------------------------------


def test_citations_from_batch(fake_archives: None, source_file: Path) -> None:
    summary = run_batch_cutouts(
        BatchSpec(sources=str(source_file), archive="fake-cutouts", size_arcsec=10)
    )
    result = collect_citations([summary.batch_dir])
    assert result["n_files_with_provenance"] == 3
    assert result["files_per_archive"] == {"fake-cutouts": 3}
    assert result["citations"] == [
        {"archives": ["fake-cutouts"], "releases": ["F1"], "text": "Cite the fake survey."}
    ]
    with pytest.raises(InvalidQueryError):
        collect_citations([])


def test_preview_table(tmp_path: Path) -> None:
    path = tmp_path / "t.ecsv"
    table = Table({"a": np.arange(100.0), "s": ["x" * 80] * 100})
    table["a"].unit = u.mag
    table.write(path)
    result = preview_table(path, n_rows=3)
    assert result["n_rows"] == 100
    assert len(result["rows"]) == 3
    assert result["columns"][0] == {
        "name": "a",
        "dtype": "float64",
        "unit": "mag",
        "min": 0.0,
        "median": 49.5,
        "max": 99.0,
    }
    assert result["rows"][0]["s"].endswith("...")
    with pytest.raises(InvalidQueryError, match="not in the table"):
        preview_table(path, columns=["zzz"])
    with pytest.raises(InvalidQueryError, match="not found"):
        preview_table(tmp_path / "none.ecsv")


# --- target-cutouts ------------------------------------------------------------------------


class SouthArchive(CutoutArchive):
    name = "fake-south"
    _coverage = DecRange(-90, 0, "southern sky")


@pytest.fixture
def target_archives(fake_archives: None) -> Iterator[None]:
    register(SouthArchive)
    yield


def test_target_cutouts_skips_uncovered_and_stops_at_max(target_archives: None) -> None:
    from skyhound.core.target import TargetSpec, run_target_cutouts

    spec = TargetSpec(
        target="10 20",
        size_arcsec=8,
        max_images=2,
        candidates=[
            ["fake-south", "V"],
            ["fake-cutouts", "V"],
            ["fake-nocutouts", "V"],
            ["fake-cutouts", "R"],
            ["fake-cutouts", "I"],
        ],
    )
    summary = run_target_cutouts(spec)
    assert [i["label"] for i in summary.images] == ["fake-cutouts V", "fake-cutouts R"]
    assert summary.skipped[0] == "fake-south V: outside the footprint"
    assert "fake-nocutouts V: no cutouts" in summary.skipped
    folder = summary.folder
    assert (folder / "01_fake-cutouts_V.fits").exists()
    assert (folder / "01_fake-cutouts_V.fits.provenance.json").exists()
    assert (folder / "mosaic.png").exists()
    assert (folder / "CITATIONS.txt").read_text().startswith("Cite the fake")
    assert json.loads((folder / "summary.json").read_text())["images"][1]["band"] == "R"
    assert not list(folder.glob(".work-*"))


def test_target_cutouts_nothing_covers(target_archives: None) -> None:
    from skyhound.core.errors import OutsideCoverageError
    from skyhound.core.target import TargetSpec, run_target_cutouts

    with pytest.raises(OutsideCoverageError, match="No archive returned an image"):
        run_target_cutouts(TargetSpec(target="10 20", candidates=[["fake-south", "V"]]))
    with pytest.raises(InvalidQueryError):
        run_target_cutouts(TargetSpec(target="10 20", max_images=0))


def test_target_job_in_process(target_archives: None, tmp_path: Path) -> None:
    job_dir = tmp_path / "tjob"
    job_dir.mkdir()
    spec = {
        "target": "10 20",
        "size_arcsec": 8,
        "max_images": 1,
        "candidates": [["fake-cutouts", "V"]],
    }
    (job_dir / "spec.json").write_text(json.dumps({"kind": "target-cutouts", "spec": spec}))
    assert jobs.run_job(job_dir) == 0
    status = json.loads((job_dir / "status.json").read_text())
    assert status["state"] == "done"
    assert status["result"]["images"][0]["archive"] == "fake-cutouts"


def test_large_image_is_downsampled_for_display(tmp_path: Path) -> None:
    from astropy.io import fits

    path = tmp_path / "big.fits"
    data = np.ones((5000, 3000), dtype=np.float32)
    data[:, :1500] = np.nan  # all-NaN blocks must not break the averaging
    fits.PrimaryHDU(data).writeto(path)
    image = load_image(path)
    assert image.shape == (1666, 1000)  # factor 3
    assert image.dtype == np.float32
    assert np.isnan(image[:, :400]).all() and (image[:, 600:] == 1).all()
    png = render_png(path)
    from PIL import Image

    assert max(Image.open(png).size) <= 2048
    result = ImageResult.from_fits(path)
    assert result.shape == (5000, 3000)
    assert result.stats["nan_fraction"] == pytest.approx(0.5, abs=0.01)


def test_discover_surveys_spreads_over_regimes(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    from skyhound.core.target import discover_surveys

    records = [
        {
            "ID": "CDS/P/HLA/B",
            "hips_tile_format": "png fits",
            "hips_pixel_scale": "1.4E-5",
            "obs_regime": "Optical",
        },
        {
            "ID": "CDS/P/HLA/V",
            "hips_tile_format": "fits",
            "hips_pixel_scale": "1.4E-5",
            "obs_regime": "Optical",
        },
        {
            "ID": "CDS/P/DSS2/red",
            "hips_tile_format": "fits",
            "hips_pixel_scale": "2.2E-4",
            "obs_regime": "Optical",
        },
        {
            "ID": "CDS/P/2MASS/K",
            "hips_tile_format": "fits",
            "hips_pixel_scale": "2.2E-4",
            "obs_regime": "Infrared",
        },
        {
            "ID": "ESAVO/P/XMM/EPIC",
            "hips_tile_format": "fits",
            "hips_pixel_scale": "1E-3",
            "obs_regime": "X-ray",
        },
        {
            "ID": "CDS/P/colour-only",
            "hips_tile_format": "png",
            "hips_pixel_scale": "1E-6",
            "obs_regime": "Optical",
        },
    ]

    class Response:
        def raise_for_status(self) -> None: ...

        def json(self) -> list[dict[str, str]]:
            return records

    monkeypatch.setattr(requests, "get", lambda *a, **k: Response())
    picked = discover_surveys(SkyCoord(10 * u.deg, 20 * u.deg), limit=4)
    # one per family, regimes interleaved, finest first, PNG-only surveys skipped
    assert picked == ["CDS/P/HLA/B", "CDS/P/2MASS/K", "ESAVO/P/XMM/EPIC", "CDS/P/DSS2/red"]


def test_slurm_job_refuses_node_local_output(
    source_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs.subprocess, "run", lambda *a, **k: pytest.fail("must not submit"))
    spec = {
        "sources": str(source_file),
        "archive": "gaia",
        "size_arcsec": 10,
        "out_dir": "/tmp/agent-scratch/out",
    }
    with pytest.raises(InvalidQueryError, match="node-local"):
        jobs.start_job("batch-cutouts", spec, launcher="slurm")


class StackOnlyArchive(CutoutArchive):
    """Like Euclid at M81: only an observation stack covers the target."""

    name = "fake-stacks"

    def cutout(
        self,
        coord: SkyCoord,
        size_arcsec: float,
        *,
        band: str | None = None,
        out_dir: Path | None = None,
        allow_stacks: bool = True,
    ) -> ImageResult:
        from dataclasses import replace

        from skyhound.core.errors import ArchiveUnavailableError

        if not allow_stacks:
            raise ArchiveUnavailableError("only an observation stack; pass allow_stacks=True")
        result = super().cutout(coord, size_arcsec, band=band, out_dir=out_dir)
        return replace(result, notes=("cutout is from observation stack 4280",))


def test_target_cutouts_skips_stacks_unless_allowed(target_archives: None) -> None:
    from skyhound.core.target import STACK_LABEL, TargetSpec, run_target_cutouts

    register(StackOnlyArchive)
    candidates = [["fake-stacks", "V"], ["fake-cutouts", "V"]]
    default = run_target_cutouts(
        TargetSpec(target="10 20", size_arcsec=8, name="no-stacks", candidates=candidates)
    )
    assert [i["archive"] for i in default.images] == ["fake-cutouts"]
    assert "fake-stacks V: ArchiveUnavailableError" in default.skipped[0]
    allowed = run_target_cutouts(
        TargetSpec(
            target="10 20", size_arcsec=8, name="stacks", candidates=candidates, allow_stacks=True
        )
    )
    assert allowed.images[0]["label"] == "fake-stacks V" + STACK_LABEL
    assert allowed.images[1]["label"] == "fake-cutouts V"


def test_check_centre(tmp_path: Path) -> None:
    from skyhound.archives._common import check_centre
    from skyhound.core.errors import ArchiveUnavailableError

    path = tmp_path / "c.fits"
    write_cutout_fits(path, 61.24, -48.42, n=81)  # 8.1" at 0.1"/px
    result = ImageResult.from_fits(path)
    check_centre(result, SkyCoord(61.24 * u.deg, -48.42 * u.deg), 8)  # fine
    with pytest.raises(ArchiveUnavailableError, match=r"centred .* from the requested"):
        check_centre(result, SkyCoord(61.2416 * u.deg, -48.42 * u.deg), 8)  # ~3.8" off
    # a truncated cutout (at an image edge) only has to contain the position
    small = tmp_path / "edge.fits"
    write_cutout_fits(small, 61.24, -48.42, n=41)
    check_centre(ImageResult.from_fits(small), SkyCoord(61.2408 * u.deg, -48.42 * u.deg), 8)


class MixedUpArchive(CutoutArchive):
    """Returns the cutout of a position 5 arcsec away, as the shared client did."""

    name = "fake-mixed"

    def cutout(
        self,
        coord: SkyCoord,
        size_arcsec: float,
        *,
        band: str | None = None,
        out_dir: Path | None = None,
    ) -> ImageResult:
        path = output_path(
            self.name, "cutout", {"ra": coord.ra.deg}, ".fits", coord=coord, out_dir=out_dir
        )
        write_cutout_fits(
            path, coord.ra.deg + 5 / 3600 / np.cos(np.radians(coord.dec.deg)), coord.dec.deg, n=81
        )
        return finish_image(self, path, band=band, query={}, expected=(coord, size_arcsec))


def test_batch_marks_wrong_position_as_failed(fake_archives: None, tmp_path: Path) -> None:
    register(MixedUpArchive)
    sources = write(tmp_path, "s.csv", "id,ra,dec\na,10,20\n")
    summary = run_batch_cutouts(
        BatchSpec(sources=str(sources), archive="fake-mixed", size_arcsec=8)
    )
    assert summary.counts == {"failed": 1}
    assert "centred 5.0 arcsec" in summary.failures[0]
    assert not list(summary.batch_dir.glob("*.fits"))


def test_wait_for_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job_dir = jobs.jobs_dir() / "j1"
    job_dir.mkdir(parents=True)
    (job_dir / "status.json").write_text(json.dumps({"job_id": "j1", "state": "running"}))
    calls = {"n": 0}
    real = jobs.job_status

    def finishing(job_id: str, **kw: Any) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 3:
            (job_dir / "status.json").write_text(json.dumps({"job_id": "j1", "state": "done"}))
        return real(job_id, **kw)

    monkeypatch.setattr(jobs, "job_status", finishing)
    assert jobs.wait_for_job("j1", 30, poll_s=0.01)["state"] == "done"
    assert jobs.wait_for_job("j1", 0)["state"] == "done"


def test_prefers_coordinate_pair_with_distinct_positions(tmp_path: Path) -> None:
    """Like the Euclid Q1 morphology catalogue: ra/dec are tile centres."""
    path = tmp_path / "morph.ecsv"
    Table(
        {
            "object_id": [1, 2, 3],
            "ra": [51.77] * 3,
            "dec": [-29.0] * 3,
            "right_ascension": [51.70, 51.80, 51.90],
            "declination": [-29.1, -28.9, -29.05],
        }
    ).write(path)
    result = read_sources(path)
    assert result.detected["ra"] == "right_ascension"
    assert "ra/dec" in str(result.detected["other_coordinate_columns"])
    assert len(set(result.table["ra_deg"])) == 3
