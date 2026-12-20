"""Every MCP tool, called in-process with fake archives (no network)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table

from fakes import write_cutout_fits
from skyhound.archives import register, registry
from skyhound.core import jobs
from skyhound.core.resolve import ResolvedObject
from skyhound.mcp import server as server_module
from skyhound.mcp.server import create_server
from test_sources_batch import CutoutArchive

EXPECTED_TOOLS = {
    "resolve_object",
    "list_archives",
    "archive_status",
    "auth_status",
    "check_coverage",
    "cone_search",
    "get_cutout",
    "run_query",
    "search_products",
    "download_product",
    "preview_table",
    "quicklook",
    "citations",
    "start_batch_cutouts",
    "start_target_cutouts",
    "inspect_data_record",
    "download_data_file",
    "job_status",
    "cancel_job",
    "get_psf",
    "start_psf_batch",
}


@pytest.fixture(autouse=True)
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("SKYHOUND_OUTPUT", str(tmp_path / "out"))
    classes, instances = dict(registry._classes), dict(registry._instances)
    register(CutoutArchive)
    yield
    registry._classes.clear()
    registry._classes.update(classes)
    registry._instances.clear()
    registry._instances.update(instances)


async def call(tool: str, /, **arguments: Any) -> Any:
    result = await create_server().call_tool(tool, arguments)
    assert not result.is_error, result.content[0].text
    if result.structured_content is not None:
        return result.structured_content
    return result.content


async def call_error(tool: str, /, **arguments: Any) -> str:
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError) as exc:
        await create_server().call_tool(tool, arguments)
    return str(exc.value)


@pytest.mark.anyio
async def test_tool_list_and_descriptions() -> None:
    tools = await create_server().list_tools()
    assert {t.name for t in tools} == EXPECTED_TOOLS
    for tool in tools:
        assert tool.description and len(tool.description) > 40, tool.name
        assert "password" not in json.dumps(tool.input_schema).lower()


@pytest.mark.anyio
async def test_list_archives_and_status() -> None:
    names = [a["name"] for a in (await call("list_archives", capability="cutout"))["archives"]]
    assert "fake-cutouts" in names and "gaia" not in names
    assert (await call("archive_status", archive="fake-cutouts"))["available"] is True
    auth = await call("auth_status")
    assert {a["archive"] for a in auth["archives"]} >= {"euclid-dr1", "mast"}


@pytest.mark.anyio
async def test_resolve_and_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    import skyhound.core.resolve as resolve

    monkeypatch.setattr(
        resolve, "resolve_name", lambda name: ResolvedObject(name, "M  31", 10.68, 41.27, "SIMBAD")
    )
    assert (await call("resolve_object", name="M31"))["resolved_by"] == "SIMBAD"
    result = await call("check_coverage", target="10.68 41.27", archive="fake-cutouts")
    assert result["coverage"][0]["status"] == "inside"
    assert result["target"]["interpreted_as"] == "degrees"


@pytest.mark.anyio
async def test_cutout_and_errors_reach_the_model() -> None:
    result = await call("get_cutout", archive="fake-cutouts", target="10 20", size_arcsec=5)
    assert Path(result["path"]).exists()
    message = await call_error("get_cutout", archive="fake-cutouts", target="10 -20", size_arcsec=5)
    assert "OutsideCoverageError" in message and "outside the footprint" in message
    message = await call_error(
        "cone_search", archive="fake-cutouts", target="10 20", radius_arcsec=5
    )
    assert "does not support cone_search" in message
    message = await call_error("get_cutout", archive="nope", target="10 20", size_arcsec=5)
    assert "Unknown archive 'nope'" in message


@pytest.mark.anyio
async def test_unexpected_errors_are_reported_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("kaboom")

    monkeypatch.setattr(server_module, "get_archive", boom)
    message = await call_error("archive_status", archive="gaia")
    assert "Unexpected error (RuntimeError: kaboom)" in message


@pytest.mark.anyio
async def test_preview_quicklook_citations(tmp_path: Path) -> None:
    table_path = tmp_path / "t.ecsv"
    Table({"a": [1.0, 2.0]}).write(table_path)
    assert (await call("preview_table", path=str(table_path)))["n_rows"] == 2

    folder = tmp_path / "cutouts"
    folder.mkdir()
    for i in range(3):
        write_cutout_fits(folder / f"c{i}.fits", 10, 20, n=16)
    result = await call("quicklook", paths=[str(folder)])
    text = json.loads(result[0].text)
    assert Path(text["pages"][0]).exists()
    assert "Open the PNG" in text["tell_the_user"]
    for i in range(3, 103):
        write_cutout_fits(folder / f"c{i}.fits", 10, 20, n=8)
    many = json.loads((await call("quicklook", paths=[str(folder)]))[0].text)
    assert many["n_images"] == 103 and len(many["pages"]) == 2 and "sampled" not in many
    shown = await call("quicklook", paths=[str(folder / "c0.fits")], show_to_agent=True)
    assert shown[0].type == "image" and shown[0].mime_type == "image/png"

    cut = await call("get_cutout", archive="fake-cutouts", target="10 20", size_arcsec=5)
    cites = await call("citations", paths=[cut["path"]])
    assert cites["acknowledgement"] == "Cite the fake survey."


@pytest.mark.anyio
async def test_batch_job_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launched: list[list[str]] = []

    class FakePopen:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            launched.append(cmd)
            self.pid = 999_999_999

    monkeypatch.setattr(jobs.subprocess, "Popen", FakePopen)
    sources = tmp_path / "list.txt"
    sources.write_text("10 20\nM31\n11 21\n")
    started = await call(
        "start_batch_cutouts", sources=str(sources), archive="fake-cutouts", size_arcsec=5, band="V"
    )
    assert started["sources"]["n_sources"] == 2
    assert started["sources"]["n_names_to_resolve_in_job"] == 1
    assert started["sources"]["n_skipped"] == 0
    assert started["batch_dir"].startswith(str(tmp_path / "out"))
    job_id = started["job"]["job_id"]
    assert launched and launched[0][-2] == "run-job"
    assert (await call("job_status", job_id=job_id))["job_id"] == job_id
    assert (await call("job_status"))["jobs"][0]["job_id"] == job_id
    assert (await call("cancel_job", job_id=job_id))["state"] in ("cancelled", "failed")


def test_server_has_instructions() -> None:
    assert "start_batch_cutouts" in server_module.INSTRUCTIONS
    assert "skyhound login" in server_module.INSTRUCTIONS
    assert isinstance(SkyCoord, type)
