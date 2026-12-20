"""MCP server for skyhound (stdio transport).

Each tool is a thin wrapper: parse arguments, call the library, return a short summary.
Data is written to disk; tools return paths, never pixels or large tables. Library
errors (already written to be actionable) are passed to the model as ``ToolError`` text.

Written against the ``mcp`` Python SDK 2.x, where the high-level server class is
``mcp.server.MCPServer`` (it was ``FastMCP`` in 1.x).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypeVar

from mcp.server import MCPServer
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError

from skyhound import __version__
from skyhound.archives import check_coverage_all, get_archive, list_archives
from skyhound.core.coords import parse_target
from skyhound.core.errors import (
    AgenticAstronomerError,
    InvalidQueryError,
    NameResolutionError,
    short_message,
)

MCP_MAX_DOWNLOAD_MB = 100.0
MCP_MAX_ROWS = 500

INSTRUCTIONS = """\
Tools for retrieving astronomical data (Euclid DR1/Q1, Gaia, MAST, VizieR, SIMBAD, any \
HiPS survey, and catalogues published on Zenodo). Rules:
- Results are files. Tools return a path plus a short summary, never the data itself; use \
preview_table or quicklook to look inside.
- Targets are object names ("M31") or coordinates ("10.68 41.27" in degrees, \
"00:42:44 +41:16:09", "gal 121.2 -21.6").
- Data tools refuse positions outside an archive's footprint and say so; use \
check_coverage to see which archives cover a target.
- PSFs for mock images / convolution: get_psf (one) or start_psf_batch (many).
- For more than ~20 objects, use start_batch_cutouts with a source-list file, not repeated \
get_cutout calls. For one object seen by many archives, use start_target_cutouts. Then \
check job_status occasionally (not in a tight loop).
- Never ask the user for a password or token. If a login is needed, ask them to run \
`skyhound login <archive>` in a terminal.
- Every file has a .provenance.json sidecar; use citations to get the acknowledgement text.
- To look at images yourself (e.g. to flag bad cutouts), use quicklook with \
show_to_agent=True; to wait for a job, use job_status with wait_s.
- Leave out_dir unset unless the user asks: results then go to the user's data folder, which \
background jobs can also reach. Do not put results in a temporary or scratch directory.
"""

F = TypeVar("F", bound=Callable[..., Any])


def _tool_errors(fn: F) -> F:
    """Turn library errors into ToolError, so the model sees the actionable message."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except AgenticAstronomerError as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc
        except Exception as exc:
            raise ToolError(
                f"Unexpected error ({type(exc).__name__}: {short_message(exc, 300)}). "
                "This is probably a bug in skyhound; please report it."
            ) from exc

    return wrapper  # type: ignore[return-value]


def _fits_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            files.extend(sorted(path.glob("*.fits")))
        elif path.exists():
            files.append(path)
        else:
            raise InvalidQueryError(f"{raw} does not exist.")
    if not files:
        raise InvalidQueryError("No FITS files found in the given paths.")
    return files


def create_server() -> MCPServer:
    """Build the MCP server with all tools registered."""
    server: MCPServer = MCPServer(name="skyhound", instructions=INSTRUCTIONS, version=__version__)

    @server.tool()
    @_tool_errors
    def resolve_object(name: str) -> dict[str, Any]:
        """Resolve an object name to ICRS coordinates (SIMBAD, then NED), with its type.
        Use it to check a name or get coordinates before other calls. Coordinates in degrees."""
        from skyhound.core.resolve import resolve_name

        return resolve_name(name).summary()

    @server.tool(name="list_archives")
    @_tool_errors
    def list_archives_tool(capability: str | None = None) -> dict[str, Any]:
        """List the archives with their capabilities (cone_search, cutout, adql, products),
        bands, sky coverage and login needs. Use it to choose an archive.
        capability: optional filter, e.g. 'cutout'."""
        return {"archives": list_archives(capability)}

    @server.tool()
    @_tool_errors
    def archive_status(archive: str) -> dict[str, Any]:
        """Check whether an archive's services are up (and which mirror would be used).
        Use it when a call fails with a service error."""
        return get_archive(archive).status().summary()

    @server.tool()
    @_tool_errors
    def auth_status(archive: str | None = None) -> dict[str, Any]:
        """Which archives need a login, and whether credentials are stored (never shows them).
        Logins are done by the user in a terminal: `skyhound login <archive>`."""
        from skyhound.archives import archive_names

        names = [archive] if archive else archive_names()
        statuses = [get_archive(n).auth_status() for n in names]
        return {"archives": [s for s in statuses if archive or s["auth_method"] != "none"]}

    @server.tool()
    @_tool_errors
    def check_coverage(
        target: str, radius_arcsec: float = 0.0, archive: str | None = None
    ) -> dict[str, Any]:
        """Is a target inside an archive's sky footprint? Without archive, checks all archives
        (best first: inside, partial, unknown, outside). radius_arcsec: search radius."""
        parsed = parse_target(target)
        if archive:
            checks = [get_archive(archive).check_coverage(parsed.coord, radius_arcsec)]
        else:
            checks = check_coverage_all(parsed.coord, radius_arcsec)
        return {"target": parsed.summary(), "coverage": [c.summary() for c in checks]}

    @server.tool()
    @_tool_errors
    def cone_search(
        archive: str,
        target: str,
        radius_arcsec: float,
        columns: list[str] | None = None,
        table: str | None = None,
        max_rows: int = MCP_MAX_ROWS,
        out_dir: str | None = None,
    ) -> dict[str, Any]:
        """Catalogue sources within radius_arcsec (arcsec) of a target, nearest first; saves a
        table and returns its path and summary. table: catalogue to use where an archive has
        several (VizieR: required, e.g. 'I/355/gaiadr3'; Euclid DR1: Deep-field tables)."""
        result = get_archive(archive).cone_search(
            parse_target(target).coord,
            radius_arcsec,
            columns=columns,
            table=table,
            max_rows=max_rows,
            out_dir=Path(out_dir) if out_dir else None,
        )
        return result.summary()

    @server.tool()
    @_tool_errors
    def get_cutout(
        archive: str,
        target: str,
        size_arcsec: float,
        band: str | None = None,
        out_dir: str | None = None,
    ) -> dict[str, Any]:
        """One image cutout (FITS) of side size_arcsec (arcsec) around a target. band depends on
        the archive: Euclid 'VIS'/'NIR_Y'/'NIR_J'/'NIR_H'; hips2fits a survey such as 'DSS2-red'
        or any HiPS ID; MAST 'TESS', 'TESS:<sector>' or 'HST:<filter>'. For many objects use
        start_batch_cutouts instead."""
        result = get_archive(archive).cutout(
            parse_target(target).coord,
            size_arcsec,
            band=band,
            out_dir=Path(out_dir) if out_dir else None,
        )
        return result.summary()

    @server.tool()
    @_tool_errors
    def get_psf(
        archive: str,
        target: str,
        band: str | None = None,
        method: str = "auto",
        size_px: int | None = None,
        out_dir: str | None = None,
    ) -> dict[str, Any]:
        """PSF (point-spread function) image at a position: FITS, odd size, sum 1, peak in
        the central pixel, ready to convolve mock images with. method: 'model' = the survey's
        own PSF (Euclid MER PSF grid, bands VIS/NIR_Y/NIR_J/NIR_H/DES_G..Z) or a published
        library (archive 'mast', band 'HST:F814W', 'HST:WFC3IR:F160W', 'JWST:F200W',
        'JWST:MIRI:F770W'); 'empirical' = built from isolated Gaia stars in an image of the
        field (any archive with cutouts, e.g. hips2fits 'PanSTARRS-r', '2MASS-K'; takes ~1
        min); 'auto' = model if there is one, else empirical. The summary says which kind
        it is and the FWHM. For many positions or surveys use start_psf_batch."""
        result = get_archive(archive).psf(
            parse_target(target).coord,
            band=band,
            size_px=size_px,
            method=method,
            out_dir=Path(out_dir) if out_dir else None,
        )
        return result.summary()

    @server.tool()
    @_tool_errors
    def run_query(
        archive: str, adql: str, max_rows: int = MCP_MAX_ROWS, out_dir: str | None = None
    ) -> dict[str, Any]:
        """Run an ADQL query on an archive's TAP service (archives with the 'adql' capability);
        saves the table and returns its path and summary. Rows are capped at max_rows."""
        result = get_archive(archive).query(
            adql, max_rows=max_rows, out_dir=Path(out_dir) if out_dir else None
        )
        return result.summary()

    @server.tool()
    @_tool_errors
    def search_products(
        archive: str,
        target: str,
        radius_arcsec: float,
        filters: dict[str, Any] | None = None,
        max_rows: int = MCP_MAX_ROWS,
        out_dir: str | None = None,
    ) -> dict[str, Any]:
        """Observations / data products near a target (archives with 'products', e.g. MAST).
        filters narrow the search, e.g. {"obs_collection": "JWST", "dataproduct_type": "image"}.
        The saved table has a product_id column for download_product."""
        result = get_archive(archive).search_products(
            parse_target(target).coord,
            radius_arcsec,
            filters=filters,
            max_rows=max_rows,
            out_dir=Path(out_dir) if out_dir else None,
        )
        return result.summary()

    @server.tool()
    @_tool_errors
    def download_product(
        archive: str,
        product_id: str,
        max_mb: float = MCP_MAX_DOWNLOAD_MB,
        out_dir: str | None = None,
    ) -> dict[str, Any]:
        """Download a product from search_products (MAST: an obsid for its recommended science
        files, or '<obsid>/<productFilename>' for one file). Refuses if larger than max_mb (MB)
        and names the largest file instead."""
        result = get_archive(archive).download_product(
            product_id, max_mb=max_mb, out_dir=Path(out_dir) if out_dir else None
        )
        return result.summary()

    @server.tool()
    @_tool_errors
    def inspect_data_record(record: str) -> dict[str, Any]:
        """Describe a dataset published on Zenodo (catalogues released with papers): title,
        authors, DOI, licence, citation, description and its files with sizes (MB). record:
        Zenodo ID, DOI (10.5281/zenodo.<id>) or link. Use it before download_data_file."""
        from skyhound.data.zenodo import inspect_record

        return inspect_record(record)

    @server.tool()
    @_tool_errors
    def download_data_file(
        record: str, filename: str, max_mb: float = 500.0, out_dir: str | None = None
    ) -> dict[str, Any]:
        """Download one file of a Zenodo record (checksum-verified, with a provenance file
        holding the record's citation). Refuses files larger than max_mb (MB). Prefer the
        smallest file that has what is needed (e.g. parquet over csv). The result is a
        local path usable as a source list, in preview_table, or in your own scripts."""
        from skyhound.data.zenodo import download_record_file

        return download_record_file(
            record, filename, max_mb=max_mb, out_dir=Path(out_dir) if out_dir else None
        ).summary()

    @server.tool(name="preview_table")
    @_tool_errors
    def preview_table_tool(
        path: str, n_rows: int = 10, columns: list[str] | None = None
    ) -> dict[str, Any]:
        """First rows (at most 50) and per-column min/median/max of a saved table (ECSV, CSV,
        FITS, VOTable). Use it to look inside a result without reading the whole file."""
        from skyhound.core.preview import preview_table

        return preview_table(path, n_rows=n_rows, columns=columns)

    @server.tool(structured_output=False)
    @_tool_errors
    def quicklook(
        paths: list[str],
        stretch: str = "asinh",
        sample: int | None = None,
        out: str | None = None,
        show_to_agent: bool = False,
    ) -> Any:
        """Write PNG previews for the user to open: one FITS file gives one PNG, several files
        (or a folder of cutouts) give a labelled mosaic (100 per page, in file-name order; over
        1000 images, a random sample). Returns the PNG paths. stretch: asinh, linear, log or
        sqrt. sample: random subset of that many (the result says when it sampled).
        show_to_agent: also return the first image to you (~1-2k tokens). Set it to True
        whenever you must judge images yourself (inspecting, flagging bad cutouts)."""
        from skyhound.core.quicklook import render_mosaic, render_png

        files = _fits_files(paths)
        if len(files) == 1:
            result: dict[str, Any] = {"pages": [str(render_png(files[0], out, method=stretch))]}
        else:
            target = out or str(files[0].parent / "mosaic.png")
            result = render_mosaic(files, target, method=stretch, sample=sample)
        result["tell_the_user"] = "Open the PNG file(s) listed in pages to inspect the images."
        if show_to_agent:
            return [Image(path=result["pages"][0]), result]
        return result

    @server.tool()
    @_tool_errors
    def citations(paths: list[str]) -> dict[str, Any]:
        """Acknowledgement / citation text for result files or folders, collected from their
        provenance sidecars. Use it when writing up results."""
        from skyhound.core.citations import collect_citations

        return collect_citations(paths)

    @server.tool()
    @_tool_errors
    def start_batch_cutouts(
        sources: str,
        archive: str,
        size_arcsec: float,
        band: str | None = None,
        ra_col: str | None = None,
        dec_col: str | None = None,
        id_col: str | None = None,
        name_col: str | None = None,
        max_objects: int = 5000,
        name: str | None = None,
        out_dir: str | None = None,
        launcher: str | None = None,
    ) -> dict[str, Any]:
        """Start a background job making one cutout (size_arcsec, arcsec) per source. sources:
        a file or URL: a text file (RA Dec, sexagesimal or names per line) or a table (CSV, ECSV,
        FITS, VOTable, e.g. a cone_search result); RA/Dec columns are detected. Resumable.
        launcher: 'local' or 'slurm' (default from the user's settings). Check job_status later."""
        from skyhound.core.batch import BatchSpec
        from skyhound.core.jobs import start_job
        from skyhound.core.sources import read_sources

        def no_network(text: str) -> Any:
            raise NameResolutionError("name resolution happens in the job")

        from skyhound.core.output import output_dir

        preview = read_sources(
            sources,
            ra_col=ra_col,
            dec_col=dec_col,
            id_col=id_col,
            name_col=name_col,
            resolver=no_network,
        )
        spec = BatchSpec(
            sources=sources,
            archive=archive,
            size_arcsec=size_arcsec,
            band=band,
            ra_col=ra_col,
            dec_col=dec_col,
            id_col=id_col,
            name_col=name_col,
            max_objects=max_objects,
            name=name,
            out_dir=str(output_dir(out_dir).resolve()),
        )
        status = start_job("batch-cutouts", asdict(spec), launcher=launcher)
        summary = preview.summary()
        pending = sum("happens in the job" in why for _, why in preview.skipped)
        if pending:
            summary["n_names_to_resolve_in_job"] = pending
            summary["n_skipped"] -= pending
        return {"job": status, "sources": summary, "batch_dir": str(spec.batch_dir())}

    @server.tool()
    @_tool_errors
    def start_target_cutouts(
        target: str,
        size_arcsec: float = 300.0,
        max_images: int = 10,
        candidates: list[list[str]] | None = None,
        discover: bool = False,
        allow_stacks: bool = False,
        out_dir: str | None = None,
        launcher: str | None = None,
    ) -> dict[str, Any]:
        """Start a background job that makes cutouts of ONE target from the archives/bands
        that cover it (at most max_images), plus a labelled mosaic PNG and a citations file.
        Default: Euclid, HST, then Pan-STARRS, DSS, 2MASS, WISE, GALEX. discover=True: after
        Euclid and HST, pick from the hundreds of HiPS surveys covering the position, spread
        over wavelengths (optical, IR, UV, X-ray, radio, ...). size_arcsec (arcsec, default
        300) is clamped per archive; choose it from the object's size. allow_stacks: also use
        Euclid observation stacks where no MER mosaic exists (patchy sky around large
        galaxies). candidates: optional [[archive, band], ...] instead. Check job_status later.
        """
        from skyhound.core.jobs import start_job
        from skyhound.core.output import output_dir
        from skyhound.core.target import TargetSpec

        parsed = parse_target(target)  # fail fast on bad targets
        spec = TargetSpec(
            target=target,
            size_arcsec=size_arcsec,
            max_images=max_images,
            discover=discover,
            allow_stacks=allow_stacks,
            candidates=candidates,
            out_dir=str(output_dir(out_dir).resolve()),
        )
        status = start_job("target-cutouts", asdict(spec), launcher=launcher)
        return {"job": status, "target": parsed.summary(), "folder": str(spec.folder())}

    @server.tool()
    @_tool_errors
    def start_psf_batch(
        surveys: list[str],
        sources: str | None = None,
        target: str | None = None,
        method: str = "auto",
        size_px: int | None = None,
        name: str | None = None,
        out_dir: str | None = None,
        launcher: str | None = None,
    ) -> dict[str, Any]:
        """Start a background job making many PSFs: every position x every survey.
        surveys: ['<archive>:<band>', ...], e.g. ['euclid-dr1:VIS', 'euclid-dr1:NIR_H',
        'mast:JWST:F200W', 'hips2fits:PanSTARRS-r']. Positions: sources (a source-list file
        or URL, like start_batch_cutouts) or one target. Writes one FITS per PSF, a
        manifest.csv (updated as it runs; failed rows say why), a cube per survey/band and a
        mosaic PNG. Re-running the same batch retries only the failed PSFs. Check job_status
        later."""
        from skyhound.core.jobs import start_job
        from skyhound.core.output import output_dir
        from skyhound.core.psf_batch import PSFBatchSpec

        spec = PSFBatchSpec(
            surveys=surveys,
            sources=sources,
            target=target,
            method=method,
            size_px=size_px,
            name=name,
            out_dir=str(output_dir(out_dir).resolve()),
        )
        status = start_job("psf-batch", asdict(spec), launcher=launcher)
        return {"job": status, "folder": str(spec.folder())}

    @server.tool()
    @_tool_errors
    def job_status(job_id: str | None = None, wait_s: float = 0.0) -> dict[str, Any]:
        """Status and progress of a background job; without job_id, the recent jobs.
        wait_s (seconds, at most 90): wait for the job to finish before answering. To wait
        for a job, call this with wait_s=90 (repeat if still running); do not sleep or
        poll in a loop. When done, the result has the output folder, manifest and counts."""
        from skyhound.core.jobs import list_jobs, wait_for_job

        return wait_for_job(job_id, wait_s) if job_id else {"jobs": list_jobs()[:20]}

    @server.tool()
    @_tool_errors
    def cancel_job(job_id: str) -> dict[str, Any]:
        """Cancel a running background job (finished cutouts are kept; re-running resumes)."""
        from skyhound.core.jobs import cancel_job as cancel

        return cancel(job_id)

    return server


def main() -> None:
    """Entry point for the ``skyhound-mcp`` console script."""
    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
