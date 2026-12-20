# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## Unreleased

## 0.1.3 (2026-12-20)

### Fixed

- Euclid PSFs: a grid stamp more than 30" from the position is refused instead of
  returned. Holes in a tile's PSF grid (parts with no data) gave a PSF from up to 35'
  away, with status `ok`.
- PSFs with masked, zero or NaN pixels in the core (cut-off or holed stamps in a survey's
  PSF product) are refused (`DataQualityError`) for survey models and libraries, and
  flagged for empirical PSFs. Masked pixels in the wings are reported with the flux missing.
- `start_psf_batch` / `psf-batch`: failures are no longer lost when a job is cancelled or
  crashes. The manifest is written while the job runs, not only at the end.
- Remote FITS reads (Euclid PSF grids) retry dropped connections, timeouts and HTTP
  429/5xx (3 attempts, with backoff).
- `quicklook` on a folder of more than 100 files no longer shows a silent random sample of
  100. It pages through all of them (up to 1000, then samples and says so in `sampled`).
- `job_status` waits at most 90 s (was 120 s, the point at which MCP clients give up on a
  tool call).

### Added

- PSF batches run 4 requests in parallel (`workers`, CLI `--workers`, max 8), position by
  position. For Euclid this roughly doubles throughput.
- Every saved PSF records its centroid offset (`CENTDX`/`CENTDY`) and, if the model stops
  before the window edge, its support (`SUPPIN`/`SUPPOUT`). Both are explained in the notes.
  Euclid PSFs also carry `TILEID` and `STMPOFF` (stamp offset) in the header.

## 0.1.2 (2026-12-08)

### Fixed

- Coverage checks work again for archives whose footprint comes from the CDS MOCServer
  (`euclid-q1`, `legacysurvey`, `hips2fits`, `vizier`). It now serves space-frequency MOCs,
  which failed with "Wrong MOC type. Expected: S-MOCs. Actual: SF-MOC"; they are flattened
  over frequency. Needs `mocpy>=0.18` (was 0.17).
- A coverage map that cannot be read gives coverage "unknown" instead of aborting the request.
- Cone coverage checks stay fast with very fine maps (Gaia DR3's is order 29): the cone is
  built at order 18 (0.8 arcsec) at most.

## 0.1.1 (2026-12-02)

Documentation release: the README on PyPI now matches the released package.

### Fixed

- README: the login example used `euclid-esa`, which is not an archive name (`skyhound login
  euclid-esa` fails); it is `euclid-dr1`.
- README: with only the plugin or `claude mcp add` installed, log in with
  `uvx --from skyhound skyhound login <archive>`; the plugin's first start builds its
  environment (about a minute, then cached); how to update the plugin.
- README: the introduction lists what skyhound retrieves (PSFs, Pan-STARRS, Legacy Surveys).

## 0.1.0 (2026-12-02)

### Changed

- **Renamed to skyhound** (was agentic-astronomer): package `skyhound`, commands `skyhound`
  and `skyhound-mcp`, MCP server and plugin `skyhound`, environment variables
  `SKYHOUND_*`, default output folder `./skyhound-data`, cache `~/.cache/skyhound`,
  credentials `~/.config/skyhound/` and keyring service `skyhound:<archive>` (credentials
  stored under the old name must be stored again with `skyhound login`). Repository:
  https://github.com/Aureusa/skyhound.

### Added

- Distribution (Phase 5): version 0.1.0 everywhere (package, plugin, marketplace, and the
  plugin's MCP server pinned to `skyhound==0.1.0`); complete plugin and marketplace
  manifests; `py.typed`; README install routes (plugin, `claude mcp add`, pip) and setup
  for Claude Desktop, Cursor and other MCP clients; absolute image URLs so the README
  renders on PyPI; `scripts/check_install.py` (CLI, MCP handshake, optional live call);
  CI job that builds the wheel and smoke-tests it in a clean environment; release workflow
  (tag `v*` -> PyPI via trusted publishing -> GitHub release); `tests/test_packaging.py`.
- PSFs (Phase 4b): `Archive.psf()` / MCP `get_psf` / CLI `psf`, and the `psf-batch` job
  (MCP `start_psf_batch`, CLI `psf-batch`): many positions x surveys, one FITS each plus
  a cube per survey/band, a manifest and a mosaic. Every PSF is odd-sized, sum 1, peak
  centred, with kind, source and FWHM in the header and provenance.
  - Euclid DR1/Q1: the MER PSF grid of the mosaic (`GRID_PSF` in `aux_mosaic`), read as one
    stamp with HTTP range requests (`archives/clients/remote_fits.py`); where a mosaic has
    no grid (external DES bands) the MER catalogue-PSF stamps are used, with a note.
  - MAST: STScI empirical PSF libraries for HST and JWST (`archives/clients/stdpsf.py`).
  - Any archive with cutouts: empirical PSF from isolated Gaia stars (photutils ePSF,
    `core/psf_empirical.py`), with a linearity check that refuses display-scaled images.
- New archives `panstarrs` (PS1 DR2 calibrated stacks) and `legacysurvey` (Legacy Surveys
  DR10), both with cutouts and empirical PSFs.
- `psf-models` skill (which PSF source per survey, single and batch retrieval, checks).
- Validation notebooks `notebooks/cutouts.ipynb` and `notebooks/psfs.ipynb`.
- Eval cases P1-P2 (Euclid VIS PSF, five-survey PSF comparison).
- Graded eval scores (1-100): per-case rubrics (`evals/rubrics.py`) and a blind grader on
  fact sheets built from the run folders (`evals/score.py`); `notebooks/score_by_hand.ipynb`
  for human scores.
- New dependency: photutils.
- Study references for `inspect-cutouts`: `reference/euclid-byol.md` (galaxy cutouts
  for self-supervised pretraining, with the Walmsley et al. 2025 selection) and
  `reference/blank-fields.md` (blank sky for injected simulations). Both write
  `keep.csv`.
- `cutout_qc.py --blank`: `not_blank` flag (largest source > 5 % of the cutout or peak
  > 100 sigma) instead of `no_source`; new columns `largest_source_fraction`,
  `source_fraction`, `pixel_scale_arcsec`, `image_kind`; new `stack` flag for Euclid
  observation-stack cutouts.
- `find_empty_positions.py`: halo radii for Gaia stars (any non-Euclid archive), and
  `--registry`, a per-project record of used blank positions;
  new positions never overlap earlier ones and IDs continue across runs.
- Euclid catalogue reference: the Walmsley et al. 2025 morphology selection as ADQL,
  and a warning that `flux_vis_psf` is NaN or far too low for large sources.

### Fixed

- Compatible with astroquery 0.4.12 (CI installs the newest): Euclid cutouts no longer pass
  the deprecated `instrument` / `id` arguments to it (still passed to older versions); the
  recorded-response tests ignore request details that differ between astroquery versions
  (Euclid cutout parameters, VizieR's `-out.meta`). Observation-stack cutouts (M81) still
  work with 0.4.12.
- `find_empty_positions.py` selected on `flux_vis_psf`, which is NaN for ~15 % of large
  galaxies and saturated stars, and treated every source as a point; it now uses
  `flux_segmentation` and keeps positions clear of each source's isophotal extent.
- `cutout_qc.py` flagged 1 px rounding differences in shape as `truncated` (64 of 99
  cutouts in one batch); it now allows 2 px.

- Core library (Phase 1):
  - `core.results`: `TableResult` / `ImageResult` with `.summary()`;
    `TableResult.from_table` writes a table capped at `max_rows` and reports truncation;
    `ImageResult.from_fits` reads shape, WCS centre, pixel scale and NaN-robust stats.
  - `core.coords`: `parse_target` / `parse_coordinates` accept decimal degrees,
    sexagesimal, galactic (`gal l b` or `frame="galactic"`), object names, `SkyCoord`
    and `(ra, dec)` tuples; always return ICRS.
  - `core.resolve`: `resolve_name` tries SIMBAD then NED, caches results, and raises
    actionable errors that distinguish "not found" from "service down".
  - `core.cache`: on-disk cache keyed by SHA-256 of (archive, params), atomic writes,
    root from `SKYHOUND_CACHE` (default `~/.cache/skyhound`).
  - `core.provenance`: `<file>.provenance.json` sidecars with archive, query, release,
    citation, UTC timestamp and software versions.
  - `core.errors` and `core.limits` (default caps, e.g. 500 rows).
  - `archives.base.Archive` interface with `Capability` and `ArchiveStatus`;
    unsupported capabilities raise `CapabilityNotSupportedError`.
  - `archives.registry`: `register`, `get_archive`, `list_archives` (filter by capability).
  - `core.auth`: one login interface for all archives. `Credentials` (username/e-mail +
    password, or API token; secrets hidden from repr), `CredentialStore` (lookup order:
    env vars `SKYHOUND_<ARCHIVE>_USERNAME/PASSWORD/TOKEN`, system keyring,
    `~/.config/skyhound/credentials.netrc` (mode 600), `~/.netrc` by host).
    `Archive` gains `auth_method`, `auth_required`, `login()`, `logout()`,
    `ensure_login()` and `auth_status()`; each archive implements a small `_login()`.
  - CLI: `skyhound login <archive>` (prompts, verifies, saves),
    `logout <archive>`, `auth-status [archive]`.
  - `core.coverage`: sky footprints. Every archive must implement `coverage()`, returning
    `AllSky`, `DecRange`, `MOCCoverage` (IVOA MOC from a file, URL or the CDS MOCServer,
    downloaded once and cached) or `PointedCoverage` (no fixed footprint).
    `Archive.check_coverage(coord, radius_arcsec)` and `check_coverage_all(...)` classify
    a position or cone as inside / partial / outside / unknown with an actionable message.
    New dependency: `mocpy`.
- Archives (Phase 2, part 1):
  - `euclid-dr1` (Euclid DR1-Foundation, released 2026-11-12) and `euclid-q1`: cone search
    on the MER catalogue, ADQL, VIS / NISP Y-J-H cutouts from the MER mosaics, optional
    login, coverage maps (Q1 from the CDS MOCServer; DR1 built from the MER tile outlines),
    DOI-based citations.
  - `gaia` (Gaia DR3): cone search and ADQL, failing over from the ESA Gaia Archive to the
    AIP mirror.
  - `archives.tap.TapArchive`: generic pyvo TAP archive with endpoint failover; a new TAP
    archive is mostly configuration.
  - Data methods check coverage first (`OutsideCoverageError` with an explanation) and
    attach `notes` to results (partial coverage, mirror used).
  - Health checks read the IVOA VOSI availability document instead of trusting HTTP 200.
  - `core.output`: deterministic output paths under `$SKYHOUND_OUTPUT`
    (default `./skyhound-data`).
- Archives (Phase 2, part 2):
  - `vizier`: cone search in any VizieR catalogue (`table="I/355/gaiadr3"`), CDS with the
    CfA mirror as fallback, coverage checked against each catalogue's MOC.
  - `simbad`: objects around a position and ADQL on SIMBAD's TAP service, with the
    Harvard mirror as fallback.
  - `hips2fits`: FITS cutouts from any HiPS survey (short names for DSS2, 2MASS,
    Pan-STARRS, AllWISE, GALEX, Euclid Q1), at the survey's native pixel scale.
  - `mast`: observation search with filters, size-checked product downloads, TESS
    (TESScut) and HST (HAPcut) cutouts, optional API-token login.
  - `Archive.search_products` / `download_product` and `DownloadResult`;
    `cone_search(table=...)` for archives with several catalogues (VizieR, Euclid DR1
    Deep-field tables).
  - Coverage maps that come back empty (e.g. an unknown MOCServer ID) count as unknown,
    not as "outside".
- Bulk work and quick-look (Phase 3):
  - `core.sources`: read source lists from text files (degrees, sexagesimal, names,
    `id ra dec`), any table (column auto-detection, units, galactic) or a URL.
  - `core.batch`: resumable, parallel batch cutouts with a manifest, per-file provenance
    and `CITATION.txt`; positions outside the footprint are skipped without requests.
  - `core.jobs`: background jobs with a status file; `local` (subprocess) or `slurm`
    (`sbatch`, arguments from `SKYHOUND_SLURM_ARGS`) launchers.
  - `core.quicklook`: FITS to PNG (asinh / linear / log / sqrt), labelled mosaics paged at
    100 images; Pillow only. New dependency: `pillow`.
  - `core.citations` (citation text from provenance sidecars) and `core.preview` (first rows
    and column summaries of a saved table).
  - CLI: `batch-cutouts`, `job-status`, `cancel-job`, `quicklook`, `citations`.
- `core.target` / `target-cutouts` (CLI) / `start_target_cutouts` (MCP): cutouts of one
  target from every archive and band that covers it (default max 10), with a labelled
  mosaic and CITATIONS.txt, as a background job; `discover=True` picks among all HiPS
  surveys covering the position, spread over wavelengths.
- Euclid: the DR1 footprint includes the observation stacks; cutouts check tile outlines
  and fall back to an observation stack where no MER tile exists (e.g. the M81 core);
  one retry on transient cutout-service failures.
- MAST `band="HST"` picks the best available filter.
- `data.zenodo` and MCP tools `inspect_data_record` / `download_data_file`: catalogues
  published with papers on Zenodo (record ID, DOI or link), checksum-verified downloads
  with size limits and a provenance file holding the record's citation. Parquet catalogues
  are supported (new dependencies: pandas, pyarrow; scipy for astropy cross-matching).
- Source lists with several RA/Dec column pairs use the pair with the most distinct
  positions (the Euclid Q1 morphology catalogue's `ra`/`dec` are tile centres).
- evals: plain-Claude-Code baseline condition, tool-agnostic outcome checks, cases X1
  (cross-match) and Z1 (Walmsley et al. catalogue to Q1 cutouts), `compare.py` for charts.
- `target-cutouts` skips Euclid observation stacks unless `allow_stacks=True`, and labels
  them "(obs. stack, no MER)" when used; `skills/inspect-cutouts/reference/artefacts.md`
  explains artefacts that are in the data (stack patchwork, survey over-subtraction,
  HST footprints).
- Quick-look and image statistics are memory-safe for large cutouts (memory-mapped,
  block-averaged); background jobs refuse node-local output folders with Slurm.
- MCP server with 17 tools and server instructions; library errors reach the model as
  their actionable messages (`ToolError`), unexpected ones are reported as likely bugs.
  `quicklook` writes PNGs for the user and only returns the image to the agent on request.
- Offline tests for all of the above; sockets are blocked unless `--remote` is given.
- Repository skeleton (Phase 0): `skyhound` package layout, `pyproject.toml`
  (hatchling), console scripts `skyhound` and `skyhound-mcp`,
  an MCP server with no tools yet (mcp SDK 2.x `MCPServer`), offline test suite with
  a `--remote` opt-in for live archive tests, GitHub Actions CI (ruff, mypy, pytest
  on Python 3.11–3.13), Claude Code plugin manifests and `.mcp.json`.
