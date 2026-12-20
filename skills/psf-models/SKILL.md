---
name: psf-models
description: Use when the user needs a PSF (point-spread function) of a telescope, survey or band - e.g. for their mock images or simulations, PSF matching, or comparing PSFs across a field or across surveys. Covers which source of PSF to use per survey, single and batch retrieval, and checks. Retrieval only: convolving or building mocks is the user's own work.
---

# PSF models

A PSF from these tools is a FITS image: odd size, normalised to sum 1, peak in the central
pixel, on the survey's pixel grid (header `PIXSCALE`, arcsec/px). Its header and
provenance say what it is (`PSFKIND`): the survey's own **model**, a published **library**,
or **empirical** (built here from isolated Gaia stars in an image of the field).

## 1. Pick the source

| Survey / band | Call | Kind |
|---|---|---|
| Euclid DR1 / Q1: `VIS`, `NIR_Y`, `NIR_J`, `NIR_H`, external `DES_G/R/I/Z` | `get_psf(archive="euclid-dr1", band="VIS")` | survey model (MER PSF grid of the tile: the PSF of our Euclid cutouts; DES bands only have 21 px catalogue stamps, wings cut) |
| HST: ACS/WFC, ACS/HRC, ACS/SBC, WFC3/UVIS, WFC3/IR, WFPC2 | `get_psf(archive="mast", band="HST:F814W")` or `"HST:WFC3IR:F160W"` | library (STScI empirical PSFs) |
| JWST: NIRCam (per detector), NIRISS, MIRI | `get_psf(archive="mast", band="JWST:F200W")`, `"JWST:NRCB3:F200W"`, `"JWST:MIRI:F770W"` | library |
| Pan-STARRS g r i z y | `get_psf(archive="panstarrs", band="r")` | empirical |
| Legacy Surveys DR10 g r i z | `get_psf(archive="legacysurvey", band="z")` | empirical |
| 2MASS, WISE, GALEX, other HiPS | `get_psf(archive="hips2fits", band="2MASS-K")` | empirical, if the HiPS is linear (AllWISE Atlas images are PSF-convolved: W1 FWHM ~8-9", not 6") |

`method="auto"` (default) uses the model/library where one exists, else empirical.
`method="empirical"` also works for Euclid: a good cross-check of the model (they should
agree within ~10 % in FWHM).

- **Empirical PSFs are refused on non-linear images.** HiPS tiles of Pan-STARRS are
  display-scaled and DSS is photographic: the tool checks star flux against Gaia G and
  says so. Use `panstarrs` / `legacysurvey` (calibrated images) instead.
- **Library PSFs (HST/JWST) are for a detector position, not a sky position** (default:
  the detector centre); they vary across the detector and with time. Say so.
- **Euclid stamps are 12" apart**; the nearest one is used (the notes and header `STMPOFF`
  give the offset, `TILEID` the tile). A stamp more than 30" away is refused: the tile's
  PSF grid has a hole there (usually no data). Pick a nearby position. Max size 119 px
  (11.9"). Euclid model PSFs stop before the window edge (VIS ~1.4", NISP a ~4.8" rotated
  square; header `SUPPIN`/`SUPPOUT`). The wings beyond that are not in the model.

## 2. One or many

- One PSF: `get_psf(archive, target, band, size_px=None)`. Empirical ones take ~20-60 s.
- Many (positions x surveys): `start_psf_batch(surveys=["euclid-dr1:VIS",
  "euclid-dr1:NIR_H", "mast:JWST:F200W"], sources=<file> | target=<one>)`, then
  `job_status`. Output folder: one FITS per PSF, `manifest.csv` (kind, FWHM, status),
  `cube_<archive>_<band>.fits` (one plane per position + a POSITIONS table) and
  `mosaic.png`. Use it for PSF variation over a field, one PSF per simulated object, or a
  set of bands for matched mocks. It runs 4 requests in parallel, all bands of a position
  together, and keeps `manifest.csv` up to date while it runs (failed rows give the
  reason). Re-running the same batch retries only the failed PSFs. Euclid gives about 6 PSFs
  a minute with 4 workers (each one reads ~8 MB from a slow archive), so 480 PSFs take
  about 1.3 h.
- Sampling a survey footprint (e.g. a Sobol or random sample over Euclid Wide): get the
  tile outlines with `run_query` on the survey's tile table (Euclid: `dr1.mosaic_product`,
  `stc_s`, filtered on `purpose`/`processing_mode`), sample inside them yourself, then
  pass the positions as `sources`. Expect some positions to be refused (grid holes,
  damaged stamps), so draw a few more than you need and take them in order.

## 3. Check before using

Report for every PSF: kind, source, pixel scale, FWHM, size, and any notes. Every PSF is
checked when it is saved. **Model and library PSFs with masked, zero or NaN pixels in the
core are refused** (`DataQualityError`): the archive's product is damaged there, so use a
nearby position or `method="empirical"`. The notes also report masked pixels in the wings
(with the flux missing), a centroid more than 0.25 px from the central pixel (header
`CENTDX`/`CENTDY`; NISP PSFs are often ~1 px off; convolving shifts the image by that
much), and a model that is zero before the window edge. Sanity-check the FWHM against
the survey (Euclid VIS ~0.17-0.2", NISP ~0.45-0.55" on the 0.1" MER grid; HST optical
~0.07-0.1"; JWST F200W ~0.07"; ground-based ~0.8-1.5"). Show the PSF with
`quicklook(stretch="log")`. For empirical PSFs also report `n_stars` (fewer than ~15 means
noisy wings: say so, or use a larger field).

## Pitfalls

- Convolve with a PSF on the *same pixel scale* as the image; never mix a 0.1" PSF with
  a 0.3" image.
- Do not renormalise a cropped PSF yourself; ask for a larger `size_px` if wings matter.
- PSF matching between bands (e.g. VIS to NISP): the kernel comes from the two PSFs
  (photutils `create_matching_kernel`); both must be on the same grid first.
