---
name: cutout-dataset
description: Use when the user wants many cutouts at once - from a source list file or URL, from a catalogue selection ("the 100 brightest sources", "300 galaxies in EDF-South"), a training set for machine learning, or empty / blank-sky cutouts. Covers selecting sources, running the batch job, checking the result, sky-region splits and empty fields.
---

# Building a set of cutouts

For more than ~20 cutouts, never loop over `get_cutout`: build a source table, run one
`start_batch_cutouts` job, wait with `job_status(job_id, wait_s=90)`, then check the
manifest. Write any analysis as a script and run it (the library is importable:
`from skyhound...`); do not do numerical work by hand.

## 1. Decide and state the choices

Before querying, decide (and tell the user in the answer):

- **archive and band** (Euclid DR1 VIS by default for Euclid work; say why),
- **cutout size** in arcsec (for N pixels: N x pixel scale; Euclid VIS/NISP mosaics are
  0.1"/px, so 64 px = 6.4"),
- **what the sample is**: which table, which cuts, which column defines "bright".

If the request is ambiguous ("brightest", "empty"), pick a reasonable definition, say it,
and offer to change it. Do not stop to ask unless the choice changes the whole result.

## 2. Select the sources

From a user's file or URL: pass it straight to `start_batch_cutouts`; if the tool says it
found only one coordinate column, pass `ra_col` / `dec_col` (it lists the columns).

From a catalogue: use `run_query` (ADQL) and pass the saved table as the source list.
Read [reference/euclid-dr1-catalogue.md](reference/euclid-dr1-catalogue.md) first for
Euclid: table names, columns, and two traps:

- **Quality cuts are not optional.** Always `spurious_flag = 0`. For galaxies add
  `point_like_prob BETWEEN 0 AND 0.5`; for stars `BETWEEN 0.9 AND 1` (it is NaN for
  NIR-only detections, hence the bounds). `det_quality_flag = 0` gives a clean photometric
  sample but removes most bright sources (their detection flags are set); use it when
  clean photometry matters and say what it cost.
- **NaN fluxes sort first and pass `> 0`** in the ESA TAP service. Always bound the column:
  `flux_vis_psf BETWEEN 0 AND 1000000000`, never just `> 0` or `IS NOT NULL`. ESA's parser
  also rejects `1e9`-style literals; write `1000000000` or `1.0E9`.
- Sorting the whole 888 M-row Wide Survey table works but is slow; restricting to an area
  (`CONTAINS(POINT(...), CIRCLE(...))`) is faster and often what the user means.

For galaxies big or bright enough to show structure (morphology, pretraining sets), use
the Walmsley et al. 2025 cuts in the catalogue reference and see inspect-cutouts'
[reference/euclid-byol.md](../inspect-cutouts/reference/euclid-byol.md).

Check the table with `preview_table` (are the values finite and plausible?) before
starting the batch.

## 3. Run and check the batch

1. `start_batch_cutouts(sources=<table>, archive=..., band=..., size_arcsec=...,
   id_col=...)`; give a `name` so the folder is easy to find.
2. `job_status(job_id, wait_s=90)` until `state` is `done` (repeat the call; never sleep).
3. Read the counts: `ok`, `exists` (resumed), `outside` (not in the footprint, no request
   made), `failed` (see `error` in `manifest.csv`). Re-running the same batch retries only
   the failed ones; do that once if there are failures.
4. Report: folder, counts, what was skipped and why, cutout size and band, and
   `citations(<folder>)` for the acknowledgement.

## 4. Training sets: split by sky region

Neighbouring objects share background, artefacts and sometimes the same pixels, so a
random split leaks. Split by sky region:

```bash
python scripts/split_by_sky.py <batch>/manifest.csv --fractions 0.7 0.15 0.15 --cell-arcmin 10
```

It assigns whole sky cells (equal-area-ish, `--cell-arcmin` on a side) to train /
validation / test, writes `split.csv` next to the manifest (id, ra, dec, cell, split) and
prints the counts and a leakage check. Use cells larger than the cutout size and than
the typical clustering scale you care about.

Keep the FITS files raw: normalisation (asinh, per-image scaling, clipping) belongs in the
user's training pipeline; mention the units (`BUNIT` / provenance) instead.

## 5. Empty (blank-sky) cutouts

"Empty" = no catalogued source brighter than a limit inside the cutout. Use the script,
which does the whole procedure and verifies the result:

```bash
python scripts/find_empty_positions.py --archive euclid-dr1 --centre "61.24 -48.42" \
    --field-arcmin 20 --size 10 --n 10 --mag-limit 25 --out empty_positions.csv
```

It fetches the catalogue in the field, puts a grid over it, keeps points farther from
every catalogued source than the cutout's half-diagonal plus the source's own extent
(galaxy size for Euclid MER; a halo radius growing with brightness for Gaia stars),
inside the footprint and away from the field edge, picks the best `n` at least two
cutout sizes apart, and writes them. Then run a batch on that CSV.

Which catalogue and which images:

| Images from | `--archive` | Catalogue used | `--mag-limit` |
|---|---|---|---|
| Euclid DR1 / Q1 | `euclid-dr1` / `euclid-q1` | Euclid MER (VIS segmentation mag) | 24-25 |
| anything else (hips2fits, mast) | that archive | Gaia DR3 (G) | 21 = every Gaia source |

**Gaia has no images.** "Empty cutouts from Gaia" / "Gaia-empty fields" means positions
with no Gaia source, imaged with an imaging survey: pick the one that fits the request
(hips2fits `PanSTARRS-r` north of Dec -30, `DSS2-red` anywhere, `2MASS-K` for infrared,
Euclid where covered) and say which. Gaia stops at G ~ 21, so deep images of Gaia-empty
fields still show faint galaxies: say so.

State the catalogue, size, band and magnitude limit in the answer: "empty" only means
"nothing catalogued brighter than X". After the batch, check the pixels with
inspect-cutouts' `cutout_qc.py <folder> --blank` (any survey).

**Never reuse sky when the user needs distinct backgrounds** (one per simulated object,
or "new ones, not the ones from before"): pass `--registry <project>/blank_registry.csv`.
New positions then avoid every earlier one of that project, across sessions. For
backgrounds to inject simulations into, follow inspect-cutouts'
[reference/blank-fields.md](../inspect-cutouts/reference/blank-fields.md).

## Pitfalls

- Cutouts are only as good as the archive: `outside` is not an error; `failed` with
  "wrong position" means the service returned another position and the file was discarded
  (retry).
- A cutout size larger than the archive limit is refused (Euclid 600"); ask for less or
  use hips2fits for wide views.
- Do not write results to `/tmp` or the session scratch directory; leave `out_dir` unset.
