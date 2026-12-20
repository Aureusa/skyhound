---
name: multiwavelength-lookup
description: Use when the user asks what data exist for one object or position across archives ("what do we have on NGC 6505", "get M81 from every archive", "is my target in Euclid / HST / Gaia"), or wants a multi-wavelength overview of a single target.
---

# Multi-wavelength lookup of one target

1. **Resolve and check coverage.** `check_coverage(target)` (all archives) gives the
   resolved position and, per archive, inside / partial / outside / unknown. "Unknown" for
   MAST means pointed observations: search to find out (`search_products`).
2. **Decide the size from the object.** Use about 1.5x the object's major axis (from the
   user, SIMBAD/NED, or your knowledge), at least 30". Archive limits: Euclid 600", HST
   60", HiPS surveys 5 degrees; larger requests are clamped per archive.
3. **Fetch the images as one job:** `start_target_cutouts(target, size_arcsec=...,
   max_images=10)`, then `job_status(job_id, wait_s=90)` until done.
   - Default: Euclid, HST, then Pan-STARRS, DSS2, 2MASS, WISE, GALEX.
   - `discover=True` for breadth across wavelengths (X-ray to radio), picked from the
     hundreds of HiPS surveys covering the position.
   - Euclid observation stacks are skipped unless `allow_stacks=True` (patchy backgrounds
     near large galaxies); mention it when Euclid is skipped for that reason.
4. **Catalogues when relevant:** `cone_search` on `simbad` (what is known here), `gaia`
   (stars, parallaxes), `vizier` with a catalogue ID, `euclid-dr1` (MER sources).
5. **Report** a short table: archive / band, covered or not, size, file; the mosaic path
   (`quicklook` on the folder if the job did not make one, `show_to_agent=True` only if
   you need to judge it); what was skipped and why; and `citations(<folder>)`.

## Pitfalls

- "Inside the footprint" is not "has good data": Euclid may only have an observation stack,
  HST may cover only part of the field (black outside its footprint).
- Survey names in hips2fits short form (`DSS2-red`, `PanSTARRS-g`, `WISE-W1`, ...) or a full
  HiPS ID (`CDS/P/...`).
- If a name does not resolve (SIMBAD is sometimes down), use coordinates you trust and
  say where they came from.
