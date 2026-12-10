# Impostor DIASources for `lantern_impostor_evaluation.ipynb`

The 2-year pilot run of the `Impostors` package in
[`LSSTDESC/source_injection_detection`](https://github.com/LSSTDESC/source_injection_detection) (`Impostors/`),
so the notebook runs without that repository or a run of your own.

| File | Size | Content |
|---|---|---|
| `pilot_y2_diasources.parquet` | 7.9 MB | 31,892 DIASources: 30,734 from injected visits, 1,158 from the same visits without injection (`kind_stage == "control"`) |
| `pilot_y2_cutouts.npz` | 0.1 MB | i-band template and difference cutouts (50 px) of one cell per pair type, from epoch 100 (`diff_00100_i.fits`), with the injected positions and DIASources; read by `impostor_evaluation.load_cutouts` |

**Run.** `scripts/run_grid.py plan --name pilot_y2 --combos-per-type 6 --years 2 --width-arcmin 8 --spacing-arcsec 20`
(seed 42, pair separations 0.3-3″), then `run` and `collect`: 12 impostor pair types, 6 combos each, every combo repeated in several cells of a sky-fixed grid, injected
into DP1 ECDFS images at 139 epochs of the OpSim baseline v5.1 WFD cadence (each OpSim visit assigned a
real DP1 image in its band by seeing rank). Difference imaging and measurement with the `SL_AGN/v3.1`
functions (`SimplifiedSubtractTask`, `DetectAndMeasureTask`), whose settings are the same as in the v2.0
injections Lantern trains on.

**Columns.** The APDB DIASource columns (`ra`, `dec`, `psfFlux`, `apFlux`, `ixx`, ..., flags), plus truth and
bookkeeping from the run:

| Column | Meaning |
|---|---|
| `label` | pair type, e.g. `AGN+AGN`, `RRL+AGN`, `STARbright+STARdim`; empty for the 5,913 DIASources outside every cell (real sources in the field) |
| `cell`, `combo_id`, `cell_sep_arcsec` | grid cell (-1: outside every cell), the combo injected in it, and the distance to the nearest cell center |
| `sep_arcsec` | separation of the pair's two members |
| `epoch`, `sim_mjd` | epoch index and OpSim date (`visit`, `midpointMjdTai` are the real DP1 image's) |
| `kind_stage` | `injected` or `control` |
| `moment_ext`, `ellip_ext`, `flux_ext`, `template_flux`, `temp_sci_flux_ratio`, `psf_fwhm`, `x_y_err` | First Cut features, as `data_processing.add_engineered_features` |

Dropped from the run's `dia_all.parquet` to keep this small: the trail and `*Center` pixel-flag columns,
`reliability` (empty), errors on `ra`/`dec`, scores from an earlier model (`p_xgb`, `first_cut`, recomputed
by the notebook), and the deprecated `lensed_control` rows.
