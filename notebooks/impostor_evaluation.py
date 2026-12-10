"""Evaluate Lantern's First Cut on injected impostors and on the SL-AGN injections it trains on.

Helper for ``lantern_impostor_evaluation.ipynb``; lives next to ``data_processing.py``.

* ``load_slagn``: Shenming Fu's SL-AGN injections (``SHARED``, ``/home/sfu/shared_lagn_injection`` on the RSP), matched per
  visit to the injected systems, plus the uninjected DIASources of the same visits.
* ``add_engineered`` / ``first_cut``: ``data_processing.add_engineered_features`` and the simple-cut filter in
  ``src/lantern/filters/extendedness.py``, called on pandas tables.
* ``training_set`` / ``train``: the ``lantern_first_cut_filter.ipynb`` XGBoost recipe (t2.0.7) with 5-fold
  grouped CV (out-of-fold scores for every training row), with either Lantern's DP1 production
  negatives or pipeline-matched negatives (uninjected DIASources from the same injection runs).
* ``rates`` / ``p_ge_k``: per-DIASource pass rates and a per-object multi-visit rate.
* ``slagn_cutouts`` / ``impostor_cutouts`` / ``plot_cutouts``: template and difference cutouts of SL-AGN v3.1
  systems (from SL_AGN's saved cutouts) beside impostor pairs.

Impostor DIASources: ``load_impostors`` reads ``impostor_data/pilot_y2_diasources.parquet`` (shipped here: the 2-year
pilot run of ``source_injection_detection/Impostors``) or any run directory of that package (``runs/<name>/dia_all.parquet``).
Cutouts of the pilot are shipped too (``impostor_data/pilot_y2_cutouts.npz``), so nothing here needs the run's images.
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lantern.filters.extendedness import evaluate  # noqa: E402

SHARED = Path(os.environ.get("SLAGN_SHARED", "/home/sfu/shared_lagn_injection"))
IMPOSTOR_DATA = Path(__file__).resolve().parent / "impostor_data"
LANTERN_POSITIVES = ("v2.0", "v2.0.1", "v2.0.2")
POINT_IMAGE_VERSIONS = ("v3.1", "v3.1.1", "v3.1.2")
MATCH_DEG = 0.00085  # lagn_lookup max_sep in lantern_training_data_processing.ipynb
DP1_FIELDS = Path("dp1_fields")  # written by data_processing.load_dp1


# ---- SL-AGN injections ----------------------------------------------------

def _band(x):
    """SID writes ``band`` as a FilterLabel repr, e.g. 'FilterLabel(band="r", physical="r_03")'."""
    m = re.search(r'band="([ugrizy])"', str(x))
    return m.group(1) if m else str(x)


def folders(version, field="ecdfs", bands="ugrizy"):
    pat = re.compile(rf"^{re.escape(version)}_{field}_([{bands}])_(\d+)$")
    out = [(p, pat.match(p.name).group(1)) for p in sorted(SHARED.iterdir()) if pat.match(p.name)]
    return out


def _system_index(stamp_name: str) -> int:
    return int(str(stamp_name).split("system_")[1].split("_")[0])


def load_version(version, field="ecdfs"):
    """DIASources from one injection version, matched per visit to the injected systems.

    :return: ``(dia, injected, control)``.
        ``dia``: every DIASource from injected visits, with ``system`` (slsim index, -1 if
        unmatched), ``match_sep_arcsec``, ``version``, ``folder``.
        ``injected``: one row per (visit folder, system) injected, with ``detected`` (any match).
        ``control``: DIASources from the same visits processed without injection.
    """
    from astropy.table import Table
    from scipy.spatial import cKDTree

    dias, injs, ctrls = [], [], []
    for path, band in folders(version, field):
        cat_f = list(path.glob("inj_catalog_visit_*.fits"))
        dia_f = list(path.glob("injected_diaSources_tab_*.csv"))
        if not cat_f or not dia_f:
            continue
        cat = Table.read(cat_f[0])
        cat = cat[np.asarray(cat["source_type"]).astype(str) == "Stamp"].to_pandas()
        cat["system"] = [_system_index(s.decode() if isinstance(s, bytes) else s) for s in cat["stamp"]]
        d = pd.read_csv(dia_f[0])
        d["band"] = d["band"].map(_band)
        dec0 = np.radians(cat.dec.mean())
        tree = cKDTree(np.c_[cat.ra * np.cos(dec0), cat.dec])
        dist, idx = tree.query(np.c_[d.ra * np.cos(dec0), d.dec], k=1)
        m = dist <= MATCH_DEG
        d["system"] = np.where(m, cat.system.to_numpy()[idx], -1)
        d["match_sep_arcsec"] = dist * 3600
        d["version"], d["folder"] = version, path.name
        dias.append(d)
        hit = set(d.system[m])
        injs.append(pd.DataFrame({"folder": path.name, "version": version, "band": band, "visit": int(d.visit.iloc[0]) if len(d) else -1,
                                  "system": cat.system, "detected": cat.system.isin(hit)}))
        for f in path.glob("diaSources_tab_*.csv"):
            c = pd.read_csv(f)
            c["band"] = c["band"].map(_band)
            c["version"], c["folder"] = version, path.name
            ctrls.append(c)
    return pd.concat(dias, ignore_index=True), pd.concat(injs, ignore_index=True), pd.concat(ctrls, ignore_index=True)


def load_slagn(versions=LANTERN_POSITIVES, field="ecdfs"):
    parts = [load_version(v, field) for v in versions]
    return tuple(pd.concat([p[i] for p in parts], ignore_index=True) for i in range(3))


# ---- features and the simple-cut First Cut -----------------------------------

PROPS = ["psfFlux", "apFlux", "scienceFlux", "templateFlux", "snr", "band", "ixx", "iyy", "ixy", "ixxPSF", "iyyPSF", "ixyPSF",
         "apFlux_flag", "psfFlux_flag", "pixelFlags_cr", "pixelFlags_bad", "pixelFlags_nodata", "pixelFlags_interpolated",
         "pixelFlags_saturated", "pixelFlags_suspect"]


def first_cut(dia: pd.DataFrame) -> np.ndarray:
    """Boolean per row, from the filter itself (``lantern.filters.extendedness.evaluate``)."""
    out = np.zeros(len(dia), dtype=bool)
    recs = dia[PROPS].to_dict("records")
    for i, r in enumerate(recs):
        out[i] = evaluate({f"lsst_diaSource_{k}": v for k, v in r.items()}) is not None
    return out


def add_engineered(dia: pd.DataFrame) -> pd.DataFrame:
    """``data_processing.add_engineered_features`` on a pandas table.

    The table goes in as plain astropy columns, not ``Table.from_pandas``, which would turn NaN
    into masked values and compute the features from their fill values."""
    from astropy.table import Table
    from data_processing import add_engineered_features

    t = add_engineered_features(Table({c: dia[c].to_numpy() for c in dia.columns}))
    return pd.DataFrame({c: np.asarray(t[c]) for c in t.colnames}, index=dia.index)


# ---- XGBoost First Cut ---------------------------------------------------------

FEATURES = ["band", "psf_fwhm", "snr", "template_flux", "scienceFlux", "psfFlux", "apFlux", "temp_sci_flux_ratio", "moment_ext",
            "ellip_ext", "flux_ext", "extendedness", "psfChi2", "dipoleFitAttempted", "dipoleChi2", "dipoleLength", "x_y_err"]
PARAMS = dict(max_depth=8, learning_rate=0.03, subsample=0.6, colsample_bytree=0.9)
BANDS = pd.CategoricalDtype(sorted("ugrizy"))


def _prepare(df):
    X = df[FEATURES].copy()
    X["band"] = X["band"].astype(str).astype(BANDS)
    X["dipoleFitAttempted"] = X["dipoleFitAttempted"].astype(str).str.lower().map({"true": True, "false": False}).fillna(False).astype(bool)
    return X


def _weights(y, X):
    tmp = pd.DataFrame({"label": np.asarray(y), "band": X["band"].to_numpy()})
    w = 1.0 / tmp.groupby(["label", "band"], observed=True)["label"].transform("count")
    return (w / w.mean()).to_numpy()


def load_dp1_negatives(field="ecdfs", data_dir=DP1_FIELDS):
    """DP1 DIASources in a Lantern field, as saved by Lantern's ``data_processing.load_dp1``."""
    from astropy.table import Table

    t = Table.read(Path(data_dir) / f"{field}.fits")
    d = t.to_pandas()
    for c in d.columns:
        if d[c].dtype == object and isinstance(d[c].iloc[0], bytes):
            d[c] = d[c].str.decode("utf-8")
    d = add_engineered(d)
    d["templateFlux"] = d.template_flux  # not in dp1.DiaSource; used by the simple cuts
    return d


def training_set(slagn_dia, negatives="dp1", sid_control=None):
    """First Cut training table from SL-AGN DIASources (matched, ``system`` >= 0) and negatives.

    ``negatives="dp1"``: Lantern's choice, DP1 production DIASources in ECDFS.
    ``negatives="sid"``: pipeline-matched: real DIASources from the same SID runs without injection
    (``sid_control``, the third output of ``slagn_reference.load``), grouped in 3" sky cells. Same sky,
    same visits, same differencing code as the positives, so the model cannot learn the pipeline.
    """
    pos = add_engineered(slagn_dia[slagn_dia.system >= 0])
    pos = pos.assign(label=1, group="L" + pos.version + "_" + pos.system.astype(str))
    if negatives == "dp1":
        neg = load_dp1_negatives("ecdfs")
        neg = neg.assign(label=0, group="D" + neg.diaObjectId.astype(str))
    else:
        neg = add_engineered(sid_control)
        cell = 3 / 3600
        neg = neg.assign(label=0, group="S" + (neg.ra // cell).astype(int).astype(str) + "_" + (neg.dec // cell).astype(int).astype(str))
    keep = FEATURES + ["label", "group"]
    return pd.concat([pos[keep], neg[keep]], ignore_index=True), pos.index.to_numpy()


@dataclass
class FirstCutModel:
    models: list
    oof: np.ndarray  # out-of-fold score for every training row
    y: np.ndarray
    threshold_c95: float

    def score(self, df):
        X = _prepare(df)
        return np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0)


def train(table, n_splits=5, seed=42, n_estimators=500, n_jobs=4, verbose=True):
    """Grouped k-fold training; returns the fold models, out-of-fold scores and the c0.95 threshold."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from xgboost import XGBClassifier

    y, g, X = table["label"].to_numpy(), table["group"].to_numpy(), _prepare(table)
    oof, models = np.full(len(y), np.nan), []
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(outer.split(X, y, g)):
        # Inner grouped split for early stopping, as the notebook's train/eval split.
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 1 + k)
        a, b = next(inner.split(X.iloc[tr], y[tr], g[tr]))
        fit, ev = tr[a], tr[b]
        m = XGBClassifier(n_estimators=n_estimators, eval_metric="logloss", enable_categorical=True, random_state=seed, n_jobs=n_jobs,
                          early_stopping_rounds=50, **PARAMS)
        m.fit(X.iloc[fit], y[fit], sample_weight=_weights(y[fit], X.iloc[fit]), eval_set=[(X.iloc[ev], y[ev])], verbose=False)
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
        models.append(m)
        if verbose:
            print(f"fold {k}: AUC {roc_auc_score(y[te], oof[te]):.4f}, best iteration {m.best_iteration}")
    thr = float(np.quantile(oof[y == 1], 0.05))
    if verbose:
        print(f"out-of-fold AUC {roc_auc_score(y, oof):.4f}; c0.95 threshold {thr:.3f}; "
              f"DP1 pass rate at c0.95 {(oof[y == 0] > thr).mean():.4f}, at 0.5 {(oof[y == 0] > 0.5).mean():.4f}")
    return FirstCutModel(models, oof, y, thr)


# ---- rates ---------------------------------------------------------------------


def score(d, model):
    """Engineered features, simple cuts and XGB score/c0.95 flag for any DIASource table."""
    d = add_engineered(d)
    d["first_cut"] = first_cut(d)
    d["p_xgb"] = model.score(d)
    d["xgb_c95"] = d.p_xgb > model.threshold_c95
    return d


def p_ge_k(d, obj_cols, visit_col, n_visits_per_object, k=3, n=68):
    """Per-object probability that >= 1 DIASource passes c0.95 in a visit, then P(>= k of n visits)
    for independent visits. n = 68 is Lantern's Y1 visit count (u5 g6 r13 i15 z13 y16)."""
    from scipy.stats import binom

    hit = d[d.xgb_c95].groupby(obj_cols)[visit_col].nunique()
    p = (hit.reindex(n_visits_per_object.index).fillna(0) / n_visits_per_object).clip(0, 1)
    return float(binom.sf(k - 1, n, p).mean())


def rates(d):
    """Per-DIASource pass rates and median morphology for one class."""
    return pd.Series(dict(n_dia=len(d), first_cut_simple=d.first_cut.mean(), xgb_gt_0p5=(d.p_xgb > 0.5).mean(),
                          xgb_c95=d.xgb_c95.mean(), median_snr=d.snr.median(), median_ellip_ext=d.ellip_ext.median(),
                          median_flux_ext=d.flux_ext.median(), median_moment_ext=d.moment_ext.median()))


# ---- cutouts ----------------------------------------------------------------

STAMPS_H5 = SHARED / "lens_finding_postage_stamps_dataset/3000sqdeg_lsst_1y_sample_merged_cleaned.h5"
GROUP_COLOR = {"SL-AGN": "#c8102e", "variable pairs": "#2a78d6", "static-star pairs": "#138a60"}
STATIC_STAR_PAIRS = ("AGN+STARbright", "EB+EB", "STARbright+STARbright", "STARbright+STARdim")


def image_separation(systems, band="i"):
    """Image count and maximum image separation (arcsec) per system, from the slsim HDF5.
    Valid for the v3.1 versions only (their system numbers index ``STAMPS_H5``)."""
    import h5py

    rows = []
    with h5py.File(STAMPS_H5, "r") as f:
        for s in np.unique(systems):
            g = f.get(f"lsst_lens_{int(s)}")
            if g is None:
                continue
            md, n = g["metadata"].attrs, len(g["light_curves"])
            ra = np.array([md[f"point_source_light_{band}_ra_image_{j}"] for j in range(n)])
            dec = np.array([md[f"point_source_light_{band}_dec_image_{j}"] for j in range(n)])
            rows.append(dict(system=int(s), n_images=n,
                             max_sep_arcsec=float(np.max(np.hypot(ra[:, None] - ra[None], dec[:, None] - dec[None])))))
    return pd.DataFrame(rows)


def slagn_cutouts(v31_dia, n=4, band="i", max_sep=3.0):
    """Template and difference cutouts of detected SL-AGN v3.1 systems from the stacked cutout files
    SL_AGN v3.1 saves per visit (``cutout/{template,diff}_*_image.fits``, one ``ID_NNNN`` extension per
    stamp), spread in image separation up to ``max_sep``. Circles: the injected quasar images.
    Crosses: DIASources matched to the system in that visit."""
    from astropy.io import fits
    from astropy.table import Table
    from astropy.wcs import WCS

    det = v31_dia[v31_dia.system >= 0]
    for path, b in folders("v3.1"):
        if b != band or not list(path.glob("cutout/diff_*_image.fits")):
            continue
        cat = Table.read(next(path.glob("inj_catalog_visit_*.fits"))).to_pandas()
        cat["source_type"] = cat.source_type.map(lambda s: s.decode() if isinstance(s, bytes) else s)
        stamps = cat[cat.source_type == "Stamp"].reset_index(drop=True)
        names = stamps.stamp.map(lambda s: s.decode() if isinstance(s, bytes) else s)
        stars = cat[cat.source_type == "Star"]
        here = det[det.folder == path.name]
        cand = here.drop_duplicates("system")[["system"]].merge(image_separation(here.system), on="system")
        cand = cand[cand.max_sep_arcsec <= max_sep].sort_values("max_sep_arcsec")
        if len(cand) < n:
            continue
        pick = cand.iloc[np.linspace(len(cand) * 0.15, len(cand) - 1, n).astype(int)]
        tag = next(path.glob("cutout/diff_*_image.fits")).name[len("diff_"):-len("_image.fits")]
        hd = {k: fits.open(path / "cutout" / f"{k}_{tag}_image.fits") for k in ("template", "diff")}
        out = []
        for _, r in pick.iterrows():
            i = int(np.flatnonzero(names.str.contains(f"system_{int(r.system)}_"))[0])
            ext = f"ID_{i:04d}"
            if ext not in hd["diff"]:
                continue
            h = hd["diff"][ext].header
            w = WCS(h)
            sep = np.hypot((stars.ra - h["RA"]) * np.cos(np.radians(h["DEC"])), stars.dec - h["DEC"]) * 3600
            near, dd = stars[sep < 4], here[here.system == r.system]
            out.append(dict(title=f"SL-AGN {int(r.system)}: {int(r.n_images)} images, θ = {r.max_sep_arcsec:.1f}\"",
                            group="SL-AGN", template=hd["template"][ext].data, diff=hd["diff"][ext].data,
                            truth=np.array(w.world_to_pixel_values(near.ra, near.dec)).T.reshape(-1, 2),
                            dia=np.array(w.world_to_pixel_values(dd.ra, dd.dec)).T.reshape(-1, 2)))
        if len(out) >= n:
            return out[:n]
    return []


def impostor_cutouts(run, inj, labels, band="i", half=25):
    """Template and difference cutouts of one cell per pair type, from an Impostors run's saved difference
    images (``diff/diff_EEEEE_<band>.fits``, the middle one) and injected template. Needs the LSST stack."""
    import lsst.afw.image as afw
    import lsst.afw.math as afwMath
    import lsst.geom as geom

    run = Path(run)
    layout = pd.read_parquet(run / "layout.parquet")
    fs = sorted((run / "diff").glob(f"diff_*_{band}.fits"))
    f = fs[len(fs) // 2]
    diff = afw.ExposureF.readFits(str(f))
    tmpl = afw.ExposureF.readFits(str(run / "templates" / f"injected_{band}.fits"))
    wcs, bb = diff.getWcs(), diff.getBBox()
    here = inj[inj.epoch == int(f.name.split("_")[1])]
    warper = afwMath.Warper.fromConfig(afwMath.Warper.ConfigClass())

    def pix(ra, dec, x0, y0):
        p = [wcs.skyToPixel(geom.SpherePoint(a, b, geom.degrees)) for a, b in zip(ra, dec)]
        return np.array([[q.getX() - x0, q.getY() - y0] for q in p]).reshape(-1, 2)

    out = []
    for lab in labels:
        cells = layout[layout.label == lab].drop_duplicates("cell")
        cells = cells.assign(hit=cells.cell.isin(here.cell)).sort_values("hit", ascending=False)
        for _, q in cells.iterrows():
            p = wcs.skyToPixel(geom.SpherePoint(q.ra_cell, q.dec_cell, geom.degrees))
            x0, y0 = int(p.getX()) - half, int(p.getY()) - half
            box = geom.Box2I(geom.Point2I(x0, y0), geom.Extent2I(2 * half, 2 * half))
            if not bb.contains(box):
                continue
            dcut = diff[box].image.array
            tcut = warper.warpExposure(wcs, tmpl, destBBox=box).image.array
            if not (np.isfinite(dcut).all() and np.isfinite(tcut).mean() > 0.99):
                continue
            comp, dd = layout[layout.cell == q.cell], here[here.cell == q.cell]
            out.append(dict(title=f"{lab}, θ = {q.sep_arcsec:.1f}\"", template=tcut, diff=dcut,
                            group="static-star pairs" if lab in STATIC_STAR_PAIRS else "variable pairs",
                            truth=pix(comp.ra, comp.dec, x0, y0), dia=pix(dd.ra, dd.dec, x0, y0)))
            break
    return out, f.name


def load_impostors(run=None):
    """Impostor DIASources: the shipped pilot (``run=None``) or ``run/dia_all.parquet`` of an Impostors run.
    Drops the deprecated ``lensed_control`` label (two point images, no lens galaxy), which older runs contain."""
    f = IMPOSTOR_DATA / "pilot_y2_diasources.parquet" if run is None else Path(run) / "dia_all.parquet"
    d = pd.read_parquet(f)
    return d[d.label != "lensed_control"].reset_index(drop=True)


def save_cutouts(items, diff_file, path=IMPOSTOR_DATA / "pilot_y2_cutouts.npz"):
    """Store ``impostor_cutouts`` output (arrays + titles) so the notebook can show it without the run's images."""
    arrays = {f"{k}_{i}": np.asarray(it[k], dtype=np.float32) for i, it in enumerate(items) for k in ("template", "diff", "truth", "dia")}
    meta = dict(diff_file=diff_file, items=[dict(title=it["title"], group=it["group"]) for it in items])
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)


def load_cutouts(path=IMPOSTOR_DATA / "pilot_y2_cutouts.npz"):
    """Inverse of ``save_cutouts``: ``(items, diff_file)``, as returned by ``impostor_cutouts``."""
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    items = [dict(m, **{k: z[f"{k}_{i}"] for k in ("template", "diff", "truth", "dia")}) for i, m in enumerate(meta["items"])]
    return items, meta["diff_file"]


def plot_cutouts(items, ncol=2):
    """Template | difference pairs, framed by class color (red SL-AGN, blue variable pairs, green static-star
    pairs). Difference in signed grayscale (bright = positive). Cyan circles = injected point sources,
    pink crosses = measured DIASources."""
    import matplotlib.pyplot as plt

    nrow = int(np.ceil(len(items) / ncol))
    fig, axes = plt.subplots(nrow, 2 * ncol, figsize=(10, 2.7 * nrow), squeeze=False)
    for k, it in enumerate(items):
        r, c = divmod(k, ncol)
        at, ad = axes[r, 2 * c], axes[r, 2 * c + 1]
        t = it["template"]
        lo, hi = np.nanpercentile(t, [5, 99.7])
        at.imshow(np.arcsinh((t - lo) / max(hi - lo, 1e-9) * 10), origin="lower", cmap="gray")
        lim = np.nanpercentile(np.abs(it["diff"]), 99.5)
        ad.imshow(it["diff"], origin="lower", cmap="gray", vmin=-lim, vmax=lim)
        color = GROUP_COLOR[it["group"]]
        for ax in (at, ad):
            if len(it["truth"]):
                ax.scatter(*it["truth"].T, s=70, facecolor="none", edgecolor="#00e5ff", lw=1.6)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(color); s.set_lw(2)
        if len(it["dia"]):
            ad.scatter(*it["dia"].T, s=80, marker="x", color="#ff3fa4", lw=2.0)
        at.set_title(it["title"], fontsize=8, loc="left", color=color)
        ad.set_title("difference" + ("" if len(it["dia"]) else " (no DIASource)"), fontsize=8)
    for k in range(len(items), nrow * ncol):
        r, c = divmod(k, ncol)
        axes[r, 2 * c].axis("off"); axes[r, 2 * c + 1].axis("off")
    fig.tight_layout()
    return fig
