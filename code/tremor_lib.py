"""
tremor_lib.py
-------------
Author: Alex Faloppa
Date:   2026-06-30
Purpose:
    Shared helper library for the bilateral essential-tremor feature-analysis
    project. It gathers every helper used by the three top-level scripts so each
    of them keeps a short, linear main():

      * prepare_data.py        -> PIPELINE helpers (loading, signal, features)
      * basic_statistics.py    -> CALCULATIONS + PLOTTING (group differences)
      * repeatability_time.py  -> CALCULATIONS + PLOTTING (ICC / MDE with time)

    The file is organised into clearly separated sections:
        1. CONSTANTS      shared config / display order / colour bands
        2. PIPELINE       raw .mat -> dynamic-g -> windowed features
        3. CALCULATIONS   statistics (group diff, ICC / MDE, mixed-model fits)
        4. PLOTTING       the figures (split violins, banded ICC / MDE bars)
"""

import os
import warnings
import numpy as np
import pandas as pd
import h5py
from scipy import signal, stats
import statsmodels.formula.api as smf
from statsmodels.stats.power import TTestPower
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


# ============================================================================
# 1. CONSTANTS
# ============================================================================

# --- metadata / feature layout (shared by every script) --------------------
META = ["participant", "wrist", "label", "t_start"]

# Display order: group features by family (per-axis families first, then the
# magnitude families), rather than alphabetically.
FEATURE_ORDER = [
    "x_rms", "y_rms", "z_rms",
    "x_band_ratio", "y_band_ratio", "z_band_ratio",
    "mean_axis_band_ratio", "max_axis_band_ratio",
    "mag_band_ratio",
    "mag_dom_freq", "mag_spec_centroid", "mag_spec_entropy",
    "mag_peak_power", "mag_total_power",
    "mag_rms", "mag_std", "mag_zcr",
]

# --- prepare_data pipeline knobs -------------------------------------------
# Tuning these changes every downstream feature -- they are the main knobs.
TARGET_FS = 50.0             # Hz - Apple Watch CoreMotion target rate
WINDOW_S = 2.0               # window length in seconds
STEP_S = 1.0                 # hop between windows (50% overlap)
GUARD_S = 3.0                # ignore rest windows within this margin of a block edge
GRAVITY_LP_HZ = 0.5          # low-pass cutoff used to estimate the gravity vector
HIGHPASS_HZ = 0.7            # high-pass cutoff to remove gravity/drift -> dynamic accel
TREMOR_BAND = (4.0, 12.0)    # essential-tremor frequency band (Hz)
ANALYSIS_BAND = (1.0, 24.0)  # band used for "total" power / spectral stats
WRISTS = {
    "left":  ["Aclx", "Acly", "Aclz"],
    "right": ["Acrx", "Acry", "Acrz"],
}

# --- basic_statistics plotting colours -------------------------------------
REST_COLOUR = "#4575b4"      # left half of each split violin
TREMOR_COLOUR = "#d73027"    # right half of each split violin

# --- repeatability statistics + quality bands ------------------------------
ALPHA = 0.05
POWER = 0.80
BIN_S = 30.0                 # bin width (s)
MAX_MIN = 5.0                # minutes of recording kept per participant
CONDITIONS = ["tremor", "rest"]

# Quality bands. Colours go red -> orange/yellow -> light green -> dark green
# with INCREASING goodness. For ICC higher is better, for MDE% lower is better,
# so the MDE bands are ordered from the low (best) end.
RED, ORANGE, LGREEN, DGREEN = "#d73027", "#fee08b", "#a6d96a", "#1a9850"
ICC_BANDS = [  # (lo, hi, quality, colour)
    (0.00, 0.50, "poor", RED),
    (0.50, 0.75, "moderate", ORANGE),
    (0.75, 0.90, "good", LGREEN),
    (0.90, 1.00, "excellent", DGREEN),
]
MDE_BANDS = [
    (0.0, 10.0, "excellent", DGREEN),
    (10.0, 25.0, "good", LGREEN),
    (25.0, 50.0, "moderate", ORANGE),
    (50.0, np.inf, "poor", RED),
]


def order_features(feats):
    """Sort features by FEATURE_ORDER; unknown names fall to the end (alphabetical)."""
    rank = {f: i for i, f in enumerate(FEATURE_ORDER)}
    return sorted(feats, key=lambda f: (rank.get(f, len(FEATURE_ORDER)), f))


# ============================================================================
# 2. PIPELINE  (raw MATLAB v7.3 .mat -> windowed feature rows)
# ============================================================================

def _decode_str(h5, dataset):
    """Decode a MATLAB char array (stored as uint codes) into a Python string."""
    arr = np.array(dataset).flatten()
    return "".join(chr(c) for c in arr if c != 0)


def load_recording(mat_path):
    """Return dict with fs, channel names, data [N,nch], and block intervals [s]."""
    with h5py.File(mat_path, "r") as h:
        s = h["SmrData"]
        fs = float(np.array(s["SR"]).ravel()[0])
        names = [_decode_str(h, h[ref]) for ref in np.array(s["WvTits"]).ravel()]
        data = np.array(s["WvData"])               # [N, nch]
        marker_vals = np.array(s["markerData"]).ravel().astype(int)
        marker_t = np.array(s["markerTime"]).ravel().astype(float)

    # Build posture-block intervals from (2 -> 3) marker pairs.
    blocks = []
    pending_start = None
    for v, t in zip(marker_vals, marker_t):
        if v == 2:
            pending_start = t
        elif v == 3 and pending_start is not None:
            blocks.append((pending_start, t))
            pending_start = None
    return {"fs": fs, "names": names, "data": data, "blocks": blocks}


def to_dynamic_g(xyz, fs):
    """ADC counts [N,3] -> dynamic acceleration in g (gravity & drift removed).

    Gravity calibration: the low-passed 3-axis vector magnitude is dominated by
    gravity, whose true magnitude is 1 g, so its median gives ADC counts per g.
    """
    xyz = xyz.astype(float)

    # 1) Estimate gravity vector with a low-pass filter, derive ADC-per-g.
    b_lp, a_lp = signal.butter(2, GRAVITY_LP_HZ / (fs / 2.0), btype="low")
    gravity = signal.filtfilt(b_lp, a_lp, xyz, axis=0)
    g_ref = np.median(np.linalg.norm(gravity, axis=1))
    if not np.isfinite(g_ref) or g_ref <= 0:
        g_ref = np.std(xyz)  # degenerate fallback

    xyz_g = xyz / g_ref

    # 2) High-pass to remove gravity/orientation drift -> userAcceleration-like.
    b_hp, a_hp = signal.butter(2, HIGHPASS_HZ / (fs / 2.0), btype="high")
    dyn = signal.filtfilt(b_hp, a_hp, xyz_g, axis=0)
    return dyn


def resample_to_target(xyz, fs):
    """Anti-aliased resample [N,3] from fs to TARGET_FS."""
    if abs(fs - TARGET_FS) < 1e-6:
        return xyz
    g = np.gcd(int(round(fs)), int(TARGET_FS))
    up = int(TARGET_FS) // g
    down = int(round(fs)) // g
    return signal.resample_poly(xyz, up, down, axis=0)


def _spectrum(sig1d, fs):
    """One-sided power spectrum of a Hann-windowed 1-D signal."""
    n = len(sig1d)
    w = np.hanning(n)
    sig1d = (sig1d - sig1d.mean()) * w
    P = np.abs(np.fft.rfft(sig1d)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / fs)
    return f, P


def _band_power(f, P, lo, hi):
    m = (f >= lo) & (f < hi)
    return float(P[m].sum())


def _spectral_feats(sig1d, fs):
    """Scale-relevant + scale-invariant spectral features of one axis/magnitude."""
    f, P = _spectrum(sig1d, fs)
    ana = (f >= ANALYSIS_BAND[0]) & (f < ANALYSIS_BAND[1])
    total = float(P[ana].sum()) + 1e-12
    tremor = _band_power(f, P, *TREMOR_BAND)
    band_ratio = tremor / total
    # dominant frequency within the analysis band
    if ana.any():
        dom_freq = float(f[ana][np.argmax(P[ana])])
        peak_power = float(P[ana].max())
    else:
        dom_freq, peak_power = 0.0, 0.0
    # spectral entropy (normalised, within analysis band)
    p = P[ana] / total
    p = p[p > 0]
    spec_entropy = float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 0.0
    # spectral centroid
    centroid = float((f[ana] * P[ana]).sum() / total) if ana.any() else 0.0
    return {
        "band_ratio": band_ratio,
        "dom_freq": dom_freq,
        "peak_power": peak_power,
        "total_power": total,
        "spec_entropy": spec_entropy,
        "spec_centroid": centroid,
    }


def window_features(win, fs):
    """Features for one [W,3] window of dynamic acceleration (g)."""
    x, y, z = win[:, 0], win[:, 1], win[:, 2]
    mag = np.sqrt((win ** 2).sum(axis=1))

    feats = {}
    # Magnitude spectral features (orientation-independent).
    m = _spectral_feats(mag, fs)
    feats.update({f"mag_{k}": v for k, v in m.items()})
    # Time-domain on magnitude.
    feats["mag_rms"] = float(np.sqrt(np.mean(mag ** 2)))
    feats["mag_std"] = float(np.std(mag))
    mz = mag - mag.mean()
    feats["mag_zcr"] = float(np.mean(np.abs(np.diff(np.sign(mz))) > 0))

    # Per-axis: band ratio + rms (compact orientation cues).
    ratios = []
    for name, axis in (("x", x), ("y", y), ("z", z)):
        sf = _spectral_feats(axis, fs)
        feats[f"{name}_band_ratio"] = sf["band_ratio"]
        feats[f"{name}_rms"] = float(np.sqrt(np.mean(axis ** 2)))
        ratios.append(sf["band_ratio"])
    feats["max_axis_band_ratio"] = float(np.max(ratios))
    feats["mean_axis_band_ratio"] = float(np.mean(ratios))
    return feats


def label_window(t0, t1, blocks):
    """Return 'tremor', 'rest', or None (drop) for a window spanning [t0,t1]."""
    for b0, b1 in blocks:
        if t0 >= b0 and t1 <= b1:
            return "tremor"
    for b0, b1 in blocks:
        # overlaps a block or its guard margin -> ambiguous, drop
        if not (t1 <= b0 - GUARD_S or t0 >= b1 + GUARD_S):
            return None
    return "rest"


def process_participant(folder):
    """Window + feature-extract one participant folder; return a list of row dicts.

    Wrists are emitted as INDEPENDENT single-wrist samples (the watch has one
    tri-axial accelerometer); any wrist missing a channel is skipped.
    """
    pid = os.path.basename(folder)
    mat = os.path.join(folder, "Posture_off.mat")
    if not os.path.exists(mat):
        print(f"  [skip] {pid}: no Posture_off.mat")
        return []

    rec = load_recording(mat)
    rows = []
    win_n = int(round(WINDOW_S * TARGET_FS))
    step_n = int(round(STEP_S * TARGET_FS))

    for wrist, chans in WRISTS.items():
        if not all(c in rec["names"] for c in chans):
            print(f"  [skip] {pid} {wrist}: missing channels (have {rec['names']})")
            continue
        idx = [rec["names"].index(c) for c in chans]
        raw = rec["data"][:, idx]

        dyn = to_dynamic_g(raw, rec["fs"])
        dyn = resample_to_target(dyn, rec["fs"])

        n = dyn.shape[0]
        n_tremor = n_rest = 0
        for start in range(0, n - win_n + 1, step_n):
            t0 = start / TARGET_FS
            t1 = (start + win_n) / TARGET_FS
            label = label_window(t0, t1, rec["blocks"])
            if label is None:
                continue
            feats = window_features(dyn[start:start + win_n], TARGET_FS)
            feats["participant"] = pid
            feats["wrist"] = wrist
            feats["label"] = label
            feats["t_start"] = t0          # window start time (s) from recording start
            rows.append(feats)
            n_tremor += label == "tremor"
            n_rest += label == "rest"
        print(f"  {pid} {wrist}: tremor={n_tremor} rest={n_rest} "
              f"(fs={rec['fs']:.0f}Hz, blocks={len(rec['blocks'])})")
    return rows


# ============================================================================
# 3. CALCULATIONS
# ============================================================================

# --- group-difference statistics (basic_statistics.py) ---------------------

def bh_fdr(pvals):
    """Benjamini-Hochberg FDR-adjusted p-values (q-values)."""
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    # enforce monotonicity from the largest p downwards
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def cohens_d(a, b):
    """Pooled Cohen's d between two 1-D arrays (a = tremor, b = rest)."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def sig_stars(p):
    """Significance markers for a p-value (ns / * / ** / ***)."""
    if not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def compute_group_differences(df, feats):
    """Per-feature tremor-vs-rest table (descriptives, Cohen's d, Mann-Whitney).

    The Mann-Whitney U test runs on the per-participant means (7 rest vs 7 tremor)
    -- a rank test, robust to the heavy skew of the rms / power features and
    appropriate for the small subject count; collapsing to subject means avoids
    treating the (non-independent) windows as the unit of inference. P-values are
    BH-FDR-corrected across features. Rows are sorted by descending |Cohen's d|.
    """
    rows = []
    for ft in feats:
        tremor = df.loc[df.label == "tremor", ft].dropna().values
        rest = df.loc[df.label == "rest", ft].dropna().values

        # Mann-Whitney U on the per-subject means (rank test, 7 rest vs 7 tremor).
        subj = (df.dropna(subset=[ft])
                  .groupby(["participant", "label"])[ft].mean()
                  .unstack("label"))
        means = subj.dropna(subset=["tremor", "rest"])
        if len(means) >= 2:
            mwu_p = stats.mannwhitneyu(means["tremor"], means["rest"],
                                       alternative="two-sided").pvalue
        else:
            mwu_p = np.nan

        rest_mean = rest.mean()
        rows.append({
            "feature": ft,
            "rest_mean": rest_mean,
            "rest_std": rest.std(ddof=1),
            "tremor_mean": tremor.mean(),
            "tremor_std": tremor.std(ddof=1),
            "pct_diff": 100 * (tremor.mean() - rest_mean) / rest_mean if rest_mean else np.nan,
            "cohens_d": cohens_d(tremor, rest),
            "mannwhitney_p": mwu_p,
            "n_subjects": len(means),
        })

    res = pd.DataFrame(rows)
    res["mannwhitney_q_bh"] = bh_fdr(res["mannwhitney_p"].fillna(1.0).values)
    res["sig_raw"] = res["mannwhitney_p"].map(sig_stars)        # raw Mann-Whitney
    res["sig_fdr"] = res["mannwhitney_q_bh"].map(sig_stars)     # after BH-FDR
    res = res.sort_values("cohens_d", key=lambda s: s.abs(),
                          ascending=False).reset_index(drop=True)
    return res


# --- repeatability statistics (repeatability_time.py) ----------------------

def band_colour(value, bands):
    """Colour for a value given the band table (last band catches the rest)."""
    if not np.isfinite(value):
        return "lightgrey"
    for lo, hi, _, colour in bands:
        if lo <= value < hi:
            return colour
    return bands[-1][3]


def effect_size(n_subjects):
    """Two-sided one-sample t-test effect size detectable at the given N."""
    return TTestPower().solve_power(effect_size=None, nobs=n_subjects,
                                    alpha=ALPHA, power=POWER,
                                    alternative="two-sided")


def _robust_fit(formula, d):
    """Fit a random-intercept model, picking the best optimum by REML log-lik.

    statsmodels' default 'lbfgs' optimizer can silently return a degenerate
    optimum (collapsed random-effect variance and a wrong fixed intercept) while
    reporting converged=True, so we try several optimizers and keep the highest
    log-likelihood fit.
    """
    mod = smf.mixedlm(formula, d, groups=d["participant"], re_formula="~1")
    best = None
    for method in ("bfgs", "powell", "cg", "nm"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fm = mod.fit(method=method, reml=True)
            except Exception:
                continue
        if fm is None or not np.isfinite(fm.llf):
            continue
        if best is None or fm.llf > best.llf:
            best = fm
    return best


def bin_condition(df, label):
    """First MAX_MIN min, 30 s feature-mean bins per participant (wrists pooled)."""
    feats = [c for c in df.columns if c not in META]
    d = df[(df.label == label) & (df.t_start < MAX_MIN * 60)].copy()
    d["bin"] = (d.t_start // BIN_S).astype(int)
    agg = d.groupby(["participant", "bin"])[feats].mean().reset_index()
    agg["time_min"] = (agg["bin"] * BIN_S + BIN_S / 2.0) / 60.0
    return agg, feats


def analyse_repeatability(df, label):
    """Per-feature ICC / MDE for one condition, with elapsed time as a covariate.

    Fits  feature ~ 1 + time_min  (random intercept by participant) on the 30 s
    binned data and extracts:
        BSV  = between-subject variance       ICC  = BSV / (BSV + WSV)
        WSV  = within-subject (residual) var  MDE  = Es * sqrt(WSV)
        mu   = intercept (value at t = 0)     MDEp = 100 * MDE / mu
    with Es the effect size detectable at N = n_participants, alpha=0.05, power=0.8.
    time_coef / time_p report the drift slope and its significance.
    """
    agg, feats = bin_condition(df, label)
    n_all = agg["participant"].nunique()
    rows = []
    for ft in feats:
        d = agg.dropna(subset=[ft]).reset_index(drop=True)
        if d["participant"].nunique() < 2 or len(d) < n_all + 3:
            continue
        fm = _robust_fit(f"{ft} ~ 1 + time_min", d)
        if fm is None:
            continue
        n_subj = d["participant"].nunique()
        bsv = float(fm.cov_re.values[0][0])
        wsv = float(fm.scale)
        mu = float(fm.params["Intercept"])
        icc = bsv / (bsv + wsv) if (bsv + wsv) > 0 else np.nan
        es = effect_size(n_subj)
        mde_abs = es * np.sqrt(wsv)
        mde_pct = abs(100 * mde_abs / mu) if mu != 0 else np.nan
        rows.append({
            "condition": label, "feature": ft,
            "n_subjects": n_subj, "n_bins": len(d),
            "mu": mu, "BSV": bsv, "WSV": wsv, "ICC": icc,
            "MDE_abs": mde_abs, "MDE_pct": mde_pct,
            "time_coef": float(fm.params["time_min"]),
            "time_p": float(fm.pvalues["time_min"]),
        })
    return pd.DataFrame(rows)


# ============================================================================
# 4. PLOTTING
# ============================================================================

def _tukey_bounds(data):
    """Tukey whisker fences [Q1-1.5*IQR, Q3+1.5*IQR], clamped to the data range.

    Used to clip outlier tails for visualisation so the bulk of each
    distribution is legible (heavy-tailed rms / power features otherwise stretch
    the axis with a few large tremor outliers).
    """
    q1, q3 = np.percentile(data, [25, 75])
    iqr = q3 - q1
    return max(data.min(), q1 - 1.5 * iqr), min(data.max(), q3 + 1.5 * iqr)


def _half_violin(ax, data, side, colour, pos=0.0, width=0.85):
    """Draw one half (left/right) of a violin at x=pos, plus a median tick."""
    data = np.asarray(data, float)
    if len(data) < 2 or np.ptp(data) == 0:
        return
    v = ax.violinplot(data, positions=[pos], widths=width, showextrema=False)
    for body in v["bodies"]:
        verts = body.get_paths()[0].vertices
        if side == "left":
            verts[:, 0] = np.minimum(verts[:, 0], pos)
        else:
            verts[:, 0] = np.maximum(verts[:, 0], pos)
        body.set_facecolor(colour)
        body.set_edgecolor("grey")
        body.set_linewidth(0.5)
        body.set_alpha(0.85)
    med = np.median(data)
    x0, x1 = (pos - width / 2, pos) if side == "left" else (pos, pos + width / 2)
    ax.hlines(med, x0, x1, color="black", lw=1.2, zorder=3)


def plot_tremor_vs_rest_violins(df, res, feats, fig_dir):
    """Split-violin grid: rest (left half) vs tremor (right half) per feature.

    Features are grouped by family and marked with the raw Mann-Whitney
    significance; outlier tails are clipped with per-condition Tukey fences
    (visualisation only). Returns the saved figure path.
    """
    feats_ord = order_features(feats)
    info = res.set_index("feature")
    os.makedirs(fig_dir, exist_ok=True)
    ncols = 5
    nrows = int(np.ceil(len(feats_ord) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.9 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, ft in zip(axes, feats_ord):
        rest = df.loc[df.label == "rest", ft].dropna().values
        tremor = df.loc[df.label == "tremor", ft].dropna().values
        lo_r, hi_r = _tukey_bounds(rest)
        lo_t, hi_t = _tukey_bounds(tremor)
        rest_v = rest[(rest >= lo_r) & (rest <= hi_r)]
        tremor_v = tremor[(tremor >= lo_t) & (tremor <= hi_t)]
        lo, hi = min(lo_r, lo_t), max(hi_r, hi_t)
        if hi <= lo:
            lo, hi = float(min(rest.min(), tremor.min())), float(max(rest.max(), tremor.max())) + 1e-9
        _half_violin(ax, rest_v, "left", REST_COLOUR)
        _half_violin(ax, tremor_v, "right", TREMOR_COLOUR)
        ax.set_title(f"{ft}\n{info.loc[ft, 'sig_raw']}", fontsize=9)
        ax.set_xlim(-0.7, 0.7)
        pad = (hi - lo) * 0.05 or 1.0
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xticks([])
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes[len(feats_ord):]:
        ax.axis("off")
    legend = [
        Patch(facecolor=REST_COLOUR, edgecolor="grey", label="rest (left half)"),
        Patch(facecolor=TREMOR_COLOUR, edgecolor="grey", label="tremor (right half)"),
        Line2D([0], [0], color="black", lw=1.2, label="median"),
        Line2D([], [], color="none", label="subplot mark = Mann-Whitney significance"),
        Line2D([], [], color="none", label="*  p<0.05    **  p<0.01    ***  p<0.001"),
        Line2D([], [], color="none", label="ns  not significant"),
    ]
    fig.legend(handles=legend, loc="lower right", fontsize=9,
               bbox_to_anchor=(0.99, 0.03))
    fig.suptitle("Rest vs Tremor — Mann-Whitney U test", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path = os.path.join(fig_dir, "tremor_vs_rest_violins.png")
    fig.savefig(path, dpi=130)
    return path


def plot_banded(rep, metric, bands, xmax, xlabel, title, fig_dir, fname):
    """Horizontal banded bar chart of a repeatability metric, both conditions.

    One subplot per condition; bars coloured by quality band over shaded band
    backgrounds; features grouped by family (first family on top). Bars whose
    true value runs past the clipped axis are annotated. Returns the saved path.
    """
    os.makedirs(fig_dir, exist_ok=True)
    y_order = order_features(rep["feature"].unique())[::-1]   # first family on top
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(14, 7), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cond in zip(axes, CONDITIONS):
        sub = rep[rep.condition == cond].set_index("feature").reindex(y_order)
        vals = sub[metric].values
        for lo, hi, _, colour in bands:                      # shaded band backgrounds
            ax.axvspan(lo, min(hi, xmax), color=colour, alpha=0.13, zorder=0)
        colours = [band_colour(v, bands) for v in vals]
        disp = np.clip(vals, 0, xmax)
        ax.barh(y_order, disp, color=colours, edgecolor="black", lw=0.4, zorder=2)
        for yi, (v, d) in enumerate(zip(vals, disp)):        # label clipped bars
            if np.isfinite(v) and v > xmax:
                ax.text(xmax * 0.985, yi, f"{v:.0f}", va="center", ha="right",
                        fontsize=7, color="white", zorder=3)
        ax.set_xlim(0, xmax)
        ax.set_xlabel(xlabel)
        ax.set_title(cond)
        ax.grid(axis="x", alpha=0.25, zorder=1)
    legend = [Patch(facecolor=c, edgecolor="black",
                    label=f"{q} [{lo:g}-{hi:g}{'+' if np.isinf(hi) else ''}]")
              for lo, hi, q, c in bands]
    axes[-1].legend(handles=legend, loc="lower right", fontsize=8,
                    title="repeatability" if metric == "ICC" else "sensitivity")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    path = os.path.join(fig_dir, fname)
    fig.savefig(path, dpi=130)
    return path
