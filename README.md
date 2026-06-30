# Tremor Feature Analysis - tremor-vs-rest

## Background & aim

**Essential tremor** is a common movement disorder whose hallmark is an
involuntary, roughly rhythmic shaking of the hands at about **4–12 Hz**. This
project works with **wrist-worn accelerometer recordings** of that shaking and
asks a simple question: *which numerical descriptions ("features") of the signal
are reliable enough to be trusted as tremor measurements?*

**The dataset.** Bilateral (both-wrist) accelerometer recordings from people with
essential tremor, collected at Oxford under deep-brain-stimulation (DBS)
conditions (He et al., 2025, *Movement Disorders*). During each session the
participant alternates between **posture-holding blocks**, where tremor is
present, and **quiet periods** at rest. We use the DBS-OFF posture recordings
(`Posture_off.mat`); the lab sensor samples very fast (2048 or 4096 Hz) in raw
units. After cleaning, **7 participants** with complete three-axis data enter the
analysis. The raw data is not redistributed here (see [Data](#data)).

**The aim.** From each recording we extract a set of short-window **features**
(summary numbers describing the movement) and then **measure how repeatable each
feature is** — i.e. whether it gives a stable, characteristic value for a given
person across repeated measurements, rather than jumping around randomly. A
repeatable feature is a candidate *biomarker*; an unrepeatable one is mostly
noise. As a secondary check we also test which features **separate tremor from
rest**.

Throughout, the signal is processed to mimic an **Apple Watch** (50 Hz
`userAcceleration`, the motion-only signal Apple's CoreMotion exposes), so that
features which look good here could be computed on a real wearable.

## The features, intuitively

Each short window of signal is reduced to **17 features** that fall into four
intuitive groups. (Exact definitions live in `code/prepare_data.py`.)

| What it captures | Features | A high value means… | Survives calibration? |
|---|---|---|---|
| **How tremor-like the rhythm is** — share of energy in the 4–12 Hz tremor band | `mag_band_ratio`, `x/y/z_band_ratio`, `max_/mean_axis_band_ratio` | most of the shaking sits in the tremor frequency band | ✅ scale-invariant |
| **How fast it shakes** — the dominant rhythm | `mag_dom_freq`, `mag_spec_centroid` | faster oscillation / higher centre-of-energy frequency | ✅ scale-invariant |
| **How clean vs noisy the rhythm is** | `mag_spec_entropy`, `mag_zcr` | *entropy:* more disordered/broadband; *zcr:* more sign-flips per second | ✅ scale-invariant |
| **How big the movement is** — raw amplitude / energy | `mag_rms`, `mag_std`, `x/y/z_rms`, `mag_peak_power`, `mag_total_power` | larger, more energetic motion | ⚠️ scale-dependent |

"Magnitude" (`mag_*`) features use the combined motion `‖a‖ = √(x²+y²+z²)`, which
is independent of how the watch is oriented; "per-axis" features keep the x/y/z
directions. The **scale-invariant** groups don't depend on absolute amplitude, so
they survive the approximate sensor-to-*g* calibration and transfer to the watch;
the **scale-dependent** amplitude group carries real movement size but is
sensitive to calibration — and, as the results show, far less repeatable.

## How the features are extracted (pipeline)

The raw lab signal is turned into watch-like windowed features in a few steps —
in plain terms:

1. **Calibrate to *g*.** Convert raw sensor counts into units of gravity (1 *g*),
   using the constant pull of gravity as a known reference.
2. **Keep only motion.** A high-pass filter (0.7 Hz) removes gravity and slow
   tilting, leaving just the dynamic shaking — the same "user acceleration" an
   Apple Watch reports.
3. **Downsample to 50 Hz** to match the watch's sampling rate.
4. **Slice into 2 s windows**, stepping 1 s at a time (windows overlap by half) —
   each window is a short snapshot of movement.
5. **Label each window** `tremor` (it falls inside a posture-holding block) or
   `rest` (a quiet period); windows straddling a block edge are dropped so the
   labels stay clean.
6. **Compute the 17 features** for every window.

```
raw Posture_off.mat (2048/4096 Hz, lab sensor units)
        │  prepare_data.py
        ▼
calibrate → g  →  high-pass (remove gravity)  →  resample to 50 Hz
        ▼
2 s sliding windows (1 s step)  →  label {tremor | rest} from posture markers
        ▼
17 spectral + time-domain features per window
        ▼
   code/features.csv   ← committed, lets you rerun the analysis without raw data
        │
        ├── basic_statistics.py   → separability (tremor vs rest, Mann-Whitney)
        └── repeatability*.py     → repeatability (mixed model: ICC, MDE)
```

Processing is **per participant, per wrist** — the left and right wrists are
treated as independent single-wrist samples, because a watch has just one
accelerometer on one wrist. Each row of `features.csv` is the 17 feature columns
plus metadata (`participant`, `wrist`, `label`, `t_start` = window start time in
seconds).

---

## Methods

### Feature extraction

For each participant and wrist the raw `Posture_off.mat` accelerometer signal is
calibrated to *g* (gravity as the 1-g reference), high-pass filtered at 0.7 Hz to
remove gravity/drift (yielding CoreMotion-style `userAcceleration`), and
anti-alias resampled to **50 Hz**. A **2 s window** is then slid in **1 s steps**
(50 % overlap); each window is labelled `tremor` (fully inside a posture-holding
block), `rest` (outside every block plus a 3 s guard margin), or dropped. Per
window we compute the **17 features** described [above](#the-features-intuitively)
— magnitude and per-axis spectral statistics over the 4–12 Hz tremor band and the
1–24 Hz analysis band, plus time-domain rms/std/zero-crossing-rate. The result is
`code/features.csv`, one row per window. See `code/prepare_data.py`.

### Group comparison — Mann-Whitney U on per-participant means

We test, per feature, whether the value differs between rest and tremor
(`code/basic_statistics.py`). Because the thousands of 2 s windows within a
participant are **not independent**, the unit of inference is the participant:
each feature is averaged to **one mean per participant per condition**, giving
**7 rest means vs 7 tremor means**. These two groups are compared with a
two-sided **Mann-Whitney U test** (Mann & Whitney, 1947; `scipy.stats.mannwhitneyu`).

A **non-parametric rank test** is used deliberately:

- the per-window feature distributions are **heavily right-skewed** (especially
  the rms / power features), so the normality assumption of a *t*-test is
  violated;
- with only **N = 7 participants** per group, distributional assumptions cannot
  be checked and a rank-based test is the conservative, assumption-light choice.

For each feature we also report **Cohen's d** as a descriptive (window-level)
effect-size magnitude, and apply **Benjamini–Hochberg FDR** correction across the
17 features to control for multiple comparisons. (The earlier paired *t*-test was
dropped for the reasons above.)

### Repeatability — linear mixed-effects model

Repeatability is estimated with a **random-intercept linear mixed-effects model**
fit per feature × condition (`code/repeatability_time.py`, statsmodels `mixedlm`;
Seabold & Perktold, 2010). To stop slow within-session drift (warm-up, fatigue,
electrode settling) from inflating the noise term, we keep the **first 5 minutes**
of each recording, average each feature into **30 s bins** per participant (wrists
pooled), and add elapsed time as a fixed covariate:

```
yᵢⱼ = β₀ + β₁·tᵢⱼ + uᵢ + εᵢⱼ

       uᵢ  ~ N(0, σ²_B)      between-subject random intercept   (BSV)
       εᵢⱼ ~ N(0, σ²_W)      within-subject residual            (WSV)
```

where `yᵢⱼ` is the feature value for participant *i* in 30 s bin *j*, `tᵢⱼ` is the
bin-centre elapsed time in minutes, and the model is fit by REML. The fixed slope
`β₁` absorbs any linear drift (reported as `time_coef` / `time_p`; not significant
on this data), so it does not leak into `σ²_W`.

The example below shows the binned trajectories the model consumes — the **spread
between participant lines is BSV**, the **scatter of a line about its own level is
WSV**:

![Example: 30 s binning per participant](figures/example_repeatability_binning.png)

*One feature (`max_axis_band_ratio`) in 30 s bins over the first 5 minutes; each
coloured line is one participant, the dashed line is the grand mean. During
**tremor** the lines are well-separated and individually flat (large BSV, small
WSV → high ICC); at **rest** they collapse together (small BSV → low ICC).*

> **Optimizer gotcha:** statsmodels' default `lbfgs` can silently return a
> degenerate fit (collapsed `BSV`, wrong intercept) while reporting
> `converged=True`. All repeatability scripts use a `_robust_fit` helper that
> tries `bfgs / powell / cg / nm` and keeps the highest-REML-log-likelihood fit.
> Do not revert to a single `lbfgs` fit.

### ICC — intraclass correlation (reliability)

The ICC is the fraction of total variance that is *real between-subject signal*
rather than measurement noise (Shrout & Fleiss, 1979):

```
ICC = σ²_B / (σ²_B + σ²_W) = BSV / (BSV + WSV)        ∈ [0, 1],  higher = better
```

Quality bands follow Koo & Li (2016): poor `0–0.5`, moderate `0.5–0.75`,
good `0.75–0.9`, excellent `0.9–1`.

### MDE / MDEp — minimal detectable effect (sensitivity)

The MDE is the smallest true change a study of this size could reliably detect
against the measurement noise, derived from a power analysis (Cohen, 1988;
statsmodels `TTestPower`). The detectable standardised effect `Es` is the effect
size that a two-sided one-sample *t*-test reaches at **N = n_participants,
α = 0.05, power = 0.80**:

```
Es        = solve_power(nobs = n_participants, α = 0.05, power = 0.80)
MDE       = Es · σ_W = Es · √WSV          (absolute, feature units)
MDEp (%)  = 100 · MDE / μ ,  μ = β₀       (mean level at t = 0)
```

Bands: excellent `0–10 %`, good `10–25 %`, moderate `25–50 %`, poor `50 %+`.
MDEp depends on WSV (noise) and μ (signal level), so features that are both
low-noise and large-signal score best.

---

## Results

### 1. Separability — does the feature change with tremor?

![Rest vs tremor split violins](figures/tremor_vs_rest_violins.png)

*Split violins (rest = blue/left, tremor = red/right; black tick = median; stars =
Mann-Whitney significance on the per-participant means, `*` p<0.05 `**` p<0.01).
The per-axis and magnitude amplitude features separate the conditions
(`z_rms` p=0.007 `**`; `x_rms`, `y_rms`, `mag_rms`, `mag_std` p<0.05 `*`) — every
participant's acceleration amplitude rises with tremor. The band-ratio / frequency
features only trend (`mag_band_ratio` p=0.053, `z_band_ratio` & `mag_dom_freq`
p=0.073, all `ns`). With N=7, none survive Benjamini–Hochberg correction across the
17 features, so read these as a feature-screening signal rather than confirmatory.*

### 2. Repeatability — is the feature reproducible?

`repeatability_time.py` applies the [mixed-effects model](#repeatability--linear-mixed-effects-model)
to every feature and reports **ICC** and **MDE%**, split by condition.

![ICC by feature](figures/repeatability_icc.png)

*ICC by feature, tremor vs rest, coloured by quality band. During **tremor**, the
band-ratio family reaches good→excellent reliability (`max_axis_band_ratio`
excellent at 0.92; `mean_axis_band_ratio`, `y_band_ratio`, `z_band_ratio`,
`x_band_ratio`, `mag_spec_centroid`, `mag_zcr` good). At **rest** most features are
poor — expected, since with no tremor there is little real between-subject signal.*

![MDE% by feature](figures/repeatability_mde.png)

*Minimal detectable effect (smaller = more sensitive). Spectral band-ratio /
centroid / entropy features sit in the good–excellent band (≲25 %); amplitude
features (peak/total power, rms, std) need >100 % changes to be detected and are
effectively unusable as reliable markers.*

### Separability vs repeatability — the trade-off

The two analyses disagree on purpose, and that is the key result:

- **Amplitude features** (rms, std) give the clearest *group separation* —
  acceleration is consistently larger during tremor — **but are the least
  repeatable** (poor ICC, MDE > 100 %) and scale-dependent, so they generalise
  poorly to the watch.
- **Band-ratio / frequency features** are **scale-invariant and the most
  repeatable** (good→excellent ICC, MDE ≤ 25 %) and *almost* separate the
  conditions (`mag_band_ratio` p=0.053), but fall just short of significance at
  N=7.

So a single feature does not win on both axes here. For a transferable on-watch
classifier, pairing a repeatable scale-invariant band-ratio feature with an
amplitude feature — and validating on more participants — is the sensible path.

---

## Repository layout

```
code/
  prepare_data.py          # raw .mat  → features.csv  (signal pipeline)
  basic_statistics.py      # separability: tremor vs rest (Mann-Whitney U)
  repeatability.py         # ICC / MDE per feature, split by (label × wrist)
  repeatability_rest.py    # ICC / MDE, rest only (noise floor)
  repeatability_tremor.py  # ICC / MDE, tremor only
  repeatability_time.py    # main analysis: time-adjusted, 30 s bins
  features.csv             # committed feature table — input to all analyses
  *.csv                    # analysis outputs (one row per feature)
figures/                   # generated plots (shown above), including the
                           #   example_repeatability_binning.png illustration
README.md
```

> The illustration figure `figures/example_repeatability_binning.png` is
> committed, but its one-off generator lives under `scratch/` and is **not**
> shipped (git-ignored).

`features.csv` is committed so the full analysis is reproducible **without** the
raw dataset. The `code/*.csv` result tables and the `figures/*.png` are the
regenerated outputs of the analysis scripts.

---

## Reproducing the analysis

Requires Python 3.12 with `numpy 1.26`, `scipy`, `pandas`, `scikit-learn 1.5`,
`statsmodels`, `h5py`, `matplotlib`. (No `requirements.txt` is shipped;
`numpy` is pinned to 1.26 for `coremltools`/`scikit-learn` compatibility.)

```bash
cd code
python -m venv .venv && source .venv/bin/activate
pip install "numpy==1.26.*" scipy pandas "scikit-learn==1.5.*" statsmodels h5py matplotlib

# Re-run the analyses from the committed feature table (no raw data needed):
python basic_statistics.py     # → basic_statistics.csv + violin figure
python repeatability_time.py   # → repeatability_time.csv + ICC/MDE figures
python repeatability.py
python repeatability_rest.py
python repeatability_tremor.py
```

To regenerate `features.csv` from scratch you additionally need the raw dataset
(below):

```bash
python prepare_data.py         # reads ../Bilateral_tremor_data/cDBS_*/Posture_off.mat
```

---

## Data

The raw per-participant recordings live in `Bilateral_tremor_data/`
(`cDBS_01..09/Posture_off.mat`, etc.) and are **git-ignored** — they are large
and not redistributed here. Source: He et al., 2025, *Movement Disorders*.

Notes / known gotchas:

- Only `Posture_off.mat` (DBS-OFF) is used; `Posture_on.mat` is ignored.
- **cDBS_03** has only x/y channels (no z) and is skipped — the pipeline needs
  all three axes.
- Tremor band is 4–12 Hz, analysis band 1–24 Hz (constants at the top of
  `prepare_data.py`); changing them changes every feature.

---

## References

- **Mann-Whitney U test** — Mann, H. B., & Whitney, D. R. (1947). On a test of
  whether one of two random variables is stochastically larger than the other.
  *Annals of Mathematical Statistics*, 18(1), 50–60.
  https://doi.org/10.1214/aoms/1177730491
- **SciPy** (implements `mannwhitneyu`) — Virtanen, P., Gommers, R., Oliphant,
  T. E., et al. (2020). SciPy 1.0: fundamental algorithms for scientific
  computing in Python. *Nature Methods*, 17, 261–272.
  https://doi.org/10.1038/s41592-019-0686-2
- **statsmodels** (mixed-effects model, power analysis) — Seabold, S., &
  Perktold, J. (2010). statsmodels: Econometric and statistical modeling with
  Python. *Proceedings of the 9th Python in Science Conference (SciPy)*, 92–96.
  https://doi.org/10.25080/Majora-92bf1922-011
- **Intraclass correlation (ICC)** — Shrout, P. E., & Fleiss, J. L. (1979).
  Intraclass correlations: uses in assessing rater reliability. *Psychological
  Bulletin*, 86(2), 420–428. https://doi.org/10.1037/0033-2909.86.2.420
- **ICC reporting & quality bands** — Koo, T. K., & Li, M. Y. (2016). A guideline
  of selecting and reporting intraclass correlation coefficients for reliability
  research. *Journal of Chiropractic Medicine*, 15(2), 155–163.
  https://doi.org/10.1016/j.jcm.2016.02.012
- **Minimal detectable effect / power analysis (MDE)** — Cohen, J. (1988).
  *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence
  Erlbaum Associates.
- **Dataset** — He et al. (2025), *Movement Disorders* — bilateral essential-
  tremor recordings under DBS. See `Bilateral_tremor_data/Dataset_Description.txt`
  for the full provenance and variable spec.
```
