"""
repeatability_time.py
---------------------
Author: Alex Faloppa
Date:   2026-06-30
Purpose:
    Estimate the repeatability (ICC) and minimal detectable effect (MDE) of every
    feature, per condition (tremor / rest), with elapsed TIME added as a fixed
    covariate. Features are averaged into 30 s bins over the first few minutes of
    each recording and fitted with a random-intercept mixed model
    (feature ~ 1 + time_min) so any slow within-session drift is absorbed by the
    time slope rather than inflating the within-subject variance. ICC and MDE are
    derived from the between/within-subject variances and summarised in two banded
    bar charts (quality bands: poor / moderate / good / excellent).

    All statistics and plotting helpers live in tremor_lib.py; this file is just
    the driver.

Outputs:
    code/repeatability_time.csv     one row per (condition, feature)
    figures/repeatability_icc.png   ICC per feature, both conditions, banded
    figures/repeatability_mde.png   MDE% per feature, both conditions, banded
"""

import os
import pandas as pd
import tremor_lib as tl

HERE = os.path.dirname(__file__)
IN_CSV = os.path.join(HERE, "features.csv")
OUT_CSV = os.path.join(HERE, "repeatability_time.csv")
FIG_DIR = os.path.join(HERE, "..", "figures")


def main():
    df = pd.read_csv(IN_CSV)
    pd.set_option("display.width", 220, "display.max_columns", None)

    rep = pd.concat([tl.analyse_repeatability(df, c) for c in tl.CONDITIONS],
                    ignore_index=True)
    rep = rep.sort_values(["condition", "ICC"], ascending=[True, False]).reset_index(drop=True)
    rep.to_csv(OUT_CSV, index=False)

    for cond in tl.CONDITIONS:
        print(f"\n=== {cond.upper()}: ICC / MDE with time covariate "
              f"(first {tl.MAX_MIN:g} min, {tl.BIN_S:g}s bins) ===")
        print(rep[rep.condition == cond].drop(columns="condition")
                 .round(4).to_string(index=False))
    print(f"\nSaved -> {OUT_CSV}")

    icc_path = tl.plot_banded(rep, "ICC", tl.ICC_BANDS, 1.0, "ICC",
                              "ICC", FIG_DIR, "repeatability_icc.png")
    mde_path = tl.plot_banded(rep, "MDE_pct", tl.MDE_BANDS, 100.0, "MDE %",
                              "MDE percentage", FIG_DIR, "repeatability_mde.png")
    print(f"Saved -> {os.path.normpath(icc_path)}")
    print(f"Saved -> {os.path.normpath(mde_path)}")


if __name__ == "__main__":
    main()
