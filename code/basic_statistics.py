"""
basic_statistics.py
-------------------
Author: Alex Faloppa
Date:   2026-06-30
Purpose:
    Describe every feature in features.csv and test the tremor-vs-rest group
    difference. Per feature it reports per-label descriptives, the percent
    difference, Cohen's d, and a Mann-Whitney U test on the per-participant means
    (7 rest vs 7 tremor) with Benjamini-Hochberg FDR correction. A split-violin
    grid (rest = left half, tremor = right half) visualises the distributions.

    All statistics and plotting helpers live in tremor_lib.py; this file is just
    the driver.

Outputs:
    code/basic_statistics.csv             one row per feature
    figures/tremor_vs_rest_violins.png    split-violin grid (rest vs tremor)
"""

import os
import pandas as pd
import tremor_lib as tl

HERE = os.path.dirname(__file__)
IN_CSV = os.path.join(HERE, "features.csv")
OUT_CSV = os.path.join(HERE, "basic_statistics.csv")
FIG_DIR = os.path.join(HERE, "..", "figures")


def main():
    df = pd.read_csv(IN_CSV)
    feats = [c for c in df.columns if c not in tl.META]

    res = tl.compute_group_differences(df, feats)
    res.to_csv(OUT_CSV, index=False)

    pd.set_option("display.width", 170, "display.max_columns", None)
    print("=== Tremor vs Rest: group differences (sorted by |Cohen's d|) ===")
    print(res.round(4).to_string(index=False))
    print(f"\nSaved -> {OUT_CSV}")

    fig_path = tl.plot_tremor_vs_rest_violins(df, res, feats, FIG_DIR)
    print(f"Saved -> {os.path.normpath(fig_path)}")


if __name__ == "__main__":
    main()
