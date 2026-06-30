"""
prepare_data.py
---------------
Author: Alex Faloppa
Date:   2026-06-30
Purpose:
    Turn the raw OFF-DBS bilateral essential-tremor recordings into a windowed
    feature table (features.csv) for training a tremor-vs-rest classifier
    targeting the Apple Watch. Per participant and per wrist the pipeline reads
    the MATLAB v7.3 Posture_off.mat, calibrates ADC counts to g (gravity as the
    1-g reference), high-passes to a CoreMotion-style userAcceleration signal,
    anti-alias resamples to 50 Hz, slides a 2 s / 1 s window, labels each window
    from the posture-block markers, and extracts spectral + time-domain features.

    All processing helpers live in tremor_lib.py; this file is just the driver.
"""

import os
import glob
import pandas as pd
import tremor_lib as tl

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "Bilateral_tremor_data")
OUT_CSV = os.path.join(os.path.dirname(__file__), "features.csv")


def main():
    folders = sorted(glob.glob(os.path.join(DATA_DIR, "cDBS_*")))
    all_rows = []
    for folder in folders:
        print(f"Processing {os.path.basename(folder)} ...")
        all_rows.extend(tl.process_participant(folder))

    df = pd.DataFrame(all_rows)
    # Stable column order: features first, metadata last.
    feat_cols = [c for c in df.columns if c not in tl.META]
    df = df[feat_cols + tl.META]
    df.to_csv(OUT_CSV, index=False)

    print("\n=== Summary ===")
    print(f"Total windows: {len(df)}")
    print(df["label"].value_counts().to_string())
    print(f"Participants: {sorted(df['participant'].unique())}")
    print(f"Feature columns ({len(feat_cols)}): {feat_cols}")
    print(f"Saved -> {OUT_CSV}")


if __name__ == "__main__":
    main()
