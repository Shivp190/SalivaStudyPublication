"""Export the three manuscript figures as journal-ready TIFFs.

PLOS ONE format: TIFF or EPS, 300-600 ppi, <= 10 MB each, named to match the
caption number (Fig1.tif, Fig2.tif, ...). No titles inside the image; captions
live in the manuscript.

All three figures are drawn from one file in one run, so they always share the
same rows as each other. The script stops if the row count is not the one
expected, and prints the correlation matrix to compare with the tables.

    python PLOSExport.py --csv FullDataset.csv
    python PLOSExport.py --csv sample_data/synthetic.csv
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

parser = argparse.ArgumentParser(description="Export manuscript figures as TIFFs.")
parser.add_argument("--csv", default="FullDataset.csv", help="Path to CSV file")
parser.add_argument("--expected-n", type=int, default=111, help="Rows the analysis should have")
args = parser.parse_args()

COLS = {  # expected column headers
    "pH": "pH",
    "SWLS": "SWLS Score",
    "PSS-10": "PSS-10 Score",
    "PSQI": "PSQI Score",
}
DPI = 400
BAR = "#5ED7E8"

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10})

raw = pd.read_csv(args.csv)

# Match columns loosely: case, spaces, dashes and underscores don't matter,
# and common long names ("Life Satisfaction", "Perceived Stress", ...) work too.
KEYWORDS = {
    "pH": ["ph", "salivaryph", "saliva"],
    "SWLS": ["swls", "satisfaction", "lifesatisfaction"],
    "PSS-10": ["pss", "pss10", "stress", "perceivedstress"],
    "PSQI": ["psqi", "sleep", "sleepquality"],
}
norm = lambda s: "".join(ch for ch in str(s).lower() if ch.isalnum())
mapping = {}
for label, keys in KEYWORDS.items():
    exact = [c for c in raw.columns if norm(c) == norm(COLS[label])]
    loose = [c for c in raw.columns if any(k in norm(c) for k in keys)]
    hits = exact or loose
    if label == "pH":  # "ph" is a substring of many words; prefer short/exact names
        hits = exact or [c for c in raw.columns if norm(c) in ("ph", "salivaryph")] or loose
    if len(hits) != 1:
        raise SystemExit(
            f"Could not pick a column for {label} (candidates: {hits}).\n"
            f"Columns in your file: {list(raw.columns)}\n"
            f"Set COLS['{label}'] to the exact name and rerun."
        )
    mapping[hits[0]] = label
print("Using columns:", mapping)

df = raw.rename(columns=mapping)[list(KEYWORDS)].dropna()
if len(df) != args.expected_n:
    raise SystemExit(f"Expected {args.expected_n} complete rows, got {len(df)}")


def save_tiff(fig, name):
    png = f"{name}.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    # PLOS rejects alpha channels; flatten to RGB and LZW-compress
    Image.open(png).convert("RGB").save(
        f"{name}.tif", dpi=(DPI, DPI), compression="tiff_lzw"
    )
    print(f"wrote {name}.tif")


# Fig 1: histograms (order matches caption: pH, SWLS, PSQI, PSS-10)
fig, axes = plt.subplots(2, 2, figsize=(7.5, 5))
for ax, (col, label) in zip(
    axes.flat,
    [("pH", "Salivary pH"), ("SWLS", "Life satisfaction (SWLS)"),
     ("PSQI", "Sleep quality (PSQI)"), ("PSS-10", "Perceived stress (PSS-10)")],
):
    ax.hist(df[col], bins="auto", color=BAR, edgecolor="white")
    ax.set_xlabel(label)
    ax.set_ylabel("Frequency")
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save_tiff(fig, "Fig1")

# Fig 2: scatter with OLS line (pH on y, SWLS on x, as in the draft)
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.scatter(df["SWLS"], df["pH"], s=28, color=BAR, edgecolor="black", linewidth=0.6)
slope, intercept = np.polyfit(df["SWLS"], df["pH"], 1)
xs = np.linspace(df["SWLS"].min(), df["SWLS"].max(), 100)
ax.plot(xs, intercept + slope * xs, color="black", linewidth=1.4)
ax.set_xlabel("Life satisfaction (SWLS score)")
ax.set_ylabel("Salivary pH")
ax.spines[["top", "right"]].set_visible(False)
save_tiff(fig, "Fig2")

# Fig 3: Pearson heat map, same order as Table 3 (pH, SWLS, PSS-10, PSQI)
order = ["pH", "SWLS", "PSS-10", "PSQI"]
r = df[order].corr(method="pearson")
print("Check against Table 3:\n", r.round(3))
fig, ax = plt.subplots(figsize=(5.2, 4.3))
im = ax.imshow(r, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(4), order)
ax.set_yticks(range(4), order)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{r.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
fig.colorbar(im, ax=ax, label="Pearson r")
save_tiff(fig, "Fig3")

# Sensitivity check: does the main correlation depend on the single lowest pH value?
low = df["pH"].idxmin()
r_all = df["pH"].corr(df["SWLS"])
r_drop = df.drop(index=low)["pH"].corr(df["SWLS"])
print(f"pH-SWLS r = {r_all:.3f} (all), {r_drop:.3f} without pH = {df.loc[low, 'pH']:.2f}")
