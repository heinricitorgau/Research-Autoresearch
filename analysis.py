"""
Autoresearch Experiment Analysis

Analysis of autonomous hyperparameter tuning results from `results.tsv`.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

import csv
import os
import sys

TSV_PATH = "results.tsv"
if not os.path.exists(TSV_PATH):
    print(f"[ERROR] '{TSV_PATH}' not found. Run at least one experiment first.")
    print("Expected columns: commit, val_bpb, memory_gb, status, description")
    sys.exit(1)

# Load the TSV (tab-separated, 5 columns: commit, val_bpb, memory_gb, status, description)
# commit and description are text. Left to inference, an all-digit short hash
# ("0123456") becomes an int and loses its leading zero, and an empty
# description becomes NaN, which every print and plot label below would show
# as the literal string "nan".
# program.md defines the file as plain tab-separated text with no quoting, so
# a '"' in a description is an ordinary character. With pandas' default
# quoting, a description starting with an unclosed '"' swallows the rows after
# it (up to the next '"'), or aborts with "EOF inside string" if there is none.
EXPECTED_COLUMNS = ["commit", "val_bpb", "memory_gb", "status", "description"]
try:
    df = pd.read_csv(TSV_PATH, sep="\t", dtype={"commit": str, "description": str},
                     quoting=csv.QUOTE_NONE)
except pd.errors.EmptyDataError:
    # A 0-byte file (e.g. created with `touch`) has no header line at all.
    print(f"[ERROR] '{TSV_PATH}' is empty; it needs at least the header line:")
    print("  " + "\t".join(EXPECTED_COLUMNS))
    sys.exit(1)

# Header cells written by hand often pick up stray spaces ("val_bpb ") or a
# BOM from a Windows editor. Strip those, then check the header up front:
# a misnamed or comma-separated header would otherwise surface much later as
# a bare KeyError: 'val_bpb' with no hint that the header is the problem.
df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
if missing:
    print(f"[ERROR] '{TSV_PATH}' header is missing column(s): {', '.join(missing)}")
    print(f"  found:    {list(df.columns)}")
    print("  expected (tab-separated): " + "\t".join(EXPECTED_COLUMNS))
    sys.exit(1)

for col in ("commit", "description"):
    if col in df.columns:
        df[col] = df[col].fillna("")
df["val_bpb"] = pd.to_numeric(df["val_bpb"], errors="coerce")
df["memory_gb"] = pd.to_numeric(df["memory_gb"], errors="coerce")
df["status"] = df["status"].str.strip().str.upper()

# A row only carries a measurement if val_bpb parsed to a positive number.
# Crashes are logged as 0.000000 (program.md); a hand-edited or truncated
# line can also leave the cell empty or unparsable, which becomes NaN above.
# Such rows must not become the baseline or the "best" result, so every
# statistic below is taken over measured rows only.
measured = df["val_bpb"].notna() & (df["val_bpb"] > 0)
unmeasured = df[(df["status"] != "CRASH") & ~measured]
if not unmeasured.empty:
    print(f"[WARN] {len(unmeasured)} non-crash row(s) have no usable val_bpb "
          f"and are left out of the statistics (results.tsv rows, 0-based):")
    for i, row in unmeasured.iterrows():
        print(f"  #{i:3d}  status={row['status']}  commit={row.get('commit', '?')}")

print(f"Total experiments: {len(df)}")
print(f"Columns: {list(df.columns)}")
print(df.head(10))
print("\n" + "="*80 + "\n")

counts = df["status"].value_counts()
print("Experiment outcomes:")
print(counts.to_string())

n_keep = counts.get("KEEP", 0)
n_discard = counts.get("DISCARD", 0)
n_crash = counts.get("CRASH", 0)
n_decided = n_keep + n_discard
if n_decided > 0:
    print(f"\nKeep rate: {n_keep}/{n_decided} = {n_keep / n_decided:.1%}")
    
print("\n" + "="*80 + "\n")

# Show all KEPT experiments (the improvements that stuck)
kept = df[(df["status"] == "KEEP") & measured].copy()
print(f"KEPT experiments ({len(kept)} total):\n")
for i, row in kept.iterrows():
    bpb = row["val_bpb"]
    desc = row["description"]
    print(f"  #{i:3d}  bpb={bpb:.6f}  mem={row['memory_gb']:.1f}GB  {desc}")
    
print("\n" + "="*80 + "\n")

# ---------------------------------------------------------
# Val BPB Over Time
# Track how the best (kept) val_bpb evolves as experiments progress. 
# The running minimum shows the "frontier" -- the best result achieved so far.
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(16, 8))

# Filter out crashes (and any row without a usable val_bpb) for plotting.
# A crash is recorded as val_bpb 0.000000 (program.md), so it must never
# serve as the baseline.
# The original results.tsv row index is kept (no reset_index), so the x-axis
# "Experiment #" is the same number printed as "#i" in the text output above;
# renumbering after dropping crashes would shift every later point left.
valid = df[(df["status"] != "CRASH") & measured].copy()

if valid.empty:
    print("[ERROR] No experiment in results.tsv produced a usable val_bpb; there is no baseline to plot against.")
    sys.exit(1)

# The baseline is the first experiment that actually produced a val_bpb.
baseline_bpb = valid["val_bpb"].iloc[0]

# Only plot points at or below baseline (the interesting region)
below = valid[valid["val_bpb"] <= baseline_bpb + 0.0005]

# Plot discarded as faint background dots
disc = below[below["status"] == "DISCARD"]
ax.scatter(disc.index, disc["val_bpb"],
           c="#cccccc", s=12, alpha=0.5, zorder=2, label="Discarded")

# Plot kept experiments as prominent green dots
kept_v = below[below["status"] == "KEEP"]
ax.scatter(kept_v.index, kept_v["val_bpb"],
           c="#2ecc71", s=50, zorder=4, label="Kept", edgecolors="black", linewidths=0.5)

# Running minimum step line
kept_mask = valid["status"] == "KEEP"
kept_idx = valid.index[kept_mask]
kept_bpb = valid.loc[kept_mask, "val_bpb"]
running_min = kept_bpb.cummin()
ax.step(kept_idx, running_min, where="post", color="#27ae60",
        linewidth=2, alpha=0.7, zorder=3, label="Running best")

# Label each kept experiment with its description
for idx, bpb in zip(kept_idx, kept_bpb):
    desc = str(valid.loc[idx, "description"]).strip()
    if len(desc) > 45:
        desc = desc[:42] + "..."

    ax.annotate(desc, (idx, bpb),
                textcoords="offset points",
                xytext=(6, 6), fontsize=8.0,
                color="#1a7a3a", alpha=0.9,
                rotation=30, ha="left", va="bottom")

n_total = len(df)
n_kept = len(df[df["status"] == "KEEP"])
ax.set_xlabel("Experiment # (results.tsv row, 0-based)", fontsize=12)
ax.set_ylabel("Validation BPB (lower is better)", fontsize=12)
ax.set_title(f"Autoresearch Progress: {n_total} Experiments, {n_kept} Kept Improvements", fontsize=14)
ax.legend(loc="upper right", fontsize=9)
ax.grid(True, alpha=0.2)

# Y-axis: from just below best to just above baseline
if len(kept_bpb) > 0:
    best_bpb = kept_bpb.min()
    margin = (baseline_bpb - best_bpb) * 0.15 if baseline_bpb != best_bpb else 0.01
    ax.set_ylim(best_bpb - margin, baseline_bpb + margin)
else:
    ax.set_ylim(baseline_bpb - 0.05, baseline_bpb + 0.05)

plt.tight_layout()
plt.savefig("progress.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved to progress.png")

print("\n" + "="*80 + "\n")

# ---------------------------------------------------------
# Summary Statistics
# ---------------------------------------------------------

# Summary stats
# Reuse the non-crash baseline from above: df.iloc[0] would be 0.0 whenever the
# first run crashed, turning the improvement into -inf%.
kept = df[(df["status"] == "KEEP") & measured].copy()

if kept.empty:
    print(f"Baseline val_bpb:  {baseline_bpb:.6f}")
    print("No KEEP experiments yet — no improvement to report.")
else:
    best_bpb = kept["val_bpb"].min()
    best_row = kept.loc[kept["val_bpb"].idxmin()]
    print(f"Baseline val_bpb:  {baseline_bpb:.6f}")
    print(f"Best val_bpb:      {best_bpb:.6f}")
    print(f"Total improvement: {baseline_bpb - best_bpb:.6f} ({(baseline_bpb - best_bpb) / baseline_bpb * 100:.2f}%)")
    print(f"Best experiment:   {best_row['description']}")
print()

# How many experiments to find each improvement
print("Cumulative effort per improvement:")
kept_sorted = kept.reset_index()
for i, (_, row) in enumerate(kept_sorted.iterrows()):
    desc = str(row["description"]).strip()
    print(f"  Experiment #{row['index']:3d}: bpb={row['val_bpb']:.6f}  {desc}")

print("\n" + "="*80 + "\n")
    
# ---------------------------------------------------------
# Top Hits (Kept Experiments by Improvement)
# ---------------------------------------------------------

# Each kept experiment's delta is measured vs the previous kept experiment's bpb
# (since experiments are cumulative -- each one builds on the last kept state)
kept = df[(df["status"] == "KEEP") & measured].copy()

if len(kept) < 2:
    print("Not enough KEEP experiments for delta analysis (need at least 2).")
else:
    kept["prev_bpb"] = kept["val_bpb"].shift(1)
    kept["delta"] = kept["prev_bpb"] - kept["val_bpb"]

    # Drop baseline (no delta)
    hits = kept.iloc[1:].copy()

    # Sort by delta improvement (biggest first)
    hits = hits.sort_values("delta", ascending=False)

    print(f"{'Rank':>4}  {'Delta':>8}  {'BPB':>10}  Description")
    print("-" * 80)
    for rank, (_, row) in enumerate(hits.iterrows(), 1):
        print(f"{rank:4d}  {row['delta']:+.6f}  {row['val_bpb']:.6f}  {row['description']}")

    print(f"\n{'':>4}  {hits['delta'].sum():+.6f}  {'':>10}  TOTAL improvement over baseline")
