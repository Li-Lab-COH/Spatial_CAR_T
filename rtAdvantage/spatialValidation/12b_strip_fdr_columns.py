"""Remove the FDR / significance columns from the stage-03 Gi* outputs.

Gi* is a measurement of local elevation, not a test of a biological hypothesis. Asking
"is this cell significantly hot" and then correcting across ~65,000 spatially autocorrelated
cells is the wrong frame, and the resulting flags were never used to define a zone - stages
09-12 all recompute the 5% quantile from `z__<field>`. The flags mark 8-25% of cells, so they
are easy to mistake for the zone, which they are not.

What this removes:
  * gistar_z_k{10,25,50}.parquet  -> the 66 `hot__<field>` / `cold__<field>` boolean columns
  * hotzone_summary.csv           -> frac_hot, frac_cold, frac_hot_analytic, frac_cold_analytic

What it keeps:
  * every `z__<field>` column - that is the measurement
  * null_comparison.csv and saddlepoint_vs_mc.csv, as methods documentation of a calculation
    that is no longer used for anything

Originals move to hotspots/_superseded_fdr/ rather than being deleted, so this is reversible.
Run once. Safe to re-run: it is a no-op if the columns are already gone.
"""
import shutil, sys
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq

_HPC = Path("/coh_labs/yunroseli/Jona/CAR-T"); _LOC = Path("/Users/janzules/Roselab/Spatial/CAR_T")
PROJ = _HPC if _HPC.exists() else _LOC
HOT = PROJ/"results/rt_advantage/spatial_validation/hotspots"
OLD = HOT/"_superseded_fdr"; OLD.mkdir(exist_ok=True)

(OLD/"README.txt").write_text(
    "Originals of the stage-03 outputs that carried FDR / significance flags on Gi*.\n"
    "Removed 2026-11-24: Gi* is a measurement, not a hypothesis test, and these flags were\n"
    "never used to define a zone (every stage recomputes the 5% quantile from z__<field>).\n"
    "They mark 8-25% of cells and are easy to mistake for the 5% zone. Restore from here if\n"
    "the saddlepoint tail probabilities are ever needed again.\n")

total_before = total_after = 0
for k in (10, 25, 50):
    src = HOT/f"gistar_z_k{k}.parquet"
    if not src.exists():
        print(f"  {src.name}: missing, skipped"); continue
    names = pq.ParquetFile(src).schema_arrow.names
    drop = [c for c in names if c.startswith(("hot__", "cold__"))]
    if not drop:
        print(f"  {src.name}: already clean"); continue
    keep = [c for c in names if c not in drop]
    dst = OLD/src.name
    if not dst.exists(): shutil.move(str(src), str(dst))
    df = pd.read_parquet(dst, columns=keep)
    df.to_parquet(src, index=False)
    b, a = dst.stat().st_size/1e6, src.stat().st_size/1e6
    total_before += b; total_after += a
    print(f"  {src.name}: dropped {len(drop)} flag columns, kept {len(keep)}  "
          f"({b:.0f} MB -> {a:.0f} MB)")

f = HOT/"hotzone_summary.csv"
if f.exists():
    d = pd.read_csv(f)
    drop = [c for c in d.columns if c.startswith(("frac_hot", "frac_cold"))]
    if drop:
        dst = OLD/f.name
        if not dst.exists(): shutil.copy2(f, dst)
        d.drop(columns=drop).to_csv(f, index=False)
        print(f"  {f.name}: dropped {drop}")
    else:
        print(f"  {f.name}: already clean")

print(f"\ntotal {total_before:.0f} MB -> {total_after:.0f} MB; originals in {OLD}")
