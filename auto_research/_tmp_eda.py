import numpy as np
import pandas as pd
from pathlib import Path

DS = Path(r"C:\Users\Nostromo\Desktop\auto_research\dataset")
PAD = 512
SHORT = 256

NAME = {1: "EW", 2: "EA", 4: "RRab", 5: "RRc", 6: "RRd", 8: "RS CVn", 13: "LPV"}

def true_lengths(path):
    df = pd.read_parquet(path, columns=["object_id", "object_class", "lightcurve"])
    df = df[df["lightcurve"].notna()].copy()
    lens = np.fromiter((len(lc["mjd"]) for lc in df["lightcurve"]), dtype=np.int64, count=len(df))
    return pd.DataFrame({"object_class": df["object_class"].to_numpy(),
                         "length": lens,
                         "object_id": df["object_id"].to_numpy()}), df

def per_class_table(d, split):
    N = len(d)
    rows = []
    for c, g in d.groupby("object_class"):
        L = g["length"].to_numpy()
        n = len(L)
        gt = int((L > PAD).sum())
        rows.append({
            "id": c, "name": NAME.get(c, "?"), "n": n, "pct_split": 100*n/N,
            "n_gt512": gt, "pct_gt512": 100*gt/n,
            "min": int(L.min()), "median": float(np.median(L)),
            "mean": float(L.mean()), "p90": float(np.percentile(L, 90)),
            "max": int(L.max()), "pct_short": 100*(L < SHORT).mean(),
        })
    t = pd.DataFrame(rows).sort_values("n")
    print(f"\n===== {split} per-class length distribution (N={N}, true untruncated event count) =====")
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 50)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    return t, N

def headroom_table(d, split, maj_id):
    rows = []
    for c, g in d.groupby("object_class"):
        L = g["length"].to_numpy()
        nonoverlap = int(np.floor(L / PAD).sum())
        extra = int(np.clip(L - PAD, 0, None).sum())
        rows.append({"id": c, "name": NAME.get(c, "?"), "n": len(L),
                     "nonoverlap_windows": nonoverlap, "extra_events": extra})
    t = pd.DataFrame(rows).sort_values("n")
    maj = t[t["id"] == maj_id].iloc[0]
    t["windows_vs_maj"] = t["nonoverlap_windows"] / maj["nonoverlap_windows"]
    t["extra_vs_maj"] = t["extra_events"] / maj["extra_events"]
    print(f"\n===== {split} augmentation headroom (majority={NAME.get(maj_id)}) =====")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return t

for split, fn in [("TRAIN", "StarEmbed_final_train.parquet"),
                  ("VAL", "StarEmbed_final_val.parquet"),
                  ("TEST", "StarEmbed_final_test.parquet")]:
    d, raw = true_lengths(DS / fn)
    t, N = per_class_table(d, split)
    if split == "TRAIN":
        maj_id = int(t.sort_values("n").iloc[-1]["id"])
        headroom_table(d, split, maj_id)
        # sanity spot-check: recount one object directly
        row = raw.iloc[0]
        lc = row["lightcurve"]
        print("\nSANITY: object_id", row["object_id"], "class", row["object_class"],
              "len(mjd)=", len(lc["mjd"]), "len(flux)=", len(lc["flux"]),
              "matches table source row length:", len(lc["mjd"]) == d.iloc[0]["length"])
        print("RECONCILE: sum(n per class)=", int(t["n"].sum()), "== N=", N, "->", int(t["n"].sum()) == N)
