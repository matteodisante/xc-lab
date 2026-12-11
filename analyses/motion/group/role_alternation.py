"""How fast do the roles of a contact pair alternate? Derived from the lead windows of v8_lead (cache windows.parquet), written to out/v8_lead/role_alternation.json.

The lead windows of a pair (flight a, flight b) are sorted by the start t of the 10-min past (5-min grid of UTC seconds); `a_leads` says who leads. Three numbers per terrain (terr 0, 1, 2 =
lowland, low mountains, high mountains) and pooled:
  runs        a run is a maximal sequence of lead windows of one pair with the same leader and consecutive windows 5 min apart (the grid step); `single_run_share` = the runs made of one window
              (one 10-min past) over all runs. A run is cut at a change of pair, a change of leader, or a gap over 300 s.
  flip_2000   among consecutive lead windows of one pair at most 2000 s apart, the share whose leader differs (`n_pairs_of_windows` of them).
  flip_adjacent  the same for consecutive windows exactly 300 s apart.
Also: the number of pairs with lead windows and the number whose two flights both lead at some time.

    common/memguard.sh 3 uv run python -m analyses.motion.group.role_alternation
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.group import numbers_v2_tex as nv

CACHE = Path(os.environ.get("V8_LEAD_CACHE", "/Volumes/SSD_DATA/xc-lab/groups_v8_lead")) / "windows.parquet"
TERR = {0: "lowland", 1: "low", 2: "high"}
GAP_ADJ, GAP_NEAR = 300, 2000


def alternation(w):
    """The three numbers above from a frame with fa, fb, t, a_leads (lead windows only)."""
    w = w.sort_values(["fa", "fb", "t"]).reset_index(drop=True)
    n = len(w)
    out = {"lead_windows": int(n)}
    if n < 2:
        return out
    same = (w.fa.values[1:] == w.fa.values[:-1]) & (w.fb.values[1:] == w.fb.values[:-1])
    dt = w.t.values[1:] - w.t.values[:-1]
    flip = w.a_leads.values[1:] != w.a_leads.values[:-1]
    adj = same & (dt <= GAP_ADJ)
    near = same & (dt <= GAP_NEAR)
    cut = ~same | flip | (dt > GAP_ADJ)
    run_id = np.r_[0, np.cumsum(cut)]
    lengths = np.bincount(run_id)
    g = w.groupby(["fa", "fb"]).a_leads
    out.update({
        "n_runs": int(len(lengths)),
        "single_run_share": float((lengths == 1).mean()),
        "median_run_windows": float(np.median(lengths)),
        "mean_run_windows": float(lengths.mean()),
        "n_pairs_of_windows_2000": int(near.sum()),
        "flip_2000": float(flip[near].mean()) if near.any() else None,
        "n_pairs_of_windows_adjacent": int(adj.sum()),
        "flip_adjacent": float(flip[adj].mean()) if adj.any() else None,
        "pairs_with_lead_windows": int(g.ngroups),
        "pairs_with_both_leaders": int((g.nunique() == 2).sum()),
    })
    return out


def main():
    w = pd.read_parquet(CACHE, columns=["fa", "fb", "terr", "t", "lead", "a_leads"])
    w = w[w.lead]
    res = {"params": {"cache": str(CACHE), "gap_adjacent_s": GAP_ADJ, "gap_near_s": GAP_NEAR, "definition": __doc__.split("\n\n")[0]}, "pooled": alternation(w)}
    for code, t in TERR.items():
        res[t] = alternation(w[w.terr == code])
    p = nv.SRC / "v8_lead" / "role_alternation.json"
    p.write_text(json.dumps(res, indent=1))
    print(p, json.dumps({k: {x: res[k][x] for x in ("single_run_share", "flip_2000")} for k in res if k != "params"}))


if __name__ == "__main__":
    main()
