"""For each cell, top summer days: the level with most climb crossings (to pick a populated plane)."""
from common import *
store = thermal_store.load_store()
for c in store.cells():
    for day, n in store.summer_days(c)[:3]:
        pts, plane, nvis = load_day(store, c, str(day))
        if not len(pts):
            continue
        lv = height_levels(c.max_agl_m)
        cnt = pts.groupby("level").size()
        top = cnt.sort_values(ascending=False).head(1)
        low = cnt[[int(l) for l in cnt.index if lv[int(l)] <= 800]]
        print(c.ix, c.iy, day, n, "max", int(top.values[0]), "at", round(lv[int(top.index[0])]),
              "| best<=800m", int(low.max()) if len(low) else 0, round(lv[int(low.idxmax())]) if len(low) else "-")
