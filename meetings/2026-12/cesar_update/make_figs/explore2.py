from common import *
store = thermal_store.load_store()
cells = store.cells()
for c in cells:
    if c.terrain not in ("Low mountains","High mountains"): continue
    day = store.summer_days(c)[0][0]
    pts, plane, nvis = load_day(store, c, day)
    lv = height_levels(c.max_agl_m)
    h = lv[pts.level.astype(int)]
    print(c.ix,c.iy,c.terrain,day,"ptsTotal",len(pts),"flights",len(pts[['discipline','flight_id']].drop_duplicates()),"visitors",nvis, "maxagl",c.max_agl_m)
    bins = np.arange(0,c.max_agl_m+250,250)
    cnt = np.histogram(h,bins)[0]
    print("  ", dict(zip(bins[:-1].astype(int), cnt)))
    print("  ", pts.discipline.value_counts().to_dict())
