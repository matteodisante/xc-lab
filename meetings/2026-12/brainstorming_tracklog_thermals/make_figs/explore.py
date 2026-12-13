import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from xc_viewer import thermal_store, segmentation
store = thermal_store.load_store()
print(store.path, store.disciplines, store.sources)
cells = store.cells()
for c in cells:
    n = store.activity_counts[c.ix,c.iy]
    sd = store.summer_days(c)[:3]
    print(c, n, sd, store.defaults(c))
