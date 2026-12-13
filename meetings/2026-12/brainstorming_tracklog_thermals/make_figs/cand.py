import sys
from common import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xc_viewer.core.disciplines import DISCIPLINES
store = thermal_store.load_store()
ix, iy, day = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
heights = [float(h) for h in sys.argv[4].split(",")]
cell = [c for c in store.cells() if (c.ix,c.iy)==(ix,iy)][0]
pts, plane, nvis = load_day(store, cell, day)
lv = height_levels(cell.max_agl_m)
rel = store.relief(cell)
print(rel[0].shape, rel[1].keys() if rel else None, rel[1].get("extent"), cell.bounds)
print({k:v.color for k,v in DISCIPLINES.items()})
fig, axs = plt.subplots(1,3,figsize=(18,6.5))
west,south,_,_=cell.bounds
for ax,h in zip(axs,heights):
    level=int(np.argmin(abs(lv-h)))
    p = pts.loc[pts.level==level]
    w,s,e,n = rel[1]["extent"]
    ax.imshow(rel[0], extent=((w-west)/1000,(e-west)/1000,(s-south)/1000,(n-south)/1000), origin="upper", alpha=.6)
    for d,g in p.groupby("discipline"):
        ax.scatter((g.x-west)/1000,(g.y-south)/1000,s=23,edgecolors="white",linewidths=.6,color=DISCIPLINES[d].color,label=f"{d}: {len(g)}")
    ax.set(xlim=(0,5),ylim=(0,5)); ax.set_aspect("equal")
    ax.set_title(f"z={lv[level]:.0f} m  {len(p)} crossings {len(p[['discipline','flight_id']].drop_duplicates())} flights")
    ax.legend()
fig.savefig(f"/private/tmp/claude-501/s/327996882515/scratchpad/cand_{ix}_{iy}.png",dpi=60)
