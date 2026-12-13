from common import *
store = thermal_store.load_store()
c=[c for c in store.cells() if (c.ix,c.iy)==(190,1306)][0]
lv=height_levels(c.max_agl_m)
for day,n in store.summer_days(c)[:6]:
    pts,plane,nvis=load_day(store,c,day)
    print(day,n,len(pts),pts.discipline.value_counts().to_dict(), "flights",len(pts[['discipline','flight_id']].drop_duplicates()))
pts,plane,nvis=load_day(store,c,'2020-07-25')
h=lv[pts.level.astype(int)]
for z in (800,900,1000,1100,1200,1300,1400,1500,1600,1700,1800,1900,2000,2100):
    p=pts[np.isclose(h,z)]
    print(z,len(p),len(p[['discipline','flight_id']].drop_duplicates()))
