from common import *
import sys
from PyQt6.QtWidgets import QApplication
from xc_viewer.app import configure_graphics
from xc_viewer.widgets.english import use_english
from xc_viewer.widgets.theme import apply_theme
configure_graphics()
app = QApplication([]); use_english(); apply_theme(app)
from xc_viewer.thermal_3d import load_scene
from xc_viewer.widgets.thermal_3d import Thermal3D
store = thermal_store.load_store()
cell=[c for c in store.cells() if (c.ix,c.iy)==(190,1306)][0]
d=date.fromisoformat("2020-07-25")
start,end=local_bounds(d)[0],local_bounds(d)[1]-1e-6
scene=load_scene(store,cell,start,end,windows=wall_windows([d],(8.0,19.0)))
print(len(scene.points), scene.contributing_flights, scene.terrain.shape, scene.terrain.min(), scene.terrain.max(), cell.ground_m)
w=Thermal3D(); w.resize(1600,1000)
w.set_scene(scene); w.show()
for _ in range(20): app.processEvents()
w._view.setCameraPosition(azimuth=-60, elevation=25, distance=9000)
for _ in range(20): app.processEvents()
img=w.grab(); print(img.size()); img.save("/private/tmp/claude-501/s/327996882515/scratchpad/try3d.png")
fb = w._view.grabFramebuffer(); print(fb.size()); fb.save("/private/tmp/claude-501/s/327996882515/scratchpad/try3d_fb.png")
