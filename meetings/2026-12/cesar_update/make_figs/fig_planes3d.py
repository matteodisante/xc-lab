"""Grab the viewer's real '3D terrain' window (needs a GUI session: QPA=cocoa)."""
import sys, os
from common import *
from PyQt6.QtWidgets import QApplication
from xc_viewer.app import configure_graphics
from xc_viewer.widgets.english import use_english
from xc_viewer.widgets.theme import apply_theme
configure_graphics()
app = QApplication([]); use_english(); apply_theme(app)
from xc_viewer.thermal_3d import load_scene
from xc_viewer.widgets.thermal_3d import Thermal3D
store = thermal_store.load_store()
cell = [c for c in store.cells() if (c.ix, c.iy) == (190, 1306)][0]
d = date.fromisoformat("2020-07-25")
start, end = local_bounds(d)[0], local_bounds(d)[1] - 1e-6
scene = load_scene(store, cell, start, end, windows=wall_windows([d], (8.0, 19.0)))
print(len(scene.points), scene.contributing_flights)
w = Thermal3D(); w.resize(1600, 1000)
w.set_scene(scene); w.show()
def spin(n=15):
    for _ in range(n): app.processEvents()
spin()
w._point_strength.setValue(float(sys.argv[1])); w._point_size.setValue(float(sys.argv[2]))
out = sys.argv[3]
for tag, az, el, dist in [a.split(":") for a in sys.argv[4:]]:
    w._view.setCameraPosition(azimuth=float(az), elevation=float(el), distance=float(dist))
    from PyQt6.QtGui import QVector3D
    w._view.opts["center"] = w._view.opts["center"] + QVector3D(0, 0, float(os.environ.get("DZ", "0")))
    spin()
    w.grab().save(f"{out}_{tag}.png")
w._view.stop_movement = lambda: None
w.hide()
import os; os._exit(0)
