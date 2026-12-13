"""Crop the raw grab of the viewer's 3D terrain window and add a large caption."""
from PIL import Image, ImageDraw, ImageFont
import numpy as np

RAW = "/private/tmp/claude-501/s/327996882515/scratchpad/raw3d_z.png"
OUT = "/Users/matteodisante/local_master_thesis/xc-lab/meetings/2026-12/brainstorming_tracklog_thermals/fig/planes3d.png"
im = Image.open(RAW).convert("RGB")
scene = im.crop((0, 400, 3200, 1710))
a = np.asarray(scene).astype(int)
bg = a[600, 40]
mask = abs(a - bg).sum(2) > 25
ys, xs = np.where(mask)
pad = 60
x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, scene.width)
y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, scene.height)
print(x0, x1, y0, y1)
scene = scene.crop((x0, y0, x1, y1))
W = 3200
canvas = Image.new("RGB", (W, scene.height + 230), tuple(int(v) for v in bg))
canvas.paste(scene, ((W - scene.width) // 2, 230))
d = ImageDraw.Draw(canvas)
f1 = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 80)
f2 = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 56)
d.text((60, 25), "3D terrain: climb crossings every 20 m stack into thermal columns", fill=(20, 20, 30), font=f1)
d.text((60, 135), "High mountains #1 · 2020-07-25, 08:00-19:00 Paris · 5,155 crossings · 94 paraglider flights · 5 x 5 km, true scale", fill=(60, 60, 70), font=f2)
canvas.save(OUT)
print(canvas.size)
