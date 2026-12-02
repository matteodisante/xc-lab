"""The body of tikz/d8_grid.tex: D8 flow on a toy DEM (heights, arrows, streams, basins, divide).

    python3 tikz/d8_grid.py
"""
from pathlib import Path
import math
NX, NY, S = 7, 6, 0.8  # columns, rows (row 0 at top), cell size in cm
def ridge(r): return 3.0 + 0.9 * math.sin(1.1 * r)
z = [[round(300 - 45 * abs(c + 0.5 - ridge(r)) - 12 * r) for c in range(NX)] for r in range(NY)]
stream = {(r, c) for r in range(NY) for c in (0, NX - 1)}
for r in range(NY):
    z[r][0], z[r][NX - 1] = 150 - 15 * r, 135 - 15 * r  # the streams run downhill
def d8(r, c):
    best, to = 0, None
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if (dr or dc) and 0 <= r + dr < NY and 0 <= c + dc < NX:
                s = (z[r][c] - z[r + dr][c + dc]) / math.hypot(dr, dc)
                if s > best: best, to = s, (r + dr, c + dc)
    return to
def basin(r, c):
    seen = 0
    while (r, c) not in stream and seen < 50:
        nxt = d8(r, c)
        if nxt is None: return None
        r, c = nxt; seen += 1
    return "L" if c == 0 else "R"
B = [[basin(r, c) for c in range(NX)] for r in range(NY)]
out = []
X = lambda c: c * S; Y = lambda r: -r * S
for r in range(NY):
    for c in range(NX):
        col = "steel!55" if (r, c) in stream else ("routeC!22" if B[r][c] == "L" else "greenJ!22")
        out.append(rf"\fill[{col}] ({X(c):.2f},{Y(r):.2f}) rectangle ({X(c+1):.2f},{Y(r+1):.2f});")
out.append(rf"\draw[ink2!50,line width=0.3pt] (0,0) grid[step={S}] ({X(NX):.2f},{Y(NY):.2f});")
for r in range(NY):
    for c in range(NX):
        cx, cy = X(c) + S / 2, Y(r) - S / 2
        nxt = d8(r, c)
        if nxt and (r, c) not in stream:
            dr, dc = nxt[0] - r, nxt[1] - c
            L = 0.36 * S / math.hypot(dr, dc) * math.hypot(dr, dc)
            ux, uy = dc / math.hypot(dr, dc), -dr / math.hypot(dr, dc)
            ax, ay = cx, cy - 0.16  # arrows centred in the lower half, below the height
            out.append(rf"\draw[ink,line width=0.6pt,-{{Stealth[length=1.2mm]}}] ({ax - 0.13*ux:.3f},{ay - 0.13*uy:.3f}) -- ({ax + 0.13*ux:.3f},{ay + 0.13*uy:.3f});")
        out.append(rf"\node[font=\scriptsize,text=ink] at ({cx:.3f},{cy + 0.17:.3f}) {{{z[r][c]}}};")
# streams flow down, one arrow per cell
for c in (0, NX - 1):
    for r in range(NY):
        cx, cy = X(c) + S / 2, Y(r) - S / 2
        out.append(rf"\draw[steel!60!black,line width=1.1pt,-{{Stealth[length=1.4mm]}}] ({cx:.3f},{cy - 0.04:.3f}) -- ({cx:.3f},{cy - 0.36:.3f});")
# divide: sides between cells of different basins
for r in range(NY):
    for c in range(NX):
        if c + 1 < NX and B[r][c] != B[r][c + 1] and (r, c) not in stream and (r, c + 1) not in stream:
            out.append(rf"\draw[question,line width=2pt] ({X(c+1):.2f},{Y(r):.2f}) -- ({X(c+1):.2f},{Y(r+1):.2f});")
        if r + 1 < NY and B[r][c] != B[r + 1][c]:
            out.append(rf"\draw[question,line width=2pt] ({X(c):.2f},{Y(r+1):.2f}) -- ({X(c+1):.2f},{Y(r+1):.2f});")
(Path(__file__).parent / "d8_grid_body.tex").write_text("\n".join(out) + "\n")
