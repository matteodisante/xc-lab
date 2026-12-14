"""Write LaTeX number macros from the frozen JSON of the choice sketch.

Usage: python numbers_tex.py [--run frozen] [--out story/choice/choice_numbers.tex]

Every number a paper or a deck quotes about this sketch comes from here; nothing is typed by hand.
Selections fail loudly when they find 0 or more than 1 point.
"""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / 'out'
DEFAULT_TEX = HERE.parents[2] / 'story' / 'choice' / 'choice_numbers.tex'

Z = 1.96  # 95% band

# TeX names cannot hold digits
W_WORD = {0.5: 'Half', 1: 'One', 2: 'Two', 4: 'Four', 8: 'Eight', 16: 'Sixteen', 24: 'TwentyFour', 32: 'ThirtyTwo', 40: 'Forty',
          48: 'FortyEight', 64: 'SixtyFour', 128: 'OneTwentyEight'}
LAM_WORD = {1.5: 'OneHalf', 2: 'Two', 2.5: 'TwoHalf', 3: 'Three', 3.5: 'ThreeHalf', 4: 'Four', 5: 'Five'}
LAM_WORD_SPARSE = {6: 'Six', 7: 'Seven', 8: 'Eight', 10: 'Ten', 12: 'Twelve', 15: 'Fifteen'}  # phase_sparse.json
S_WORD = {3: 'Three', 6: 'Six', 12: 'Twelve'}
SIG_WORD = {0: 'Zero', 0.05: 'Twentieth', 0.1: 'Tenth', 0.2: 'Fifth', 0.4: 'FourTenths', 2: 'Two'}
U_WORD = {0: 'UZero', 0.2: 'UTwoTenths', 0.4: 'UFourTenths', 0.6: 'USixTenths', 0.8: 'UEightTenths'}

CORR_W = [0.5, 1, 2, 4, 8, 16, 32]
DENS_LAM = [1.5, 2, 2.5, 3, 3.5, 4, 5]
WIND_U = [0, 0.2, 0.4, 0.6, 0.8]
PHASE_W = [0.5, 1, 2, 4, 8, 16, 40]
PHASE_LAM = [1.5, 2, 2.5, 3, 3.5, 4, 5]
PHASE_LAM_SPARSE = [6, 7, 8, 10, 12, 15]
CORR_W_WIDE = [24, 48, 64, 128]
PLATEAU_W_MIN = 8  # the plateau pools the raw corridor points with W/r >= this
STR_S = [3, 6, 12]
STR_SIG = [0, 0.05, 0.1, 0.2, 0.4, 2]
MAT_S = [3, 6]
MAT_SIG = [0, 0.1, 0.4]
MAT_VARS = [('Ref', 'ref'), ('Snap', 'snap'), ('Vis', 'vis')]


def load(run, name):
    return json.load(open(OUT / run / f'{name}.json'))


def sel(points, **cond):
    """The one point matching all conditions (floats compared with isclose); error otherwise."""
    def ok(p):
        for k, v in cond.items():
            x = p.get(k)
            if x is None or v is None:
                if x is not v:
                    return False
            elif isinstance(v, str):
                if x != v:
                    return False
            elif not math.isclose(x, v, abs_tol=1e-9):
                return False
        return True
    m = [p for p in points if ok(p)]
    if len(m) != 1:
        raise ValueError(f'selection {cond} found {len(m)} points (need exactly 1)')
    return m[0]


def f(x, nd):
    s = f'{x:.{nd}f}'
    if float(s) == 0:
        s = f'{0:.{nd}f}'  # no -0.000
    return s


class Out:
    def __init__(self):
        self.lines = []
        self.names = set()
        self.n = 0

    def comment(self, text):
        self.lines.append('')
        self.lines.append(f'% {text}')

    def macro(self, name, value):
        if name in self.names:
            raise ValueError(f'duplicate macro {name}')
        self.names.add(name)
        self.n += 1
        self.lines.append(f'\\newcommand{{\\{name}}}{{{value}}}')

    def dlog(self, name, p):
        m, se = p['dlog']
        self.macro(name, f(m, 3))
        self.macro(name + 'Lo', f(m - Z * se, 3))
        self.macro(name + 'Hi', f(m + Z * se, 3))

    def arr(self, name, p):
        self.macro(name, f(p['frac_off'], 2))

    def lam(self, name, x):
        self.macro(name, f(x, 2))


def speed_pct(points):
    best = 0.0
    for p in points:
        m = p['dspeed'][0]
        so = p['speed_off']
        if math.isfinite(m) and math.isfinite(so) and so > 0:
            best = max(best, 100 * abs(m) / so)
    return f'{best:.1f}'


MIN_PAIRS = 20  # a map cell with fewer paired arrivers gets no paired-speed macro (same cut as the figure)


def paired(o, name, p):
    """Paired speed change in percent (mean over seeds of the per-seed glider mean) with 95% band: name, nameLo, nameHi."""
    m, se = p['dspeed_paired']
    if p['n_pairs'] < MIN_PAIRS:
        return  # too few paired arrivers: no macro (a use of it fails loudly in LaTeX)
    if not (math.isfinite(m) and math.isfinite(se)):
        raise ValueError(f'{name}: paired speed not finite ({p["dspeed_paired"]}, n_pairs {p["n_pairs"]})')
    o.macro(name, f(m, 1))
    o.macro(name + 'Lo', f(m - Z * se, 1))
    o.macro(name + 'Hi', f(m + Z * se, 1))


def share(o, name, x):
    o.macro(name, f'{100 * x:.0f}')


def corridor_plateau(raw_points, wide_points):
    """Inverse-variance weighted mean of dlog and its SE over the raw corridor points (lambda 2.5) with W >= PLATEAU_W_MIN:
    results.json (kind corridor, tag raw) plus corridor_wide.json. Returns (mean, SE)."""
    pts = [p for p in raw_points if p['kind'] == 'corridor' and p['tag'] == 'raw' and p['W'] >= PLATEAU_W_MIN]
    pts += [p for p in wide_points if p['kind'] == 'corridor' and p['tag'] == 'raw' and p['W'] >= PLATEAU_W_MIN]
    if sorted(p['W'] for p in pts) != [8, 16, 24, 32, 48, 64, 128]:
        raise ValueError(f'plateau points {[p["W"] for p in pts]} are not W = 8, 16, 24, 32, 48, 64, 128')
    w = [1 / p['dlog'][1] ** 2 for p in pts]
    mean = sum(wi * p['dlog'][0] for wi, p in zip(w, pts)) / sum(w)
    return mean, sum(w) ** -0.5


def build(run='frozen_v2'):
    res = load(run, 'results')
    phase = load(run, 'phase')
    sparse = load(run, 'phase_sparse')
    wide = load(run, 'corridor_wide')
    strs = load(run, 'streets')
    stest = load(run, 'streets_test')
    smat = load(run, 'streets_matched')
    R, PH, ST, SM = res['points'], phase['points'], strs['points'], smat['points']
    o = Out()

    # 1 corridor
    o.comment('Corridor, thermal supply matched: results.json, kind=corridor, tag=matched, one point per W/r (r = 1). '
              'ChCorrDlogW<w>, ChCorrArrW<w> (frac_off), ChCorrLamW<w> (lam).')
    for w in CORR_W:
        p = sel(R, kind='corridor', tag='matched', W=w)
        o.dlog(f'ChCorrDlogW{W_WORD[w]}', p)
        o.arr(f'ChCorrArrW{W_WORD[w]}', p)
        o.lam(f'ChCorrLamW{W_WORD[w]}', p['lam'])
    o.comment('Wide corridor (corridor_wide.json, tag raw, lambda 2.5, B 400): ChCorrDlogW<w> for W/r = 24, 48, 64, 128. '
              'ChCorrPlateau / ChCorrPlateauSE = inverse-variance weighted mean of dlog and its SE over the raw corridor points '
              'with W/r >= 8 (8, 16, 32 from results.json; 24, 48, 64, 128 from corridor_wide.json), 3 decimals.')
    for w in CORR_W_WIDE:
        o.dlog(f'ChCorrDlogW{W_WORD[w]}', sel(wide['points'], kind='corridor', tag='raw', W=w))
    plat, plat_se = corridor_plateau(R, wide['points'])
    o.macro('ChCorrPlateau', f(plat, 3))
    o.macro('ChCorrPlateauSE', f(plat_se, 3))

    # 2 density
    o.comment('Density: results.json, kind=density (tag raw), W/r = 40, u = 0, one point per lambda/r. '
              'ChDensDlogLam<l>, ChDensArrLam<l>.')
    for l in DENS_LAM:
        p = sel(R, kind='density', W=40, u=0, lam=l)
        o.dlog(f'ChDensDlogLam{LAM_WORD[l]}', p)
        o.arr(f'ChDensArrLam{LAM_WORD[l]}', p)

    # 3 wind
    o.comment('Wind: results.json, kind=wind, W/r = 40, one point per u/V. Raw (tag=raw, lambda 2.5): ChWindRawDlog<U>, ChWindRawArr<U>. '
              'Matched (tag=matched, lambda retuned to keep solo arrival near 0.38): ChWindMatDlog<U>, ChWindMatArr<U>, ChWindMatLam<U>.')
    for u in WIND_U:
        p = sel(R, kind='wind', tag='raw', u=u)
        o.dlog(f'ChWindRawDlog{U_WORD[u]}', p)
        o.arr(f'ChWindRawArr{U_WORD[u]}', p)
    for u in WIND_U:
        p = sel(R, kind='wind', tag='matched', u=u)
        o.dlog(f'ChWindMatDlog{U_WORD[u]}', p)
        o.arr(f'ChWindMatArr{U_WORD[u]}', p)
        o.lam(f'ChWindMatLam{U_WORD[u]}', p['lam'])

    # 4 phase map
    o.comment('Phase map: phase.json, one cell per (W/r, lambda/r), u = 0. ChMapDlogW<w>Lam<l>, ChMapArrW<w>Lam<l> (frac_off).')
    cells = {}
    for w in PHASE_W:
        for l in PHASE_LAM:
            p = sel(PH, Wr=w, lamr=l)
            cells[(w, l)] = p
            o.dlog(f'ChMapDlogW{W_WORD[w]}Lam{LAM_WORD[l]}', p)
            o.arr(f'ChMapArrW{W_WORD[w]}Lam{LAM_WORD[l]}', p)
    if len(cells) != len(PH):
        raise ValueError('phase.json has points outside the 7 x 7 grid')
    o.comment('Sparse thermals (phase_sparse.json, same W/r, lambda/r = 6-15): ChMapDlogW<w>Lam<l> (+Lo, Hi) and ChMapArrW<w>Lam<l> for the six new columns; '
              'the summaries below stay over the 49 cells of phase.json. ChMapDsoloWFortyLam<l> = solo shortfall -logoff at W/r = 40 for every lambda/r of both runs (2 decimals).')
    SP = sparse['points']
    for w in PHASE_W:
        for l in PHASE_LAM_SPARSE:
            p = sel(SP, Wr=w, lamr=l)
            o.dlog(f'ChMapDlogW{W_WORD[w]}Lam{LAM_WORD_SPARSE[l]}', p)
            o.arr(f'ChMapArrW{W_WORD[w]}Lam{LAM_WORD_SPARSE[l]}', p)
    if len(SP) != len(PHASE_W) * len(PHASE_LAM_SPARSE):
        raise ValueError('phase_sparse.json has points outside the 7 x 6 grid')
    for l in PHASE_LAM:
        o.macro(f'ChMapDsoloWFortyLam{LAM_WORD[l]}', f(-sel(PH, Wr=40, lamr=l)['logoff'], 2))
    for l in PHASE_LAM_SPARSE:
        o.macro(f'ChMapDsoloWFortyLam{LAM_WORD_SPARSE[l]}', f(-sel(SP, Wr=40, lamr=l)['logoff'], 2))
    # route changed (%) at W/r = 40, every lambda/r of both runs: shows why the gain falls at rare thermals
    for l in PHASE_LAM:
        share(o, f'ChMapRouteChangedWFortyLam{LAM_WORD[l]}', sel(PH, Wr=40, lamr=l)['route_changed'])
    for l in PHASE_LAM_SPARSE:
        share(o, f'ChMapRouteChangedWFortyLam{LAM_WORD_SPARSE[l]}', sel(SP, Wr=40, lamr=l)['route_changed'])
    o.comment('Phase map summary (phase.json): ChMapMax = largest Delta over the 49 cells, ChMapMaxW / ChMapMaxLam = its W/r and lambda/r (plain numbers); '
              'ChMapNarrowMax = largest Delta over rows W/r <= 1; ChMapDenseMax = largest Delta over column lambda/r = 1.5; '
              'ChMapNoGainN = cells with |Delta| < 1.96 SE; ChMapCells = number of cells.')
    (wmax, lmax), pmax = max(cells.items(), key=lambda kv: kv[1]['dlog'][0])
    o.dlog('ChMapMax', pmax)
    o.macro('ChMapMaxW', f'{wmax:g}')
    o.macro('ChMapMaxLam', f'{lmax:g}')
    o.dlog('ChMapNarrowMax', max((p for (w, l), p in cells.items() if w <= 1), key=lambda p: p['dlog'][0]))
    o.dlog('ChMapDenseMax', max((p for (w, l), p in cells.items() if l == 1.5), key=lambda p: p['dlog'][0]))
    o.macro('ChMapNoGainN', sum(1 for p in cells.values() if abs(p['dlog'][0]) < Z * p['dlog'][1]))
    o.macro('ChMapCells', len(cells))

    # 5 streets at equal density
    o.comment('Streets at equal thermal density: streets.json, kind=street, one point per (S/r, sigma/S, u). u = 0: ChStrDlogS<S>Sig<sf>, ChStrArrS<S>Sig<sf> (frac_off). '
              'u/V = 0.4: ChStrWindDlogS<S>Sig<sf>. (Not the street_big points.)')
    for S in STR_S:
        for sf in STR_SIG:
            p = sel(ST, kind='street', S=S, sigma_over_S=sf, u=0)
            o.dlog(f'ChStrDlogS{S_WORD[S]}Sig{SIG_WORD[sf]}', p)
            o.arr(f'ChStrArrS{S_WORD[S]}Sig{SIG_WORD[sf]}', p)
    for S in STR_S:
        for sf in STR_SIG:
            p = sel(ST, kind='street', S=S, sigma_over_S=sf, u=0.4)
            o.dlog(f'ChStrWindDlogS{S_WORD[S]}Sig{SIG_WORD[sf]}', p)
    o.comment('Poisson reference at the same density: streets.json, kind=poisson_big (900 seeds). u = 0: ChPoisDlog, ChPoisArr; u/V = 0.4: ChPoisWindDlog, ChPoisWindArr.')
    p = sel(ST, kind='poisson_big', u=0)
    o.dlog('ChPoisDlog', p)
    o.arr('ChPoisArr', p)
    p = sel(ST, kind='poisson_big', u=0.4)
    o.dlog('ChPoisWindDlog', p)
    o.arr('ChPoisWindArr', p)

    # 6 streets at matched solo difficulty
    o.comment('Streets at matched solo difficulty (u = 0): streets_matched.json, one point per (var, S/r, sigma/S). Var = Ref (streets as in streets.json), '
              'Snap (glider starts on a street), Vis (streets visible from afar). ChMatDlog<Var>S<S>Sig<sf>, ChMatArr<Var>S<S>Sig<sf> (frac_off), '
              'ChMatLam<Var>S<S>Sig<sf> (matched_lam, lambda/r retuned toward solo arrival 0.40).')
    for Var, var in MAT_VARS:
        for S in MAT_S:
            for sf in MAT_SIG:
                p = sel(SM, var=var, S=S, sigma_over_S=sf)
                tag = f'{Var}S{S_WORD[S]}Sig{SIG_WORD[sf]}'
                o.dlog('ChMatDlog' + tag, p)
                o.arr('ChMatArr' + tag, p)
                o.lam('ChMatLam' + tag, p['matched_lam'])

    # 7 route freedom
    o.comment('Route freedom F = mean |y(x*) - y_start| / r at x* = 20 r on solo runs: ChFRefSSixSigZero (streets_matched.json, var ref, S 6, sigma 0); '
              'ChFDensLamOneHalf (results.json, density, lambda 1.5); ChFCorrW<w> (results.json, corridor, tag matched).')
    o.macro('ChFRefSSixSigZero', f(sel(SM, var='ref', S=6, sigma_over_S=0)['F'], 2))
    o.macro('ChFDensLamOneHalf', f(sel(R, kind='density', W=40, u=0, lam=1.5)['F'], 2))
    for w in CORR_W:
        o.macro(f'ChFCorrW{W_WORD[w]}', f(sel(R, kind='corridor', tag='matched', W=w)['F'], 2))

    # 8 speed
    allp = R + PH + ST + stest['points'] + SM
    o.comment('Speed: |Delta speed| as a percentage of the solo speed, 100 |dspeed| / speed_off, maximum over points with finite dspeed and speed_off > 0 '
              '(rounded). ChSpeedMaxPct over all points of results, phase, streets, streets_test, streets_matched; ChSpeedMapMaxPct over phase.json only.')
    o.macro('ChSpeedMaxPct', speed_pct(allp))
    o.macro('ChSpeedMapMaxPct', speed_pct(PH))

    # 8b paired outcomes: same gliders with and without company
    o.comment('Solo shortfall = -logoff = mean of -log(distance flown / L) without company (3 decimals): ChDensShortLam<l> (results.json, density), '
              'ChCorrShortW<w> (corridor, matched), ChMatShort<Var>S<S>Sig<sf> (streets_matched.json).')
    for l in DENS_LAM:
        o.macro(f'ChDensShortLam{LAM_WORD[l]}', f(-sel(R, kind='density', W=40, u=0, lam=l)['logoff'], 3))
    for w in CORR_W:
        o.macro(f'ChCorrShortW{W_WORD[w]}', f(-sel(R, kind='corridor', tag='matched', W=w)['logoff'], 3))
    for Var, var in MAT_VARS:
        for S in MAT_S:
            for sf in MAT_SIG:
                o.macro(f'ChMatShort{Var}S{S_WORD[S]}Sig{SIG_WORD[sf]}',
                        f(-sel(SM, var=var, S=S, sigma_over_S=sf)['logoff'], 3))
    o.comment('Paired speed change in percent, 100 (v_on - v_off) / v_off per glider that arrives in both runs, mean over seeds of the per-seed '
              'glider mean, with 95% band (Lo, Hi = -/+ 1.96 SE over seeds): ChDensSpeedPairedLam<l>, ChCorrSpeedPairedW<w>, '
              f'ChMapSpeedPairedW<w>Lam<l> (phase.json); points or cells with fewer than {MIN_PAIRS} pairs get no macro. '
              'ChMapSpeedPairedMax = largest paired change over the map cells, ChMapSpeedPairedMaxW / ChMapSpeedPairedMaxLam = its W/r and lambda/r.')
    for l in DENS_LAM:
        paired(o, f'ChDensSpeedPairedLam{LAM_WORD[l]}', sel(R, kind='density', W=40, u=0, lam=l))
    for w in CORR_W:
        paired(o, f'ChCorrSpeedPairedW{W_WORD[w]}', sel(R, kind='corridor', tag='matched', W=w))
    pcells = {k: p for k, p in cells.items() if p['n_pairs'] >= MIN_PAIRS and math.isfinite(p['dspeed_paired'][0])}
    for (w, l), p in pcells.items():
        paired(o, f'ChMapSpeedPairedW{W_WORD[w]}Lam{LAM_WORD[l]}', p)
    (wpm, lpm), ppm = max(pcells.items(), key=lambda kv: kv[1]['dspeed_paired'][0])
    paired(o, 'ChMapSpeedPairedMax', ppm)
    o.macro('ChMapSpeedPairedMaxW', f'{wpm:g}')
    o.macro('ChMapSpeedPairedMaxLam', f'{lpm:g}')
    o.comment('Share of gliders (percent, integer) whose route (lateral position at x* = 20 r) or landing point differs between the runs '
              'with and without company: ChDensRouteChangedLam<l>, ChDensLandChangedLam<l>, ChCorrRouteChangedW<w>, ChCorrLandChangedW<w>, '
              'ChMatRouteChanged<Var>S<S>Sig<sf>, ChMatLandChanged<Var>S<S>Sig<sf>.')
    for l in DENS_LAM:
        p = sel(R, kind='density', W=40, u=0, lam=l)
        share(o, f'ChDensRouteChangedLam{LAM_WORD[l]}', p['route_changed'])
        share(o, f'ChDensLandChangedLam{LAM_WORD[l]}', p['land_changed'])
    for w in CORR_W:
        p = sel(R, kind='corridor', tag='matched', W=w)
        share(o, f'ChCorrRouteChangedW{W_WORD[w]}', p['route_changed'])
        share(o, f'ChCorrLandChangedW{W_WORD[w]}', p['land_changed'])
    for Var, var in MAT_VARS:
        for S in MAT_S:
            for sf in MAT_SIG:
                p = sel(SM, var=var, S=S, sigma_over_S=sf)
                tag = f'{Var}S{S_WORD[S]}Sig{SIG_WORD[sf]}'
                share(o, 'ChMatRouteChanged' + tag, p['route_changed'])
                share(o, 'ChMatLandChanged' + tag, p['land_changed'])

    # 9 parameters
    P = res['params']
    o.comment('Parameters: ChParL, ChParR, ChParN, ChParWide, ChParRange = hmax V / s (glide range in r) from results.json params; '
              'ChParBCorr = B of results.json; ChParBStreets = B of streets.json params; ChParBMatched = B_final of streets_matched.json params.')
    o.macro('ChParL', f'{P["L"]:g}')
    o.macro('ChParR', f'{P["R"]:g}')
    o.macro('ChParN', f'{P["N"]:g}')
    o.macro('ChParWide', f'{P["WIDE"]:g}')
    o.macro('ChParRange', f'{P["hmax"] * P["V"] / P["s"]:g}')
    o.comment('ChParDsoloMax = ln(L / ell), ell = hmax V / s: the solo shortfall -log(distance flown / L) of a glider that finds no thermal '
              'and glides one range ell (2 decimals); ChParLamMax, ChParWMax = largest lambda/r (phase_sparse.json) and W/r (corridor_wide.json).')
    o.macro('ChParDsoloMax', f(math.log(P['L'] / (P['hmax'] * P['V'] / P['s'])), 2))
    o.macro('ChParLamMax', f'{max(sparse["lams"]):g}')
    o.macro('ChParWMax', f'{max(p["W"] for p in wide["points"]):g}')
    o.macro('ChParBCorr', f'{P["B"]:g}')
    o.macro('ChParBStreets', f'{strs["params"]["B"]:g}')
    o.macro('ChParBMatched', f'{smat["params"]["B_final"]:g}')

    # 11 threshold sweep: social sight R varied, start spread fixed (threshold.json)
    thr = load(run, 'threshold')
    R_WORD = {1: 'One', 2: 'Two', 3: 'Three', 4.5: 'FourHalf', 6: 'Six', 9: 'Nine', 12: 'Twelve'}
    o.comment('Threshold (threshold.json): ChThrDlog<S|Pois>R<R> = gain with social sight R (in r), unknown sharp streets of '
              'spacing S or random thermals, lambda = 2.5 r, start spread 6 r; ChParGap = V * stagger, distance to the glider ahead.')
    for R_v, rw in R_WORD.items():
        o.dlog(f'ChThrDlogPoisR{rw}', sel(thr['points'], kind='poisson', Rr=R_v))
        for S_v, sw in S_WORD.items():
            o.dlog(f'ChThrDlogS{sw}R{rw}', sel(thr['points'], kind='street', S=S_v, Rr=R_v))
    o.macro('ChParGap', f'{P["V"] * P["stagger"]:g}')

    # 10 estimates (from the parameters only, not measured): own-sight band of one glide, and street hit by own sight
    ell = P['hmax'] * P['V'] / P['s']
    o.comment('Estimates (parameters only, not measured): ChNOwnLam<l> = 2 r ell / lambda^2, expected thermals in the own-sight band '
              '(width 2r) of one glide of length ell = hmax V / s; ChPMissLam<l> = exp(-ChNOwn), chance that band holds none; '
              'ChPStreetS<S> = 2 r / S, share of start positions within own sight of a street line.')
    for lam_v, w in LAM_WORD.items():
        n = 2 * P['r'] * ell / lam_v ** 2
        o.macro(f'ChNOwnLam{w}', f'{n:.1f}')
        pm = math.exp(-n)
        o.macro(f'ChPMissLam{w}', f'{pm:.2f}' if pm >= 0.005 else '\\ensuremath{' + f'{pm:.0e}'.replace('e-0', '\\times10^{-').replace('e-', '\\times10^{-') + '}}')
    for S_v, w in S_WORD.items():
        o.macro(f'ChPStreetS{w}', f'{2 * P["r"] / S_v:.2f}')

    hdr = ['% generated by analyses/groups/choice/numbers_tex.py from out/frozen_v2; do not edit',
           '% Gains: X = mean of Delta log (social ON minus OFF), XLo / XHi = mean -/+ 1.96 SE (95% band).',
           '% Arr = solo (social OFF) arrival fraction; Lam = thermal spacing lambda/r; F = route freedom.']
    return '\n'.join(hdr + o.lines) + '\n', o.n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='frozen_v2')
    ap.add_argument('--out', default=str(DEFAULT_TEX))
    a = ap.parse_args()
    text, n = build(a.run)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f'{n} macros -> {out}')


if __name__ == '__main__':
    main()
