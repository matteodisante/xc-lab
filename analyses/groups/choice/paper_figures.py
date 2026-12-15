"""Figures of the route-choice sketch for the short paper (revtex4-2, two columns: 3.4 in single, 7.0 in full width)
and the slide deck (12.8 x 6.2 in, fonts >= 16 pt).  `python paper_figures.py <name|all>`; reads out/frozen/,
writes PDFs to out/paper/.

Paper figures are drawn at final size with LaTeX text (Computer Modern); slide figures use plain matplotlib text.
Error bars everywhere are 95%: +-1.96 SE, SE = second entry of `dlog`.
Names: choice_tracks, choice_map, choice_freedom, choice_streets, choice_threshold, si_speed_map, si_F_fails,
si_streets_wind (slide versions: <name>_slide*.pdf).

One colour language: solo = blue, with company = orange, thermals gold, random thermals grey; street spacings
S = 3, 6, 12 r always light-orange dotted circles / orange solid squares / brown dashed triangles (STREET).
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'common'))
from palette import POP  # noqa: E402
from sim import P0, make_field, make_street_field, simulate  # noqa: E402
from numbers_tex import corridor_plateau  # noqa: E402

HERE = Path(__file__).parent
FROZEN = HERE / 'out' / 'frozen_v2'
OUT = HERE / 'out' / 'paper'

BLUE, ORANGE = POP['S'], POP['G']
GOLD, GOLD_EDGE = '#f4c56a', '#c98a10'
GREY, LGREY = '#7a7a7a', '#bdbdbd'
TEAL, INK = '#1f8a99', '#222222'
Z95 = 1.96
MIN_PAIRS = 20  # fewer paired arrivers than this in a map cell: the paired speed change is left blank

# street spacings: the same three styles in every figure
STREET = {3: dict(color='#f4a36a', marker='o', ls=':'),
          6: dict(color=ORANGE, marker='s', ls='-'),
          12: dict(color='#8c3a0f', marker='^', ls='--')}
RANDOM_GREY = '#7a7a7a'

BASE = {'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'pdf.fonttype': 42, 'legend.frameon': False}
PAPER = {**BASE, 'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'],
         'text.latex.preamble': r'\usepackage{amsmath}',
         'font.size': 8.5, 'axes.labelsize': 8.5, 'axes.titlesize': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
         'legend.fontsize': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
         'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 1.2, 'lines.markersize': 3.5}
SLIDE = {**BASE, 'text.usetex': False, 'font.family': 'sans-serif', 'mathtext.fontset': 'dejavusans',
         'font.size': 16, 'axes.labelsize': 18, 'axes.titlesize': 18, 'xtick.labelsize': 16, 'ytick.labelsize': 16,
         'legend.fontsize': 16, 'axes.linewidth': 1.5, 'xtick.major.width': 1.5, 'ytick.major.width': 1.5,
         'xtick.major.size': 5, 'ytick.major.size': 5, 'lines.linewidth': 3.2}
SLIDE_SIZE = (12.8, 6.2)
MS, CAP, EW = 3.5, 1.8, 0.8  # paper marker size, cap size, error-bar line width


def J(name):
    return json.load(open(FROZEN / f'{name}.json'))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf')
    plt.close(fig)
    print('wrote', OUT / f'{name}.pdf')


def err(p):
    return Z95 * p['dlog'][1]


def bold(s):
    return r'\textbf{%s}' % s if plt.rcParams['text.usetex'] else s


def plabel(ax, tag, heading='', dx=0.0, dy=1.03, **kw):
    """Bold panel label '(a)' (plus an optional short heading) just above the top-left corner of the axes."""
    t = bold(tag) + (' ' + heading if heading else '')
    return ax.text(dx, dy, t, transform=ax.transAxes, ha='left', va='bottom', **kw)


def eb(ax, x, p, big=False, **kw):
    """Error-bar series (95%) over points p at x."""
    kw.setdefault('marker', 'o')
    return ax.errorbar(x, [q['dlog'][0] for q in p], [err(q) for q in p],
                       ms=11 if big else MS, capsize=5 if big else CAP, elinewidth=2.2 if big else EW,
                       capthick=2.2 if big else EW, **kw)


def fs(big, small):
    return 16 if big else small


# ------------------------------------------------------------------ tracks
W_TR, S_TR, R_TR = 40.0, 6.0, 6.0
YWIN = 8.0


def lam_snap():
    pts = J('streets_matched')['points']
    return next(p for p in pts if p['var'] == 'snap' and p['S'] == 6 and p['sigma_over_S'] == 0.0)['matched_lam']


def build(kind, seed, lam):
    """Field, starts and parameters of one single-seed run (rng convention of figures.fig_tracks)."""
    p = dict(P0); p['R'] = R_TR
    rng = np.random.default_rng(1000 + seed)
    rho = lam ** -2
    if kind == 'poisson':
        f = make_field(rng, 1, p['L'], W_TR, rho)
    else:
        f = make_street_field(rng, 1, p['L'], W_TR, rho, S_TR, 0.0)
    y0 = rng.uniform(-3, 3, (1, p['N']))
    if kind == 'snap':
        sy0, S = f[3]
        y0 = sy0[:, None] + np.round((y0 - sy0[:, None]) / S) * S
    return f, y0, p


def run_case(kind, seed, lam):
    f, y0, p = build(kind, seed, lam)
    return f, y0, p, simulate(f, y0, p, 0.0, False), simulate(f, y0, p, 0.0, True)


def pick_gain(kind, lam):
    best = None
    for seed in range(60):
        f, y0, p, a, b = run_case(kind, seed, lam)
        dd = b['xfin'][0] - a['xfin'][0]
        j = int(np.argmax(dd))
        if best is None or dd[j] > best[0]:
            best = (dd[j], seed, j)
    return best[1], best[2]


def solo_climbs(f, y0, p, j):
    """Distinct thermals the solo glider j climbs in (positions where it is in state 2)."""
    rec = []
    simulate(f, y0, p, 0.0, False, rec=rec)
    return len({(round(float(q[0][j]), 6), round(float(q[1][j]), 6)) for q in rec if q[2][j] == 2})


def pick_poisson_example(lam=2.5, min_climbs=2, verbose=True):
    """Poisson example of the tracks slide: the solo run climbs at least `min_climbs` distinct thermals, then lands
    with 15 <= x_solo <= 40, and the company run gets at least 15 farther (or arrives); largest gain wins."""
    cand = []
    for seed in range(60):   # the same 60 fields as pick_gain
        f, y0, p, a, b = run_case('poisson', seed, lam)
        for j in range(p['N']):
            xs, xc = a['xfin'][0, j], b['xfin'][0, j]
            if a['arrived'][0, j] or not (15 <= xs <= 40) or xc < xs + 15:
                continue
            n = solo_climbs(f, y0, p, j)
            if n >= min_climbs:
                cand.append((xc - xs, seed, j, n, xs, xc))
    if verbose:
        print(f'pick_poisson_example: {len(cand)} candidates qualify (>= {min_climbs} solo climbs, 15 <= x_solo <= 40, '
              f'company >= x_solo + 15)')
    if not cand:
        raise RuntimeError('no qualifying example')
    best = max(cand)
    return best[1], best[2]


def pick_same(kind, lam):
    """First seed in which a glider that does not arrive has identical solo and company tracks; among the
    gliders of that seed the one that gets farthest."""
    for seed in range(300):
        f, y0, p, a, b = run_case(kind, seed, lam)
        cand = [j for j in range(p['N']) if not a['arrived'][0, j] and not b['arrived'][0, j]
                and a['xfin'][0, j] == b['xfin'][0, j]]
        if not cand:
            continue
        r0, r1 = [], []
        simulate(f, y0, p, 0.0, False, rec=r0); simulate(f, y0, p, 0.0, True, rec=r1)
        same = [j for j in cand if all(np.array_equal(u[0][j], v[0][j]) and np.array_equal(u[1][j], v[1][j])
                                       for u, v in zip(r0, r1))]
        if same:
            return seed, max(same, key=lambda j: a['xfin'][0, j])
    raise RuntimeError('no identical-track example found')


def track_data(kind, lam, seed, j):
    f, y0, p = build(kind, seed, lam)
    r0, r1, soc = [], [], []
    a = simulate(f, y0, p, 0.0, False, rec=r0)
    b = simulate(f, y0, p, 0.0, True, rec=r1, rec_soc=soc)
    tx, ty, valid = f[:3]
    d = dict(tx=tx[0][valid[0]], ty=ty[0][valid[0]], xs=a['xfin'][0, j], xc=b['xfin'][0, j],
             arr_s=bool(a['arrived'][0, j]), arr_c=bool(b['arrived'][0, j]), seed=seed, j=j,
             sy0=f[3][0][0] if len(f) > 3 else None, S=S_TR, N=p['N'], hmax=p['hmax'])
    path = lambda r, i: (np.array([q[0][i] for q in r]), np.array([q[1][i] for q in r]))
    d['solo'] = path(r0, j); d['comp'] = path(r1, j)
    d['others'] = [path(r1, i) for i in range(p['N']) if i != j]
    d['h_solo'] = np.array([q[3][j] for q in r0]); d['h_comp'] = np.array([q[3][j] for q in r1])
    d['land_s'] = r0[-1][2][j] == 4; d['land_c'] = r1[-1][2][j] == 4
    ks = sorted({k for (t, jj, ii, k) in soc if jj == j})
    # thermals learned from a companion AND then climbed in (glider in climbing state at the thermal)
    X, Y = d['comp']
    st = np.array([q[2][j] for q in r1])
    d['learned'] = [(tx[0, k], ty[0, k]) for k in ks]
    d['climbed'] = [(tx[0, k], ty[0, k]) for k in ks
                    if np.any((st == 2) & (np.abs(X - tx[0, k]) < 1e-9) & (np.abs(Y - ty[0, k]) < 1e-9))]
    # the recording starts after the first step: put the start (x = 0, y0, full height) in front of every path
    d['start'] = (0.0, float(y0[0, j]))
    pre = lambda X, Y, i: (np.r_[0.0, X], np.r_[y0[0, i], Y])
    d['solo'] = pre(*d['solo'], j); d['comp'] = pre(*d['comp'], j)
    d['others'] = [pre(*o, i) for o, i in zip(d['others'], [i for i in range(p['N']) if i != j])]
    d['h_solo'] = np.r_[p['hmax'], d['h_solo']]; d['h_comp'] = np.r_[p['hmax'], d['h_comp']]
    for key, land in (('h_solo', d['land_s']), ('h_comp', d['land_c'])):
        if land:
            d[key][-1] = 0.0  # the landing point is on the ground
    return d


def _arrow(ax, X, Y, frac, col, big):
    """One arrowhead on the path at a fraction of its arc length, pointing along the motion."""
    seg = np.hypot(np.diff(X), np.diff(Y))
    cum = np.r_[0.0, np.cumsum(seg)]
    i0 = int(np.searchsorted(cum, frac * cum[-1]))
    i1 = int(np.searchsorted(cum, cum[i0] + 0.8))
    i1 = min(i1, len(X) - 1)
    if i1 <= i0:
        i0, i1 = max(i1 - 1, 0), len(X) - 1
    ax.annotate('', xy=(X[i1], Y[i1]), xytext=(X[i0], Y[i0]), zorder=7,
                arrowprops=dict(arrowstyle='-|>', color=col, lw=0, shrinkA=0, shrinkB=0,
                                mutation_scale=34 if big else 9))


def draw_track(ax, d, big=False, hax=None):
    """Ground track on ax; with hax, the height of the focal glider along x on the second axes."""
    lw1, lw2, lwo = (7.0, 2.4, 1.2) if big else (3.4, 1.0, 0.5)
    ms = 90 if big else 8
    if d['sy0'] is not None:
        for k in range(-8, 9):
            yy = d['sy0'] + k * d['S']
            if abs(yy) <= YWIN + 1:
                ax.axhline(yy, color='#8f8f8f', lw=2 if big else 0.8, ls=':', zorder=0)
                if big and abs(yy) <= YWIN - 0.6:
                    ax.text(59.6, yy + 0.25, 'street', ha='right', va='bottom', color='#555555', zorder=1,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.0))
    for X, Y in d['others']:  # the company: the other gliders of the company run
        ax.plot(X, Y, color='#9c9c9c' if big else '#cfcfcf', lw=1.6 if big else lwo, zorder=1)
    ax.scatter(d['tx'], d['ty'], s=ms, facecolor=GOLD, edgecolor=GOLD_EDGE, lw=1.0 if big else 0.4, zorder=2)
    X, Y = d['solo']
    ax.plot(X, Y, color=BLUE, lw=lw1, alpha=0.4, zorder=3, solid_capstyle='round')
    X2, Y2 = d['comp']
    ax.plot(X2, Y2, color=ORANGE, lw=lw2, zorder=4, solid_capstyle='round')
    _arrow(ax, X, Y, 0.33, BLUE, big)
    _arrow(ax, X2, Y2, 0.62, ORANGE, big)
    for (XX, YY), col, land, m, w in ((d['solo'], BLUE, d['land_s'], 14 if big else 6.5, 4.0 if big else 2.0),
                                      (d['comp'], ORANGE, d['land_c'], 10 if big else 4.5, 2.4 if big else 1.0)):
        if land:
            ax.plot(XX[-1], YY[-1], 'x', color=col, ms=m, mew=w, zorder=6)
    sx, sy = d['start']
    ax.scatter([sx], [sy], s=170 if big else 22, color='k', zorder=8, clip_on=False)
    if big:
        ax.text(sx + 1.0, sy + 0.6, 'start', ha='left', va='bottom', zorder=8,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.0))
    if d['climbed']:
        lx, ly = zip(*d['climbed'])
        ax.scatter(lx, ly, s=ms * (3.2 if big else 4.0), facecolor='none', edgecolor=ORANGE, lw=2.4 if big else 0.9,
                   zorder=5)
    ax.set_xlim(0, 60); ax.set_ylim(-YWIN, YWIN)
    ax.set_aspect('equal', adjustable='box')
    ax.set_yticks([-5, 0, 5])
    if hax is not None:
        hm = d['hmax']
        for (XX, _), hh, col, lw, alpha, z in ((d['solo'], d['h_solo'], BLUE, lw1, 0.4, 3),
                                               (d['comp'], d['h_comp'], ORANGE, lw2, 1.0, 4)):
            hax.plot(XX, hh / hm, color=col, lw=lw, alpha=alpha, zorder=z, solid_capstyle='round')
        for (XX, _), col, land, m, w in ((d['solo'], BLUE, d['land_s'], 14 if big else 6.5, 4.0 if big else 2.0),
                                         (d['comp'], ORANGE, d['land_c'], 10 if big else 4.5, 2.4 if big else 1.0)):
            if land:
                hax.plot(XX[-1], 0.0, 'x', color=col, ms=m, mew=w, zorder=6, clip_on=False)
        hax.set_xlim(0, 60); hax.set_ylim(-0.06, 1.06)
        hax.set_yticks([0, 0.5, 1]); hax.set_yticklabels(['0', '0.5', '1'])
        ax.tick_params(labelbottom=False)


def track_handles(big=False, street=False, ring=True):
    h = [Line2D([], [], color=BLUE, lw=7 if big else 3.4, alpha=0.4, label='solo'),
         Line2D([], [], color=ORANGE, lw=2.4 if big else 1.0, label='with company')]
    h.append(Line2D([], [], color='#9c9c9c' if big else '#cfcfcf', lw=1.6 if big else 0.9,
                    label='companions (other gliders)' if big else 'other gliders'))
    if not big:
        h.append(Line2D([], [], marker='o', ls='', color='k', ms=4.5, label='start'))
    h.append(Line2D([], [], marker='o', ls='', mfc=GOLD, mec=GOLD_EDGE, ms=10 if big else 3.5, label='thermal'))
    if ring:
        h.append(Line2D([], [], marker='o', ls='', mfc='none', mec=ORANGE, mew=2.4 if big else 0.9,
                        ms=15 if big else 7, label='learned from a companion, then climbed'))
    h.append(Line2D([], [], marker='x', ls='', color=INK, mew=3 if big else 1.2, ms=12 if big else 5, label='landing'))
    if street:
        h.append(Line2D([], [], color='#8f8f8f', lw=2 if big else 0.8, ls=':', label='street'))
    return h


ROWS = [('poisson', 2.5, r'\textbf{(a)} random thermals', 'random thermals'),
        ('street', 2.5, r'\textbf{(b)} unknown streets', 'unknown streets'),
        ('snap', None, r'\textbf{(c)} known street: solo and company identical', 'known street: solo and company identical')]


def fig_choice_tracks():
    lam_c = lam_snap()
    seeds = {}
    seeds['poisson'] = pick_poisson_example(2.5)
    seeds['street'] = pick_gain('street', 2.5)
    seeds['snap'] = pick_same('snap', lam_c)
    data = {}
    for kind, lam, lab, _ in ROWS:
        lam = lam_c if kind == 'snap' else lam
        s, j = seeds[kind]
        data[kind] = track_data(kind, lam, s, j)
        d = data[kind]
        ys = np.concatenate([d['solo'][1], d['comp'][1]])
        print(f"tracks {kind:8s} lam={lam:.2f} seed={s} glider={j + 1} x_solo={d['xs']:.1f} x_company={d['xc']:.1f} "
              f"arrived solo/company={d['arr_s']}/{d['arr_c']} learned={len(d['learned'])} "
              f"rings(learned and climbed)={len(d['climbed'])} focal y range=[{ys.min():.1f}, {ys.max():.1f}]")
    with plt.rc_context(PAPER):
        Wf, Hf = 7.0, 9.1
        left, wax = 0.7, 6.2
        hax = wax * 2 * YWIN / 60.0
        hh = 0.4 * hax
        gp = 0.07   # track panel to height panel
        rowgap = 0.38  # room for the tick labels of the height panel
        ytop = Hf - 0.12
        fig = plt.figure(figsize=(Wf, Hf))
        for i, (kind, lam, lab, _) in enumerate(ROWS):
            ytr = ytop - i * (hax + gp + hh + rowgap) - hax
            ax = fig.add_axes([left / Wf, ytr / Hf, wax / Wf, hax / Hf])
            yh = ytr - gp - hh
            hx = fig.add_axes([left / Wf, yh / Hf, wax / Wf, hh / Hf], sharex=ax)
            draw_track(ax, data[kind], hax=hx)
            ax.text(0.008, 0.965, lab, transform=ax.transAxes, ha='left', va='top', zorder=10,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.5))
            ax.set_ylabel('$y/r$')
            hx.set_ylabel(r'height $h/h_{\max}$')
            if i == len(ROWS) - 1:
                hx.set_xlabel(r'$x/r$ (goal and wind direction $\rightarrow$)')
        fig.legend(handles=track_handles(street=True), loc='lower center', ncol=4, handlelength=1.8,
                   columnspacing=1.4, handletextpad=0.5, bbox_to_anchor=(0.5, 0.0))
        save(fig, 'choice_tracks')
    for kind, name, ttl in (('poisson', 'choice_tracks_slide_poisson', 'random thermals'),
                            ('street', 'choice_tracks_slide_streets', 'unknown streets'),
                            ('snap', 'choice_tracks_slide_known', 'known street: solo and company identical')):
        with plt.rc_context(SLIDE):
            Wf, Hf = SLIDE_SIZE
            left, wax = 1.35, 10.5
            hax = wax * 2 * YWIN / 60.0
            hh = 0.42 * hax
            ybot = 1.62  # bottom of the height panel: room for tick labels, x label and the 2-row legend
            fig = plt.figure(figsize=SLIDE_SIZE)
            hx = fig.add_axes([left / Wf, ybot / Hf, wax / Wf, hh / Hf])
            ax = fig.add_axes([left / Wf, (ybot + hh + 0.12) / Hf, wax / Wf, hax / Hf], sharex=hx)
            d = data[kind]
            draw_track(ax, d, big=True, hax=hx)
            ax.set_title(ttl, loc='left', fontsize=20, pad=6)
            hx.set_xlabel(r'$x/r$ (goal and wind direction $\rightarrow$)', labelpad=2)
            ax.set_ylabel('$y/r$'); hx.set_ylabel('height\n$h/h_{\\max}$')
            h = track_handles(True, street=False, ring=bool(d['climbed']))
            fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=1.6,
                       handletextpad=0.5)
            fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=0.05); plt.close(fig)  # tight: larger on the slide


# ------------------------------------------------------------------ one decision step by step (slide)
def step_facts(kind='poisson', lam=2.5):
    """The recorded example of the tracks slide: the first social learning of the focal glider that turns it
    toward the thermal a companion climbs in. rec[k] is the state after step k (time k dt), so the state at
    which the glider senses and decides in step k is rec[k - 1]."""
    seed, j = pick_poisson_example(lam)
    f, y0, p = build(kind, seed, lam)
    r0, r1, soc = [], [], []
    simulate(f, y0, p, 0.0, False, rec=r0)
    simulate(f, y0, p, 0.0, True, rec=r1, rec_soc=soc)
    tx, ty, valid = f[:3]
    dt = p['dt']
    pos = lambda r, i, k: (float(r[k][0][i]), float(r[k][1][i]))
    ev = None
    for (t, jj, ii, kk) in soc:
        if jj != j:
            continue
        k = int(round(t / dt))
        a, b = pos(r1, j, k - 1), pos(r1, j, k)
        v = np.array(b) - np.array(a)
        w = np.array([tx[0, kk], ty[0, kk]]) - np.array(a)
        if r1[k - 1][2][j] == 1 and np.linalg.norm(v) > 0 and abs(v[1]) > 1e-6 \
                and v @ w / (np.linalg.norm(v) * np.linalg.norm(w)) > 0.999:   # this step turns it toward the thermal
            ev = (t, k, ii, kk)
            break
    t, k, comp, th = ev
    kfirst = int(np.nonzero([q[2][j] > 0 for q in r1])[0][0])
    k1 = min(kfirst + 6, k - 2)   # before the event: gliding with nothing known (here the glide has just started)
    k3 = next(q for q in range(k, len(r1)) if r1[q][2][j] == 2)   # first step of the climb at the thermal
    dist = np.hypot(*(np.array(pos(r1, j, k - 1)) - np.array(pos(r1, comp, k - 1))))
    return dict(seed=seed, j=j, p=p, f=f, y0=y0, r0=r0, r1=r1, t=t, k=k, comp=comp, th=th,
                dist=dist, kfirst=kfirst, ks=(k1, k - 1, k3))


def fig_choice_step():
    S = step_facts()
    j, p, r0, r1, f = S['j'], S['p'], S['r0'], S['r1'], S['f']
    tx, ty, valid = f[:3]
    r, R, hm, dt = p['r'], p['R'], p['hmax'], p['dt']
    th = (tx[0, S['th']], ty[0, S['th']])
    x0e, y0e = r1[S['ks'][1]][0][j], r1[S['ks'][1]][1][j]   # window around the event
    XL, YL = (x0e - 3.85, x0e + 9.15), (y0e - 5.3, y0e + 5.1)
    S1, S2, S3 = S['ks']
    # a straight glide up to the event, with no thermal within own sight along it
    seg = [(r1[q][0][j], r1[q][1][j]) for q in range(S['kfirst'], S['k'])]
    assert np.allclose([y for _, y in seg], seg[0][1])
    assert not any(np.hypot(tx[0][valid[0]] - x, ty[0][valid[0]] - y).min() <= r for x, y in seg)
    fx = lambda q: (float(r1[q][0][j]), float(r1[q][1][j]), float(r1[q][3][j]) / hm)
    print(f"choice_step seed={S['seed']} glider={j + 1} event t={S['t']} (step {S['k']}), companion={S['comp'] + 1}, "
          f"thermal idx={S['th']} at ({th[0]:.2f}, {th[1]:.2f}), distance to companion={S['dist']:.2f}")
    for nm, q in zip(('1', '2 (sensing)', '3'), S['ks']):
        x, y, hh = fx(q)
        print(f'choice_step panel {nm}: t={q * dt}, focal ({x:.2f}, {y:.2f}), h/hmax={hh:.3f}')
    print('choice_step solo at event:', (float(r0[S2][0][j]), float(r0[S2][1][j])), 'final x', float(r0[-1][0][j]),
          'state', int(r0[-1][2][j]))
    with plt.rc_context(SLIDE):
        Wf, Hf = SLIDE_SIZE
        w = 4.02; gap = 0.2; left = (Wf - 3 * w - 2 * gap) / 2
        h = w * (YL[1] - YL[0]) / (XL[1] - XL[0])
        ybot = 1.3
        fig = plt.figure(figsize=SLIDE_SIZE)
        axs = [fig.add_axes([(left + i * (w + gap)) / Wf, ybot / Hf, w / Wf, h / Hf]) for i in range(3)]
        titles = ['1 · glide: nothing known ahead →\nstraight downwind',
                  '2 · a companion climbs within $R$ →\nits thermal is known → choose again',
                  '3 · thermal reached → climb to\n$h_{\\max}$ → choose again']
        mask = valid[0]
        for ax, q, ttl in zip(axs, S['ks'], titles):
            ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect('equal', adjustable='box')
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color('#cccccc'); sp.set_linewidth(1.2)
            ax.set_title(ttl, fontsize=15, loc='left', pad=6)
            ax.scatter(tx[0][mask], ty[0][mask], s=130, facecolor=GOLD, edgecolor=GOLD_EDGE, lw=1.0, zorder=2)
            X = [0.0] + [float(r1[i][0][j]) for i in range(S['kfirst'], q + 1)]
            Y = [float(S['y0'][0, j])] + [float(r1[i][1][j]) for i in range(S['kfirst'], q + 1)]
            ax.plot(X, Y, color=ORANGE, lw=3.2, zorder=4, solid_capstyle='round')
            ax.scatter([0], [S['y0'][0, j]], s=70, color='k', zorder=8)
            fxq, fyq, hq = fx(q)
            for i in range(p['N']):   # companions that have started
                if i == j or r1[q][2][i] == 0:
                    continue
                cx, cy = float(r1[q][0][i]), float(r1[q][1][i])
                ax.scatter([cx], [cy], s=150, color='#8a8a8a', zorder=5, edgecolor='white', lw=1.0)
                if r1[q][2][i] == 2 and ax is not axs[0]:
                    ax.annotate('', xy=(cx, cy + 1.45), xytext=(cx, cy + 0.35), zorder=7,
                                arrowprops=dict(arrowstyle='-|>', color='#555555', lw=2.4, mutation_scale=20))
            ax.scatter([fxq], [fyq], s=240, color=ORANGE, zorder=9, edgecolor='white', lw=1.2)
            ax.text(0.5, -0.045, f'$h$ = {hq:.2f} $h_{{\\max}}$', transform=ax.transAxes, ha='center', va='top',
                    fontsize=19, fontweight='bold', color=INK)
        # panel 1: own sight, straight downwind
        ax = axs[0]
        x1, y1, _ = fx(S1)
        ax.add_patch(plt.Circle((x1, y1), r, fill=False, ls='--', lw=2.2, color=ORANGE, zorder=6))
        ax.annotate('', xy=(x1 + 3.6, y1), xytext=(x1 + 1.25, y1), zorder=7,
                    arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=3.2, mutation_scale=26))
        ax.text(x1 + 0.3, y1 - 1.7, 'own sight $r$', color=ORANGE, ha='center', va='top', fontsize=16)
        # panel 2: social sight, new target, solo run
        ax = axs[1]
        x2, y2, _ = fx(S2)
        # social sight R as a filled orange disc (like the own-sight circle): the glider is aware of what lies in it
        ax.add_patch(plt.Circle((x2, y2), R, facecolor=ORANGE, alpha=0.07, edgecolor='none', zorder=0))
        ax.add_patch(plt.Circle((x2, y2), R, fill=False, ls='-', lw=2.2, color=ORANGE, alpha=0.75, zorder=1))
        ax.add_patch(plt.Circle((x2, y2), r, fill=False, ls='--', lw=2.0, color=ORANGE, zorder=6))
        ax.text(XL[1] - 0.2, YL[0] + 0.55, 'social sight $R$', color=ORANGE, ha='right', va='center', fontsize=16,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.0), zorder=3)
        ax.scatter([th[0]], [th[1]], s=520, facecolor='none', edgecolor=ORANGE, lw=3.2, zorder=6)
        ax.annotate('', xy=(th[0] - 0.12, th[1] - 0.62), xytext=(x2 + 0.13, y2 + 0.33), zorder=8,
                    arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=3.4, mutation_scale=28, shrinkA=0, shrinkB=0))
        ax.text(x2 + 1.2, (y2 + th[1]) / 2 + 0.7, 'new target', color=ORANGE, ha='right', va='center', fontsize=16,
                fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.0), zorder=9)
        # the same glider in the solo run: it sees nothing and keeps its heading until it lands
        sx = [float(r0[q][0][j]) for q in range(S['kfirst'], len(r0))]
        sy = [float(r0[q][1][j]) for q in range(S['kfirst'], len(r0))]
        ax.plot([0.0] + sx, [float(S['y0'][0, j])] + sy, color=BLUE, lw=7, alpha=0.4, zorder=3, solid_capstyle='round')
        ax.scatter([float(r0[S2][0][j])], [float(r0[S2][1][j])], s=520, color=BLUE, zorder=8, edgecolor='white', lw=1.2)
        if r0[-1][2][j] == 4:
            ax.plot(sx[-1], sy[-1], 'x', color=BLUE, ms=14, mew=4.0, zorder=6)
        ax.text(x2 + 0.6, y2 - 2.3, 'solo: sees nothing,\nglides on', color=BLUE, ha='left', va='top', fontsize=16,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.0),
                zorder=9)
        # panel 3: the climb
        ax = axs[2]
        x3, y3, _ = fx(S3)
        ax.scatter([x3], [y3], s=520, facecolor='none', edgecolor=ORANGE, lw=3.2, zorder=6)
        ax.annotate('', xy=(x3, y3 + 1.75), xytext=(x3, y3 + 0.5), zorder=8,
                    arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=3.0, mutation_scale=22))
        ax.text(x3 + 0.75, y3 + 1.1, 'climb', color=ORANGE, ha='left', va='center', fontsize=16,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.0), zorder=9)
        fig.savefig(OUT / 'choice_step_slide.pdf', bbox_inches='tight', pad_inches=0.05); plt.close(fig)  # tight: no blank margin on the slide


# ------------------------------------------------------------------ map
def phase_arrays():
    d, sp = J('phase'), J('phase_sparse')  # phase: lambda/r 1.5-5; phase_sparse: same W, lambda/r 6-15 (rare thermals)
    assert d['Ws'] == sp['Ws']
    Ws, Ls, pts = d['Ws'], d['lams'] + sp['lams'], d['points'] + sp['points']
    at = lambda W, l: next(p for p in pts if p['Wr'] == W and p['lamr'] == l)
    M = lambda f: np.array([[f(at(W, l)) for l in Ls] for W in Ws], float)
    return Ws, Ls, M, at


def outlined(c='w', w=2.0, ow=3.6):
    return [pe.Stroke(linewidth=ow, foreground='k'), pe.Normal()]


def n_own(lam, ell=P0['hmax'] * P0['V'] / P0['s'], r=P0['r']):
    """thermals in own sight per glide, 2 r ell / lambda^2, glide range ell = hmax V / s = 10 r"""
    return 2 * r * ell / lam ** 2


def fig_choice_map():
    Ws, Ls, M, at = phase_arrays()
    D = M(lambda p: p['dlog'][0]); E = M(lambda p: p['dlog'][1]); Ds = M(lambda p: -p['logoff'])  # solo shortfall D_solo: the gain cannot exceed it
    nW, nL = D.shape
    nodet = np.abs(D) <= Z95 * E  # <=: a cell where nobody arrives (D = SE = 0) is also 'no detectable gain'
    print('n_own per column:', [round(n_own(l), 2) for l in Ls])

    def draw(ax, big):
        im = ax.pcolormesh(np.arange(nL + 1) - .5, np.arange(nW + 1) - .5, D, cmap='cividis', shading='flat')
        if not big:
            for i in range(nW):
                for j in range(nL):
                    ax.text(j, i, f'{D[i, j] + 0.0:.2f}'.replace('-0.00', '0.00'), ha='center', va='center', fontsize=8,
                            color='w' if D[i, j] < 0.55 * np.nanmax(D) else 'k', zorder=6,
                            path_effects=[pe.withStroke(linewidth=3.0, foreground=im.cmap(im.norm(D[i, j])))])
        ii, jj = np.nonzero(nodet)
        ax.scatter(jj + (0.0 if big else 0.30), ii - (0.0 if big else 0.28), s=60 if big else 11, marker='o',
                   facecolor='#d8d8d8', edgecolor='k', lw=1.4 if big else 0.5, zorder=5)
        ax.contour(np.arange(nL), np.arange(nW), Ds, levels=[0.1], colors='w', linewidths=4.5 if big else 1.6,
                   zorder=4).set_path_effects(outlined())
        ax.set_xticks(range(nL)); ax.set_xticklabels([f'{l:g}' for l in Ls])
        ax.set_yticks(range(nW)); ax.set_yticklabels([f'{w:g}' if w < max(Ws) else r'$40\approx\infty$' for w in Ws])  # top row: walls never reached (solo sideways spread <= 1.7 r), same as open field
        ax.set_xlabel(r'thermal spacing $\lambda/r$'); ax.set_ylabel(r'corridor width $W/r$')
        ax.set_xlim(-.5, nL - .5); ax.set_ylim(-.5, nW - .5)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        top = ax.secondary_xaxis('top')
        top.set_xticks(range(nL)); top.set_xticklabels([f'{n_own(l):.1f}' if n_own(l) >= 1 else f'{n_own(l):.2f}' for l in Ls])
        top.tick_params(length=0)
        top.spines['top'].set_visible(False)
        top.set_xlabel(r'thermals in own sight per glide, $n_{\mathrm{own}}$', loc='right')
        return im

    def annotate(ax, big):
        f = fs(big, 8)
        lw = 2.2 if big else 0.8
        # W <= r: two bottom rows, bracket on the right edge
        xb = nL - .5 + 0.12
        ax.plot([xb, xb + .1, xb + .1, xb], [-.45, -.45, 1.45, 1.45], color=INK, lw=lw, clip_on=False)
        ax.text(xb + .2, 0.5, r'$W\leq r$:' + '\n' + 'one route', fontsize=f, va='center', ha='left', color=INK,
                clip_on=False)

    def handles(big):
        return [Line2D([], [], marker='o', ls='', mfc='#d8d8d8', mec='k', mew=1.4 if big else .5, ms=10 if big else 4,
                       label='no detectable gain'),
                Line2D([], [], color='w', lw=4 if big else 1.8,
                       path_effects=[pe.withStroke(linewidth=7 if big else 3.2, foreground='k')])]

    with plt.rc_context(PAPER):
        fig = plt.figure(figsize=(7.0, 3.7))
        ax = fig.add_axes([0.115, 0.2, 0.62, 0.58]); cax = fig.add_axes([0.86, 0.2, 0.018, 0.58])
        im = draw(ax, False); annotate(ax, False)
        cb = fig.colorbar(im, cax=cax); cb.set_label(r'$\Delta$', rotation=0, labelpad=7); cb.outline.set_visible(False)
        cb.ax.tick_params(direction='out')
        fig.legend(handles=handles(False), labels=[r"gain not distinguishable from 0 (95\%)", r"$D_{\rm solo}=0.1$: left of it, $\Delta<0.1$"], loc='lower left',
                   ncol=2, bbox_to_anchor=(0.07, -0.01), columnspacing=2, handlelength=2.2,
                   handler_map={tuple: HandlerTuple(ndivide=None)})
        save(fig, 'choice_map')
    with plt.rc_context(SLIDE):
        fig = plt.figure(figsize=SLIDE_SIZE)
        ax = fig.add_axes([0.12, 0.22, 0.615, 0.52]); cax = fig.add_axes([0.86, 0.22, 0.02, 0.52])
        im = draw(ax, True); annotate(ax, True)
        cb = fig.colorbar(im, cax=cax); cb.set_label(r'$\Delta$', rotation=0, labelpad=12); cb.outline.set_visible(False)
        fig.legend(handles=handles(True), labels=["gain not distinguishable from 0 (95%)", r"$D_\mathrm{solo}=0.1$: left of it, $\Delta<0.1$"], loc='lower left',
                   ncol=2, bbox_to_anchor=(0.06, -0.01), columnspacing=2.5, handlelength=2.2,
                   handler_map={tuple: HandlerTuple(ndivide=None)})
        save(fig, 'choice_map_slide')


def fig_si_speed_map():
    Ws, Ls, M, at = phase_arrays()
    # paired change: same gliders arriving with and without company; cells with fewer than MIN_PAIRS pairs stay blank
    Z = M(lambda p: p['dspeed_paired'][0] if p['n_pairs'] >= MIN_PAIRS and np.isfinite(p['dspeed_paired'][0]) else np.nan)
    nW, nL = Z.shape
    with plt.rc_context(PAPER):
        fig = plt.figure(figsize=(7.0, 3.3))
        ax = fig.add_axes([0.115, 0.18, 0.74, 0.78]); cax = fig.add_axes([0.9, 0.18, 0.018, 0.78])
        Zm = np.ma.masked_invalid(Z)
        im = ax.pcolormesh(np.arange(nL + 1) - .5, np.arange(nW + 1) - .5, Zm, cmap='cividis', shading='flat')
        ax.set_facecolor('#f2f2f2')
        for i in range(nW):
            for j in range(nL):
                if not np.isnan(Z[i, j]):
                    ax.text(j, i, f'{Z[i, j]:.1f}', ha='center', va='center', fontsize=8,
                            color='w' if Z[i, j] < 0.55 * np.nanmax(Z) else 'k')
        ax.set_xticks(range(nL)); ax.set_xticklabels([f'{l:g}' for l in Ls])
        ax.set_yticks(range(nW)); ax.set_yticklabels([f'{w:g}' if w < max(Ws) else r'$40\approx\infty$' for w in Ws])  # top row: walls never reached (solo sideways spread <= 1.7 r), same as open field
        ax.set_xlabel(r'thermal spacing $\lambda/r$'); ax.set_ylabel(r'corridor width $W/r$'); ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, cax=cax); cb.outline.set_visible(False); cb.ax.tick_params(direction='out')
        cb.set_label(r'paired change of ground speed ($\%$)')
        save(fig, 'si_speed_map')


def fig_si_route_land():
    """Share of gliders whose route (lateral position at x* = 20 r) and whose landing point differ between the runs
    with and without company, over the corridor sweep (a) and the density sweep (b)."""
    R = J('results')['points']
    cor = sorted([p for p in R if p['kind'] == 'corridor' and p['tag'] == 'matched'], key=lambda p: p['W'])
    den = sorted([p for p in R if p['kind'] == 'density'], key=lambda p: p['lam'])
    with plt.rc_context(PAPER):
        fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
        for ax, pts, key, xlab, ticks, tag in [
                (axs[0], cor, 'W', r'corridor width $W/r$', [0.5, 1, 2, 4, 8, 16, 32], '(a)'),
                (axs[1], den, 'lam', r'thermal spacing $\lambda/r$', [1.5, 2, 3, 4, 5], '(b)')]:
            x = [p[key] for p in pts]
            ax.plot(x, [100 * p['route_changed'] for p in pts], color=BLUE, marker='o', ls='-', label='route changes')
            ax.plot(x, [100 * p['land_changed'] for p in pts], color=ORANGE, marker='s', ls='--', label='landing changes')
            ax.set_xscale('log'); ax.minorticks_off()
            ax.set_xticks(ticks); ax.set_xticklabels([f'{t:g}' for t in ticks])
            ax.set_xlim(min(ticks) / 1.2, max(ticks) * 1.2)
            ax.set_xlabel(xlab)
            plabel(ax, tag, fontsize=8)
        axs[0].set_ylabel(r'share of gliders ($\%$)'); axs[0].set_ylim(-3, 103)
        axs[0].legend(loc='lower right', handlelength=1.8, borderaxespad=0.2)
        fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.2, wspace=0.08)
        save(fig, 'si_route_land')


# ------------------------------------------------------------------ freedom
def fig_choice_freedom():
    P = J('results')['points']
    sel = lambda kind, tag: sorted([p for p in P if p['kind'] == kind and p['tag'] == tag], key=lambda p: (p['W'], p['u']))
    cor, wr, wm = sel('corridor', 'matched'), sel('wind', 'raw'), sel('wind', 'matched')
    # wide extension (corridor_wide.json: raw, lambda 2.5, B 400); at lambda 2.5 raw = matched for W >= 2, so one curve
    wide = sorted(J('corridor_wide')['points'], key=lambda p: p['W'])
    cor = sorted(cor + wide, key=lambda p: p['W'])
    plat, _ = corridor_plateau(P, wide)

    def walls(ax, big):
        x = [p['W'] for p in cor]
        ax.axvspan(0.4, 1.0, color='#e6e6e6', lw=0, zorder=0)
        ax.hlines(plat, 0.4, 180, color=GREY, lw=1.4 if big else 0.6, ls='--', zorder=1)
        ax.text(1.1, plat + 0.004, 'plateau', fontsize=fs(big, 7), color=GREY, ha='left', va='bottom')
        eb(ax, x, cor, big, color=ORANGE, zorder=3)
        if not big:
            for p in cor:
                ax.annotate(f"{p['frac_off']:.2f}", (p['W'], p['dlog'][0] - err(p)), textcoords='offset points',
                            xytext=(0, -6.5), ha='center', va='top', fontsize=7, color=GREY)
        ax.text(0.64, 0.19, 'sight\nspans the\ncorridor' if not big else 'sight spans\nthe corridor', fontsize=fs(big, 7.5),
                color='#555555', ha='center', va='top')
        ax.axhline(0, color=INK, lw=1.2 if big else 0.5, zorder=1)
        ax.set_xscale('log'); ax.set_xlim(0.4, 180)
        ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32, 64, 128]); ax.set_xticklabels(['0.5', '1', '2', '4', '8', '16', '32', '64', '128'])
        ax.minorticks_off()
        ax.set_xlabel(r'corridor width $W/r$'); ax.set_ylim(-0.045, 0.2)

    def wind(ax, big):
        dx = 0.014
        eb(ax, [p['u'] - dx for p in wr], wr, big, color=ORANGE, marker='s', mfc='white', mew=2.2 if big else 0.9,
           ls='--', zorder=3)
        eb(ax, [p['u'] + dx for p in wm], wm, big, color=ORANGE, marker='s', zorder=3)
        for p in wr:
            ax.annotate(f"{p['frac_off']:.2f}", (p['u'] - dx, p['dlog'][0]), textcoords='offset points',
                        xytext=(-5, -4) if not big else (-12, -8), ha='right', va='top', fontsize=fs(big, 7), color=GREY)
        ax.text(0.40, 0.155, r'solo arrival held at $\approx 0.4$', fontsize=fs(big, 8), color=INK, ha='center',
                va='bottom')
        ax.text(0.66, 0.038, 'same thermals', fontsize=fs(big, 8), color=INK, ha='center', va='bottom')
        ax.axhline(0, color=INK, lw=1.2 if big else 0.5, zorder=1)
        ax.set_xlim(-0.13, 0.87); ax.set_ylim(-0.045, 0.2)
        ax.set_xlabel(r'wind speed $u/V$')

    ylab = r'gain $\Delta$'
    with plt.rc_context(PAPER):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
        walls(a, False); wind(b, False)
        a.set_ylabel(ylab)
        plabel(a, '(a)', 'walls'); plabel(b, '(b)', 'wind')
        a.text(0.99, 0.985, 'grey numbers: solo arrival', transform=a.transAxes, ha='right', va='top', fontsize=7,
               color=GREY)
        b.tick_params(labelleft=False)
        fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.17, wspace=0.06)
        save(fig, 'choice_freedom')
    with plt.rc_context(SLIDE):
        fig, ax = plt.subplots(figsize=SLIDE_SIZE)
        walls(ax, True); ax.set_ylabel(ylab)
        fig.subplots_adjust(left=0.1, right=0.985, top=0.96, bottom=0.15)
        save(fig, 'choice_freedom_slide_walls')
        fig, ax = plt.subplots(figsize=SLIDE_SIZE)
        wind(ax, True); ax.set_ylabel(ylab)
        ax.text(0.01, 0.03, 'grey numbers: solo arrival', transform=ax.transAxes, fontsize=16, color=GREY)
        fig.subplots_adjust(left=0.1, right=0.985, top=0.96, bottom=0.15)
        save(fig, 'choice_freedom_slide_wind')


# ------------------------------------------------------------------ streets
SFS = [0, 0.05, 0.1, 0.2, 0.4, 2]
SF_LAB = ['0', '0.05', '0.1', '0.2', '0.4', 'iso']
SOFF = {3: -0.07, 6: 0.0, 12: 0.07}


def blur_panel(ax, u, big, below=True):
    P = J('streets')['points']
    xs = np.arange(len(SFS))
    pois = next(p for p in P if p['kind'] == 'poisson_big' and p['u'] == u)
    m, e = pois['dlog'][0], err(pois)
    ax.axhspan(m - e, m + e, color='#dcdcdc', lw=0, zorder=0)
    ax.axhline(m, color=RANDOM_GREY, lw=1.5 if big else 0.7, zorder=1)
    for S in (3, 6, 12):
        pts = [next(p for p in P if p['kind'] == 'street' and p['S'] == S and p['sigma_over_S'] == sf and p['u'] == u)
               for sf in SFS]
        st = STREET[S]
        eb(ax, xs + SOFF[S], pts, big, color=st['color'], marker=st['marker'], ls=st['ls'], zorder=3)
        up = S != 12 or not below  # S = 12 r is labelled below its first point when `below`
        ax.annotate(f'$S={S}\\,r$', (SOFF[S], pts[0]['dlog'][0] + (err(pts[0]) if up else -err(pts[0]))),
                    textcoords='offset points', xytext=(0, (6 if big else 2.5) * (1 if up else -1)), ha='center',
                    va='bottom' if up else 'top', fontsize=fs(big, 8), color=INK)
    ax.text(-0.5, m + (-e - 0.01 if below else e + 0.01), 'random thermals', fontsize=fs(big, 8), color='#555555',
            ha='left', va='top' if below else 'bottom')
    ax.axhline(0, color=INK, lw=1.2 if big else 0.5, zorder=1)
    ax.set_xticks(xs); ax.set_xticklabels(SF_LAB)
    ax.set_xlabel(r'street blur $\sigma/S$')
    ax.set_xlim(-1.15 if not big else -1.1, len(SFS) - 0.6)
    return m, e


def fig_choice_streets():
    pts = J('streets_matched')['points']
    VARS = [('ref', 'unknown streets', ORANGE, 'o', -0.2), ('snap', 'start on a street', TEAL, 's', 0.0),
            ('vis', 'streets visible', INK, 'D', 0.2)]
    SF3 = (0.0, 0.1, 0.4)
    get = lambda v, S, sf: next(p for p in pts if p['var'] == v and p['S'] == S and abs(p['sigma_over_S'] - sf) < 1e-9)

    def known(ax, S, big):
        x = np.arange(3)
        for v, lab, col, mk, off in VARS:
            d = [get(v, S, sf) for sf in SF3]
            eb(ax, x + off, d, big, color=col, marker=mk, ls='', mfc=col if v != 'vis' else 'white',
               mew=2.2 if big else 0.9, label=lab, zorder=3)
        ax.axhline(0, color=INK, lw=1.2 if big else 0.5, zorder=1)
        ax.set_xticks(x); ax.set_xticklabels([f'{s:g}' for s in SF3])
        ax.set_xlim(-0.55, 2.55); ax.set_xlabel(r'street blur $\sigma/S$')

    ylab = r'gain $\Delta$'
    with plt.rc_context(PAPER):
        fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9), sharey=True, gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
        a, b, c = axs
        blur_panel(a, 0.0, False)
        a.set_ylabel(ylab)
        a.set_ylim(-0.04, 0.72)
        plabel(a, '(a)', 'unknown streets')
        known(b, 6, False); known(c, 3, False)
        plabel(b, '(b)', '$S=6\\,r$'); plabel(c, '(c)', '$S=3\\,r$')
        for q in (b, c):
            q.tick_params(labelleft=False)
        fig.subplots_adjust(left=0.075, right=0.99, top=0.9, bottom=0.29, wspace=0.07)
        h, lab = b.get_legend_handles_labels()
        pb, pc = b.get_position(), c.get_position()
        fig.legend(h, lab, loc='lower center', ncol=3, bbox_to_anchor=((pb.x0 + pc.x1) / 2, 0.0), columnspacing=1.2,
                   handletextpad=0.3)
        fig.text((pb.x0 + pc.x1) / 2, 0.095, r'(b), (c): thermal spacing set so that solo arrival $\approx 0.4$',
                 ha='center', va='bottom', fontsize=7, color=GREY)
        save(fig, 'choice_streets')
    with plt.rc_context(SLIDE):
        fig, ax = plt.subplots(figsize=SLIDE_SIZE)
        blur_panel(ax, 0.0, True)
        ax.set_ylabel(ylab); ax.set_ylim(-0.04, 0.72)
        fig.subplots_adjust(left=0.1, right=0.985, top=0.66, bottom=0.16)
        blur_examples(fig, ax)
        save(fig, 'choice_streets_slide_blur')
        fig, axs = plt.subplots(1, 2, figsize=SLIDE_SIZE, sharey=True)
        for q, S in zip(axs, (6, 3)):
            known(q, S, True)
            q.text(0.97, 0.97, f'$S={S}\\,r$', transform=q.transAxes, ha='right', va='top', fontsize=18)
        axs[0].set_ylabel(ylab); axs[1].tick_params(labelleft=False)
        axs[0].set_ylim(-0.04, 0.7)
        h, lab = axs[0].get_legend_handles_labels()
        fig.legend(h, lab, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=1.5)
        fig.subplots_adjust(left=0.1, right=0.985, top=0.96, bottom=0.26, wspace=0.08)
        save(fig, 'choice_streets_slide_known')


def blur_examples(fig, ax, S=6.0, lam=2.5, seed=3):
    """Illustration only (not a simulation output): one small field per x tick of the blur panel, showing what the
    street blur sigma/S means. Thermals on lines y = kS, Poisson along each line with the density of random thermals
    at spacing lam, each shifted sideways by a Gaussian of std sigma; 'iso' = uniform random thermals, same density."""
    rng = np.random.default_rng(seed)
    rho = lam ** -2; Lx, Ly = 12.0, 1.25 * S
    fig.canvas.draw()
    pos = ax.get_position(); x0, x1 = ax.get_xlim()
    w = 0.115
    for i, sf in enumerate(SFS):
        xc = pos.x0 + (i - x0) / (x1 - x0) * pos.width
        a = fig.add_axes([xc - w / 2, pos.y1 + 0.03, w, 0.2])
        if sf >= 2:
            n = rng.poisson(rho * Lx * 2 * Ly)
            tx, ty = rng.uniform(0, Lx, n), rng.uniform(-Ly, Ly, n)
        else:
            tx, ty = [], []
            for k in (-1, 0, 1):
                n = rng.poisson(rho * S * Lx)
                tx.append(rng.uniform(0, Lx, n)); ty.append(k * S + sf * S * rng.standard_normal(n))
                a.axhline(k * S, color='#8f8f8f', lw=1, ls=':', zorder=0)
            tx, ty = np.concatenate(tx), np.concatenate(ty)
        a.scatter(tx, ty, s=26, facecolor=GOLD, edgecolor=GOLD_EDGE, lw=0.6, zorder=2)
        a.set_xlim(0, Lx); a.set_ylim(-Ly, Ly); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(True); s.set_color('#bbbbbb')
    fig.text(pos.x0, pos.y1 + 0.245, r'examples ($S=6\,r$): thermals (dots) scattered sideways by $\sigma$ around street lines (dotted)',
             ha='left', va='bottom', fontsize=15, color=GREY)


# ------------------------------------------------------------------ threshold
def fig_choice_threshold():
    pts = J('threshold')['points']
    stagger = P0['stagger']
    V = P0['V']

    def draw(ax, big):
        ax.set_xscale('log')
        series = [('poisson', None, dict(color=RANDOM_GREY, marker='o', ls='-'), 'random\nthermals')]
        series += [('street', S, STREET[S], f'$S={S}\\,r$') for S in (3, 6, 12)]
        for kind, S, st, lab in series:
            p = sorted([q for q in pts if q['kind'] == kind and q['S'] == S], key=lambda q: q['Rr'])
            x = [q['Rr'] for q in p]
            eb(ax, x, p, big, color=st['color'], marker=st['marker'], ls=st['ls'], zorder=3)
            ax.annotate(lab, (x[-1], p[-1]['dlog'][0]), textcoords='offset points', xytext=(fs(big, 4) * (1.8 if big else 1), 0),
                        ha='left', va='center', fontsize=fs(big, 8), color=INK, annotation_clip=False,
                        linespacing=0.95)
        ax.axhline(0, color=INK, lw=1.2 if big else 0.5, zorder=1)
        Rg = V * stagger
        for xv, lab in ((1.0, r'$R=r$' + '\nown sight'), (Rg, r'$R=V\tau$' + '\nglider ahead')):
            ax.axvline(xv, color='#555555', lw=2 if big else 0.7, ls=(0, (1, 2.2)) if not big else (0, (1, 1.5)), zorder=1)
            ax.text(xv * 1.05, 0.835, lab, fontsize=fs(big, 7.5), color='#444444', ha='left', va='top', linespacing=0.95)
        ax.set_xlim(0.9, 12.5); ax.set_ylim(-0.03, 0.84)
        ax.set_xticks([1, 2, 3, 6, 12]); ax.set_xticklabels(['1', '2', '3', '6', '12'])
        ax.minorticks_off()
        ax.set_xlabel(r'social sight $R/r$'); ax.set_ylabel(r'gain $\Delta$')

    with plt.rc_context(PAPER):
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        draw(ax, False)
        fig.subplots_adjust(left=0.17, right=0.82, top=0.97, bottom=0.17)
        save(fig, 'choice_threshold')
    with plt.rc_context(SLIDE):
        fig, ax = plt.subplots(figsize=SLIDE_SIZE)
        draw(ax, True)
        fig.subplots_adjust(left=0.09, right=0.84, top=0.97, bottom=0.15)
        save(fig, 'choice_threshold_slide')


def fig_si_streets_wind():
    with plt.rc_context(PAPER):
        fig, ax = plt.subplots(figsize=(3.4, 2.7))
        blur_panel(ax, 0.4, False, below=False)
        ax.set_ylabel(r'gain $\Delta$')
        ax.set_ylim(-0.03, 0.55)
        fig.subplots_adjust(left=0.16, right=0.985, top=0.97, bottom=0.18)
        save(fig, 'si_streets_wind')


def fig_si_F_fails():
    R = J('results')['points']; St = J('streets')['points']; Sm = J('streets_matched')['points']
    fam = [  # random-thermal families in greys, street families as in choice_streets
        ('corridor (matched)', [p for p in R if p['kind'] == 'corridor' and p['tag'] == 'matched'], '#4a4a4a', 'o', True),
        ('wind (raw and matched)', [p for p in R if p['kind'] == 'wind'], '#8c8c8c', 's', True),
        ('thermal density', [p for p in R if p['kind'] == 'density'], '#b4b4b4', 'v', True),
        ('unknown streets', [p for p in St if p['kind'] == 'street' and p['u'] == 0.0] +
         [p for p in Sm if p['var'] == 'ref'], ORANGE, 'o', True),
        ('start on a street', [p for p in Sm if p['var'] == 'snap'], TEAL, 's', True),
        ('streets visible', [p for p in Sm if p['var'] == 'vis'], INK, 'D', False),
    ]
    with plt.rc_context(PAPER):
        fig, ax = plt.subplots(figsize=(3.4, 3.1))
        for lab, pts, col, mk, fill in fam:
            ax.errorbar([p['F'] for p in pts], [p['dlog'][0] for p in pts], [err(p) for p in pts], ls='', marker=mk,
                        ms=3.5, color=col, mfc=col if fill else 'white', mew=0.8, elinewidth=EW, capsize=1.5,
                        capthick=EW, label=lab, zorder=3 if col == ORANGE else 2)
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xlabel(r'solo lateral spread $F$')
        ax.set_ylabel(r'gain $\Delta$')
        ax.set_xlim(-0.05, 1.95); ax.set_ylim(-0.04, 0.8)
        ax.text(1.0, 0.5, 'largest $\\Delta$ (unknown\nstreets) at small $F$', fontsize=7.5, color='#555555',
                ha='left', va='top')
        ax.legend(loc='upper right', labelspacing=0.25, handletextpad=0.3, borderaxespad=0.1, fontsize=7.5)
        fig.subplots_adjust(left=0.15, right=0.985, top=0.97, bottom=0.14)
        save(fig, 'si_F_fails')


def fig_si_threshold_tau():
    """Deciding test: the switch-on in R moves with the stagger tau (distance to the glider ahead) and with the start
    spread y0. Four panels: (a, b) tau = 1.5, 3, 6 at y0 = 6; (c, d) y0 = 2, 6, 12 at tau = 3 (y0 = 6 from threshold.json
    is not mixed in: the tau = 3, y0 = 6 curve of threshold_tau.json is used, B = 200)."""
    pts = J('threshold_tau')['points']
    shades = ['#f4a36a', '#eb6834', '#8c2f0f']

    def get(tag, lay, key, val):
        return sorted([q for q in pts if q['tag'] == tag and q['layout'] == lay and q[key] == val], key=lambda q: q['R'])

    with plt.rc_context(PAPER):
        fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.2), sharey=True)
        panels = [('(a)', 'S6', 'tau', [1.5, 3.0, 6.0], r'streets $S=6\,r$', r'$\tau={}$'),
                  ('(b)', 'pois', 'tau', [1.5, 3.0, 6.0], 'random thermals', r'$\tau={}$'),
                  ('(c)', 'S6', 'ystart', [2.0, 6.0, 12.0], r'streets $S=6\,r$', r'$y_0={}\,r$'),
                  ('(d)', 'pois', 'ystart', [2.0, 6.0, 12.0], 'random thermals', r'$y_0={}\,r$')]
        for ax, (tg, lay, key, vals, head, fmt) in zip(axs, panels):
            for v, c in zip(vals, shades):
                p = get('tau', lay, 'tau', 3.0) if (key == 'ystart' and v == 6.0) else get(key, lay, key, v)
                x = [q['R'] for q in p]
                eb(ax, x, p, color=c, marker='o', ls='-', label=fmt.format(f'{v:g}'))
                if key == 'tau':
                    ax.axvline(P0['V'] * v, color=c, lw=0.7, ls=(0, (1, 2)), zorder=1)
            ax.axhline(0, color=INK, lw=0.5, zorder=1)
            ax.set_xscale('log'); ax.set_xticks([1, 2, 3, 6, 12]); ax.set_xticklabels(['1', '2', '3', '6', '12'])
            ax.minorticks_off(); ax.set_xlim(0.9, 13)
            ax.set_xlabel(r'social sight $R/r$')
            plabel(ax, tg, head, fontsize=8)
            ax.legend(frameon=False, fontsize=7, loc='upper left', handlelength=1.2, borderaxespad=0.2)
        axs[0].set_ylabel(r'gain $\Delta$'); axs[0].set_ylim(-0.03, 0.75)
        fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.2, wspace=0.12)
        save(fig, 'si_threshold_tau')


FIGS = {'choice_tracks': fig_choice_tracks, 'choice_map': fig_choice_map, 'choice_freedom': fig_choice_freedom,
        'choice_streets': fig_choice_streets, 'choice_threshold': fig_choice_threshold,
        'si_speed_map': fig_si_speed_map, 'si_route_land': fig_si_route_land, 'si_F_fails': fig_si_F_fails, 'si_streets_wind': fig_si_streets_wind,
        'si_threshold_tau': fig_si_threshold_tau, 'choice_step': fig_choice_step}

if __name__ == '__main__':
    name = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if name != 'all' and name not in FIGS:
        sys.exit(f'name must be one of {list(FIGS)} or all')
    for n in (FIGS if name == 'all' else [name]):
        FIGS[n]()
