"""Figures of the route-choice sketch: `python figures.py <name|all> [--run frozen]`.

Names: summary, phase, streets, streets_test, streets_matched, tracks.  The JSON comes from
out/<run>/ (default out/frozen, the frozen run) or, with `--run .`, from out/ (fresh sweeps);
the figures go to out/<name>.png.  Tables are printed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sim import P0, make_street_field, simulate

OUT = Path(__file__).parent / 'out'
BL, OR, GR = '#1f5fa8', '#d9731a', '#8a8a8a'


def load(run, name):
    """JSON of a sweep.  `results` (corridor + wind + density) is read whole in the frozen run and merged
    from the three files of a fresh run."""
    d = OUT / run
    if name == 'results':
        if (d / 'results.json').exists():
            return json.load(open(d / 'results.json'))
        parts = [json.load(open(d / f'{n}.json')) for n in ('corridor', 'wind', 'density')]
        return dict(params=parts[0]['params'], matched_lambda=parts[1]['matched_lambda'],
                    points=sum((p['points'] for p in parts), []))
    return json.load(open(d / f'{name}.json'))


def fig_summary(run):
    P = load(run, 'results')['points']
    sel = lambda kind, tag: sorted([p for p in P if p['kind'] == kind and p['tag'] == tag],
                                   key=lambda p: (p['W'], p['u'], p['lam']))
    cor, wr, wm, den = sel('corridor', 'matched'), sel('wind', 'raw'), sel('wind', 'matched'), sel('density', 'raw')

    def left(ax, key, xlabel):
        for pts, col, fill, lab, mk in [(cor, BL, True, 'corridor sweep W/r = 0.5 ... 32 (matched thermal supply)', 'o'),
                                        (wr, OR, False, 'wind sweep u/V = 0 ... 0.8, same thermal density', 's'),
                                        (wm, OR, True, 'wind sweep, density retuned to keep solo arrival 0.38', 's'),
                                        (den, GR, True, 'density sweep (for reference)', '.')]:
            x = [p[key] for p in pts]; y = [p['dlog'][0] for p in pts]; e = [p['dlog'][1] for p in pts]
            ax.errorbar(x, y, e, color=col, marker=mk, ms=7 if mk != '.' else 8, mfc=col if fill else 'white',
                        lw=1 if col != GR else 0.6, capsize=2, label=lab, alpha=1 if col != GR else .7)
        for p in cor:
            ax.annotate(f"W={p['W']:g}", (p[key], p['dlog'][0]), textcoords='offset points', xytext=(3, -11), fontsize=7, color=BL)
        for p in wm:
            ax.annotate(f"u={p['u']:g}", (p[key], p['dlog'][0]), textcoords='offset points', xytext=(-4, 7), fontsize=7, color=OR)
        ax.axhline(0, color='k', lw=.5)
        ax.set_xlabel(xlabel); ax.set_ylabel('Δ mean log(distance / L)  (social ON − OFF)')
        ax.set_ylim(-0.01, 0.30); ax.legend(fontsize=7, loc='upper left', frameon=False)

    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    left(a, 'F', 'route freedom F = mean |y(x*) − y_start| / r  at x* = 20 r   (solo, social OFF)')
    a.set_title('Δ against measured route freedom', fontsize=10)
    x = [p['lam'] for p in den]
    b.errorbar(x, [p['dlog'][0] for p in den], [p['dlog'][1] for p in den], color=BL, marker='o', capsize=2, label='Δ mean log distance')
    b.axhline(0, color='k', lw=.5)
    b.set_xlabel('thermal spacing λ / r   (wide strip, no wind)'); b.set_ylabel('Δ mean log(distance / L)', color=BL)
    b2 = b.twinx(); b2.plot(x, [p['frac_off'] for p in den], color=GR, ls='--', marker='s', ms=4, label='fraction arriving, solo')
    b2.set_ylabel('fraction arriving, social OFF', color=GR); b2.set_ylim(0, 1.05)
    b.set_title('company matters in a window of thermal density', fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / 'summary.png', dpi=140); plt.close(fig)

    fig, a = plt.subplots(figsize=(6.5, 4.8))
    left(a, 'F_ang', 'alternative freedom: rms ground-track angle of solo glides (rad)')
    fig.tight_layout(); fig.savefig(OUT / 'summary_Fang.png', dpi=140); plt.close(fig)


def fig_phase(run):
    d = load(run, 'phase'); Ws, Ls = d['Ws'], d['lams']
    at = lambda W, l: next(p for p in d['points'] if p['Wr'] == W and p['lamr'] == l)
    g = lambda key, i=None: np.array([[at(W, l)[key] if i is None else at(W, l)[key][i] for l in Ls] for W in Ws])
    D, E, Fo, Sp, SpE, F = g('dlog', 0), g('dlog', 1), g('frac_off'), g('dspeed', 0), g('dspeed', 1), g('F')
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, Z, ttl, lab in ((axs[0], D, 'Δ mean log distance', 'Δ mean log(distance / L)'),
                            (axs[1], Sp, 'Δ ground speed of arrivers', 'Δ speed (ON − OFF)')):
        im = ax.pcolormesh(np.arange(len(Ls) + 1) - .5, np.arange(len(Ws) + 1) - .5, Z, cmap='viridis', shading='flat')
        plt.colorbar(im, ax=ax, label=lab)
        for i in range(len(Ws)):
            for j in range(len(Ls)):
                ax.text(j, i, f'{Z[i, j]:.2f}', ha='center', va='center', fontsize=6.5, color='w' if Z[i, j] < Z.max() * .6 else 'k')
        cs = ax.contour(np.arange(len(Ls)), np.arange(len(Ws)), Fo, levels=[0.5], colors='w', linewidths=2.2)
        ax.clabel(cs, fmt={0.5: 'frac_off = 0.5'}, fontsize=7)
        ax.contour(np.arange(len(Ls)), np.arange(len(Ws)), Fo, levels=[0.25, 0.75], colors='w', linewidths=.8, linestyles='--')
        ax.set_xticks(range(len(Ls))); ax.set_xticklabels([f'{l:g}' for l in Ls])
        ax.set_yticks(range(len(Ws))); ax.set_yticklabels([f'{w:g}' for w in Ws])
        ax.set_xlabel('thermal spacing λ / r'); ax.set_ylabel('corridor width W / r'); ax.set_title(ttl, fontsize=10)
    for i, j in zip(*np.nonzero(np.abs(D) < 2 * E)):
        axs[0].plot(j, i + .33, marker='x', color='#ff3030', ms=8, mew=2)
    axs[0].plot([], [], 'x', color='#ff3030', mew=2, label='Δ within 2 SE of 0'); axs[0].legend(fontsize=7, loc='upper right', frameon=True)
    fig.tight_layout(); fig.savefig(OUT / 'phase.png', dpi=140); plt.close(fig)
    for name, M, fmt in (('dlog', D, None), ('frac_off', Fo, '{:11.3f}'), ('dspeed', Sp, None), ('F', F, '{:11.2f}')):
        print(name, '  W \\ lam  ' + ' '.join(f'{l:>11g}' for l in Ls))
        for i, W in enumerate(Ws):
            cells = [fmt.format(M[i, j]) if fmt else f"{M[i, j]:+.3f}({(E if name == 'dlog' else SpE)[i, j]:.3f})" for j in range(len(Ls))]
            print(f'W={W:<5g} ' + ' '.join(cells))


def fig_streets(run):
    P = load(run, 'streets')['points']
    sfs = [0, 0.05, 0.1, 0.2, 0.4, 2]; xs = np.arange(len(sfs))
    col = {3: '#d9731a', 6: '#1f5fa8', 12: '#2a9d5c'}
    get = lambda S, u: [next(p for p in P if p['kind'] == 'street' and p['S'] == S and p['sigma_over_S'] == sf and p['u'] == u) for sf in sfs]
    pois = next(p for p in P if p['kind'] == 'poisson' and p['u'] == 0.0)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key, yl in ((axs[0], 'dlog', 'Δ mean log(distance / L)  (ON − OFF)'), (axs[1], 'dspeed', 'Δ ground speed of arrivers (ON − OFF)')):
        for S in (3, 6, 12):
            pts = get(S, 0.0)
            ax.errorbar(xs, [p[key][0] for p in pts], [p[key][1] for p in pts], color=col[S], marker='o', capsize=2, label=f'S = {S} r, u = 0')
        pts = get(6, 0.4)
        ax.errorbar(xs, [p[key][0] for p in pts], [p[key][1] for p in pts], color=col[6], marker='s', mfc='white', ls='--', capsize=2, label='S = 6 r, u = 0.4 V')
        m, e = pois[key]
        ax.axhspan(m - e, m + e, color='#999999', alpha=.3, lw=0)
        ax.axhline(m, color='#666666', lw=.8, ls=':'); ax.text(xs[-1] + .1, m, 'Poisson (u = 0)', fontsize=7, va='bottom', ha='right', color='#555555')
        ax.axhline(0, color='k', lw=.5)
        ax.set_xticks(xs); ax.set_xticklabels([f'{s:g}' for s in sfs])
        ax.set_xlabel('lateral jitter σ / S   (0 = perfect streets, 2 = isotropic)'); ax.set_ylabel(yl)
    axs[0].legend(fontsize=8, frameon=False, loc='upper right')
    axs[0].set_title('company gain against street sharpness', fontsize=10)
    axs[1].set_title('effect on ground speed', fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / 'streets.png', dpi=140); plt.close(fig)
    print('S sf u | dlog  se | dspeed se | dfrac | frac_off | F | street_off street_on')
    for u in (0.0, 0.4):
        for S in (3, 6, 12):
            for p in get(S, u):
                print(f"S={S:2d} sf={p['sigma_over_S']:<5} u={u} | {p['dlog'][0]:.3f} {p['dlog'][1]:.3f} | {p['dspeed'][0]:.3f} {p['dspeed'][1]:.3f} | "
                      f"{p['dfrac'][0]:.3f} {p['dfrac'][1]:.3f} | {p['frac_off']:.3f} | {p['F']:.2f} | {p['street_off']:.2f} {p['street_on']:.2f}")
    print('--- Poisson / isotropic checks')
    for p in P:
        if p['kind'] != 'street':
            print(p['kind'], p['S'], p['u'], 'B', p['B'], f"dlog {p['dlog'][0]:.3f}+-{p['dlog'][1]:.3f} dspeed {p['dspeed'][0]:.3f}+-{p['dspeed'][1]:.3f} "
                  f"frac_off {p['frac_off']:.3f} F {p['F']:.2f}")


VARS = [('ref', 'reference', '#555555'), ('snap', 'start on street', '#d95f02'), ('vis', 'visible streets', '#1b9e77')]


def fig_streets_test(run):
    pts = load(run, 'streets_test')['points']
    SFS = (0, 0.05, 0.1, 0.2, 0.4)
    get = lambda v, S, sf: [p for p in pts if p['var'] == v and p['S'] == S and abs(p['sigma_over_S'] - sf) < 1e-9][0]
    print('var S s/S | dlog+-SE | dfrac | dspeed+-SE | frac_off')
    for v, _, _ in VARS:
        for S in (3, 6, 12):
            for sf in SFS:
                p = get(v, S, sf)
                print(f"{v:4s} {S:2d} {sf:4.2f} | {p['dlog'][0]:+.3f}+-{p['dlog'][1]:.3f} | {p['dfrac'][0]:+.3f} | "
                      f"{p['dspeed'][0]:+.4f}+-{p['dspeed'][1]:.4f} | {p['frac_off']:.2f}")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    x = np.array(SFS)
    for v, lab, col in VARS:
        for S, ls in ((6, '-'), (3, '--'), (12, ':')):
            d = [get(v, S, sf) for sf in SFS]
            m = [q['dlog'][0] for q in d]; e = [q['dlog'][1] for q in d]
            if S == 6:
                ax[0].errorbar(x, m, e, color=col, marker='o', ls='-', label=lab, capsize=2)
            ax[1].errorbar(x, m, e, color=col, marker='o', ls=ls, capsize=2)
    ax[0].set_title('S = 6'); ax[1].set_title('S = 3 (dashed), 6 (solid), 12 (dotted)')
    for a in ax:
        a.axhline(0, color='k', lw=.5); a.set_xlabel('σ / S')
    ax[0].set_ylabel('Δ mean log distance (ON − OFF)'); ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'streets_test.png', dpi=130); plt.close(fig)


def fig_streets_matched(run):
    pts = load(run, 'streets_matched')['points']
    SFS = (0.0, 0.1, 0.4)
    get = lambda v, S, sf: [p for p in pts if p['var'] == v and p['S'] == S and abs(p['sigma_over_S'] - sf) < 1e-9][0]
    print('var S s/S | lam | frac_off | dlog+-SE | dfrac+-SE | dspeed+-SE')
    for S in (3, 6):
        for v, _, _ in VARS:
            for sf in SFS:
                p = get(v, S, sf)
                print(f"{v:4s} {S} {sf:3.1f} | {p['matched_lam']:.2f} | {p['frac_off']:.2f} | {p['dlog'][0]:+.3f}+-{p['dlog'][1]:.3f} | "
                      f"{p['dfrac'][0]:+.3f}+-{p['dfrac'][1]:.3f} | {p['dspeed'][0]:+.4f}+-{p['dspeed'][1]:.4f}")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    x = np.arange(len(SFS)); off = {'ref': -0.08, 'snap': 0.0, 'vis': 0.08}
    for a, S in zip(ax, (6, 3)):
        for v, lab, col in VARS:
            d = [get(v, S, sf) for sf in SFS]
            a.errorbar(x + off[v], [q['dlog'][0] for q in d], [q['dlog'][1] for q in d], color=col, marker='o', capsize=3, label=lab)
        a.axhline(0, color='k', lw=.5); a.set_xticks(x); a.set_xticklabels([str(s) for s in SFS])
        a.set_xlabel('σ / S'); a.set_title(f'S = {S}, λ tuned so that solo arrival ≈ 0.40')
    ax[0].set_ylabel('Δ mean log distance (ON − OFF)'); ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'streets_matched.png', dpi=130); plt.close(fig)


def fig_tracks(run=None):
    """Thermal field for sigma/S = 0, 0.2, 2 with one OFF and one ON glider track (no JSON needed)."""
    p = dict(P0); p['R'] = 6.0
    W, rho, S, u = 40.0, 2.5 ** -2, 6.0, 0.0
    fig, axs = plt.subplots(3, 1, figsize=(8.5, 8.6), sharex=True)
    for ax, sf in zip(axs, (0.0, 0.2, 2.0)):
        best = None
        for seed in range(60):  # clear example: the glider with the largest ON gain
            rng = np.random.default_rng(1000 + seed)
            f = make_street_field(rng, 1, p['L'], W, rho, S, sf * S)
            y0 = rng.uniform(-3, 3, (1, p['N']))
            a = simulate(f, y0, p, u, False); b = simulate(f, y0, p, u, True)
            dd = b['xfin'][0] - a['xfin'][0]
            j = int(np.argmax(dd))
            if best is None or dd[j] > best[0]:
                best = (dd[j], seed, j)
        _, seed, j = best
        rng = np.random.default_rng(1000 + seed)
        f = make_street_field(rng, 1, p['L'], W, rho, S, sf * S)
        y0 = rng.uniform(-3, 3, (1, p['N']))
        tx, ty, valid = f[:3]; sy0 = f[3][0][0]
        rec0, rec1 = [], []
        a = simulate(f, y0, p, u, False, rec=rec0); b = simulate(f, y0, p, u, True, rec=rec1)
        for k in range(-8, 9):
            yy = sy0 + k * S
            if abs(yy) <= W / 2:
                ax.axhline(yy, color='#bbbbbb', lw=.6, ls=':', zorder=0)
        ax.scatter(tx[0][valid[0]], ty[0][valid[0]], s=22, facecolor='#f4c56a', edgecolor='#c98a10', lw=.5, zorder=1)
        for rec, col, lab, xf in ((rec0, '#555555', 'solo (social OFF)', a['xfin'][0, j]),
                                  (rec1, '#1f5fa8', 'with company (ON)', b['xfin'][0, j])):
            X = np.array([r[0][j] for r in rec]); Y = np.array([r[1][j] for r in rec])
            ax.plot(X, Y, color=col, lw=1.8, label=f'{lab}: reaches x = {xf:.0f}', zorder=3)
            ax.plot(X[0], Y[0], 'o', color=col, ms=4, zorder=4)
        ax.set_ylim(-W / 2, W / 2); ax.set_xlim(0, p['L'])
        ax.set_ylabel('y / r'); ax.set_title(f'σ/S = {sf:g}  (S = {S:g} r;  glider {j + 1}, solo vs with company)', fontsize=10, loc='left')
        ax.legend(fontsize=8, loc='upper right', frameon=True)
    axs[-1].set_xlabel('x / r  (wind and goal direction →)')
    fig.tight_layout(); fig.savefig(OUT / 'tracks.png', dpi=130); plt.close(fig)


FIGS = dict(summary=fig_summary, phase=fig_phase, streets=fig_streets, streets_test=fig_streets_test,
            streets_matched=fig_streets_matched, tracks=fig_tracks)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('name', choices=list(FIGS) + ['all'])
    ap.add_argument('--run', default='frozen', help="subfolder of out/ with the JSON ('.' for fresh sweeps)")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for n in (FIGS if a.name == 'all' else [a.name]):
        FIGS[n](a.run)
        print('wrote', OUT / f'{n}.png')
