"""Sweeps of the route-choice sketch: `python sweeps.py <name> [-j N]` writes out/<name>.json.

Names: corridor, wind, density, phase, streets, streets_test, streets_matched, all.
Every point is one `sim.run_point` call with its own seed, so a point is reproducible alone
(`point(name, **meta)` rebuilds the arguments of one point from its labels).

Baseline: r = 1, R = 6, hmax = 1.25, s = 1/8 (glide range 10 r), L = 60, N = 8, stagger 3, B seeds
of fields; wide strip W = 40 r; thermal spacing lambda = rho**-1/2 (baseline lambda = 2.5 r).
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

from sim import P0, run_point

OUT = Path(__file__).parent / 'out'
OVER = dict(R=6.0)
WIDE = 40.0
LAM0 = 2.5
RHO0 = LAM0 ** -2
SEED = 7

# Wind sweep, thermal spacing lambda(u) retuned so that the solo arrival fraction stays 0.38
# (bisection on a wide strip, B = 250, seed 99, 8 steps from [1.2, 9]); frozen here from the run.
LAM_WIND = {0.0: 2.5253906249999996, 0.2: 2.860546875, 0.4: 3.2566406249999997,
            0.6: 3.591796875, 0.8: 3.957421875}

# Streets at matched difficulty: spacing lambda per (variant, S, sigma/S) tuned so that the solo arrival
# fraction is 0.40 +- 0.05 (log-bisection on B = 100, seed 99, then secant corrections at B = 300),
# frozen here from the run.  (ref, 6, 0) never reaches 0.40 (plateau 0.30-0.35): lambda = 2.5 is the
# closest of the scan LAM_SCAN.
TARGET = 0.40
TOL = 0.05
LAM_STREETS = {
    ('snap', 3, 0.0): 3.1279143885174823, ('vis', 3, 0.0): 3.1279143885174823,
    ('snap', 3, 0.1): 3.054379746630119, ('vis', 3, 0.1): 3.0811616163388984,
    ('snap', 3, 0.4): 2.4655092991928003, ('vis', 3, 0.4): 2.477288446398507,
    ('snap', 6, 0.0): 4.376815273402096, ('vis', 6, 0.0): 4.315974903136179,
    ('snap', 6, 0.1): 3.8050919053368566, ('vis', 6, 0.1): 4.080953855163893,
    ('snap', 6, 0.4): 2.571251540119778, ('vis', 6, 0.4): 2.571251540119778,
    ('ref', 3, 0.0): 2.890234332030627, ('ref', 3, 0.1): 2.8977797577886926,
    ('ref', 3, 0.4): 2.4655092991928003, ('ref', 6, 0.1): 3.216721568985183,
    ('ref', 6, 0.4): 2.53715809866906, ('ref', 6, 0.0): 2.5,
}
LAM_SCAN = (1.2, 1.4, 1.6, 1.9)


def spec(W, rho, u, B, over, seed=SEED, **meta):
    return dict(W=W, rho=rho, u=u, B=B, seed=seed, over=over, meta=meta)


def street_over(var, S, sf):
    o = dict(OVER, street=(float(S), float(sf * S)))
    if var == 'snap':
        o['snap'] = True
    if var == 'vis':
        o['vis'] = True
    return o


def job(sp):
    o = run_point((sp['W'], sp['rho'], sp['u'], sp['seed'], sp['B'], sp['over']))
    o.update(sp['meta'])
    return o


def heavy_first(specs):
    return sorted(specs, key=lambda j: -j['rho'] * j['W'])


# ---- job lists -------------------------------------------------------------------------------------
def jobs_corridor():
    js = []
    for W in [0.5, 1, 2, 4, 8, 16, 32]:
        js.append(spec(W, RHO0, 0.0, 400, OVER, kind='corridor', tag='raw'))
        js.append(spec(W, RHO0 * 2.0 / min(W, 2.0), 0.0, 400, OVER, kind='corridor', tag='matched'))
    return heavy_first(js)


def jobs_wind():
    js = []
    for u, lam in LAM_WIND.items():
        js.append(spec(WIDE, RHO0, u, 400, OVER, kind='wind', tag='raw'))
        js.append(spec(WIDE, lam ** -2, u, 400, OVER, kind='wind', tag='matched'))
    return heavy_first(js)


def jobs_density():
    return heavy_first([spec(WIDE, lam ** -2, 0.0, 400, OVER, kind='density', tag='raw')
                        for lam in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]])


PHASE_W = [0.5, 1, 2, 4, 8, 16, 40]
PHASE_LAM = [1.5, 2, 2.5, 3, 3.5, 4, 5]


def jobs_phase():
    js = [spec(float(W), lam ** -2, 0.0, 300, OVER, Wr=W, lamr=lam) for W in PHASE_W for lam in PHASE_LAM]
    return sorted(js, key=lambda j: -j['meta']['Wr'] / j['meta']['lamr'] ** 2)


def jobs_streets():
    js = []
    for u in (0.0, 0.4):
        for S in (3, 6, 12):
            for sf in (0, 0.05, 0.1, 0.2, 0.4, 2):
                js.append(spec(WIDE, RHO0, u, 300, dict(OVER, street=(float(S), float(sf * S))),
                               kind='street', S=S, sigma_over_S=sf))
        js.append(spec(WIDE, RHO0, u, 300, OVER, kind='poisson', S=None, sigma_over_S=None))
        js.append(spec(WIDE, RHO0, u, 900, OVER, seed=SEED + 100, kind='poisson_big', S=None, sigma_over_S=None))
        for S in (3, 6, 12):
            js.append(spec(WIDE, RHO0, u, 900, dict(OVER, street=(float(S), float(2 * S))), seed=SEED + 100,
                           kind='street_big', S=S, sigma_over_S=2))
    return sorted(js, key=lambda j: -j['B'])


STREETS_TEST_SF = (0, 0.05, 0.1, 0.2, 0.4)
STREETS_TEST_S = (3, 6, 12)


def jobs_streets_test():
    return [spec(WIDE, RHO0, 0.0, 300, street_over(v, S, sf), var=v, S=S, sigma_over_S=sf)
            for v in ('ref', 'snap', 'vis') for S in STREETS_TEST_S for sf in STREETS_TEST_SF]


def jobs_streets_matched():
    js = [spec(WIDE, lam ** -2, 0.0, 300, street_over(v, S, sf), var=v, S=S, sigma_over_S=sf, matched_lam=lam)
          for (v, S, sf), lam in LAM_STREETS.items()]
    js += [spec(WIDE, lam ** -2, 0.0, 300, street_over('ref', 6, 0.0), var='scan', matched_lam=lam) for lam in LAM_SCAN]
    return js


# ---- assembly of the JSON --------------------------------------------------------------------------
def doc_corridor(res):
    return dict(params={**P0, **OVER, 'B': 400, 'WIDE': WIDE, 'LAM0': LAM0, 'seed': SEED}, points=res)


def doc_wind(res):
    return dict(params={**P0, **OVER, 'B': 400, 'WIDE': WIDE, 'LAM0': LAM0, 'target_frac_off': 0.38, 'seed': SEED},
                matched_lambda={str(u): lam for u, lam in LAM_WIND.items()}, points=res)


def doc_density(res):
    return dict(params={**P0, **OVER, 'B': 400, 'WIDE': WIDE, 'seed': SEED}, points=res)


def doc_phase(res):
    return dict(params={**P0, **OVER, 'B': 300, 'seed': SEED}, Ws=PHASE_W, lams=PHASE_LAM, points=res)


def doc_streets(res):
    return dict(params={**P0, **OVER, 'B': 300, 'W': WIDE, 'lam': LAM0, 'seed': SEED}, points=res)


def doc_streets_test(res):
    return dict(points=res)


def doc_streets_matched(res):
    scan = {str(o['matched_lam']): [o['frac_off'], o['dlog']] for o in res if o['var'] == 'scan'}
    pts = [o for o in res if o['var'] != 'scan']
    for o in pts:
        o['ok'] = bool(abs(o['frac_off'] - TARGET) <= TOL)
        if (o['var'], o['S'], o['sigma_over_S']) == ('ref', 6, 0.0):
            o['note'] = 'target 0.40 unreachable (frac_off plateaus ~0.30-0.35 for lambda 1-3.5); closest lambda of scan'
    scan['2.5'] = [next(o['frac_off'] for o in pts if o['var'] == 'ref' and o['S'] == 6 and o['sigma_over_S'] == 0.0),
                   next(o['dlog'] for o in pts if o['var'] == 'ref' and o['S'] == 6 and o['sigma_over_S'] == 0.0)]
    return dict(params=dict(W=WIDE, u=0.0, R=6.0, target=TARGET, tol=TOL, B_final=300, seed=SEED),
                points=pts, scan_ref_S6_s0=scan)


SWEEPS = dict(corridor=(jobs_corridor, doc_corridor), wind=(jobs_wind, doc_wind), density=(jobs_density, doc_density),
              phase=(jobs_phase, doc_phase), streets=(jobs_streets, doc_streets),
              streets_test=(jobs_streets_test, doc_streets_test),
              streets_matched=(jobs_streets_matched, doc_streets_matched))


def point(name, **meta):
    """The job spec of the one point of sweep `name` whose labels (or W, rho, u, B) contain `meta`."""
    hit = [sp for sp in SWEEPS[name][0]() if all({**sp, **sp['meta']}.get(k) == v for k, v in meta.items())]
    assert len(hit) == 1, (name, meta, len(hit))
    return hit[0]


def run(name, workers=7):
    t0 = time.time()
    jobs, doc = SWEEPS[name]
    with Pool(workers) as pool:
        res = pool.map(job, jobs(), chunksize=1)
    out = doc(res)
    out['wall_s'] = time.time() - t0
    OUT.mkdir(exist_ok=True)
    json.dump(out, open(OUT / f'{name}.json', 'w'), indent=1, default=float)
    print(name, 'done', round(out['wall_s']), 's', flush=True)


def calibrate_wind(u, target=0.38, seed=99, B=250):
    """How LAM_WIND was found (not part of `all`): bisection on lambda so that solo arrival = target."""
    lo, hi = 1.2, 9.0
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        if run_point((WIDE, mid ** -2, u, seed, B, OVER))['frac_off'] > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('name', choices=list(SWEEPS) + ['all'])
    ap.add_argument('-j', type=int, default=7, help='workers (about 100 MB each)')
    a = ap.parse_args()
    for n in (SWEEPS if a.name == 'all' else [a.name]):
        run(n, a.j)
