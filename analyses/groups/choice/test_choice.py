"""Tests of the route-choice sketch.

Fast (seconds): sanity of the model, small regressions on stored numbers, job lists against the frozen run.
Frozen run (skipped if out/frozen is missing): the numbers quoted in README.md.
Slow (set CHOICE_SLOW=1, ~6 min on 7 cores): one point per sweep family rebuilt and compared with the
frozen JSON, exactly.
"""
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import sweeps  # noqa: E402
from sim import P0, make_field, make_street_field, run_point, simulate

FROZEN = Path(__file__).parent / 'out' / 'frozen_v2'
RHO0 = 2.5 ** -2
needs_frozen = pytest.mark.skipif(not FROZEN.exists(), reason='out/frozen missing')


# ---- sanity of the model -----------------------------------------------------------------------------
def test_no_thermals_glide_range():
    p = dict(P0)
    rng = np.random.default_rng(1)
    f = make_field(rng, 20, p['L'], 20.0, 0.0)
    y0 = rng.uniform(-2, 2, (20, p['N']))
    o = simulate(f, y0, p, 0.0, True)
    assert np.allclose(o['xfin'], p['hmax'] * p['V'] / p['s'], atol=1e-6)  # 10 r
    assert not o['arrived'].any()


def test_single_glider_company_changes_nothing():
    p = dict(P0, N=1)
    rng = np.random.default_rng(1)
    f = make_field(rng, 50, p['L'], 20.0, 0.1)
    y0 = rng.uniform(-2, 2, (50, 1))
    a = simulate(f, y0, p, 0.0, False)
    b = simulate(f, y0, p, 0.0, True)
    assert np.array_equal(a['xfin'], b['xfin']) and np.array_equal(a['yref'], b['yref'])


def test_street_field_density_matches_poisson():
    W, B = 40.0, 200
    rng = np.random.default_rng(3)
    n_poisson = make_field(rng, B, P0['L'], W, RHO0)[2].sum(1).mean()
    n_loose = make_street_field(rng, B, P0['L'], W, RHO0, 6.0, 12.0)[2].sum(1).mean()  # sigma / S = 2
    assert n_poisson == pytest.approx(RHO0 * P0['L'] * W, rel=0.02)
    assert n_loose == pytest.approx(n_poisson, rel=0.03)


def test_perfect_streets_sit_on_lines():
    rng = np.random.default_rng(4)
    tx, ty, valid, (sy0, S) = make_street_field(rng, 5, P0['L'], 40.0, RHO0, 6.0, 0.0)
    for b in range(5):
        d = np.abs(np.mod(ty[b][valid[b]] - sy0[b] + S / 2, S) - S / 2)
        assert d.max() < 1e-9


# ---- small regressions (values from the sketch code before the merge into sim.py) --------------------
CASES = {  # name: (args of run_point, dlog, frac_off, frac_on, dspeed, F)
    'poisson_W4': ((4.0, RHO0, 0.0, 7, 12, dict(R=6.0)),
                   0.32249319947316785, 0.09375, 0.16666666666666666, 0.010225577552321341, 0.5860113596334857),
    'street': ((40.0, RHO0, 0.0, 7, 8, dict(R=6.0, street=(6.0, 3.6))),
               0.12950517557615787, 0.40625, 0.46875, 0.02384982089236609, 0.9287780245953948),
    'snap': ((40.0, RHO0, 0.0, 7, 8, dict(R=6.0, street=(6.0, 0.6), snap=True)),
             0.004021071953032461, 0.875, 0.875, 0.026200292692896476, 0.5358557274510383),
    'vis_wind': ((40.0, RHO0, 0.4, 7, 8, dict(R=6.0, street=(3.0, 0.9), vis=True)),
                 0.0001785770496000559, 0.859375, 0.859375, 0.0258542638951329, 0.8063978596678508),
}


@pytest.mark.parametrize('name', CASES)
def test_small_regression(name):
    args, dlog, f_off, f_on, dspeed, F = CASES[name]
    o = run_point(args)
    assert o['dlog'][0] == pytest.approx(dlog, rel=1e-9, abs=1e-12)
    assert o['frac_off'] == pytest.approx(f_off, rel=1e-9)
    assert o['frac_on'] == pytest.approx(f_on, rel=1e-9)
    assert o['dspeed'][0] == pytest.approx(dspeed, rel=1e-9)
    assert o['F'] == pytest.approx(F, rel=1e-9)


# ---- job lists against the frozen run -----------------------------------------------------------------
def frozen_points(name):
    f = 'results' if name in ('corridor', 'wind', 'density') else name
    pts = json.load(open(FROZEN / f'{f}.json'))['points']
    if name in ('corridor', 'wind', 'density'):
        pts = [p for p in pts if p['kind'] == name]
    return pts


@needs_frozen
@pytest.mark.parametrize('name,n', [('corridor', 14), ('wind', 10), ('density', 7), ('phase', 49), ('streets', 46),
                                    ('streets_test', 45), ('streets_matched', 18), ('phase_sparse', 42),
                                    ('corridor_wide', 4)])
def test_job_lists_match_frozen_counts(name, n):
    jobs = sweeps.SWEEPS[name][0]()
    assert len([j for j in jobs if j['meta'].get('var') != 'scan']) == n == len(frozen_points(name))


def test_matched_constants_are_the_stored_ones():
    if not FROZEN.exists():
        pytest.skip('out/frozen missing')
    r = json.load(open(FROZEN / 'results.json'))
    assert {float(k): v for k, v in r['matched_lambda'].items()} == sweeps.LAM_WIND
    for p in json.load(open(FROZEN / 'streets_matched.json'))['points']:
        assert sweeps.LAM_STREETS[(p['var'], p['S'], p['sigma_over_S'])] == p['matched_lam']


# ---- the numbers the README quotes (frozen run) -------------------------------------------------------
def pick(name, **kv):
    hit = [p for p in frozen_points(name) if all(p.get(k) == v for k, v in kv.items())]
    assert len(hit) == 1, (name, kv)
    return hit[0]


@needs_frozen
def test_corridor_narrow_has_no_gain_wide_has():
    assert pick('corridor', tag='matched', W=0.5)['dlog'] == [0.0, 0.0]
    assert pick('corridor', tag='matched', W=1)['dlog'] == [0.0, 0.0]
    assert pick('corridor', tag='matched', W=8)['dlog'][0] == pytest.approx(0.124, abs=0.001)


@needs_frozen
def test_density_window():
    assert pick('density', lam=1.5)['dlog'][0] == pytest.approx(0.003, abs=0.001)  # thermals everywhere
    assert pick('density', lam=4.0)['dlog'][0] == pytest.approx(0.183, abs=0.002)


@needs_frozen
def test_wind_gain_at_same_density_and_matched():
    assert pick('wind', tag='raw', u=0.8)['dlog'][0] == pytest.approx(0.005, abs=0.001)
    assert pick('wind', tag='matched', u=0.8)['dlog'][0] == pytest.approx(0.105, abs=0.002)


@needs_frozen
def test_streets_reference():
    ref = pick('streets', kind='street', S=6, sigma_over_S=0, u=0.0)
    assert ref['dlog'][0] == pytest.approx(0.60, abs=0.01)
    assert pick('streets', kind='poisson_big', u=0.0)['dlog'][0] == pytest.approx(0.10, abs=0.01)
    # the reference of the street test is the same run
    t = pick('streets_test', var='ref', S=6, sigma_over_S=0)
    assert t['dlog'] == ref['dlog']


@needs_frozen
def test_streets_matched_known_streets_remove_the_gain():
    for var in ('snap', 'vis'):
        assert pick('streets_matched', var=var, S=6, sigma_over_S=0.0)['dlog'][0] <= 0.02
        assert pick('streets_matched', var=var, S=3, sigma_over_S=0.0)['dlog'][0] == pytest.approx(0.12, abs=0.01)
    assert pick('streets_matched', var='ref', S=6, sigma_over_S=0.1)['dlog'][0] > 0.4


# ---- slow: rebuild one point per family and compare with the frozen JSON, exactly ----------------------
REPRO = [('corridor', dict(tag='raw', W=4)), ('wind', dict(tag='raw', u=0.8)), ('density', dict(rho=5.0 ** -2)),
         ('phase', dict(Wr=4, lamr=3)), ('phase_sparse', dict(Wr=40, lamr=15)),
         ('corridor_wide', dict(tag='raw', W=48)), ('streets', dict(kind='street', S=6, sigma_over_S=0.1, u=0.0)),
         ('streets_test', dict(var='snap', S=6, sigma_over_S=0.1)),
         ('streets_matched', dict(var='snap', S=6, sigma_over_S=0.0))]


def same(a, b):
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return a == b


def rebuild(item):
    name, meta = item
    sp = sweeps.point(name, **meta)
    return name, json.loads(json.dumps(sweeps.job(sp), default=float))


@needs_frozen
@pytest.mark.skipif(not os.environ.get('CHOICE_SLOW'), reason='slow: set CHOICE_SLOW=1')
def test_reproduce_one_point_per_family():
    with Pool(7) as pool:
        out = pool.map(rebuild, REPRO, chunksize=1)
    for (name, new), (_, meta) in zip(out, REPRO):
        old = [p for p in frozen_points(name)
               if p['W'] == new['W'] and p['u'] == new['u'] and p['B'] == new['B'] and p['rho'] == new['rho']
               and all(p.get(k) == v for k, v in meta.items())]
        assert len(old) == 1, (name, meta)
        for k, v in new.items():
            if k not in old[0]:  # paired keys exist only in the families rerun for frozen_v2
                continue
            assert same(v, old[0][k]), (name, meta, k, v, old[0][k])
