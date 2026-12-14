"""The committed story/choice/choice_numbers.tex must match out/frozen exactly."""
import json
import math
import re

import pytest

from numbers_tex import DEFAULT_TEX, OUT, build

pytestmark = pytest.mark.skipif(not (OUT / 'frozen_v2').exists(), reason='out/frozen missing')


def macros():
    return dict(re.findall(r'\\newcommand\{\\(\w+)\}\{([^}]*)\}', DEFAULT_TEX.read_text()))


def points(name):
    return json.load(open(OUT / 'frozen_v2' / f'{name}.json'))['points']


def test_tex_equals_regenerated():
    text, n = build('frozen_v2')
    assert DEFAULT_TEX.read_text() == text
    assert len(macros()) == n


def test_spot_checks_against_json():
    M = macros()
    p = next(p for p in points('results') if p['kind'] == 'corridor' and p['tag'] == 'matched' and p['W'] == 8)
    assert M['ChCorrDlogWEight'] == f"{p['dlog'][0]:.3f}" == '0.124'
    p = next(p for p in points('streets') if p['kind'] == 'street' and p['S'] == 6 and p['sigma_over_S'] == 0 and p['u'] == 0)
    assert M['ChStrDlogSSixSigZero'] == f"{p['dlog'][0]:.3f}" == '0.604'
    p = next(p for p in points('streets_matched') if p['var'] == 'snap' and p['S'] == 6 and p['sigma_over_S'] == 0)
    assert M['ChMatDlogSnapSSixSigZero'] == '0.000'
    assert abs(p['dlog'][0]) < 5e-4
    p = next(p for p in points('results') if p['kind'] == 'density' and p['lam'] == 1.5)
    assert M['ChDensDlogLamOneHalf'] == f"{p['dlog'][0]:.3f}" == '0.003'


def test_band_is_196_se():
    M = macros()
    p = next(p for p in points('results') if p['kind'] == 'corridor' and p['tag'] == 'matched' and p['W'] == 8)
    m, se = p['dlog']
    assert M['ChCorrDlogWEightLo'] == f'{m - 1.96 * se:.3f}'
    assert M['ChCorrDlogWEightHi'] == f'{m + 1.96 * se:.3f}'


def test_phase_summary_matches_cells():
    M = macros()
    ph = points('phase')
    best = max(ph, key=lambda p: p['dlog'][0])
    assert M['ChMapMax'] == f"{best['dlog'][0]:.3f}"
    assert float(M['ChMapMaxW']) == best['Wr'] and float(M['ChMapMaxLam']) == best['lamr']
    assert int(M['ChMapCells']) == len(ph) == 49
    assert int(M['ChMapNoGainN']) == sum(abs(p['dlog'][0]) < 1.96 * p['dlog'][1] for p in ph)


def test_no_negative_zero():
    assert '-0.000' not in DEFAULT_TEX.read_text()


def test_wide_and_sparse_extensions():
    M = macros()
    wide = points('corridor_wide')
    sparse = points('phase_sparse')
    raw = [p for p in points('results') if p['kind'] == 'corridor' and p['tag'] == 'raw' and p['W'] >= 8] + wide
    assert sorted(p['W'] for p in raw) == [8, 16, 24, 32, 48, 64, 128]
    w = [1 / p['dlog'][1] ** 2 for p in raw]
    mean = sum(a * p['dlog'][0] for a, p in zip(w, raw)) / sum(w)
    assert M['ChCorrPlateau'] == f'{mean:.3f}'
    assert M['ChCorrPlateauSE'] == f'{sum(w) ** -0.5:.3f}'
    p = next(p for p in sparse if p['Wr'] == 40 and p['lamr'] == 15)
    assert M['ChMapDlogWFortyLamFifteen'] == f"{p['dlog'][0]:.3f}"
    assert M['ChMapDsoloWFortyLamFifteen'] == f"{-p['logoff']:.2f}"
    p = next(p for p in wide if p['W'] == 128)
    assert M['ChCorrDlogWOneTwentyEight'] == f"{p['dlog'][0]:.3f}"
    assert M['ChCorrDlogWOneTwentyEightHi'] == f"{p['dlog'][0] + 1.96 * p['dlog'][1]:.3f}"
    assert M['ChParDsoloMax'] == f'{math.log(60 / 10):.2f}' == '1.79'
    assert M['ChParLamMax'] == '15' and M['ChParWMax'] == '128'
