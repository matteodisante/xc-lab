"""Sketch: company (social information) helps only where the glider has freedom to choose its route.

Continuous strip x in [0, L] (goal at x = L, downwind = +x), y in [-W/2, W/2].
Thermals fixed to the ground, climb rate c: Poisson (make_field) or on streets parallel to the wind
(make_street_field).  Glider: airspeed V, sink s, height h <= hmax, wind u along +x.
Ground velocity = V(cos phi, sin phi) + (u, 0).

Own sensing: thermals within r (remembered).  Social sensing: thermals under gliders that are
climbing within R (remembered).
DECISION RULE (one line): when leaving a thermal, or when a new thermal becomes known, fly to the
known thermal with Delta x > 0 and glide cost s*t < h - margin that MAXIMISES Delta x / (s t)
(forward ground progress per height spent); if none, glide straight downwind (phi = 0).
ROUTE FREEDOM (measured on social-OFF runs): F = mean over gliders of |y(x*) - y_start| / r at
x* = XREF (a fixed forward distance; glider that landed earlier counts its final y).
Alternative (reported, not primary): F_ang = rms ground-track angle of glide segments, time weighted.

Options of run_point (key `over`, all off by default):
  street = (S, sigma)  thermals on streets of spacing S, lateral jitter sigma (same total density);
  snap   = True        every start y is moved to the nearest street line (start on a street);
  vis    = True        with no known thermal ahead, glide toward the nearest street line (streets visible).

The walls never act (every glide is a straight line between points inside the strip).
Everything is vectorised over seeds (B) and gliders (N).
"""
import numpy as np

P0 = dict(L=60.0, r=1.0, R=4.0, V=1.0, s=0.125, hmax=1.25, c=1.0, N=8, stagger=3.0,
          dt=0.25, margin=0.02, xref=20.0)


def ttime(dx, dy, u, V):
    """time to cover ground displacement (dx, dy) in wind u along +x, airspeed V (u < V)."""
    a = V * V - u * u
    return (-u * dx + np.sqrt(u * u * dx * dx + a * (dx * dx + dy * dy))) / a


def make_field(rng, B, L, W, rho):
    cnt = rng.poisson(rho * L * W, B)
    T = max(int(cnt.max()), 1)
    tx = rng.uniform(0, L, (B, T))
    ty = rng.uniform(-W / 2, W / 2, (B, T))
    valid = np.arange(T)[None, :] < cnt[:, None]
    tx = np.where(valid, tx, 1e6)
    ty = np.where(valid, ty, 1e6)
    return tx, ty, valid


def make_street_field(rng, B, L, W, rho, S, sigma):
    """Thermals on streets y = y0 + k S (parallel to the wind, +x), 1D Poisson along x with line density rho*S,
    lateral Gaussian jitter sigma.  Total density in the strip = rho.  Returns (tx, ty, valid, (y0_street, S))."""
    sy0 = rng.uniform(0, S, B)
    m = 4.0 * sigma + S
    kmin = int(np.floor((-W / 2 - m) / S)) - 1; kmax = int(np.ceil((W / 2 + m) / S)) + 1
    ks = np.arange(kmin, kmax + 1)
    X, Y = [], []
    for b in range(B):
        yk = sy0[b] + ks * S
        cnt = rng.poisson(rho * S * L, ks.size)
        idx = np.repeat(np.arange(ks.size), cnt)
        x = rng.uniform(0, L, idx.size)
        y = yk[idx] + sigma * rng.standard_normal(idx.size)
        keep = np.abs(y) <= W / 2
        X.append(x[keep]); Y.append(y[keep])
    T = max(max(len(a) for a in X), 1)
    tx = np.full((B, T), 1e6); ty = np.full((B, T), 1e6); valid = np.zeros((B, T), bool)
    for b in range(B):
        n = len(X[b]); tx[b, :n] = X[b]; ty[b, :n] = Y[b]; valid[b, :n] = True
    return tx, ty, valid, (sy0, S)


def simulate(field, y0, p, u, social, rec=None, rec_soc=None):
    tx, ty, valid = field[:3]
    street = field[3] if len(field) > 3 else None
    tstreet = np.zeros(y0.shape)
    B, T = tx.shape
    N = p['N']
    L, r, R, V, s, hmax, c, dt, mg = (p[k] for k in ('L', 'r', 'R', 'V', 's', 'hmax', 'c', 'dt', 'margin'))
    xref = p['xref']
    x = np.zeros((B, N)); y = y0.copy(); h = np.full((B, N), hmax)
    state = np.zeros((B, N), np.int8)  # 0 wait, 1 glide, 2 climb, 3 arrived, 4 landed
    tgt = np.full((B, N), -1); curk = np.full((B, N), -1)
    t0 = np.broadcast_to(np.arange(N) * p['stagger'], (B, N))
    force = np.zeros((B, N), bool)
    known = np.zeros((B, N, T), bool)
    t_arr = np.full((B, N), np.nan); xfin = np.zeros((B, N))
    yref = np.full((B, N), np.nan)
    ang2 = np.zeros((B, N)); tg = np.zeros((B, N))
    bidx = np.arange(B)[:, None]
    nsteps = int((N * p['stagger'] + 2.5 * L / max(V - 0.0, 0.2) + 100) / dt)
    for step in range(nsteps):
        t = step * dt
        st = (state == 0) & (t0 <= t + 1e-9)
        state[st] = 1; force |= st
        act = (state == 1) | (state == 2)
        if not act.any():
            if (state == 0).any():
                continue
            break
        # ---- sensing
        d2 = (tx[:, None, :] - x[:, :, None]) ** 2 + (ty[:, None, :] - y[:, :, None]) ** 2
        own = (d2 <= r * r) & valid[:, None, :] & act[:, :, None]
        newk = (own & ~known).any(-1)
        known |= own
        if social:
            clim = state == 2
            gg = (x[:, :, None] - x[:, None, :]) ** 2 + (y[:, :, None] - y[:, None, :]) ** 2  # (b, j, i)
            vis = (gg <= R * R) & clim[:, None, :] & act[:, :, None]
            bj, jj, ii = np.nonzero(vis)
            if bj.size:
                kk = curk[bj, ii]
                fresh = ~known[bj, jj, kk]
                known[bj, jj, kk] = True
                if rec_soc is not None:  # seed 0: (time, learner, climbing companion, thermal index)
                    for q in np.nonzero(fresh & (bj == 0))[0]:
                        rec_soc.append((t, int(jj[q]), int(ii[q]), int(kk[q])))
                newk[bj[fresh], jj[fresh]] = True
        # ---- decisions
        ev = (state == 1) & ((tgt < 0) | newk | force)
        force[:] = False
        bi, ni = np.nonzero(ev)
        if bi.size:
            ddx = tx[bi] - x[bi, ni][:, None]; ddy = ty[bi] - y[bi, ni][:, None]
            cost = s * ttime(ddx, ddy, u, V)
            ok = known[bi, ni] & valid[bi] & (ddx > 1e-6) & (cost < h[bi, ni][:, None] - mg) & (cost > 1e-9)
            eff = np.where(ok, ddx / np.maximum(cost, 1e-9), -np.inf)
            best = eff.argmax(1)
            has = ok.any(1)
            tgt[bi, ni] = np.where(has, best, -1)
        # ---- gliding
        g = state == 1
        if g.any():
            hasT = g & (tgt >= 0)
            tk = np.maximum(tgt, 0)
            Tx = np.take_along_axis(tx, tk, 1); Ty = np.take_along_axis(ty, tk, 1)
            ddx = Tx - x; ddy = Ty - y
            trem = np.maximum(ttime(ddx, ddy, u, V), 1e-12)
            vx = np.where(hasT, ddx / trem, V + u); vy = np.where(hasT, ddy / trem, 0.0)
            if p.get('vis') and street is not None:
                # VISIBLE STREETS rule: with no known thermal ahead, glide toward the nearest street line,
                # aiming at the point on it a forward distance max(|dy|, 0.5) ahead (<= 45 deg, forward progress).
                sy0v, Sv = street
                yk = sy0v[:, None] + np.round((y - sy0v[:, None]) / Sv) * Sv
                dyv = yk - y
                dxv = np.maximum(np.abs(dyv), 0.5)
                tv = np.maximum(ttime(dxv, dyv, u, V), 1e-12)
                nt = g & ~hasT
                vx = np.where(nt, dxv / tv, vx); vy = np.where(nt, dyv / tv, vy)
            fT = np.where(hasT, trem / dt, np.inf)
            fL = np.where(vx > 0, (L - x) / (vx * dt), np.inf)
            fh = h / (s * dt)
            F = np.stack([fT, fL, fh])
            et = F.argmin(0); fm = F.min(0)
            fuse = np.where(g, np.minimum(fm, 1.0), 0.0)
            xo = x.copy(); yo = y.copy()
            x = x + vx * dt * fuse; y = y + vy * dt * fuse; h = h - s * dt * fuse
            ang2 += np.where(g, np.arctan2(vy, vx) ** 2 * dt * fuse, 0.0); tg += dt * fuse
            if street is not None:
                sy0, S = street
                dd = np.abs(np.mod(0.5 * (y + yo) - sy0[:, None] + S / 2, S) - S / 2)
                tstreet += np.where(g & (dd < r), dt * fuse, 0.0)
            cr = g & (xo < xref) & (x >= xref) & (x > xo)
            yref[cr] = (yo + (xref - xo) / np.where(x > xo, x - xo, 1) * (y - yo))[cr]
            hit = g & (fm <= 1.0)
            m0 = hit & (et == 0)  # reached thermal
            x = np.where(m0, Tx, x); y = np.where(m0, Ty, y)
            curk = np.where(m0, tgt, curk); tgt = np.where(m0, -1, tgt); state[m0] = 2
            m1 = hit & (et == 1)
            state[m1] = 3; t_arr[m1] = (t + fuse * dt)[m1]; xfin[m1] = L; x[m1] = L
            m2 = hit & (et == 2)
            state[m2] = 4; xfin[m2] = x[m2]
        if rec is not None:
            rec.append((x[0].copy(), y[0].copy(), state[0].copy(), h[0].copy()))
        # ---- climbing
        cl = state == 2
        if cl.any():
            h = np.where(cl, np.minimum(hmax, h + c * dt), h)
            done = cl & (h >= hmax - 1e-12)
            state[done] = 1; force |= done; tgt[done] = -1
    undone = state < 3
    xfin[undone] = x[undone]
    yref = np.where(np.isnan(yref), y, yref)
    return dict(xfin=xfin, arrived=(state == 3), t_arr=t_arr, yref=yref, y0=y0,
                ang2=ang2, tg=tg, t0=np.array(t0), unfinished=undone.sum(), tstreet=tstreet)


def stats(off, on, p, nboot=300, rng=None):
    L = p['L']
    lo = lambda d: np.log(np.clip(d['xfin'], 0.5, L) / L)
    dl = (lo(on) - lo(off)).mean(1)  # per seed
    B = dl.size
    out = {'dlog': [dl.mean(), dl.std(ddof=1) / np.sqrt(B)],
           'logoff': float(lo(off).mean()), 'logon': float(lo(on).mean())}
    da = (on['arrived'].astype(float) - off['arrived'].astype(float)).mean(1)
    out['dfrac'] = [da.mean(), da.std(ddof=1) / np.sqrt(B)]
    out['frac_off'] = float(off['arrived'].mean()); out['frac_on'] = float(on['arrived'].mean())

    def sp(d):
        v = np.where(d['arrived'], L / np.maximum(d['t_arr'] - d['t0'], 1e-9), 0.0)
        return v.sum(1), d['arrived'].sum(1)
    s0, n0 = sp(off); s1, n1 = sp(on)
    def dv(idx):
        a0, b0, a1, b1 = s0[idx].sum(), n0[idx].sum(), s1[idx].sum(), n1[idx].sum()
        return a1 / b1 - a0 / b0 if (b0 > 0 and b1 > 0) else np.nan
    est = dv(np.arange(B))
    rng = rng or np.random.default_rng(0)
    bs = np.array([dv(rng.integers(0, B, B)) for _ in range(nboot)])
    out['dspeed'] = [float(est), float(np.nanstd(bs))]
    out['speed_off'] = float(s0.sum() / max(n0.sum(), 1)); out['speed_on'] = float(s1.sum() / max(n1.sum(), 1))
    # route freedom from OFF
    out['F'] = float(np.abs(off['yref'] - off['y0']).mean() / p['r'])
    out['F_ang'] = float(np.sqrt(off['ang2'].sum() / max(off['tg'].sum(), 1e-9)))
    # losers: share of gliders (pooled) with ON log distance worse than OFF
    d = lo(on) - lo(off)
    out['p_better'] = float((d > 1e-9).mean()); out['p_worse'] = float((d < -1e-9).mean())
    # paired outcomes (same glider in both runs): speed change over gliders arriving in BOTH runs, and shares that change
    both = off['arrived'] & on['arrived']
    v = lambda d_: L / np.maximum(d_['t_arr'] - d_['t0'], 1e-9)
    pc = np.where(both, 100.0 * (v(on) - v(off)) / v(off), 0.0)
    nb = both.sum(1); ok = nb > 0
    ps = pc.sum(1)[ok] / nb[ok]
    out['dspeed_paired'] = ([float(ps.mean()), float(ps.std(ddof=1) / np.sqrt(ps.size)) if ps.size > 1 else float('nan')]
                            if ok.any() else [float('nan'), float('nan')])
    out['n_pairs'] = int(nb.sum())
    out['route_changed'] = float((np.abs(on['yref'] - off['yref']) > 1e-9).mean())
    out['land_changed'] = float((np.abs(on['xfin'] - off['xfin']) > 1e-9).mean())
    return out


def run_point(args):
    W, rho, u, seed, B, over = args
    p = dict(P0); p.update(over or {})
    rng = np.random.default_rng(seed)
    st = p.get('street')
    field = make_field(rng, B, p['L'], W, rho) if st is None else make_street_field(rng, B, p['L'], W, rho, st[0], st[1])
    b = min(W, p.get('ystart', p['R']))  # start spread; 'ystart' fixes it when R is varied (threshold sweep)
    y0 = rng.uniform(-b / 2, b / 2, (B, p['N']))
    if p.get('snap') and st is not None:  # START ON STREET: snap each start y to the nearest street line
        sy0, S = field[3]
        y0 = sy0[:, None] + np.round((y0 - sy0[:, None]) / S) * S
    off = simulate(field, y0, p, u, False)
    on = simulate(field, y0, p, u, True)
    out = stats(off, on, p, rng=np.random.default_rng(seed + 1))
    if st is not None:
        out['street_off'] = float(off['tstreet'].sum() / max(off['tg'].sum(), 1e-9))
        out['street_on'] = float(on['tstreet'].sum() / max(on['tg'].sum(), 1e-9))
        out['S'] = st[0]; out['sigma'] = st[1]
    out.update(W=W, rho=rho, lam=rho ** -0.5, u=u, B=B, unfinished=int(off['unfinished'] + on['unfinished']))
    return out
