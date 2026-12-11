p = 'story/motion/paper_motion_outline.tex'  # run from xc-lab
s = open(p).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


def cut(start, end):
    """remove s[start:end) (end exclusive marker kept)"""
    global s
    i = s.index(start)
    j = s.index(end, i)
    out = s[i:j]
    s = s[:i] + s[j:]
    return out


# ---------------- abstract
i = s.index(r"\begin{abstract}")
j = s.index(r"\end{abstract}")
s = s[:i] + r"""\begin{abstract}
\begin{itemize}
  \item \textbf{Phenomenon.} 126\,850 paraglider flights over France spread alike for a minute
        ($\alpha^*\approx0.92$--$0.94$ at 60~s). At 2.6~h lowland flights are still nearly ballistic
        ($\alpha^*=0.96$), low-mountain flights 0.65, high-mountain flights 0.33, below diffusion.
  \item \textbf{Two kinds of flight.} Where a flight lands splits it: open (lands far from take-off) or
        returned. 89\% of lowland flights are open, 17\% of high-mountain ones.
  \item \textbf{The terrain acts on the route.} The same pilots keep the contrast. The clock of glides and
        breaks has the same rhythm everywhere and costs little persistence; the route sets the long lags.
  \item \textbf{Relief and wind turn routes back.} At equal wind, high-mountain routes turn back about
        twice as often as lowland ones (3.9 against 2.1 per 100~km on calm days); the lowland wind
        straightens its routes further (0.26 above 4~m/s).
  \item \textbf{Coming back.} Returned flights fall below $\frac12$ within 1--2~h; open flights stay at
        0.97, 0.91, 0.82. A mountain pilot comes back along the corridor of the way out and reuses its
        thermals.
  \item \textbf{Long scales.} Within a flight no class reaches diffusion: open flights stay
        superdiffusive, returned flights are bounded.
\end{itemize}
""" + s[j:]

rep(r"""Points marked \rhowait{} are still split by the CFD label and move to the
measured opening $\rho$ when its run is complete. Version 3""", r"""Version 3 applies the judges of 2026-12-09 evening
(scratchpad judge\_critic.md, judge\_reader.md; decisions in story/plan.md). Version 3""")

rep(r"""route or clock (\ref{s:split}) $\to$ turn-backs and legs (\ref{s:turns}) $\to$ coming home
        (\ref{s:home}) $\to$ how a route comes back (\ref{s:back}) $\to$ the lowland wind
        (\ref{s:wind}) $\to$ how far flights get""", r"""route or clock (\ref{s:split}) $\to$ relief and wind turn routes back (\ref{s:turns}) $\to$ which
        flights fall below $\frac12$ (\ref{s:home}) $\to$ how a route comes back (\ref{s:back}) $\to$
        how far flights get""")

# ---------------- Sec 2
rep(r"""Persistence $\alpha^*(\tau)=d\ln\MSD/d\ln\tau$""", r"""Persistence $\alpha^*(\tau)=\frac12\,d\ln\MSD/d\ln\tau$""")
rep(r"""3~km or 5\% of its length. The label describes the track, so the paper measures the opening
        $\rho$ itself (Sec.~\ref{s:home}). \done""", r"""3~km or 5\% of its length. The label describes the scored track, so the paper measures how a
        flight ends. \done
  \item \textbf{Two kinds of flight on every terrain} (Fig.~\ref{f:opening}a). Opening $\rho$ = landing
        distance from take-off over the largest distance reached (M\ref{m:rho}); its histogram is U-shaped
        in the lowland and low mountains, flatter in high mountains. Open ($\rho>0.8$) 89\%, 47\%, 17\%;
        returned ($\rho<0.2$) 8\%, 26\%, 43\%; between 3\%, 26\%, 39\% (\LL, \LM, \HM). From here on
        open and returned flights are shown side by side. \done""")
s = s.replace(r"""  \item \textbf{Two kinds of flight on every terrain} (Fig.~\ref{f:opening}a). The opening $\rho$
        (M\ref{m:rho}) is U-shaped: open ($\rho>0.8$) 11\,235, 9\,159, 16\,490 flights; returned
        ($\rho<0.2$) 989, 5\,108, 40\,952; between 401, 5\,050, 37\,414 (\LL, \LM, \HM). From here on
        open and returned flights are shown side by side. \done
""", "")
i = s.index(r"  \item No single exponent:")
j = s.index(r"\end{itemize}", i)
s = s[:i] + r"""  \item Not self-similar: structure functions $\zeta(q)$ are nearly linear in $q$ (close to one fractal
        dimension), yet the shape of the displacement distribution changes with the lag (flatness, failed
        collapse); so persistence is read lag by lag (S\ref{s:zeta}). \done
""" + s[j:]

# ---------------- Sec 4
rep(r"""\textbf{The clock is the same everywhere}: 6.6--7.8 glides per hour, light-tailed durations (no
        Lévy walk, S\ref{s:durations});""", r"""\textbf{The clock has the same rhythm everywhere}: 6.6--7.8 glides per hour, light-tailed
        durations (no Lévy walk, S\ref{s:durations}), so its toll must fade at long lags, as a renewal
        clock with light tails does;""")

# ---------------- Sec 5 title, rates, wind merged
rep(r"""\section{Relief multiplies turn-backs and bends the legs}\label{s:turns}
\Q{How does a route lose its direction on each terrain?}""", r"""\section{Relief and wind turn routes back}\label{s:turns}
\Q{How does a route lose its direction on each terrain, and is it the relief or the wind?}""")
wind = cut(r"""% =====================================================================================
\section{The wind in the lowland}""", r"""% =====================================================================================
\section{How far flights get}""")
rep(r"""flights turn back as often as returned ones: they reverse and still end far away. Most
        lowland turn-backs of open flights lie within 3~km of take-off (71\%): local soaring before
        departure (counted apart, M\ref{m:dep}). \done""", r"""flights turn back as often as returned ones: they reverse and still end far away. Most
        lowland turn-backs of open flights lie within 3~km of take-off (71\%): local soaring before
        departure (counted apart, M\ref{m:dep}). \done
  \item \textbf{Relief at equal wind} (Fig.~\ref{f:wind}). Flights of 40--80~km by the day's wind:
        at 0--2~m/s \HM{} 3.89 [3.61, 4.19] against \LL{} 2.08 [1.37, 2.88] turn-backs per 100~km, $C$
        at 10~km 0.21 against 0.50; at 2--3~m/s 3.16 against 1.25. The relief doubles the turn-backs. \done{}
        [wind known for 1\,692 of 11\,057 \HM{} flights: check the wind coverage]
  \item \textbf{The lowland wind does the rest.} Lowland rate 2.08 at 0--2~m/s, 0.26 above 4~m/s; windy minus
        calm $C$ at 10~km $+0.18$ [0.17, 0.21], within 47 pilots $+0.19$. The lowland is the windy
        terrain (median 4.4 against 1.7~m/s), so the pooled contrast (about 15 between open flights after
        departure) is relief times wind. Windy days may also be better days. \done""")
rep(r"""        Pooled over courses, $C$ looks exponential in the mountains ($\ell=12.5$, 6.9~km): a mixture of
        the two kinds (S\ref{s:pooled}). \done""", r"""        Pooled over courses, $C$ looks exponential in the mountains ($\ell=12.5$, 6.9~km): a mixture of
        the two kinds (S\ref{s:pooled}). \done
  \item The plateau of open flights is partly selection: ending far away on a long flight requires a high
        $C$. \hyptext{A drift set by the day's wind.} Deciding test: fixed-length cohorts without the
        $\rho$ filter, and $C$ in the air frame. \todo""")
rep(r"""        Routes jump between crest trees: how often, and whether the heading survives a jump.
        \todo{} \hyptext{Jumps between crest trees may set $\ell$.}""", r"""        Routes jump between crest trees: how often, and whether the heading survives a jump. \todo""")
rep(r"""\Take{The relief multiplies turn-backs. A lowland flight that leaves keeps its heading; a high-mountain
flight that leaves loses it slowly, reversing as often as one that comes home.}""", r"""\begin{figure}[t]\centering
\IncFig{0.95\linewidth}{wind_lowland}
\caption{Flights of 40--80~km by the day's wind: (a) turn-backs per 100~km, (b) $C$ at 10~km; lowland
and high mountains.}\label{f:wind}
\end{figure}
\Take{At equal wind the relief doubles the turn-backs and halves the heading memory at 10~km; the lowland
wind straightens its routes further.}""")

# ---------------- Sec 6
rep(r"""\section{Coming home}\label{s:home}
\Q{Is $\alpha^*<\frac12$ the mountains, or the flights that come back to take-off?}
\Tools{} $\alpha^*$ of each $\rho$ class, same pieces and bootstrap as Sec.~\ref{s:pheno}.""",
    r"""\section{Which flights fall below one half}\label{s:home}
\Q{High-mountain flights fall below $\frac12$: which of them, and when?}
\Tools{} $\alpha^*$ of each $\rho$ class, same pieces and bootstrap as Sec.~\ref{s:pheno}. Since $\rho$ is
defined by the landing, splitting by $\rho$ decomposes the pooled value; the findings are the shares of each
class, the terrain contrast inside the open class, and when returned flights cross $\frac12$.""")
rep(r"""  \item So the pooled \HM{} value (0.33) is the 83\% of flights that come back fully or part way. The
        route sets it in every class (topology 86--99\% of $-\ln\alpha^*$ in \HM). \done""",
    r"""  \item So the pooled \HM{} value (0.33) is the 83\% of flights that come back fully or part way. In open
        \HM{} flights the route makes 86\% [85, 87] of $-\ln\alpha^*$ at 9350~s. \done
  \item Why do 43\% of high-mountain flights come home and 8\% of lowland ones (relief, scoring, the
        task pilots set)? \open{} Deciding test of the dynamics: $\alpha^*$ and $C$ only before a flight
        reaches its farthest point. \todo""")
rep(r"""\Take{Below $\frac12$ means coming back. Open flights stay superdiffusive on every terrain within a flight.}""",
    r"""\Take{Flights that come back fall below $\frac12$ within one to two hours; open flights stay superdiffusive
on every terrain, ordered by relief.}""")

# ---------------- Sec back
rep(r"""\textbf{A corridor, not a line.} At 3~km tolerance""", r"""\textbf{Within a corridor of 1--3~km.} At 3~km tolerance""")
rep(r"""twice the null (9\%); Pyrenees 19\% against 10\%; lowland no excess. \done""",
    r"""twice the null (9\%); Pyrenees 19\% against 10\%; lowland no excess. \done{} The null does not keep
        the route within 1~km, so part of this follows from the retrace itself; deciding test: a null that
        keeps the retrace (the way back of another flight along the same corridor). \todo""")
rep(r"""\Next{The lowland barely turns back: what keeps its routes straight?}""", r"""\Next{How far does each terrain take a pilot?}""")

# ---------------- asym
rep(r"""\Take{Lowland flights stay superdiffusive as far as they go; mountain routes forget their heading within
ten kilometres and diffuse, and the flights that come home stay bounded.}""",
    r"""\Take{Within a flight no class reaches diffusion: open flights stay superdiffusive, ordered by relief, and
the flights that come home are bounded. Diffusion of the mountain walk would need lengths beyond one flight.}""")
open(p, 'w').write(s)
print('ok', len(wind))
