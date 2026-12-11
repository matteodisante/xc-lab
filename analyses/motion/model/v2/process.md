# Model v2, step 1: the process and its kinetic equation (revision 1, 2026-12-11)

Each ingredient is here because step 0 (PLAN_v2.md, "Step 0 result") or the motion paper measured it, and each names
the claim that depends on it. Parameters are measured on the tracks. The targets of step 4 are tests only.

The first draft was reviewed by an adversarial referee (Fable) and checked numerically (`v2/heading/sde_check.py`, `out/step1/`).
Both found the same main problem: a Langevin heading with sinusoidal pulls, using the one-step D_θ of step 0, gives about
half the measured order, for the terrain axis in HM and for the wind in LL. The order is matched only with a small true
diffusion (D ≈ 0.02 per km). The rest of the one-step variance is sub-step wiggle, which does not erode the order. The
estimator check gives these biases on 500 m chord headings:
- the equilibrium order is unbiased (0.94-1.01);
- the regressions are attenuated, a_n lag-2 by about 0.55;
- D adjacent comes out at ⅔ of the true value from chord averaging, and it is inflated by noise.

Revision 1 changes the following:
- Parameters come from the order and from the multi-lag decay, not from the one-step regression (§2).
- The wind pull becomes a flight-specific goal direction (§2). In LL, R² is already 0.61 at winds of 0-2 m/s, so the plateau is not only wind.
- The stopped state gets phases (climb, search) and a reorientation kernel at its exit (§3).
- The home switch gets a reorientation and a no-homing null (§3).
- The reduction of the axial term is a guided regime, not homogenized diffusion (§5).

## 1. State and clock
- Position x ∈ ℝ² and heading θ ∈ S¹, both in the ground frame. The moving speed v is the mean ground speed of glides. Its dependence on θ through the wind (about ±30%) is neglected, and that neglect is checked in step 4 (return timing).
- Motion state s ∈ {M, C, Q}: M is moving (glide); C is climb; Q is search. In C and Q the ground velocity is the wind drift w.
- Mode m ∈ {o, h}: out, or homing.
- The clock is the solar time h(t) = h₀ + t.
- A trip ends on landing (rate k_L), or in mode h on entering the base disc |x − x₀| < r₀. That boundary is absorbing for incoming headings only.

## 2. Heading in M (per unit arc length ℓ)
    dθ = −∂_θ U_m dℓ + √(2D) dW_ℓ + jumps (turn-backs, rate λ, kernel K)
    U_o = −a_g cos(θ − θ_g) − ½ a_n c(x) cos 2(θ − φ_n(x))
    U_h = −a_h cos(θ − θ_b(x)) − ½ a_n c(x) cos 2(θ − φ_n(x))

The observed heading is θ + η, where η is sub-step wiggle (static variance σ_η², short correlation). It does not erode the order.

The terms:
- **θ_g is the flight's goal direction.** It is drawn at departure from a von Mises law around the downwind direction θ_w. Its concentration κ_g(|w|) is measured: cos β per wind class, with the step-0 β taken on held-out halves.
  - Claims that depend on it: the C(u) plateau (R² up to 0.83), the straight LL routes, and the downwind bias.
  - This is the generic goal-directed term. For a forager, θ_g points to a patch.
- **The axial terrain lock a_n c(x).** Claims that depend on it: routes follow the valleys; C(u) decays in HM.
- **D is the true heading diffusion**, measured from the slope of 1 − ⟨cos Δθ(u)⟩ ≈ σ_η² + D u (plus pull terms of order u²) at lags u from 0.5 to 3 km. The intercept is the wiggle.
- **a_g, a_n and a_h come from the equilibrium orders and D**, never from the one-step regression:
  - ⟨cos 2ψ⟩ per coherence bin gives κ_n, and a_n c = 2 D κ_n.
  - ⟨cos(θ − θ_g)⟩ gives κ_g' and a_g = D κ_g'.
  - Jumps correct the polar order (π flips leave the axial order unchanged): use the harmonic balance a_g/(D + λ(1 − ⟨cos Δθ⟩_K)).
- **Test of the Langevin form:** the measured relaxation of the order fluctuations along the route, i.e. the decay length of ⟨δcos2ψ(s) δcos2ψ(s+u)⟩, must match what (a_n c, D) predict. This is a test, not an input.
- **In home mode only the vector a_h e_b + a_g e_g is identifiable**, so the goal term is switched off in home mode: the walker heads for the base. Whether the wind still biases the way home is checked in step 4.

## 3. Switching
- **M → C and M → Q at rates k_MC and k_MQ.**
  - C → M at rate k_CM; glides and climbs have exponential tails (motion).
  - Q is semi-Markov with the measured dwell law ψ_Q(t), which is not exponential. In the equation it is written with an age variable a.
- **At the exit from a stop** the heading is reset with a kernel R(θ − θ_before). It is measured: the cosine between the glide headings before and after a climb or a search, against glide-glide pairs at the same arc separation.
- **o → h at rate k_h(h(t))**, followed by a reorientation through U_h, not an instant turn.
  - The step-0 hazard is a hazard of reaching the farthest point, which is not a stopping time.
  - So the step-0 estimator is run on simulated trips with a known k_h, and on a no-homing null, where landing is clock-driven and there is no switch. That gives the part of the clock effect that comes from the definition alone.
  - k_h is a model input only after that correction. The correction is indirect inference on an input, declared as such. It never touches the step-4 targets.
- **Landing at rate k_L(h(t), τ).** Given h₀, the clock and the elapsed time are the same function of t, so the h₀ mixture is what separates them.

## 4. Kinetic equation
With f_{s,m}(x, θ, t) and, for Q, the age a, f_{Q,m}(x, θ, a, t):

    𝓛_m f = ∂_θ[D ∂_θ f + (∂_θ U_m) f] + λ ∫ K(θ − θ')[f(θ') − f(θ)] dθ'
    ∂_t f_{M,m} + v e(θ)·∇f_{M,m} = v 𝓛_m f_{M,m} − (k_MC + k_MQ) f_{M,m}
                                     + k_CM R∗f_{C,m} + ∫ β_Q(a) R∗f_{Q,m}(a) da − k_L f_{M,m} ± [k_h f_{M,o}]
    ∂_t f_{C,m} + w·∇f_{C,m}       = k_MC f_{M,m} − k_CM f_{C,m} − k_L f_{C,m} ± [k_h f_{C,o}]
    (∂_t + ∂_a) f_{Q,m} + w·∇f_{Q,m} = −β_Q(a) f_{Q,m} − k_L f_{Q,m} ± [k_h f_{Q,o}],   f_{Q,m}(a = 0) = k_MQ f_{M,m}

- β_Q(a) = ψ_Q(a)/∫_a^∞ψ_Q is the exit hazard of a search of age a.
- R∗ is the angular convolution with the reset kernel.
- ±[k_h f_{·,o}] means: minus in mode o, plus in mode h. Here k_h = k_h(h(t)), and k_L = k_L(h(t), τ).
- In the referee's check, units and conservation are correct.

## 5. What the reductions must give (step 3)
1. **Telegraph.** With w = 0 and θ frozen in stops, x(t) = X(T_M(t)) exactly (subordination). So D_eff = p_M v ℓ_p / 2 from the mean dwells only. The velocity autocorrelation has two exponentials; the single-time telegraph holds when 1/τ_p ≪ the switching rates. With w ≠ 0 the dwell variance enters through (V_M − w)² Var T_M / 2t. That term matters in LL.
2. **Goal (polar) pull.** Mean velocity V = p_M v ⟨cos(θ − θ_g)⟩ e_g + (1 − p_M) w, then advection-diffusion. Across flights, the spread of θ_g adds a ballistic term at the population level. This is the LL α* ≈ 1.
3. **Axial lock.** κ_n ≈ 0.6-1.1, so the lock is not perturbative, and ℓ_p∥ (12-30 km) ≫ the relaxation length (≈ 2 km).
   - The coarse level is guided motion along the axis lines: a 1D telegraph along the guide, with flips between the two wells (Kramers rate plus turn-backs) and transfers where the axis field decorrelates (length ℓ_n, to be measured).
   - The large-scale equation is ∂_i∂_j(D_ij ρ) (Hillen-Painter), not an averaged Fickian tensor. If a Fickian limit exists, it is of Dykhne type, √(D_∥ D_⊥), not the mean.
4. **Return.** Any out-and-back gives α* < ½ at lags of about half the trip (MSD'' = 2C, Taylor 1921). The result is the explicit two-time solution with the h₀ mixture and the clock-driven switch, at the ballistic level (Pe ≫ 1, the home leg is a few τ_p long). It is presented as a finite-trip effect. It is not an FP confinement.
5. **Where FP holds:** out mode at lags ≫ ℓ_n/v and ≫ the dwell times. It does not hold within a trip in HM (guided regime), nor across the switch to home.

## 6. Inputs to measure (step 1b), each for one term
1. D and σ_η² from 1 − ⟨cos Δθ(u)⟩ at u = 0.5-3 km, per terrain × coherence bin and per wind class.
2. κ_n per coherence bin from ΔS; κ_g' from ⟨cos(θ − θ_g)⟩ on the second half of each flight, with θ_g = the chord of the first half (held out), per wind class.
3. Relaxation length of the cos 2ψ fluctuations (test of the Langevin form).
4. Reset kernel R across climbs and searches, against glide-glide pairs.
5. The axis correlation length ℓ_n along the routes, and along the axis lines of the field.
6. The step-0 home hazard re-run on simulated trips and on a no-homing null: this goes in step 2, with the simulator.

## 8. Measured inputs (step 1b, 2026-12-11; `v2/heading/out/step1b/inputs.json`, open flights, pilot × day bootstrap with 200 draws, not frozen)

**Heading diffusion.** From G(u) = σ_η² + D u (u ≤ 3 km):

| terrain | D (per km) | σ_η² (wiggle) |
|---|---|---|
| LL | 0.026 [0.025, 0.028] | 0.018 |
| LM | 0.040 [0.039, 0.043] | 0.021 |
| HM | 0.044 [0.042, 0.045] | 0.023 |

- This is half the one-step value of step 0, and it agrees with the estimator check, which said the true D is small.
- D falls with the wind speed; in LL it goes from 0.046 to 0.024.

**Axial lock.** κ_n by coherence bin, from the lowest bin to the highest:

| terrain | κ_n | a_n c (per km) |
|---|---|---|
| HM | 0.27, 0.46, 0.81, 1.12 | 0.026-0.081 |
| LM | 0.10, 0.25, 0.42, 0.73 | 0.008-0.057 |
| LL | 0 | 0 |

**Goal.**
- The held-out first-half chord predicts the second half about as well as the downwind direction: in LL at 2-4 m/s, 0.817 against 0.814. So θ_g ≈ θ_w plus scatter, with κ_g rising with |w|: in LL 2.2, 8.5 and 23.5; in HM 0.8, 1.8 and 2.7.
- The pull follows from the held-out order through I₁/I₀(a_g/D) = ⟨cos(θ − θ_g)⟩. In LL at 2-4 m/s this gives κ ≈ 3 and a_g ≈ 0.08 per km. That is a lower bound, because a held-out θ_g is a noisy goal.

**Stops do not freeze the heading.**
- The cosine across a stop falls with its duration (<2, 2-5, 5-10 and >10 min):
  - HM climbs: 0.86, 0.75, 0.61 and 0.47, against 0.87-0.77 for glide-glide pairs. Short climbs keep the heading.
  - HM searches: 0.63, 0.50, 0.41 and 0.28. A search resets the heading even when it is short.
  - LL resets less: climbs 0.91 to 0.70.
- **Decision.** In C and Q, θ diffuses in time at a rate D_C or D_Q, and Q starts with a reset kernel of mean cosine A_Q ≈ 0.7. This replaces "θ frozen" and the general kernel R. The two parameters per stop type come from these curves.
- **Consequence for §5.1:** the subordination x(t) = X(T_M(t)) is no longer exact. The persistence time picks up the stop terms.

**Langevin test (relaxation of cos 2ψ fluctuations).** Data against the prediction with a homogeneous axis:

| terrain, coherence | data | homogeneous prediction |
|---|---|---|
| HM, c 0.4-0.6 | 5.3 km | 5.1 km |
| HM, c > 0.6 | 8.3 km | 5.8 km |

- The Langevin form holds at moderate coherence. At high coherence the lock lasts 1.4-1.9 times longer than predicted.

**The routes follow the axis lines.**
- The axis correlation length along HM routes is ℓ_n = 28.9 km [27.2, 31.1]. Along random straight lines from the same starts it is 11.4 km.
- In LL and LM the routes and random lines agree (about 10 km).
- With the field's own ℓ_n, a simulated walker relaxes about twice as fast as the data.

**Open question, decided by the first run of step 2.**
- Does the local pull, with the measured a_n c and D on the real axis field, make walkers follow the axis lines? The test is whether the simulated route ℓ_n reaches about 29 km in HM.
- If not, the terrain needs a second term: attraction in x toward the guide lines (crests and valleys). Motion shows routes lie near crest lines. That is the guided regime of §5.3. It enters only if this test fails.

## 7. Known theory (cite, do not claim)
- Persistence and stops: Lovely-Dahlquist 1975; Taktikos et al. 2013; Großmann et al. 2016; Detcheverry 2017; Schnitzer 1993; Angelani 2013.
- Biased walks in fields: Codling-Plank-Benhamou 2008 (BCRW); Hillen-Painter 2013; Takatori-Brady 2014; Coffey-Kalmykov (Langevin in periodic potentials, I₁/I₀).
- Intermittent search: Bénichou et al., RMP 2011.
- Return: resetting with non-instantaneous return (Pal-Kuśmierz-Reuveni 2019, Bodrova-Sokolov 2020); central-place foraging (Holgate-Okubo; Moorcroft-Lewis 2006; McClintock 2012; Michelot 2017); Taylor 1921.
- The C < 0 rule, 1/τ_p and I₁/I₀ are textbook results.
