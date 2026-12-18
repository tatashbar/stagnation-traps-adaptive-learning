# Stagnation Traps under Adaptive Learning: When a Held Rate Hike Costs Growth for Good

Tohid Atashbar. Version v1.2, 17 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24964315 (all versions). Version 1.2: https://doi.org/10.5281/zenodo.25332665 . Version 1.1: https://doi.org/10.5281/zenodo.24975730 . Version 1.0: https://doi.org/10.5281/zenodo.24964316 .

## What this is

A paper (`paper/stagnation_traps_learning.pdf`, with its LaTeX source and figures), the programs behind its
numbers (`code/`) and their saved outputs (`outputs/`).

## The question

In the Keynesian growth model of Benigno and Fornaro (2018) a zero lower bound on the policy rate creates a
second steady state, a "stagnation trap" with slack and low growth, next to full employment. Which of the two
do households and firms reach when they learn from experience instead of holding rational expectations? Can a
stagnation trap be learned at all? And can a temporary monetary tightening push a learning economy into one,
so that growth is lower for good?

## What is in the paper

Learning is steady-state Euler-equation learning: households and firms forecast next period's consumption and employment
and update the forecasts from outcomes. `r - g` is the log gap between the real rate and growth at full
employment, `d` the fastest fall of nominal wages that the labour market allows, `rho` the rate of time
preference and `sigma` the inverse of the elasticity of intertemporal substitution.

- The baseline trap is a tipping point. In Benigno and Fornaro's own setting (`sigma > 1`) the stagnation
  steady state is a saddle under learning (Proposition 1), and full employment is E-stable under Benigno and
  Fornaro's condition for local determinacy (Proposition 2). In the computed baseline, forecasts above the saddle's stable manifold recover (Figure 1); forecasts far enough
  below it collapse to zero growth (Lemma 2). When the learning map is monotone, every path of the
  E-stability ODE goes to full employment, to the saddle or to the collapse point, and policy paths can be
  ordered (Theorem 1, Corollary 1). In the baseline the hikes needed to tip the economy are large (Table 1).
- When a trap can be learned. A stagnation steady state is, throughout, a steady state with slack at which
  the zero lower bound binds. With Benigno and Fornaro's representative household and a wage Phillips curve,
  it is learnable only if `sigma < 1` and wage growth
  is insensitive to slack at the trap (Theorem 2, Corollary 2). A learnable trap requires `r - g < d`; with
  a well-posed full employment the window is `0 < r - g < d`, and it is empty when nominal wages cannot fall
  (Theorems 3 and 4). Conversely, when `sigma < 1` and `r - g < d < rho`, a Phillips curve that sits at its
  floor around a point given in closed form has a stagnation steady state there, provided the zero lower
  bound binds and consumption is positive there, E-stable under a simple condition, with a growth loss of exactly
  `(d - (r - g))/(1 - sigma)` and an employment gap of `sigma` times that (Theorem 5). Steady states with
  slack and a positive policy rate are a different matter: they can exist and be E-stable also with
  `sigma > 1` and a zero wage floor (Remark 2), and the results above do not cover them.
- Utility from wealth (Section 5.3, new in version 1.2). The conditions above rest on the representative
  household, whose long-run elasticity of consumption with respect to the real rate is infinite. With utility
  from (zero net supply) bond wealth this elasticity is finite, as in overlapping-generations models and
  models with idiosyncratic risk. Let `delta` be the share of the marginal value of saving that comes from
  wealth at a steady state. A no-growth steady state at the zero lower bound is then E-stable for every
  `sigma` when wage inflation is constant, also with a zero floor on wage growth; a steady state with growth
  at the zero lower bound is a saddle if `delta < delta*` and can be E-stable if `delta > delta*`, where
  `delta* = m h/(sigma - k + m h)` is about 0.25 for `sigma = 2` and 0.08 for `sigma = 1.05` (Theorem 6,
  Corollary 3). With constant wage inflation and `sigma > 1`, every zero-lower-bound steady state with growth
  next to full employment is a saddle, and a learnable trap with growth exists only if full employment is
  not a steady state with a positive policy rate (Theorem 7). In a computed example with `sigma = 2` and zero
  wage inflation, full employment, a saddle and a no-growth trap with employment 0.93 coexist, both outer
  steady states E-stable, with `delta = 0.01` at the trap. A computed example of a learnable trap with growth
  next to full employment needs wage inflation near 40 percent and a log real rate near -0.30 a period.
- Policy. Once expectations have settled near the learnable trap, no later cut of the rule's intercept
  dislodges them (Proposition 4). A central bank that holds the rate fixed instead of following its rule makes full
  employment a saddle for as long as it holds (Proposition 5; this is Howitt's peg instability in this model).
  For the linearized dynamics the hike that tips the economy falls geometrically in the length of the hold,
  while the basin of full employment under the rule does not depend on the hold (Proposition 6).
- Numbers. In two computed parameter sets where the economy returns to full employment after expectation
  shocks of up to 1.5 and 2.3 percent, holding the rate 0.14 points above neutral for 12 periods in the
  first, and 0.33 points for 16 periods in the second, sends it to a trap (Tables 3 and 4); in the computed cases,
  holding a cut of the same size returns it to full employment (Section 6.1). Growth in these two traps is near
  zero because the wage floor is set just below the rate of time preference.

## What is known and is used as such

- The model, its two steady states and the steady-state identity `beta g^(1-sigma) = psi(L)` are Benigno and
  Fornaro's (2018). What is added to the identity is its reading for `sigma < 1`.
- E-stability and the learning scheme follow Evans and Honkapohja (2001). That E-stability holds at
  full employment under Benigno and Fornaro's determinacy condition is a result of the kind shown by
  McCallum (2007).
- That an interest-rate peg is unstable under learning is Howitt's (1992); Evans and McGough (2018) show it
  for a peg at a higher rate in New Keynesian models. Proposition 5 carries it into this model.
- Saddle-type liquidity traps under learning are known from Evans, Guse and Honkapohja (2008) and Evans,
  Honkapohja and Mitra (2022); Gibbs (2018) shows a learnable secular-stagnation steady state in an
  overlapping-generations model.
- Utility from wealth: Michau (2018) obtains a secular-stagnation steady state with a preference for wealth;
  Michaillat and Saez (2021) put wealth in the utility function of a New Keynesian model; McKay, Nakamura and
  Steinsson (2017) derive a discounted Euler equation from income risk and borrowing constraints. Section 5.3
  uses the form of Michaillat and Saez in the Benigno-Fornaro economy under learning.
- No earlier study of the Benigno and Fornaro model under learning was found. The working paper with the
  closest title (Aoki 2026, SSRN) studies a New Keynesian model without endogenous growth.

## Limits

- All learning results use steady-state Euler-equation learning. Infinite-horizon learning is not derived.
- Wide basins need a high neutral nominal rate: 8 percent and 6 percent in the two sets with basins of 1.5
  and 2.3 percent. At a neutral rate of 2 percent the basin is about 0.4 percent, and then small pessimistic
  shocks tip the economy without any hike.
- The separation result (Proposition 6) is proved for the linearized dynamics while the rate is held. For
  the nonlinear model it is checked in three parameter sets of one family.
- The global result (Theorem 1) is for the E-stability ODE; its version for constant gain is open.
- The learnable traps are growth traps, with employment gaps of 0.7 to 2.7 percent in the three sets.
- The bound on the tipping hike in the baseline model is a first-order bound for a small neutral rate.
- Full employment lies on a kink of the learning map (employment cannot exceed one). E-stability there refers
  to the one-sided Jacobians; local stability of the kinked map is seen in simulations and is not proved.
- Every table and figure, the basin radii, the thresholds for held hikes and the results on held cuts are
  computed, not proved. The basin radii are minima over a finite set of directions.
- In the three parameter sets a period reads as a year, so holds of 12 to 16 periods are long.
- The calibrated version of Benigno and Fornaro's model is not analysed.
- The results on utility from wealth (Section 5.3) cover steady states and their E-stability under one form
  of the household problem; overlapping generations and idiosyncratic risk are not modelled, and the policy
  experiments of Section 6 are not redone. The examples there are computed, not proved.

## Changes in version 1.2

Version 1.2 adds Section 5.3 on utility from wealth (Theorems 6 and 7, Corollary 3, three computed examples)
and the program `code/wealth_utility.py` with its output `outputs/wealth_utility.txt`. No earlier result
changes. The statements that hold only for the representative household (Corollary 2, Theorem 3,
Theorem 4) are now marked as such in the abstract, the introduction, Section 5, the limits, the conclusion and
this file. The literature review adds Michau (2018), Michaillat and Saez (2021) and McKay, Nakamura and
Steinsson (2017). The paper thanks Luca Fornaro for helpful comments. The status paragraph of the paper's last section no
longer lists the revisions made before version 1.0.

## Changes in version 1.1

Version 1.1 changes no result. It corrects one entry of Table 1 (0.041 where version 1.0 had 0.042), draws
Figure 1 again with two panels, and removes five wrong word breaks; the paper's last section lists the changes.
This file is corrected in four sentences (whose determinacy condition is meant, what Figure 1 shows, where the
held cuts are reported, which program reads which file), and `outputs/README.md` has two new notes, on
`basins.txt` and on the threshold 0.0415 in `hikes.txt`.

## How to check

Python 3 with `numpy`, `scipy` and `matplotlib`. Run the programs from inside `code/`.
`outputs/README.md` lists the command and the output file behind each number. `fig.py` reads `manifold.npy` and
`grid.npy`, and `round2_checks.py` reads `manifold.npy`; `basins.py` writes both, and copies are in `code/`.
`wealth_utility.py` (Section 5.3) runs in about three minutes. To rebuild the paper: `pdflatex stagnation_traps_learning.tex`, three times,
in `paper/`; the reference list is written out in the source, so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Claude Fable 5.2
(Anthropic) and Astra 6.2 (OpenAI), inside his own AI modeling tool, Economic Modeling Studio ("The Studio"),
https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance;
see the section of that name in the paper. The author is responsible for the content and for any errors.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

> This repository is part of my **experiments** with [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio), using different AI models ([summary of all repositories](https://github.com/tatashbar/tatashbar/blob/main/REPOSITORIES.md)). I choose each problem, suggest how to attack it, and guide the work step by step. I follow the main reasoning, and accept it, reject it, or suggest another way. I usually do not read every line of the texts or the code, except in specific cases. So if you ask me later about a specific line, I will most probably need to go back and read it to refresh my memory. Any errors are mine. The results are not yet peer reviewed.
