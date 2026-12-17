# Saved outputs and the commands behind them

All commands are run from inside `code/`. In each file the first line, which starts with `$`, is the command,
and the lines below it are what the command printed. `E_f` is full employment, `E_u` the stagnation steady
state of the baseline model, `E_1` the saddle and `E_2` the trap of the model with a wage Phillips curve;
`ibar` is the neutral nominal rate (the intercept of the rule), `phi` the response of the rule to employment,
`D*` a tipping threshold for a hike, `N` the number of periods a hike or a held rate lasts, `lam` or `lambda`
the unstable eigenvalue at full employment while the rate is held, and `r_B` the basin radius of full
employment.

"Calibration A" is the baseline model of Sections 3 and 4 of the paper (`beta = 0.99`, `sigma = 2`). "Set A",
"set W" and "set V" are the three parameter sets of the model with a kinked wage Phillips curve (Tables 2
to 4). They are different objects.

## Outputs behind numbers in the paper

| Output file | Program and arguments | What it gives |
|---|---|---|
| `check1.txt` | `check1.py` | Propositions 1 and 2: the two Jacobians against finite differences. |
| `basins.txt`, `fig.txt` | `basins.py`, then `fig.py` | Figure 1. `basins.py` writes `manifold.npy` and `grid.npy` (about 15 minutes; copies are in `code/`); `fig.py` reads them, runs the two hikes of panel (b), writes `phase_plane.png` and prints a check of the grid (see the notes). |
| `hikes.txt` | `hikes.py` | Table 1 (the rows `cap=True`), and the grid classification quoted under Figure 1 (line `grid`). |
| `round2_checks.txt` | `round2_checks.py` | Lemma 3: the bound `phi_c` and the 120 by 120 grid check of monotonicity; calibration B. Reads `manifold.npy`. |
| `calib2.txt` | `calib2.py` | Calibration B: a stagnation gap of 7.5 percent and the neutral rate that goes with it. |
| `scaling.txt` | `scaling.py` | Note to Table 1: thresholds in a quarterly calibration as the neutral rate varies. |
| `round2_more.txt` | `round2_more.py` | Note to Table 1: the hike at which the comparison point falls below `E_u`. |
| `floor_trap2.txt` | `floor_trap2.py` | Table 2; closed forms next to the computed roots; the sweep of 100 parameter combinations. |
| `round4.txt` | `round4.py` | Smooth Phillips curves that are flat below a point `L_m`. |
| `slack_off_zlb.txt` | `slack_off_zlb.py` | Remark 2: a steady state with slack and a positive policy rate, with `sigma = 2` and a zero wage floor. |
| `floor_sim2.txt`, `round4c.txt` | `floor_sim2.py`, `round4c.py` | Shifts of the rule's intercept in set A; a cut to zero from the trap. |
| `round5_A.txt`, `round5_W.txt`, `round5_V.txt` | `round5.py A`, `round5.py W`, `round5.py V` | Table 3 (all columns except `r_B`) and Table 4; held cuts; the distance `r_u` along the hold direction (line "distance to boundary along hold direction"). |
| `basin_radius_A.txt`, `basin_radius_W.txt`, `basin_radius_V.txt` | `basin_radius.py A`, `basin_radius.py W`, `basin_radius.py V` | The basin radii `r_B` of Table 3. |
| `cut_hold_employment_A.txt`, `_W.txt`, `_V.txt` | `cut_hold_employment.py A`, `W`, `V` | Largest employment reached while a cut is held. |
| `set_checks.txt` | `set_checks.py` | The window `0 < r-g < d < rho` for the three sets, the Jacobians at full employment, the distance to the saddle, the growth-loss identity, the determinant while the rate is held, and the constants of Proposition 6. |
| `fig_separation.txt` | `fig_separation.py` | Figure 2 (the program prints nothing; it writes `fig_separation.png` and `fig_separation.pdf` from numbers copied from the `round5` and `basin_radius` outputs). |
| `round4d.txt` | `round4d.py` | A second computation of the held-hike thresholds of set A. |
| `wealth_utility.txt` | `wealth_utility.py` | Section 5.3 (utility from wealth): the values of `delta*`, the Jacobians of Theorem 6 against finite differences, the concavity used in Theorem 7, the steady states of Examples 1 to 3 and the learning paths quoted in the text. |

## Other outputs

These programs were written while the paper was being developed. No number in the paper comes from them, and
they are kept for the record.

| Output file | Program | What it does |
|---|---|---|
| `ext.txt` | `ext.py` | Baseline model with a decreasing gain, and with a wage Phillips curve `pi_w L^nu`. |
| `floor_trap.txt`, `floor_sim.txt` | `floor_trap.py`, `floor_sim.py` | The case of a zero floor on wage inflation, behind the remark after Table 2. |
| `learnable.txt`, `learnable_sim.txt` | `learnable.py`, `learnable_sim.py` | First programs on a learnable trap with a smooth, S-shaped Phillips curve. |
| `round4b.txt` | `round4b.py` | Further checks in the kinked family. |
| `round5_screen.txt` | `round5_screen.py` | A screen of parameter sets of the kinked family. |

## Notes

- `round5.py` reports a basin radius from a bisection along 24 directions. The bisection assumes that tipping
  is monotone along each direction, which fails in some directions, and the 24 directions miss the direction
  of the saddle. The paper uses the radii of `basin_radius.py`, which scans outward along a finer set of
  directions. For set A the two differ (0.427 percent in `round5_A.txt`, see `basin_radius_A.txt` for the
  value used).
- In `round4c.txt` the entry "L^e only: 50.000%" is the upper end of the search window, not a threshold.
- The same holds for the values `inf` in `floor_sim.txt` (search window up to 0.05) and for the entry
  "critical L^e" in `calib2.txt` (lower end of the window).
- `hikes.py` and `learnable_sim.py` are slow, and their runs were stopped before the end. `hikes.txt` holds
  all rows with a constant gain, which are the only ones Table 1 uses, and lacks the last block (a decreasing
  gain) and the file `hike_thresholds.json`. `learnable_sim.txt` holds the steady states only. No number in
  the paper comes from the missing parts.
- In `learnable_sim.txt` one line is a numerical warning of the Python library (an overflow in an exponential
  that is then capped); a local folder name was removed from that line.
- `basins.txt` prints the grid points that do not return to full employment as "other", and none as
  "collapse": its test for collapse (a consumption forecast below 1e-6 within 4,000 periods) is too strict,
  because forecasts fall toward zero slowly. `hikes.py` classifies a 30 by 30 grid on the same ranges with the
  collapse region of Lemma 2 (line `grid` of `hikes.txt`: 40 percent return, 60 percent collapse, none left
  over), and `fig.py` checks that every point of `grid.npy` that does not return enters that region
  (`fig.txt`: 921 points, none missing). Figure 1 labels these points as collapsing.
- In `hikes.txt` the threshold for `phi=1.0`, `gain=0.05`, `N=20` is printed as 0.0415; to more digits it is
  0.04146, and Table 1 has 0.041.
- The figures in the paper are the PNG files written by `fig.py` and `fig_separation.py`.
