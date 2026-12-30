# Public teaching edition 0.1.2: accuracy and checks

Checked 30 December 2026. These are synthetic teaching helpers reconstructed from the published e3nn lectures, not the original research source or a reproduction of the private CFD simulations. The website's historical figures and numerical tables have not been regenerated or re-labelled as results of this reconstructed code.

## Installation and validation

A fresh Python 3.12 Linux x86-64 virtual environment installed the declared public requirements and CPU PyTorch. The notebook converter generated the 15 runnable notebooks; all 361 Python cells parsed, and generated local lesson links and remote media references resolved. The expanded helper smoke suite passed, including:

- surface-average condition, independently re-solving a rotated suspension, exact fixed-point map and Anderson convergence;
- O(3)/permutation and e3nn-vs-PyTorch checks, and deliberate rejection of nonfinite outputs;
- attention output parity, fully masked rows and finite backward gradients;
- independently computed shielding and a nonzero aggregate mixed difference;
- explicit input dtype, prediction without labels, non-overlapping train/test snapshot splits, timing history, metric definitions and a short fit.

The original 0.1.0 published helper release was exercised on this clean environment. Fully executed notebook lessons: 00, 01a, 01b, 02a, 02b, 02c, 02d, 03a, 05b and 05c (10 of 15). Lesson 01c stopped because the helper lacked its documented dtype argument; 05d and 05e encountered the missing cumulative training timing history. An intermediate 01c rerun then exposed a second inference-only bug: predict required labels even when only inputs had been supplied. All three helper API issues have been fixed and regression-tested in 0.1.1. The corrected 01c rerun completed all code cells in about 615 s, and the updated 00 and 01a notebooks also completed. This makes 11 of 15 distinct lessons exercised end to end across this audit, of which 00, 01a and 01c were re-exercised with the corrected helper API. The four remaining long training runs (05a, 05d, 05e and 05f) were stopped after substantial CPU execution, before any full notebook completion. 05d and 05e had advanced past the previously failing interfaces into multi-model training; 05a and 05f reached their empirical training sweeps. This is not complete end-to-end validation of all 15.

The reconstructed 01c rerun reproduced the qualitative warning that the toy backflow formula is a worse estimate than the sampled exterior mean, but not the old numerical values (relative lab error 5.054 versus 0.839 on the reconstructed run, rather than the website's saved 2.461 versus 0.499). Published empirical guards remain intact. Some long lessons compare against the original data-generation and training draws, and may report different scores or stop when an empirical threshold is not reproduced. No private simulation data, research weights or original helper source are supplied.

## Corrections

- Local installation now points to the exact public directory, notebook generator, and smoke test, not missing Jupyter Book build inputs. The original bibliography and interactive demonstrations are linked online.
- Numerical symmetry checks reject NaN/Inf; fully masked softmax rows produce zero and do not introduce NaN gradients; rotated snapshots actually re-solve their slip equations. Data input dtype, prediction without labels, training timers, split checking and pooled metric edge cases are documented and implemented.
- Added the aggregate mixed-difference proof for the shielding toy, distinguished structural expressiveness from fitted error and from changes to the particles' supplied context, completed the degenerate span argument, clarified coordinate symmetries with fixed periodic domains/forcing, qualified universal set-representation conditions and C2 cutoff/context claims, and added the course's pooled metric convention.
- The public avatar site is explicitly a reading publication: no private Avatar helper/package is supplied. The secondary-motion lesson now states the damped semi-implicit Euler stability bound for its actual update, rather than the undamped bound, and the kinematic tree wording excludes the root from the parent requirement. We did not rerun the original private Avatar notebooks.

The public reading pages retain their original design, interactive assets, saved code and outputs. Claims that depend on the unavailable original DNS or avatar artifacts remain attributed to the original reported experiments; this audit does not independently establish those numbers.


## Follow-up helper interface checks (0.1.2)

Lesson 05a inspects MiniB's per-block attention maps after a forward pass; that documented method was
missing from the reconstructed helper. Added it using the actual cached attention matrices. Three plotting
checks also exposed clipped vectors (axes scaled only around the arrow origins), dropped attention axis
and colour-bar labels, and training curves starting at epoch zero rather than epoch one. These were
corrected and regression-tested; the original website's plotted figures and saved outputs are unchanged.
