# NRMSE versus R²

:::{admonition} Coming soon
:class: note
This lesson is **coming soon**.
The learning goals and outline below are fixed; the notebook will follow the course template.
:::

## What you will learn

- define R² and NRMSE and the relation NRMSE_std² = 1 - R²
- show how the target variance and mean change R² for the same error

## Outline

Compares metrics on toy snapshots with different flow intensity, explaining when R² flatters or punishes a model and why a fixed normalisation is needed to compare cases.


## Metric convention used in these notebooks

For prediction vectors `p_i` and target vectors `y_i`, let SSE be the sum of squared prediction errors
and SST the sum of squared target deviations from the per-component target mean. The helpers use
`R² = 1 - SSE/SST` and `NRMSE_std = sqrt(SSE/SST)` over the same rows and components. This is
normalisation by the pooled target standard deviation, not by a value range or a mean magnitude.
The identity `NRMSE_std² = 1 - R²` follows immediately. Both normalised scores are undefined for a
constant target (SST = 0); the public helpers return NaN in that case. Ordinary RMSE remains defined.
Use the same target and split in comparisons, and do not compare R² across differently centred or
normalised targets without explaining the convention.
