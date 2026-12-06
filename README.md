# Multi-Objective Learning to Predict Pareto Fronts Using Hypervolume Maximization

This repository contains the source code to train multiple neural networks for simple multi-objective (MO) regression as an illustration of the HV maximization approach described in arXiv preprint **[Multi-Objective Learning to Predict Pareto Fronts Using Hypervolume Maximization](https://arxiv.org/abs/2102.04523)**.

A full version of the manuscript's source code will be made available upon peer-review and publication of the manuscript.

Note: the source code is developed and tested on Linux platforms.

## Installation of dependencies
The pinned dependencies are legacy releases and are not compatible with Python 3.12. In particular, Matplotlib 3.4.3 fails to build on Python 3.12, and SciPy 1.4.1 requires NumPy below 1.24. After installing [uv](https://docs.astral.sh/uv/), use Python 3.8 in a virtual environment:

```bash
uv python install 3.8.20
uv venv --python 3.8.20 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
```

Regenerate the pip-compatible lockfile after changing dependencies with:

```bash
uv pip compile requirements.txt --python-version 3.8 --output-file requirements-lock.txt
```

## MO regression example with 2 losses
The following script runs MO regression as explained in the paper using the HV maximization approach for 2 MSE losses and saves the output figures in the folder "output_files/mo_regression".


mo_regression_2obj.py

## MO regression example with 3 losses
The following script runs MO regression as explained in the paper using the HV maximization approach for 3 MSE losses and saves the output figures in the folder "output_files/mo_regression".


mo_regression_3obj.py

## HV consistency variant A
The per-sample HV optimizer can optionally regularize network labeling while retaining its
HV-derived loss weights. Set `hv_consistency_level` in the regression config to:

- `"off"` to use the original HV optimizer (the default when the setting is omitted);
- `"order"` for the two-objective adjacent-order penalty;
- `"position"` for the soft relative-position EMA penalty (also used for three or more objectives).

The two-objective example enables `"order"` and the three-objective example enables
`"position"`. `hv_consistency_lambda` controls the maximum penalty weight (default `0.1`).
Training warms up and ramps this weight by default; `hv_consistency_warmup_fraction`,
`hv_consistency_ramp_fraction`, `hv_consistency_refresh_interval`,
`hv_consistency_width_threshold`, and `hv_consistency_ema_decay` can override those settings.
With consistency enabled, the returned `training_consistency` series records its width-weighted
order violation or relative-position error each iteration, alongside `training_hv`; rerun with
different lambda values to compare the HV-consistency trade-off.
These consistency variants are hypotheses built on the paper's setup and have not been
experimentally validated here. In particular, the trade-off coordinate is undefined when all
objectives are exactly zero; the implementation suppresses its penalty on collapsed fronts.

## Variant B
Set `mo_variant = "B"` to replace independent solution networks with one
`ConditionedNet`. The network receives a learned interpolation
`e(alpha) = (1-alpha) * e0 + alpha * e1` for each of the `n_mo_sol` positions.
The 2D and 3D regression scripts enable Variant B by default.

Variant B uses per-sample training. `variant_b_embedding_dim` controls the learned
embedding size (default `16`). Level 0 (`hv_consistency_level = "order"`) or Level 1
(`"position"`) consistency can still be used as a safeguard.

The scripts save a restart-ready result and model checkpoint at
`output_files/mo_regression/variant_b_2d_output.pt` or
`variant_b_3d_output.pt`. Reload one with:

```python
checkpoint = torch.load("output_files/mo_regression/variant_b_2d_output.pt")
output_dict = checkpoint["output_dict"]
```

## Neural style transfer
Three content images without a source link in Table C2 (Deer, Dolomites, Sitojaure) are available in "style_transfer/content_images".

The generated images for all 25 image sets B1-B25 (see Table C2) are available in "style_transfer/generated_images_2d".
