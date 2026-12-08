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

Each run also saves a compressed result snapshot; the five most recent runs per objective count are kept. Recreate the plots from the latest snapshot without training:

```bash
python mo_regression_2obj.py --plot-saved
python mo_regression_3obj.py --plot-saved
```

Pass a snapshot path after `--plot-saved` to replot a specific run. The figures include separate training-loss plots per objective, training/validation loss curves, and predictions for both the training and held-out validation samples.

## Neural style transfer
Three content images without a source link in Table C2 (Deer, Dolomites, Sitojaure) are available in "style_transfer/content_images".

The generated images for all 25 image sets B1-B25 (see Table C2) are available in "style_transfer/generated_images_2d".
