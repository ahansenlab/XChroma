# XChroma

XChroma predicts cell-type-specific 3D genome contacts at 1-kb resolution from
DNA and chromatin accessibility. DNA-only prediction first uses a cell-specific
xATAC model to supply the accessibility input.

This package runs on your own computer or GPU server. It does not send DNA to
xchroma.ai. Model checkpoints are downloaded separately from the official
[GitHub Releases](https://github.com/ahansenlab/XChroma/releases).

## Install

Python 3.10–3.12 is supported. For GPU use, install the PyTorch build appropriate
for your CUDA platform before installing XChroma.

```bash
python -m pip install xchroma
xchroma --version
xchroma --help
```

For data preparation or scoring, optional dependencies can be installed with
`python -m pip install 'xchroma[prepare]'` or `python -m pip install 'xchroma[metrics]'`.
To install from a source checkout instead, run `python -m pip install .` in the repository root.

## Predict a 3D genome map

Download the ten contact-model checkpoints from the official release and verify
them before prediction:

```bash
xchroma weights --weights-dir weights
xchroma predict \
  --genome-fa /path/to/hg38.fa \
  --atac-dir /path/to/cell_atac \
  --assembly hg38 \
  --region chr8:127000000-128000000 \
  --weights-dir weights \
  --device cuda \
  --out outputs/MYC.dna-atac
```

The output is a 1,000 × 1,000 matrix in `prediction.npz`, with a provenance
manifest. Replace `--device cuda` with `--device cpu --threads 8` to use a CPU.
Input coordinates are 0-based and half-open; an interval spans exactly 1 Mb.

For DNA-only inference, `xchroma atac` runs the existing cell-specific xATAC
predictor. Pass its normalized NPZ to `xchroma predict --atac-npz` as described
in the [DNA-only guide](https://github.com/ahansenlab/XChroma#predict-a-contact-map-from-dna-only).
Cell-specific checkpoints and their registered calibration are required.

## Existing interfaces

The package retains `python -m xtrain.predict`, `python -m xatac.predict`,
`python -m xtrain.checkpoints.verify` and the `xbench.metrics` modules. The
`xchroma` command is a thin dispatcher to those same implementations. It does
not change the published ten-checkpoint ensemble to the website's fast profile.

Training workflows remain documented for source checkouts in the
[repository](https://github.com/ahansenlab/XChroma); this package's command-line
entry points cover inference and weight verification.

Source code and license: [ahansenlab/XChroma](https://github.com/ahansenlab/XChroma).
