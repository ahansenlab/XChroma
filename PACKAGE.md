# XChroma

Predict a cell-type-specific 3D genome from DNA. The command downloads the
required weights automatically on its first run and reuses the verified cache
on later runs. Computation runs on your own CPU or NVIDIA GPU.

## Install and predict

Use Linux or macOS with Python 3.10–3.12. For GPU inference, install the PyTorch build for your CUDA
platform first.

```bash
python -m pip install --upgrade xchroma
xchroma predict --fasta sequence.fa --cell-type GM12878 --out result
```

`sequence.fa` contains one **1,048,576-base** DNA sequence (FASTA or plain text,
A/C/G/T/N). The model predicts the central **1,000,000 bp** at **1-kb resolution**.
No reference genome or experimental ATAC file is needed for this input mode.

The first run downloads about **161 MB**: one shared 3D-genome checkpoint
(15 MB) and one checkpoint for the selected cell type (146 MB). Each is the
parameter average of its ten source checkpoints, so prediction requires one
forward pass through each model. Other cell types are not downloaded.

Outputs include `result/map.png`, `result/prediction.npz` and a provenance
manifest. The numerical matrix is in native **ln(O/E)** space; the PNG uses the
orange YlOrRd palette with display-only P1–P99 limits.

Available cell types are **GM12878, HCT116, HepG2, K562 and THP-1**. Names are
case-insensitive; `THP1` is accepted. The command selects CUDA when available,
otherwise CPU; use `--device cuda` or `--device cpu` to choose explicitly.

## Cache weights ahead of time

```bash
xchroma download --cell-type GM12878
xchroma predict --fasta sequence.fa --cell-type GM12878 --out result --offline
```

Weights are size- and SHA256-checked, downloaded atomically, and cached under
`~/.cache/xchroma`. Set `XCHROMA_CACHE_DIR` or pass `--cache-dir` to use another
location. `--offline` requires all requested weights to be present and valid.
`xchroma download` without a cell type fetches only the shared 3D-genome model.

## Use a reference genome interval

```bash
xchroma predict --genome-fa /path/to/hg38.fa --assembly hg38 \
  --region chr8:127000000-128000000 --cell-type GM12878 --out result
```

The indexed FASTA must include the full 1,048,576-base context centered on the
requested 1-Mb interval. Coordinates are 0-based and half-open.

For measured accessibility, supply `--atac-dir` instead of `--cell-type`, or
supply an already normalized predicted accessibility NPZ with `--atac-npz`.
These input formats remain documented in the
[inference guide](https://github.com/ahansenlab/XChroma/blob/main/xtrain/GETTING_STARTED.md).

## Averaged weights and the original ensemble

The default `--profile mean` uses the same ten-checkpoint parameter averages
validated for the XChroma website. This is distinct from averaging ten predicted
maps. To run the original output ensemble, choose `--profile ensemble`; it
automatically downloads the original ten contact checkpoints and the ten
accessibility checkpoints for the selected cell type.

```bash
xchroma predict --fasta sequence.fa --cell-type GM12878 \
  --profile ensemble --out result_ensemble
```

Both profiles retain the original architectures, input processing and
normalization. The four human benchmark cells use their registered training
calibrations. THP-1 uses the registered PPIF wild-type calibration, fixed across
sequence edits; this calibration has not been established as genome-wide.

## Existing source interfaces

The package retains `python -m xtrain.predict`, `python -m xatac.predict`,
`python -m xtrain.checkpoints.verify` and `xbench.metrics`. Their scientific
implementations are unchanged. The `xchroma atac` and `xchroma weights` commands
also retain their original arguments. Training workflows remain documented for
source checkouts in the repository.

Optional dependencies: `python -m pip install 'xchroma[prepare]'` for ATAC data
preparation, or `python -m pip install 'xchroma[metrics]'` for benchmark metrics.
To install a source checkout, run `python -m pip install .` in its root.

Source and license: [ahansenlab/XChroma](https://github.com/ahansenlab/XChroma).
