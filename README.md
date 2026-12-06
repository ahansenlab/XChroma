# XChroma

High-resolution, cell-type-specific 3D genome prediction and in silico mutagenesis.

XChroma predicts a 1-Mb contact map at 1-kb resolution from DNA sequence and chromatin accessibility. The same contact model can be applied to new cell types without retraining.

**DNA-only prediction and in silico mutagenesis.** [xatac](xatac/) learns sequence-to-accessibility mappings from experimental ATAC-seq, with one model per cell type. Its predicted accessibility, together with the DNA sequence, supplies the frozen XChroma model to predict how sequence edits alter genome folding in that cellular context.

## Zero-shot prediction across human cell types

<p align="center">
  <img src="zero-shot-predictions.png" alt="XChroma training and cell-type-specific DNA-only prediction. The same contact-model weights are reused with cell-specific predicted accessibility. Four MYC examples show ENCODE Hi-C (2026) in the upper-right triangle and XChroma DNA-only predictions in the lower-left at 1-kb resolution." width="960">
</p>

These DNA-only examples use cell-specific predicted ATAC-seq with the same frozen XChroma contact model across four human cell types. They show a **1-Mb interval at the MYC locus** at native **1-kb resolution**, with **ENCODE Hi-C (2026)** contacts above the diagonal and **XChroma DNA-only** predictions below it.

## Install

Python 3.10–3.12 is supported. For GPU inference, install the PyTorch build for
your CUDA platform first.

```bash
python -m pip install xchroma
xchroma --version
xchroma --help
```

Model checkpoints are downloaded separately. The package runs locally on your
CPU or GPU and retains the existing `xtrain` and `xatac` interfaces below. See
the [package guide](PACKAGE.md) for the `xchroma` commands and optional dependencies.

## Predict a contact map from DNA and ATAC

After installing XChroma, download the ten contact-model checkpoint files from the [model release](https://github.com/ahansenlab/XChroma/releases/tag/main-model-avg10-30500-35000) into `weights/`:

```bash
python -m xtrain.checkpoints.verify --weights-dir weights
```

Supply a matching reference genome and chromatin-accessibility input:

```bash
python -m xtrain.predict \
  --genome-fa /path/to/hg38.fa \
  --atac-dir /path/to/cell_atac \
  --assembly hg38 \
  --region chr8:127000000-128000000 \
  --weights-dir weights \
  --device cuda \
  --out outputs/MYC.dna-atac
```

The output is a 1,000 × 1,000 contact map in `prediction.npz`, at 1-kb resolution. Use `--device cpu` for CPU inference. See the [inference guide](xtrain/GETTING_STARTED.md) for input formats and output values.

## Predict a contact map from DNA only

Use a cell-specific **xatac** model to predict accessibility, then pass its output
and the same DNA sequence to **XChroma**. The contact model and weights are the same
as above.

Download the ten GM12878 xATAC checkpoints, `xatac_models.json` and `SHA256SUMS`
from the [xATAC release](https://github.com/ahansenlab/XChroma/releases/tag/xatac-avg10-20261102)
into `weights/xatac/gm12878`, then predict accessibility with the fixed training
calibration. Use the matching indexed hg38 reference FASTA. See the
[xatac guide](xatac/README.md#pretrained-ensembles) for checksum verification,
other cell types and the scope of each calibration.

```bash
python -m xatac.predict \
  --checkpoint weights/xatac/gm12878/XChroma_xATAC_gm12878_step*.pt \
  --fasta /path/to/hg38.fa --assembly hg38 --chrom chr8 \
  --start 127000000 --end 128000000 \
  --xchroma-scale 1062.9903291441547 --gp99 6.207031 \
  --device cuda --output outputs/MYC.atac.npz
```

Then predict the contact map:

```bash
python -m xtrain.predict \
  --genome-fa /path/to/hg38.fa \
  --atac-npz outputs/MYC.atac.npz \
  --assembly hg38 \
  --region chr8:127000000-128000000 \
  --weights-dir weights \
  --device cuda \
  --out outputs/MYC.dna-only
```

The DNA-only map is saved as `outputs/MYC.dna-only/prediction.npz`. The predicted
accessibility is already normalized for XChroma; this command uses it directly.

For CPU inference, replace `--device cuda` with `--device cpu --threads 8`
in both commands. Verified 1-Mb DNA-only examples took 6.0–6.4 min
with eight CPU threads on Linux, after reference-context preparation.
