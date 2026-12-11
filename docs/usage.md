# XChroma

Predict a cell-type-specific 3D genome from DNA. The command downloads the
required weights automatically on its first run and reuses the verified cache
on later runs. Computation runs on your own CPU or NVIDIA GPU.

## Install and predict

Use Linux or macOS with Python 3.10–3.12. For GPU inference, install the PyTorch build for your CUDA
platform first.

```bash
pip install xchroma
xchroma predict --fasta sequence.fa --cell-type GM12878
```

`sequence.fa` contains one **1,048,576-base** DNA sequence (FASTA or plain text,
A/C/G/T/N). The model predicts the central **1,000,000 bp** at **1-kb resolution**.
No reference genome or experimental ATAC file is needed for this input mode.

The first run downloads about **161 MB**: one shared 3D-genome checkpoint
(15 MB) and one checkpoint for the selected cell type (146 MB). Each is the
parameter average of its ten source checkpoints, so prediction requires one
forward pass through each model. Other cell types are not downloaded.

Outputs include `sequence_GM12878/sequence_GM12878_3D_genome.png`,
`sequence_GM12878/sequence_GM12878_prediction.npz` and
`sequence_GM12878/sequence_GM12878_manifest.json`. The numerical matrix is in native **ln(O/E)** space; the PNG uses the
orange YlOrRd palette with display-only P1–P99 limits.

With **0.3.3 or later**, output filenames include the resolved gene symbol or
input filename, plus the cell type. Reference-interval filenames also include
the assembly and coordinates. DNA and accessibility intermediate files use the
same prefix; their contents and inference settings are unchanged. The manifest's
`files` object records the output filenames for scripts that consume the results.

After a successful prediction, XChroma opens the result folder on your local
desktop and prints its absolute path. Use `--no-open` for batch work. SSH and
headless sessions skip opening a window; a missing file manager never makes a
completed prediction fail.

With **0.3.2 or later**, `--out` is optional. The default directory is named
`GENE_CELL` for gene input or `filename_CELL` for DNA files. Existing default
names receive `_2`, `_3`, and so on. Add `--out my_folder` to choose a new
directory explicitly; existing paths are never overwritten. Supplied ATAC
inputs use `filename_ATAC` when `--out` is omitted.

Available cell types are **GM12878, HCT116, HepG2, K562 and THP-1**. Names are
case-insensitive; `THP1` is accepted. The command selects CUDA when available,
otherwise CPU; use `--device cuda` or `--device cpu` to choose explicitly.

## Predict around a gene

```bash
xchroma predict --gene MYC --cell-type K562
```

Gene mode automatically resolves a human gene in **hg38/GRCh38**, fetches its
surrounding **1,048,576-base** reference DNA, and predicts the central **1 Mb**.
The map is centered on the **transcription start site (TSS)** of Ensembl's
canonical transcript. This is where RNA transcription begins, placing the
gene's promoter region at the center with approximately 500 kb on either side.
No additional centering option is needed. This default requires version
**0.3.1 or later**.

Symbols and Ensembl gene IDs are supported. Annotation and regional reference
DNA come from the official [Ensembl REST service](https://rest.ensembl.org/).
Only the requested sequence is downloaded, not the entire genome. Queries are
cached under the XChroma cache; `--offline` can repeat a previously cached query
when the model weights are also cached.

The PNG labels the gene, cell type and genomic coordinates. `MYC_K562_prediction.npz`
contains the genomic interval, gene symbol and centering mode, and
`MYC_K562_manifest.json` records the resolved gene, annotation source and sequence hash.
Negative-strand genes retain the reference chromosome's forward orientation;
TSS selection accounts for the strand. Windows too close to a chromosome end
are rejected rather than padded or shifted. Unresolvable or ambiguous gene
names produce an error rather than selecting a different gene silently.

Gene mode currently supports human hg38 only and cannot be combined with
`--fasta`, `--region` or supplied ATAC. It uses reference DNA, not a cell line's
individual genotype. The model, cell-specific calibration and prediction
pipeline are the same as for a supplied DNA file. To update an older package:
`pip install --upgrade xchroma`.

## Cache weights ahead of time

```bash
xchroma download --cell-type GM12878
xchroma predict --fasta sequence.fa --cell-type GM12878 --offline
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
