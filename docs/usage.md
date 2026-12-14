# XChroma

Predict a cell-type-specific 3D genome from DNA. XChroma downloads the required
weights on the first run and computes locally on your CPU or NVIDIA GPU.
Version **0.4.1** adds gene/BED batches, reusable Python models, verified result
caching, and human/mouse reference lookup.

## Install and predict

Use Linux or macOS with Python 3.10–3.12. For GPU inference, install the PyTorch
build for your CUDA platform first.

```bash
pip install --upgrade xchroma
xchroma predict --gene MYC --cell-type K562
```

The map covers **1 Mb at 1-kb resolution**, centered on the transcription start
site (TSS) of Ensembl's canonical transcript. Only the surrounding reference DNA
is downloaded. Gene symbols and Ensembl gene IDs are accepted; `OCT4` resolves
to `POU5F1` in human and `Pou5f1` in mouse.

Human cells default to **hg38/GRCh38**, mouse cells to **mm39/GRCm39**. You can
choose the reference explicitly, independently of the cell model:

```bash
xchroma predict --gene Pou5f1 --cell-type MDP --assembly mm39
xchroma predict --gene Pou5f1 --cell-type MDP --assembly mm10
```

For mm10, the canonical mouse TSS is mapped to GRCm38 before fetching reference
DNA. Ambiguous mappings are rejected. Annotation, coordinate and DNA provenance
are recorded in the result manifest. Negative-strand genes keep the reference
chromosome's forward orientation; the strand is used to locate the TSS. A
window too close to a chromosome end is rejected, without padding or shifting.

An explicit point can use the same input, with a **1-based** position:

```bash
xchroma predict --gene 'mm10 chr8 127736230' --cell-type MDP
```

Run `xchroma cells` to list the available models. Names are case-insensitive;
`THP1` and `A549` are accepted aliases. `xchroma cells --profile ensemble` lists
cells with the original ten-checkpoint ensemble.

## Supply your own DNA

```bash
xchroma predict --fasta sequence.fa --cell-type GM12878
```

Supply one **1,048,576-base** sequence in FASTA or plain-text TXT, containing only
A/C/G/T/N. The central **1,000,000 bp** is predicted. An edited DNA sequence uses
the same command. No reference genome or experimental ATAC file is required.
Sequences are not silently padded, trimmed or changed.

For an indexed reference FASTA:

```bash
xchroma predict --genome-fa hg38.fa --assembly hg38 \
  --region chr8:127000000-128000000 --cell-type K562
```

Here `--region` is exactly **1 Mb**, with **0-based, half-open** coordinates.
The FASTA must contain the additional 24,288 bp on each side for the full model
context. Create its index beforehand with `samtools faidx hg38.fa`.

## Predict a gene list

Create `genes.txt` with one symbol or Ensembl gene ID per line:

```text
MYC
TP53
SOX2
```

Blank lines, `#` comments and an optional `gene`, `gene_symbol` or `gene_id`
header are accepted.

```bash
xchroma predict --genes genes.txt --cell-type K562 --out genes_K562
```

A single model pair is reused sequentially; XChroma does not launch a GPU task
for every row at once. Duplicate inputs remain separate rows and can reuse the
same verified numerical prediction. Each row gets its own directory. The
batch root contains:

| File | Contents |
| --- | --- |
| `summary.tsv` | Input, completion/error status, cache hit, result directory and matrix path |
| `batch_manifest.json` | Input/model/reference identity, row progress and output checksums |

A failed row is recorded and later rows continue. The process returns a nonzero
exit status if any row fails. This summary contains execution information;
it does not calculate enhancer–promoter scores.

## Predict BED intervals

```bash
xchroma predict --bed regions.bed --genome-fa hg38.fa --assembly hg38 \
  --cell-type K562 --out regions_K562
```

BED requires chromosome, start and end; column 4 optionally names each region.
Coordinates are **0-based, half-open**. Each interval's midpoint, rounded down
to a base, centers a fixed **1-Mb output**; the BED interval is not the output
window. The chromosome names must match the indexed FASTA. Every requested
native DNA context is checked before model loading. No chromosome-edge padding
or genome-wide scan is performed.

## Resume a batch

Repeat the same command and add `--resume`:

```bash
xchroma predict --genes genes.txt --cell-type K562 --out genes_K562 --resume
```

Resume requires explicit `--out`. XChroma checks the input, model hashes,
calibration, reference contexts and prediction options, then verifies saved
output checksums. Completed rows are skipped. Failed, interrupted or damaged
results are recomputed into a new attempt directory; earlier files are kept.
A changed input/model/options combination requires a new batch directory.

## Python / notebooks

```python
from xchroma import Predictor

with Predictor("K562", device="auto") as model:
    myc = model.predict_gene("MYC")
    tp53 = model.predict_gene("TP53")
    edited = model.predict_fasta("edited_sequence.fa")
    matrix = myc.matrix
    print(myc.output_dir, myc.cache_hit)
```

`matrix` is a NumPy array of shape `(1000, 1000)` in native **ln(O/E)** space.
`PredictionResult` also provides `.manifest`, `.output_dir` and `.cache_hit`.
The matrix loads when accessed, so a list of result objects does not itself
load all maps into RAM.

For a local reference:

```python
with Predictor("K562") as model:
    result = model.predict_region(
        "hg38.fa", "chr8:127000000-128000000", assembly="hg38", no_plot=True
    )
```

Models load only when needed and stay resident for repeated calls. At most one
contact model and one accessibility model are retained per `Predictor`; ensemble
members replace weights in those slots. Calls on the same instance are
serialized. Use a context manager or `.close()` to release the models. Avoid
creating many simultaneous predictors on one GPU.

Optional constructor arguments: `device`, `profile`, `cache_dir`, `offline`,
`threads` and `cache_results`. Prediction methods accept optional `out` and
`no_plot`; gene and reference methods also accept `assembly`. Python and batch
calls never open file-manager windows.

## Weights, cache and offline use

The default `--profile mean` downloads two parameter-averaged checkpoints,
about **161 MB** total: one shared 3D-genome model and one cell-specific
DNA-to-accessibility model. Only the selected cell model is downloaded. Weights
are SHA256- and size-checked, downloaded atomically and cached.

Completed numerical predictions have a separate local cache. Its identity
includes the DNA sequence, genomic context, model hashes, calibration and
inference implementation. A matching entry is checksum-verified and reused
without loading the models or running the GPU. Output labels, manifests and
plots are generated for the current request. A damaged cache entry is treated
as a miss. Cache hits do not regenerate accessibility intermediates.

Both caches live under `~/.cache/xchroma`, or `XCHROMA_CACHE_DIR` / `--cache-dir`.
Each cached numerical map takes about 8 MB; requested output folders are saved
separately. Use `--no-cache` to disable numerical result caching, or
`Predictor(..., cache_results=False)` in Python. This keeps weight caching.

```bash
xchroma download --cell-type GM12878
xchroma predict --fasta sequence.fa --cell-type GM12878 --offline
```

`--offline` prevents weight and reference downloads. A cached final prediction
can be used without weight files; a cache miss requires the weights locally.
Gene/coordinate queries also need their cached reference lookup and DNA.

## Output files and device choice

`--out` is optional. By default, results use `GENE_CELL/` or `filename_CELL/`.
Existing default names receive `_2`, `_3`, and so on. Explicit output paths must
be new, except when resuming a batch. Existing results are not overwritten.

For `MYC` / `K562`, the main files are:

- `MYC_K562_prediction.npz`: numerical map, coordinates, cell and model identity.
- `MYC_K562_3D_genome.png`: map in the orange palette, with display-only P1–P99 limits.
- `MYC_K562_manifest.json`: reference, input, model and runtime provenance.

The manifest's `files` object identifies filenames programmatically. Gene,
reference or input names and the cell type appear in filenames. Fresh inference
also saves the accessibility output; reference-query runs save the native DNA.

Single predictions open the result directory on a local desktop. Use `--no-open`
to disable this. SSH/headless sessions skip it. A file-manager failure does not
affect the result. Use `--no-plot` when only numerical outputs are needed.

CUDA is selected when available, otherwise CPU. Override with `--device cpu`
or `--device cuda`. `--threads` controls CPU threads (default 8). CPU inference
is slower but requires no GPU allocation.

## Original ensemble and measured accessibility

The mean profile uses parameter averages, distinct from averaging ten output
maps. Where the original checkpoints are published, choose the latter with:

```bash
xchroma predict --fasta sequence.fa --cell-type GM12878 --profile ensemble
```

Both retain their registered architectures, preprocessing and calibration.
Cell-specific conversion values are fixed across sequence edits. Mean-profile
calibration is recorded with the model registry; original ensemble identities
remain separate.

Existing measured-accessibility interfaces are unchanged. Use `--atac-dir`
instead of `--cell-type`, or `--atac-npz` for an already normalized predicted
accessibility input, with a reference and region as described in the
[inference guide](https://github.com/ahansenlab/XChroma/blob/main/xtrain/GETTING_STARTED.md).

The package also retains `python -m xtrain.predict`, `python -m xatac.predict`,
`python -m xtrain.checkpoints.verify`, `xbench.metrics`, `xchroma atac` and
`xchroma weights`. Optional dependencies: `pip install 'xchroma[prepare]'` for
ATAC preparation; `pip install 'xchroma[metrics]'` for metrics. Training remains
documented for source checkouts.

Source and license: [ahansenlab/XChroma](https://github.com/ahansenlab/XChroma).
