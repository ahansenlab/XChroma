# XChroma

High-resolution, cell-type-specific 3D genome prediction and in silico mutagenesis.

[Preprint (bioRxiv)](https://www.biorxiv.org/content/10.64898/2026.12.04.771483v1)

XChroma predicts a 1-Mb contact map at 1-kb resolution from DNA sequence and chromatin accessibility. The same contact model can be applied to new cell types without retraining.

**DNA-only prediction and in silico mutagenesis.** [xatac](xatac/) learns sequence-to-accessibility mappings from experimental ATAC-seq, with one model per cell type. Its predicted accessibility, together with the DNA sequence, supplies the frozen XChroma model to predict how sequence edits alter genome folding in that cellular context.

## Zero-shot prediction across human cell types

<p align="center">
  <img src=".github/assets/zero-shot-predictions.png" alt="XChroma training and cell-type-specific DNA-only prediction. The same contact-model weights are reused with cell-specific predicted accessibility. Four MYC examples show ENCODE Hi-C (2026) in the upper-right triangle and XChroma DNA-only predictions in the lower-left at 1-kb resolution." width="960">
</p>

These DNA-only examples use cell-specific predicted ATAC-seq with the same frozen XChroma contact model across four human cell types. They show a **1-Mb interval at the MYC locus** at native **1-kb resolution**, with **ENCODE Hi-C (2026)** contacts above the diagonal and **XChroma DNA-only** predictions below it.

## Quick start

```bash
pip install xchroma
```

Use Python **3.10–3.12** on Linux or macOS. Inference runs on your own NVIDIA GPU
when CUDA is available, otherwise on CPU. To update an older installation, run
`pip install --upgrade xchroma`. Batch prediction, mouse references and the Python API below require **0.4.0 or later**.

### Gene name + cell type

```bash
xchroma predict --gene MYC --cell-type K562
```

XChroma finds the gene, downloads only the surrounding
reference DNA from [Ensembl](https://rest.ensembl.org/), and predicts a **1-Mb
3D-genome map centered on the transcription start site (TSS)** at **1-kb
resolution**. The TSS is where RNA transcription begins; centering on it places
the gene's promoter region in the middle of the map. XChroma uses the TSS of
Ensembl's canonical transcript. No DNA file, whole-genome download or additional
centering option is needed. Gene symbols and Ensembl gene IDs are accepted.
Human cells default to **hg38**, mouse cells to **mm39**; `--assembly hg38`,
`--assembly mm39` or `--assembly mm10` explicitly selects the reference DNA.

### DNA sequence + cell type

```bash
xchroma predict --fasta dna.txt --cell-type GM12878
```

Supply one **1,048,576-base** sequence containing A/C/G/T/N, in plain-text TXT
or single-record FASTA format. XChroma predicts the central **1,000,000 bp** at
**1-kb resolution**. You can supply an edited sequence in the same way.

### A list of genes or genomic regions

Put one gene per line in `genes.txt`, then run:

```bash
xchroma predict --genes genes.txt --cell-type K562 --out genes_K562
```

One model pair stays loaded for the batch. A result is saved for each input,
and `summary.tsv` lists the completed and failed rows. Resume an interrupted
batch with the same command plus `--resume`; verified completed rows are skipped.

For BED input, each interval's midpoint centers a 1-Mb prediction:

```bash
xchroma predict --bed regions.bed --genome-fa hg38.fa --assembly hg38 --cell-type K562
```

The reference FASTA must be indexed. BED coordinates are **0-based, half-open**;
no whole-genome inference or score calculation is requested by this command.

### Python / notebooks

```python
from xchroma import Predictor

with Predictor("K562") as model:
    myc = model.predict_gene("MYC")
    tp53 = model.predict_gene("TP53")
    matrix = myc.matrix  # 1000 × 1000, native ln(O/E)
    print(myc.output_dir)
```

Models load on demand and are reused. Repeating the same sequence, cell model,
reference context and inference settings reuses the verified local prediction
cache. Cached results do not run the GPU again. Python and batch calls do not
open file-manager windows.

### Cell types and results

Run `xchroma cells` for the available public cell types. Names are
case-insensitive; `THP1` and `A549` are accepted aliases. The selected cell model
and reference assembly are separate choices.

Results are saved automatically to `MYC_K562/` or `dna_GM12878/` for the examples
above. Add `--out my_folder` to choose a different location.
After a successful prediction, the result folder opens automatically on your
desktop. Use `--no-open` to turn this off; SSH and headless sessions skip it.
The command also prints the full path to your results.

Files include the gene and cell type (or the input filename and cell type).
For the MYC example:

| File | Contents |
| --- | --- |
| `MYC_K562_3D_genome.png` | Predicted 3D-genome map; gene mode includes the gene name and genomic coordinates |
| `MYC_K562_prediction.npz` | 1000 × 1000 numerical matrix in native ln(O/E), with coordinates and cell type |
| `MYC_K562_manifest.json` | Model, input and reference information for reproducing the prediction |

If the default directory already exists, XChroma adds `_2`, `_3`, and so on.
An explicit `--out` must name a new directory; existing results are never overwritten.

The first prediction automatically downloads **two averaged checkpoints**, about
**161 MB** in total: one shared XChroma model and one DNA-to-accessibility model
for the selected cell type. Each checkpoint is the parameter average of ten
source checkpoints, matching the default **xchroma.ai** inference profile.
Later runs reuse the weight and prediction caches; choosing another cell type
downloads only its cell-specific model. No manual weight setup is required.

See the [package guide](docs/usage.md) for batch inputs, resume, cache control, offline use, reference-genome intervals,
measured ATAC inputs, the original ten-output ensemble and calibration details.
For training and source interfaces, see the [contact-model guide](xtrain/GETTING_STARTED.md),
[DNA-to-accessibility guide](xatac/README.md) and [metrics library](xbench/).
