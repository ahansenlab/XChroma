# XChroma

High-resolution, cell-type-specific 3D genome prediction and in silico mutagenesis.

XChroma predicts a 1-Mb contact map at 1-kb resolution from DNA sequence and chromatin accessibility. The same contact model can be applied to new cell types without retraining.

**DNA-only prediction and in silico mutagenesis.** [xatac](xatac/) learns sequence-to-accessibility mappings from experimental ATAC-seq, with one model per cell type. Its predicted accessibility, together with the DNA sequence, supplies the frozen XChroma model to predict how sequence edits alter genome folding in that cellular context.

## Zero-shot prediction across human cell types

<p align="center">
  <img src="zero-shot-predictions.png" alt="XChroma training and cell-type-specific DNA-only prediction. The same contact-model weights are reused with cell-specific predicted accessibility. Four MYC examples show ENCODE Hi-C (2026) in the upper-right triangle and XChroma DNA-only predictions in the lower-left at 1-kb resolution." width="960">
</p>

These DNA-only examples use cell-specific predicted ATAC-seq with the same frozen XChroma contact model across four human cell types. They show a **1-Mb interval at the MYC locus** at native **1-kb resolution**, with **ENCODE Hi-C (2026)** contacts above the diagonal and **XChroma DNA-only** predictions below it.

## Install and predict

```bash
pip install xchroma
xchroma predict --fasta sequence.fa --cell-type GM12878 --out result
```

Supply one **1,048,576-base DNA sequence**, in FASTA or plain text. XChroma
predicts the central **1 Mb** at **1-kb resolution**, saving an orange 3D-genome
map (`result/map.png`), numerical predictions (`result/prediction.npz`) and a
provenance manifest. Python 3.10–3.12 is supported. CUDA is selected when
available, otherwise inference runs on CPU.

The first run automatically downloads and verifies **one averaged contact
checkpoint and one averaged checkpoint for the selected cell type** (about
161 MB total). Later runs reuse the cache. Each checkpoint averages the
parameters of its ten original models; this is the website's 1+1 profile.
Available cells: **GM12878, HCT116, HepG2, K562 and THP-1**.

### Predict around a gene

```bash
xchroma predict --gene MYC --cell-type K562 --out MYC_K562
```

This finds the human gene in **hg38/GRCh38**, fetches only its surrounding
1,048,576-base reference DNA from [Ensembl](https://rest.ensembl.org/), and
predicts a **1-Mb map centered on the gene midpoint**. You do not need a DNA
file or a whole-genome download. The output records the gene and genomic
coordinates, and the reference sequence is cached for reuse.

Use `--center tss` to center on the Ensembl canonical transcript's transcription
start site instead. Gene symbols and Ensembl gene IDs are supported. Gene-name
input currently uses the human reference genome; supplied DNA still works as
before. Update an older installation with `pip install --upgrade xchroma`.

To download ahead of time or use the original ten-output ensemble:

```bash
xchroma download --cell-type GM12878
xchroma predict --fasta sequence.fa --cell-type GM12878 --out result --offline
xchroma predict --fasta sequence.fa --cell-type GM12878 --profile ensemble --out result_ensemble
```

For a reference-genome interval:

```bash
xchroma predict --genome-fa hg38.fa --assembly hg38 \
  --region chr8:127000000-128000000 --cell-type GM12878 --out result
```

See the [package guide](PACKAGE.md) for caching, measured ATAC inputs, model
profiles, calibration scope and output details. The original source interfaces
remain available in the [contact-model guide](xtrain/GETTING_STARTED.md),
[DNA-to-accessibility guide](xatac/README.md) and [metrics library](xbench/).
