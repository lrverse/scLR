# scLR

A scverse-native, junction-first Python framework for long-read single-cell transcriptomics.

## Install

```bash
git clone git@github.com:jefferyUstc/scLR.git
cd scLR
pip install -e .
```

## Quick look

```python
import sclr as lr

ld = lr.LongData({"gene": gene_adata, "transcript": tx_adata})
ld.gene             # AnnData of cells × genes
ld.tx               # AnnData of cells × transcripts
ld.has_junctions    # False
```
