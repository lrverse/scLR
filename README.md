[![PyPI](https://img.shields.io/pypi/v/sclr-python.svg)](https://pypi.org/project/sclr-python/)
[![Tests](https://github.com/lrverse/scLR/actions/workflows/tests.yml/badge.svg)](https://github.com/lrverse/scLR/actions/workflows/tests.yml)
[![Docs](https://readthedocs.org/projects/sclr/badge/?version=latest)](https://sclr.readthedocs.io/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/lrverse/scLR/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://github.com/lrverse/scLR/blob/main/pyproject.toml)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lrverse/scLR/main/docs/_static/img/sclr_logo_dark.svg">
  <img src="https://raw.githubusercontent.com/lrverse/scLR/main/docs/_static/img/sclr_logo.svg" align="right" width="280" alt="scLR logo">
</picture>

# scLR

A scverse-native Python framework for isoform and single-molecule analysis
of long-read single-cell and spatial transcriptomics.

Built on [**lrdata**](https://github.com/lrverse/lrdata): scLR
re-exports `LongData` and `TranscriptCatalog` from there and provides
the analysis layer — readers, `pp` / `tl` / `pl` / `bam` / `ext`
functions, plus the multi-sample `sclr.concat`.

```text
AnnData  -> scanpy
MuData   -> muon
LongData -> scLR
```

## Install

Requires Python ≥ 3.11. Install from PyPI:

```bash
pip install sclr-python
```

With BAM-backed analysis support (`pysam`):

```bash
pip install "sclr-python[bam]"
```

Available optional extras (defined in `pyproject.toml`) are `bam`,
`scywalker`, `immune`, `coordination`, `spatial`, `ucsc`, `mofa`, `velocity`,
and `spliceai`; a function that needs one raises an `ImportError` naming it.

Or install the latest development version from GitHub:

```bash
pip install git+https://github.com/lrverse/scLR
```

## Quick look

```python
import sclr

# Read a FLAMES output directory with BAM provenance attached.
ld = sclr.read_flames(
    "path/to/flames_out",
    gtf="path/to/annotation.gtf",
    build_catalog=True,
    bam_path="path/to/sample.bam",
    sample_name="sample_A",
)

ld.mod["gene"]            # AnnData of cells × genes
ld.mod["transcript"]      # AnnData of cells × transcripts
ld.catalog                # TranscriptCatalog
ld.bams                   # one row per (sample_col, sample_name, path)

# Catalog-annotation tools take the catalog, not the LongData:
sclr.tl.classify_sqanti(ld.catalog, reference_catalog)
sclr.tl.predict_productivity(ld.catalog)
sclr.tl.score_motifs(ld.catalog, fasta="path/to/ref.fa")

# BAM-backed analyses resolve paths from ld.bams:
sclr.bam.derive_junction_matrix(ld)
sclr.bam.classify_nascent_mature(ld)

# Multi-sample concat (union of features; merges the catalogs and uns["bams"]):
merged = sclr.concat(
    [
        sclr.read_flames("flames_A", sample_name="A", bam_path="A.bam"),
        sclr.read_flames("flames_B", sample_name="B", bam_path="B.bam"),
    ]
)

sclr.write_h5lr("merged.h5lr", merged)
```

## Data Contract

`LongData` lives in `lrdata`; scLR functions consume it. Access
modalities through `ld.mod["gene"]`, `ld.mod["transcript"]`,
`ld.mod["junction"]`, and so on. Catalog-aware tools use `ld.catalog`.
BAM-backed tools resolve paths from `ld.bams` and map alignments to
cells via `ld.obs["raw_barcode"]`.

Every modality is `cells × features` and all of them carry the same
cells in the same order. The keys scLR reads and writes:

| Key | Contents | Written by |
|---|---|---|
| `gene` | gene counts — the cell-metadata home | every reader |
| `transcript` | isoform counts | every reader |
| `junction` | split-read junction counts | `read_sicelore`, `bam.derive_junction_matrix` |
| `event` | PSI, with `inclusion` / `exclusion` layers | `pp.compute_psi` |
| `apa` | polyA-site counts | `read_scalpel`, `bam.recover_apa_from_bam` |
| `tss` / `tes` | 5′ / 3′ end-site counts | `bam.recover_tss_tes_from_bam` |
| `editing` | edited / unedited base counts | `bam.recover_editing_from_bam` |
| `allele` | single-molecule ref / alt / other variant counts | `bam.recover_alleles_from_bam` |
| `gene_sr` | short-read gene counts | `attach_gene_sr`, the spatial readers |

Only `gene` is assumed to exist package-wide; each tool resolves what
it needs through `LongData.require(name)`, which raises with the
available keys rather than a bare `KeyError`.

## Documentation

Full API reference and usage guides are available at [sclr.readthedocs.io](https://sclr.readthedocs.io/).
