# scLR

A scverse-native, junction-first Python framework for long-read
single-cell transcriptomics.

Built on [**lrdata**](https://github.com/jefferyUstc/lrdata): scLR
re-exports `LongData` and `TranscriptCatalog` from there and provides
the analysis layer — readers, `pp` / `tl` / `pl` / `bam` / `ext`
functions, plus the multi-sample `sclr.concat`.

```text
AnnData  -> scanpy
MuData   -> muon
LongData -> scLR
```

## Install

```bash
pip install lrdata
git clone git@github.com:jefferyUstc/scLR.git
cd scLR
pip install -e .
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

# scLR enrichment on the catalog (module-level, mirroring muon):
sclr.tl.classify_sqanti(ld.catalog, reference_catalog)
sclr.tl.predict_productivity(ld.catalog)
sclr.tl.score_motifs(ld.catalog, fasta="path/to/ref.fa")

# BAM-backed analyses resolve paths from ld.bams:
sclr.bam.derive_junction_matrix(ld)
sclr.bam.classify_nascent_mature(ld)

# Multi-sample concat (scanpy-style; merges uns["bams"] automatically):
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
