# scLR

<img src="_static/img/sclr_logo.svg#only-light" alt="scLR logo" align="right" width="280" markdown>
<img src="_static/img/sclr_logo_dark.svg#only-dark" alt="scLR logo" align="right" width="280" markdown>

**scLR** is a scverse-native framework for **isoform and single-molecule
analysis of long-read single-cell and spatial transcriptomics**. It is a *downstream* analysis layer: it
consumes isoform and junction quantifications from FLAMES, IsoQuant,
oarfish, sicelore, wf-single-cell, Scywalker and SCALPEL — plus the BAMs
behind them — and does not do fastq → align → barcode/UMI → isoform
discovery.

```python
import sclr

ld = sclr.read_flames("flames_out", gtf="annotation.gtf", build_catalog=True)
sclr.pp.compute_qc(ld)
sclr.pp.filter_cells(ld, min_genes=200, max_pct_mito=15)
sclr.tl.dtu(ld, "cell_type", method="dirichlet_multinomial")   # every pair of cell types
sclr.pl.dtu_volcano(ld, group_a="astrocyte", group_b="neuron")  # one of those pairs
```

The mental model is the scverse one, one level down:
`AnnData → scanpy`, `MuData → muon`, **`LongData → scLR`**.

## The container

`LongData` and `TranscriptCatalog` live in
[lrdata](https://github.com/lrverse/lrdata) and are re-exported here
(`sclr.LongData is lrdata.LongData`) — scLR defines no second container.
A `LongData` holds several `cells × features` modalities that all carry
the same cells in the same order, a `TranscriptCatalog` of annotation
tables, and a BAM provenance table.

Read lrdata's [data model](https://github.com/lrverse/lrdata/blob/main/docs/concepts/data-model.md)
for the container itself. What scLR adds is the vocabulary of modality
keys and the tools that consume them.

| Key | Contents | Written by |
|---|---|---|
| `gene` | gene counts — also the home for per-cell metadata | every reader |
| `transcript` | isoform counts | every reader |
| `junction` | split-read junction counts | `read_sicelore`, `bam.derive_junction_matrix` |
| `event` | PSI, with `inclusion` / `exclusion` layers | `pp.compute_psi` |
| `apa` | polyA-site counts | `read_scalpel`, `bam.recover_apa_from_bam` |
| `tss` / `tes` | 5′ / 3′ end-site counts | `bam.recover_tss_tes_from_bam` |
| `editing` | edited / unedited base counts | `bam.recover_editing_from_bam` |
| `allele` | single-molecule ref / alt / other variant counts | `bam.recover_alleles_from_bam` |
| `gene_sr` | short-read gene counts | `attach_gene_sr`, the spatial readers |

## Layout

| Namespace | What it does |
|---|---|
| `sclr.read_*` | one reader per upstream pipeline → a `LongData` |
| `sclr.pp` | QC, filtering, normalization, PSI, imputation, harmonization |
| `sclr.tl` | differential usage, splicing events, coordination, variability, trajectories, spatial |
| `sclr.pl` | matplotlib figures and ggtracks genome-browser panels |
| `sclr.bam` | derive modalities straight from BAM (needs the `[bam]` extra) |
| `sclr.ext` | bridges out to UCSC, ScIsoX, SPLISOSM |

## Results live in `uns`

Almost every `tl` function writes one payload with a fixed shape, so a
result can be found without knowing which tool produced it:

```python
sclr.tl.dtu(ld, "cell_type")
ld.mod["gene"].uns["dtu"]["tables"]["results"]   # canonical access path
```

Each payload carries `params`, `tables` and `summary`. Tables are indexed
by the features or contrasts they describe — `gene_id`, `event_id`,
`(gene_id, group_a, group_b)`, … — so a row identifies itself.

## Installing

Requires Python ≥ 3.11. Install from PyPI:

```bash
pip install sclr-python
```

Optional extras:

```bash
pip install "sclr-python[bam]"          # BAM-derived modalities (pysam)
pip install "sclr-python[scywalker]"    # Scywalker zstd reader (zstandard)
pip install "sclr-python[immune]"       # IgH CDR3 needle matching (rapidfuzz)
pip install "sclr-python[coordination]" # Leiden module detection (igraph, leidenalg)
pip install "sclr-python[spatial]"      # HSIC spatial tests (splisosm)
pip install "sclr-python[ucsc]"         # BigWig / UCSC track export (pyBigWig)
pip install "sclr-python[mofa]"         # joint_embedding(method="mofa")
pip install "sclr-python[velocity]"     # RNA velocity (scvelo)
pip install "sclr-python[spliceai]"     # score_motifs(method="spliceai")
```

Or install the latest development version from GitHub:

```bash
pip install git+https://github.com/lrverse/scLR
```

Optional dependencies are imported at call time and raise an
`ImportError` naming the extra to install. `import sclr` loads neither
matplotlib nor scanpy; `sclr.pl` brings in the plotting stack on first
access.
