# Data model

`LongData` and `TranscriptCatalog` come from
[lrdata](https://github.com/lrverse/lrdata) and are re-exported here
(`sclr.LongData is lrdata.LongData`); scLR defines no second container.
What scLR adds is the modality vocabulary and the tools that consume it.

## The container

A `LongData` is a MuData-shaped object with one cell axis shared by every
modality, a `TranscriptCatalog` and a BAM provenance table:

| level | holds |
|---|---|
| `ld.mod[name]` | an `AnnData` of cells × features (`X`, `layers`, `obs`, `var`, `obsm`, `uns`) |
| `ld.obs` / `ld.obsm` / `ld.obsp` | the MuData-level view across modalities (e.g. `uns["bams"]`, `obsm["wnn"]`) |
| `ld.catalog` | the `TranscriptCatalog` annotation tables |
| `ld.bams` | one row per sample: `sample_col`, `sample_name`, `path` |

`ld.n_obs` is the number of cells, `ld.n_vars` the size of the union of the
modalities' features. Every modality holds the same cells in the same order:
assigning a modality reorders it onto the container's cell axis when it has
the same cell set, and raises when a cell is missing. `sclr.pp.sync(ld)` is
the in-place alias for that check (`ld.align_to("gene")`), and
`sclr.pp.mirror_obsm(ld, key=...)` copies one modality's `obsm` entry onto the
others.

Per-cell metadata lives on `mod["gene"].obs`; the container-level `obs`
carries the sparse provenance columns `raw_barcode` and `sample_name`, which
are what BAM tools and `sclr.concat` use.

`sclr.concat` merges containers the way `anndata.concat` merges `AnnData`s,
with scLR's defaults so per-sample catalogs and modalities unite cleanly and
BAM provenance stays unambiguous: `join="outer"` (feature union),
`label="sample_name"` and `index_unique="-"` (each `obs_name` gets a
`-<sample_name>` suffix). Per-modality `var` columns and the catalog's event
table are dropped; restore the annotation with `mirror_catalog_columns` and
re-detect events with `catalog.detect_events()`. Two modalities that share a
feature namespace (`gene` / `gene_sr`) must first be separated with
`pp.qualify_modality_ids` if global `var`/`varm`/`varp` are present —
`sclr.concat` raises with that instruction.

## Modality keys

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

The reader that produces each container is the one matching the upstream
pipeline: `read_flames`, `read_isoquant`, `read_sicelore`,
`read_wf_single_cell`, `read_scywalker`, `read_targeted_panel`,
`read_visium_lr` and `read_slide_tags` return a `LongData`; `read_oarfish`,
`read_scalpel` and `read_10x_sr` return an `AnnData` that is merged into (or
refits) a container through `pp.refit_quantification`, `bam.recover_apa_from_bam`
or `attach_gene_sr`.

## The catalog

`ld.catalog` is annotation, independent of the quantified matrices:
`genes`, `transcripts`, `exons`, `cds`, `utr`, `junctions`, the detected
`events` table, and the sparse `tx2junctions` incidence matrix. It is built
from a GTF/GFF3 with `TranscriptCatalog.from_gtf`, or produced by a reader
(`build_catalog=True`). `catalog.detect_events()` fills the SUPPA2 event
definitions; its count is annotation-defined and can differ between `lrdata`
versions.

Query helpers: `transcripts_of_gene`, `get_exons`, `get_cds`, `get_junctions`,
`get_utr`, `exons_of`, `utrs_of`, `txs_containing`, `junction_ids_by_coords`,
`build_splice_graph`, `subset`, `rename_ids`.

Coordinates in the catalog are **1-based inclusive**.

## BAM provenance

`ld.bams` is a table of `sample_col` / `sample_name` / `path`. Register a BAM
with `ld.add_bam(path, sample_name=...)`, re-point an existing row with
`ld.update_bam_path(sample_name, path)`. Every `sclr.bam` walker resolves the
BAM through this table and maps alignments to cells through
`obs["raw_barcode"]`, scoped per sample — which is what keeps identical
barcodes from two slides apart.

## Identifier hygiene

Three helpers exist because upstream pipelines disagree on names:

| function | what it does |
|---|---|
| `pp.harmonize_ids` | strips an Ensembl version suffix (`ENSMUSG….8` → `ENSMUSG…`) across the catalog and every modality, rewriting `var` foreign keys; non-Ensembl ids are left alone |
| `pp.harmonize_junction_ids` | renames the `junction` modality from exon-boundary ids to the catalog's intron-span ids (needed before `pp.compute_psi`) |
| `pp.harmonize_barcodes` | strips/appends a literal barcode suffix, e.g. to move a container between the bare aligner barcode and the Space Ranger `-1` form |
| `pp.qualify_modality_ids` | prefixes one modality's `var_names` (`gene_sr` → `sr:…`) so the feature universe is globally unique; a catalog-keyed modality cannot be prefixed while a catalog is attached |
