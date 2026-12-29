# Conventions

## Coordinates

Two coordinate systems meet in scLR and they are **not** the same:

| where | convention |
|---|---|
| `TranscriptCatalog` tables (`genes`, `transcripts`, `exons`, `cds`, `junctions`, `events`) | **1-based inclusive** `[start, end]` |
| ggtracks / grammar plots (`tracks`, `coverage`, `sashimi`, `read_stack`, …) | **1-based half-open** `[xstart, xend)` |

Converting from the catalog to a track is `xstart = start`, `xend = end + 1`.
It is never the BED rule (`start - 1`): shifting the start would move an exon
boundary by one base in the other direction.

Spatial coordinates live in `obsm["spatial"]` as `float64` `[x, y]` — the
scverse convention, so column 0 is x (Visium `pxl_col_in_fullres`, Slide-seq
`xcoord`) and column 1 is y. `sclr.attach_spatial` writes them onto the
container and every modality; `sclr.pp.mirror_obsm` copies an existing one onto
the other modalities.

## QC columns

`pp.compute_qc` writes modality-qualified columns onto `mod["gene"].obs`,
because a `LongData` measures several modalities on the same cells and a bare
`total_counts` would be ambiguous. The gene-modality columns are the same
quantities the scanpy and Seurat tutorials call:

| scLR | scanpy | Seurat |
|---|---|---|
| `n_genes` | `n_genes_by_counts` | `nFeature_RNA` |
| `total_counts_gene` | `total_counts` | `nCount_RNA` |
| `pct_mito` | `pct_counts_mt` | `percent.mt` |
| `n_transcripts`, `total_counts_transcript` | — (transcript modality) | — |
| `n_junctions`, `total_counts_junction` | — (junction modality) | — |

`compute_qc` always recomputes from the matrices in the container; deposited
upstream QC columns (`nCount_RNA`, `nFeature_RNA`, …) may have been computed
on a different feature set and are not kept in sync.

## scanpy and Seurat interoperability

Every modality in `ld.mod` is an `AnnData` with the same cells in the same
order, so the standard scverse workflow runs on it directly: QC and filtering
(`pp.compute_qc`, `pp.filter_*`), normalization (`pp.normalize_total`,
`pp.log1p`), `sc.pp.highly_variable_genes`, `sc.pp.scale`, `sc.pp.pca`,
`sc.pp.neighbors`, `sc.tl.umap`, `sc.tl.leiden` and `sc.pl.*`. scLR wraps the
container-level tools (`tl.markers` calls `sc.tl.rank_genes_groups` and stores
its record arrays, so `sc.get.rank_genes_groups_df` reads the result) and adds
the isoform, junction and spatial layers; it defines no second AnnData type.
Embeddings written by scanpy live in `mod[...].obsm` like any other AnnData.

## Identifiers

- **Ensembl ids are the join key** between the matrices and the catalog
  (`var_names` ↔ `catalog.genes.index` / `catalog.transcripts.index`,
  `transcript.var["gene_id"]` for the transcript-to-gene link). Gene symbols
  are annotation (`var["gene_name"]`), never a key.
- Version suffixes (`ENSMUSG….8`) are handled by `pp.harmonize_ids`, which
  strips them for Ensembl ids only and rewrites the catalog together with the
  modalities.
- **Barcodes**: `obs_names` is the container's cell key and is made unique
  across samples by `sclr.concat` (`<barcode>-<sample_name>`);
  `obs["raw_barcode"]` keeps the barcode as the aligner wrote it, which is what
  the BAM `BC` tag is matched against.
- `obs["sample_name"]` ties a cell to a BAM row in `ld.bams`; without it the
  BAM tools cannot resolve a path.

## In place, or a copy

- `sclr.pp` and `sclr.tl` tools that change the container mutate it in place and
  return `None`; they take `copy=True` and then return the modified container
  instead. Nothing is mutated when validation fails.
- Exceptions, all in `sclr.pp`: the setters `attach_tcc`, `mirror_obsm` and
  `sync` are in place only (no `copy=`); `attach_junction_confidence` returns
  the number of junctions annotated, `coverage_profile` returns a DataFrame,
  and `attach_gene_sr` returns the attached modality.
- The catalog tools `classify_sqanti`, `predict_productivity` and `score_motifs`
  annotate the catalog they are given and `celltype_isoform_matrix` returns its
  table, so none of them takes `copy=`.
- Plotting functions never modify the container.

## Plotting

Two families with two contracts:

- **matplotlib exports** (`pl.qc_*`, `pl.dtu_volcano`, `pl.spatial`,
  `pl.isoform_*`, …) take `ax=`, `show=` and `save=`. `show=True` (the default)
  calls `plt.show()` and returns `None`; `show=False` returns the `Axes` (or
  `Figure`) so panels can be composed; `save=` writes the figure file. They
  render inside scLR's publication rc context.
- **ggtracks exports** (`pl.tracks`, `pl.coverage`, `pl.sashimi`,
  `pl.junction_arc`, `pl.read_stack`, `pl.browser`, `pl.editing_track`,
  `pl.tss_arch`, `pl.protein_domains`, `pl.gene_body_coverage`,
  `pl.splicing_order_arrows`, `pl.allelic_browser`) return a composable
  `ggplot` and take only `save=`, no `show=`. scLR hands ggtracks plain
  DataFrames in the ggtracks column contract — never a `LongData` or a
  `TranscriptCatalog`. The one catalog → mapper adapter is
  `pl.mapper_from_gene`.

## Optional dependencies

Heavy or niche dependencies are imported at call time and raise an
`ImportError` that names the extra to install (`pip install "sclr[bam]"`,
`[spatial]`, `[coordination]`, `[velocity]`, `[mofa]`, `[spliceai]`,
`[immune]`, `[scywalker]`, `[ucsc]`). `import sclr` loads neither matplotlib
nor scanpy; `import sclr.pl` brings in the plotting stack.
