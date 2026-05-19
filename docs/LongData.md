# LongData Structure

`LongData` is scLR's top-level container for long-read single-cell
transcriptomics. It subclasses `mudata.MuData`, keeps all measurement
matrices in `.mod`, and adds a fixed modality contract, typed convenience
aliases, clear modality-missing errors, and a `TranscriptCatalog` stored in
`.uns["catalog"]`.

## Mental Model

```text
LongData  (subclass of mudata.MuData)
|
+-- .mod                         # modality registry, dict-like
|   |
|   +-- "gene"        -- AnnData  # required
|   |   +-- X                    # cells x genes
|   |   +-- obs                  # canonical cell metadata
|   |   +-- var                  # gene metadata
|   |   +-- layers
|   |   +-- obsm
|   |   `-- uns
|   |
|   +-- "transcript"  -- AnnData  # required
|   |   +-- X                    # cells x transcripts / isoforms
|   |   +-- obs                  # aligned to gene.obs_names
|   |   +-- var                  # transcript metadata, gene_id, etc.
|   |   +-- layers               # proportion, clr, full_length_ratio, ...
|   |   +-- obsm
|   |   `-- uns
|   |
|   +-- "junction"    -- AnnData  # optional
|   |   +-- X                    # cells x junctions
|   |   +-- var                  # chrom/start/end/strand/gene_id/...
|   |   `-- layers               # counts, normalized, log1p, clr
|   |
|   +-- "event"       -- AnnData  # optional
|   |   +-- X                    # cells x splicing events, PSI matrix
|   |   +-- var                  # event_type, gene_id, alt_region, ...
|   |   `-- layers               # inclusion, exclusion
|   |
|   +-- "gene_sr"     -- AnnData  # optional paired short-read gene matrix
|   +-- "editing"     -- AnnData  # optional RNA-editing ratio matrix
|   `-- "apa"         -- AnnData  # optional alternative polyA-site counts
|
+-- .uns
|   +-- "catalog"     -- TranscriptCatalog
|   +-- "provenance"
|   +-- "bam_paths"
|   +-- "samples"
|   +-- "protocol"
|   `-- tool results: qc, dtu, switch, markers, ...
|
+-- alias properties
|   +-- .gene      -> .mod["gene"]
|   +-- .tx        -> require("transcript"); .mod["transcript"]
|   +-- .jc        -> require("junction"); .mod["junction"]
|   +-- .event     -> require("event"); .mod["event"]
|   +-- .gene_sr   -> require("gene_sr"); .mod["gene_sr"]
|   +-- .editing   -> require("editing"); .mod["editing"]
|   `-- .apa       -> require("apa"); .mod["apa"]
|
+-- presence flags
|   +-- .has_junctions
|   +-- .has_events
|   +-- .has_gene_sr
|   +-- .has_editing
|   +-- .has_apa
|   `-- .has_catalog
|
`-- helper methods
    +-- require(...)
    +-- validate(...)
    +-- mirror_obsm(...)
    +-- write_h5mu(...)
    +-- read_h5mu(...)
    +-- from_mudata(...)
    `-- copy(...)
```

In short:

```text
LongData does not directly store expression matrices.
LongData organizes multiple AnnData modalities and enforces that they share cells.
Each modality owns its own X / obs / var / layers.
The TranscriptCatalog lives in uns["catalog"], not in .mod.
```

## Access Patterns

When a modality is present, the alias and MuData-style access return the same
`AnnData` object:

```python
ld.tx is ld["transcript"] is ld.mod["transcript"]
```

The difference is error behavior. scLR aliases call `require()` for optional
or defensively checked modalities, so missing modalities raise
`ModalityMissingError` with a useful hint. Direct MuData access raises the
normal mapping error.

| Access | Code path | Returns | Missing modality behavior | Recommended use |
|---|---|---|---|---|
| `ld.tx` | `LongData.tx -> require("transcript") -> ld.mod["transcript"]` | transcript `AnnData` | `ModalityMissingError` | scLR code and user-facing workflows |
| `ld["transcript"]` | inherited `MuData.__getitem__` | transcript `AnnData` | usually `KeyError` | MuData-compatible access |
| `ld.mod["transcript"]` | direct modality mapping | transcript `AnnData` | usually `KeyError` | low-level/debug access |
| `ld.catalog` | `ld.uns["catalog"]` | `TranscriptCatalog` | `CatalogError` | catalog-aware tools |

The alias implementation is deliberately simple:

```python
@property
def tx(self) -> AnnData:
    self.require(TRANSCRIPT, _caller="LongData.tx")
    return self.mod[TRANSCRIPT]
```

`TRANSCRIPT` is the constant string `"transcript"`, so conceptually:

```python
@property
def tx(self):
    self.require("transcript", _caller="LongData.tx")
    return self.mod["transcript"]
```

`ld["transcript"]` is inherited from `mudata.MuData`:

```python
def __getitem__(self, index):
    if isinstance(index, str):
        return self.mod[index]
    else:
        return MuData(self, as_view=True, index=index)
```

## Modality Contract

| Modality key | Alias | Required | Presence flag | Main payload |
|---|---|---:|---|---|
| `"gene"` | `ld.gene` | Yes | not needed | cells x genes |
| `"transcript"` | `ld.tx` | Yes | no `has_transcripts`; it is required | cells x transcripts / isoforms |
| `"junction"` | `ld.jc` | No | `ld.has_junctions` | cells x splice junctions |
| `"event"` | `ld.event` | No | `ld.has_events` | cells x splicing events, PSI in `.X` |
| `"gene_sr"` | `ld.gene_sr` | No | `ld.has_gene_sr` | paired short-read gene matrix |
| `"editing"` | `ld.editing` | No | `ld.has_editing` | RNA-editing ratios |
| `"apa"` | `ld.apa` | No | `ld.has_apa` | polyA-site / APA counts |

`LongData` accepts only these modality keys. Unknown keys raise
`ValidationError` during construction.

## Construction Invariants

At construction time, `LongData` enforces the structural invariants that make
cross-modality analysis predictable:

| Invariant | Behavior |
|---|---|
| `"gene"` and `"transcript"` are required | Missing either raises `ModalityMissingError`. |
| Every modality value must be `AnnData` | Non-`AnnData` values raise `ValidationError`. |
| Unknown modality keys are rejected | Keys outside the scLR modality contract raise `ValidationError`. |
| Cells must match across modalities | Set mismatches in `obs_names` raise `CellAlignmentError`. |
| Cell order must match by default | Order mismatch raises when `strict=True`. |
| `strict=False` can reorder modalities | If cell sets match, non-gene modalities are reordered to match `gene.obs_names`. |

## Where Metadata Lives

Container-level metadata lives in `ld.uns`, not as custom top-level attributes.
Important keys include:

| Key | Meaning |
|---|---|
| `ld.uns["catalog"]` | `TranscriptCatalog`, accessed as `ld.catalog` |
| `ld.uns["provenance"]` | reader/tool provenance |
| `ld.uns["bam_paths"]` | BAM path references, opened on demand |
| `ld.uns["samples"]` | sample metadata |
| `ld.uns["protocol"]` | assay protocol metadata |
| `ld.uns["qc"]`, `ld.uns["dtu"]`, etc. | tool outputs |

The design keeps `LongData` close to `MuData` while making scLR's biological
contract explicit.
