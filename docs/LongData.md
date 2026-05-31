# LongData in scLR

`LongData` is implemented in `lrdata` and re-exported by scLR. scLR
does not define a second container layer; it provides readers and
analysis functions that consume `lrdata.LongData`.

## Structure

```text
LongData
|
+-- .mod
|   +-- "gene"        AnnData, cells x genes
|   +-- "transcript"  AnnData, cells x transcripts
|   +-- "junction"    AnnData, optional cells x junctions
|   +-- "event"       AnnData, optional cells x splicing events
|   +-- "gene_sr"     AnnData, optional short-read gene matrix
|   +-- "editing"     AnnData, optional editing matrix
|   `-- "apa"         AnnData, optional polyA-site matrix
|
+-- .obs              global cell metadata shared by modalities
+-- .catalog          optional TranscriptCatalog
+-- .uns["bams"]      optional BAM provenance table
`-- .obs["raw_barcode"] optional BAM barcode emitted by upstream alignments
```

Every modality must contain the same cells. `LongData` reorders
modalities when the cell sets match and raises when a modality has
different cells.

## Access

Use MuData-style access:

```python
ld.mod["gene"]
ld.mod["transcript"]
"junction" in ld.mod
ld.catalog is not None
```

scLR analysis functions should guard only for the modalities they
actually need:

```python
if "junction" not in ld.mod:
    raise ValueError("this tool requires ld.mod['junction']")
```

## BAM Provenance

BAM paths are optional and live on the container:

```python
ld = sclr.read_flames("flames_out", bam_path="sample.bam")
ld.add_bam("other.bam", sample_name="other")
```

The BAM table is `ld.bams`, backed by `ld.uns["bams"]`, with one row per
`(sample_col, sample_name, path)`. Cells point to BAM rows through
`ld.obs[sample_col]`, usually `ld.obs["sample_name"]`. BAM walkers map
alignment barcode tags to cells with `ld.obs["raw_barcode"]`.

## IO

Use scLR's re-exported lrdata IO helpers:

```python
sclr.write_h5lr("sample.h5lr", ld)
ld = sclr.read_h5lr("sample.h5lr")
```
