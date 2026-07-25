"""``sclr.read_*`` reader — scalpel."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog
from sclr._resolvers import gene_modality
from sclr.core._reader_utils import (
    _reindex_with_zero_rows,
)


def read_scalpel(
    path: str | Path,
    *,
    sample: str | None = None,
    ldata: "LongData | None" = None,
    catalog: "TranscriptCatalog | None" = None,
    int_round: bool = True,
) -> AnnData:
    """Read SCALPEL ``<sample>_APADGE.txt`` into a ``mod["apa"]`` AnnData.

    SCALPEL's APA-aware DGE format (one row per ``<gene>***<transcript>``
    polyA-resolved feature, columns are cell barcodes; see SCALPEL
    ``src/merge_DGE_PRED.R``) is the input to this reader.

    Parameters
    ----------
    path
        SCALPEL output directory **or** the ``*_APADGE.txt`` file
        directly. When a directory is supplied, exactly one
        ``*_APADGE.txt`` must be present (or ``sample=`` must be set).
    sample
        Sample prefix when ``path`` is a directory with multiple files
        and you need to pick one. The selected file is
        ``<path>/<sample>_APADGE.txt``.
    ldata
        Optional :class:`LongData`. When provided:

        - cells are intersected with ``ldata.mod['gene'].obs_names`` (order
          forced to match);
        - the resulting AnnData is attached as ``ldata.mod['apa']``.

        When ``None``, the reader returns a standalone AnnData and the
        caller is responsible for attaching it (typically via
        ``ldata.mod['apa'] = ad``).
    catalog
        Optional :class:`TranscriptCatalog`. When provided, used to
        populate ``utr_length`` (3' UTR length per transcript) and
        ``chrom`` / ``strand`` for the resulting AnnData's ``var``.
        Without a catalog, ``utr_length`` is NaN and chrom/strand are
        empty — the rest of the contract still holds.
    int_round
        SCALPEL emits ``tr_counts = tr_prob × counts`` (float). When
        True (default), round to the nearest int32 — the modality is
        registered as count-like (sparse int) and this matches the
        downstream APA DTU machinery's expectation. Set False to
        preserve the float weights (and store them as float32 sparse).

    Returns
    -------
    AnnData
        Cells × polyA-sites (sparse), with VAR_APA_COLS-complete var
        and ``counts`` / ``proportion`` layers.

    Raises
    ------
    FileNotFoundError
        Path / file does not exist.
    ValueError
        Multiple ``*_APADGE.txt`` candidates without a ``sample=``
        disambiguator; or the file is malformed (missing the
        gene***transcript separator on any row).
    """
    apa_file = _resolve_scalpel_file(Path(path), sample=sample)
    raw = pd.read_csv(apa_file, sep="\t", index_col=0)

    if raw.empty:
        raise ValueError(
            f"read_scalpel: {apa_file} parsed to an empty DataFrame."
        )

    # SCALPEL row IDs: "<gene_name>***<transcript_name>".
    gene_names, tx_names = _split_scalpel_index(raw.index.astype(str))

    cells_in = list(raw.columns)
    # SCALPEL stores features (rows) × cells (cols); transpose for AnnData.
    values = raw.to_numpy()
    if int_round:
        values = np.round(values).astype(np.int32)
        X = sp.csr_matrix(values.T)
    else:
        X = sp.csr_matrix(values.T.astype(np.float32))

    gene_id_arr, chrom_arr, strand_arr, utr_len_arr, polya_pos_arr = (
        _enrich_scalpel_var(gene_names, tx_names, catalog)
    )

    # Stable, content-derived var IDs:
    # "<gene_id_or_name>:<tx_name>". The raw "GENE***TX" ID is preserved
    # in `var["scalpel_id"]` so the user can join back if needed.
    canonical_ids = [
        f"{g or gn}:{t}" for g, gn, t in zip(gene_id_arr, gene_names, tx_names)
    ]
    var = pd.DataFrame(index=pd.Index(canonical_ids, name=None))
    var["gene_id"] = gene_id_arr
    var["gene_name"] = gene_names
    var["transcript_id"] = tx_names
    var["chrom"] = chrom_arr
    var["polya_position"] = polya_pos_arr
    var["strand"] = strand_arr
    var["utr_length"] = utr_len_arr
    var["ip_motif"] = False  # SCALPEL already filters internal priming upstream
    var["scalpel_id"] = list(raw.index.astype(str))

    from sclr.bam.apa import VAR_APA_COLS
    ordered = [c for c in VAR_APA_COLS if c in var.columns] + [
        c for c in var.columns if c not in VAR_APA_COLS
    ]
    var = var[ordered]

    obs = pd.DataFrame(index=pd.Index(cells_in, name=None))

    # Proportion layer: per cell, sites within a gene sum to 1.
    proportion = _apa_proportion_within_gene(X, gene_id_arr if any(gene_id_arr) else gene_names)

    apa_ad = AnnData(
        X=X, obs=obs, var=var,
        layers={"counts": X.copy(), "proportion": proportion},
    )

    if ldata is not None:
        ref_cells = list(gene_modality(ldata).obs_names)
        common = [c for c in ref_cells if c in set(cells_in)]
        if not common:
            raise ValueError(
                f"read_scalpel: no overlap between SCALPEL cells "
                f"(n={len(cells_in)}) and ldata.mod['gene'].obs_names "
                f"(n={len(ref_cells)})."
            )
        apa_ad = apa_ad[common].copy()
        # LongData validation requires obs_name set equality with ldata.mod['gene'];
        # cells in ldata but absent from SCALPEL get a zero row.
        full = _reindex_with_zero_rows(apa_ad, ref_cells)
        ldata.mod['apa'] = full
        return full

    return apa_ad


def _resolve_scalpel_file(path: Path, *, sample: str | None) -> Path:
    """Locate the *_APADGE.txt file for SCALPEL output.

    Accepts a file directly OR a directory containing exactly one
    ``*_APADGE.txt`` (or with a ``sample=`` disambiguator).
    """
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"SCALPEL path not found: {path}")
    if sample is not None:
        candidate = path / f"{sample}_APADGE.txt"
        if not candidate.exists():
            raise FileNotFoundError(
                f"SCALPEL: {candidate} not found (sample={sample!r})."
            )
        return candidate
    candidates = sorted(path.glob("*_APADGE.txt"))
    if not candidates:
        raise FileNotFoundError(
            f"SCALPEL: no *_APADGE.txt files in {path}."
        )
    if len(candidates) > 1:
        names = [c.name for c in candidates]
        raise ValueError(
            f"SCALPEL: multiple APADGE files in {path}: {names!r}. "
            f"Pass sample= explicitly."
        )
    return candidates[0]


def _split_scalpel_index(idx: pd.Index) -> tuple[list[str], list[str]]:
    """Split SCALPEL ``<gene>***<transcript>`` row IDs into parallel arrays.

    Raises if any row is missing the separator — we do NOT silently
    treat malformed rows as gene-only / tx-only entries.
    """
    SEP = "***"
    genes: list[str] = []
    txs: list[str] = []
    bad: list[str] = []
    for s in idx:
        if SEP not in s:
            bad.append(s)
            continue
        g, t = s.split(SEP, 1)
        genes.append(g)
        txs.append(t)
    if bad:
        head = ", ".join(bad[:3])
        raise ValueError(
            f"read_scalpel: {len(bad)} row IDs missing '{SEP}' separator "
            f"(first few: {head}). SCALPEL APADGE rows MUST be of the form "
            f"'<gene_name>***<transcript_name>'."
        )
    return genes, txs


def _enrich_scalpel_var(
    gene_names: list[str],
    tx_names: list[str],
    catalog: "TranscriptCatalog | None",
) -> tuple[list[str], list[str], list[str], list[float], list[float]]:
    """Look up gene_id / chrom / strand / utr_length from the catalog.

    Returns five parallel arrays. Missing entries are filled with
    ``""`` (strings) or ``NaN`` (floats). UTR length is the length of
    the longest 3'UTR exon for the transcript when ``catalog.utr`` is
    populated; polya_position is the transcript's 3'-most end coord.
    """
    n = len(gene_names)
    gene_ids = [""] * n
    chroms = [""] * n
    strands = [""] * n
    utr_lens: list[float] = [np.nan] * n
    polya_pos: list[float] = [np.nan] * n
    if catalog is None:
        return gene_ids, chroms, strands, utr_lens, polya_pos

    if "name" in catalog.genes.columns:
        name_to_id = dict(
            zip(catalog.genes["name"].astype(str), catalog.genes.index.astype(str))
        )
    else:
        name_to_id = {}
    tx_meta: dict[str, tuple[str, str, int]] = {}
    for tx_id, row in catalog.transcripts[["chrom", "strand", "end", "start"]].iterrows():
        # 3' end is genomic end on +, genomic start on -.
        end_pos = int(row["end"]) if row["strand"] == "+" else int(row["start"])
        tx_meta[str(tx_id)] = (str(row["chrom"]), str(row["strand"]), end_pos)

    utr_lookup: dict[str, int] = {}
    if catalog.utr is not None and not catalog.utr.empty:
        # Either an explicit "utr3"/"utr5" column or just "utr" — degrade
        # to total UTR length if 3'/5' partition unavailable.
        utr_df = catalog.utr
        if "kind" in utr_df.columns:
            utr3 = utr_df[utr_df["kind"].astype(str).str.contains("3", case=False, na=False)]
        elif "type" in utr_df.columns:
            utr3 = utr_df[utr_df["type"].astype(str).str.contains("3", case=False, na=False)]
        else:
            utr3 = utr_df
        if not utr3.empty and "tx_id" in utr3.columns:
            spans = (utr3["end"].astype(int) - utr3["start"].astype(int)).clip(lower=0)
            utr_lookup = (
                spans.groupby(utr3["tx_id"].astype(str))
                .sum()
                .to_dict()
            )

    for i, (gn, tx) in enumerate(zip(gene_names, tx_names)):
        gid = name_to_id.get(gn, "")
        gene_ids[i] = gid
        meta = tx_meta.get(tx)
        if meta is not None:
            chroms[i], strands[i], polya = meta
            polya_pos[i] = float(polya)
        utr_len = utr_lookup.get(tx)
        if utr_len is not None:
            utr_lens[i] = float(utr_len)
    return gene_ids, chroms, strands, utr_lens, polya_pos


def _apa_proportion_within_gene(
    counts: sp.csr_matrix, group_keys: list[str]
) -> sp.csr_matrix:
    """Per (cell, gene) row-sum normalize. Same as bam.apa._normalize_proportion."""
    from collections import defaultdict
    if not any(group_keys):
        return sp.csr_matrix(counts.shape, dtype=np.float32)
    dense = counts.toarray().astype(np.float32, copy=False)
    out = np.zeros_like(dense, dtype=np.float32)
    by_gene: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(group_keys):
        if g:
            by_gene[g].append(i)
    for cols in by_gene.values():
        block = dense[:, cols]
        row_sums = block.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, cols] = np.where(row_sums > 0, block / row_sums, 0.0)
    return sp.csr_matrix(out)
