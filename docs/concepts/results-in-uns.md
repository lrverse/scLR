# Results live in `uns`

Almost every `tl` function writes one payload with a fixed shape, so a
result can be found without knowing which tool produced it:

```python
sclr.tl.dtu(ld, "cell_type")
ld.mod["gene"].uns["dtu"]["tables"]["results"]   # canonical access path
```

A payload is always `{"params", "tables", "summary"}`:

| key | contents |
|---|---|
| `params` | what was run: the arguments that change the meaning of the result |
| `tables` | DataFrames keyed by role — `results`, `per_feature`, `per_group`, `edges`, `scores`, `edge_class`, `module_activity`, … |
| `summary` | the headline numbers (counts tested / significant, group labels, thresholds) |

Tables are indexed by the features or contrasts they describe — `gene_id`,
`event_id`, `(gene_id, group_a, group_b)`, … — so a row identifies itself.

## Where a result is written

| destination | functions |
|---|---|
| `mod["gene"].uns[key_added]` | `dtu`, `die`, `dsplice`, `switch`, `markers`, `classify_dtu_vs_dge`, `splicing_variability`, `differential_variability`, `isoform_diversity`, `isoform_coexpression`, `differential_utr3_length`, `coordinated_splicing`, `coordinated_features`, `differential_coordination`, `traj_switch`, `apa_test`, `alt_tss_test`, `alt_tes_test`, `spatial_isoform_test` |
| `ld.uns[key_added]` (container level) | `rbp_association`, `predict_cis_splicing`, `call_igh_clones` |
| `obsm` / `obsp` / `obs` / `layers` / tool-specific `uns` | the embedding, graph, clustering and velocity tools: `joint_embedding` (`obsm["X_joint"]`, `uns["X_joint"]`), `wnn` (`obsm["wnn"]`, `obsp["wnn_connectivities"]`, `obs["<mod>:wnn_weight"]`, `uns["wnn"]`), `cluster_by_splicing` (`obs["splicing_cluster"]`, layers), `gene_velocity` / `isoform_velocity` (scVelo layers and `var` columns), `celltype_isoform_matrix` (`ld.uns`) |
| the `TranscriptCatalog` | `classify_sqanti`, `predict_productivity`, `score_motifs` annotate the catalog passed in |

`key_added` names the destination key in every case, so two runs of the same
tool can be kept side by side.

## Reading a payload back

Plotting functions read the payload by key, which is why `pl` calls take
`key=`:

```python
sclr.pl.dtu_volcano(ld, group_a="astrocyte", group_b="neuron")        # reads uns["dtu"]
sclr.pl.differential_variability_volcano(ld, key="dv_metastasis")     # a renamed key_added
```

The container-level vs modality-level distinction matters for lookups:
`ld.uns["rbp_association"]`, but `ld.mod["gene"].uns["dtu"]`.
