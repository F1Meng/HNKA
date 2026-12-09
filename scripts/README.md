# Exceedance analysis

## Reference resources

Download the atlas and frozen reference from [HNKA](https://huggingface.co/datasets/F1Meng/HNKA), and mapping models from [HNKA-model](https://huggingface.co/F1Meng/HNKA-model).

From the repository root:

```bash
python3.9 -m pip install huggingface_hub
hf auth login
hf download F1Meng/HNKA hnka-atlas.h5ad reference/reference.json reference/geometry.npz reference/controls.csv.gz \
  --repo-type dataset --local-dir resources/HNKA
hf download F1Meng/HNKA-model healthy_reference/model_params.pt healthy_reference/attr.pkl healthy_reference/var_names.csv \
  --local-dir resources/HNKA-model
```

## Input data

H5AD with raw NK-cell counts in `X`, unique cell identifiers and gene symbols in `var_names`, `var["gene_name"]` or `var["feature_name"]`. At least 80% of the model's 3,000-gene panel must be present.

Query metadata in `obs`:

| Column | Content |
| --- | --- |
| `donor_id` | Donor identifier |
| `mapping_batch` | Batch condition for atlas mapping |
| `stimulation_condition` | Cytokine stimulation condition, including `No stimulation` controls; required for stimulation analysis |
| `stimulation_duration` | `acute` (2 days) or `chronic` (7 days); required for stimulation analysis |

Atlas fields: `pathological_context`, `disease_condition`, `tissue`, `nk_compartment`, `nk_state` and `atlas_partition` (`0`: reference; `1`: analysis, including Normal controls).

## Mapping and analysis

Set input and output paths in [external_query.yaml](configs/external_query.yaml):

```bash
python3.9 scripts/run_exceedance.py map --config scripts/configs/external_query.yaml
python3.9 scripts/run_exceedance.py analyze --config scripts/configs/external_query.yaml
```

Mapping writes `obsm["X_scpoliall"]`, `nk_compartment`, `nk_state` and their support values.

For stimulation analysis, use [perturbation.yaml](configs/perturbation.yaml), with unstimulated controls at each duration.

For mapped input, set `paths.mapped_h5ad` and run `analyze`. Required fields:

| Analysis | `obs` columns | `obsm` key |
| --- | --- | --- |
| External query | `donor_id`, `nk_compartment`, `nk_state` | `X_scpoliall` |
| Stimulation | `donor_id`, `stimulation_condition`, `stimulation_duration`, `nk_state`, `nk_state_support` | `X_scpoliall` |

Paths are relative to the YAML file. Custom input columns can be assigned through `obs_columns`.

To plot existing results:

```bash
python3.9 scripts/run_exceedance.py plot --config scripts/configs/external_query.yaml
```
