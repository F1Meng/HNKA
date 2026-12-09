# HNKA

HNKA is a single-cell atlas of human natural killer cells across tissues and disease contexts. This repository provides code for mapping new samples to the atlas and analyzing changes in NK-cell states. [Preprint](https://doi.org/10.64898/2026.10.22.760478)

[![HNKA study overview](assets/Overview.png)](assets/Overview.png)

<details>
<summary>HNKA disease extension</summary>

[![HNKA disease extension across tissues and disease conditions](assets/HNKAd.png)](assets/HNKAd.png)

</details>

## Installation

Linux, Python 3.9.

```bash
git clone https://github.com/F1Meng/HNKA.git
cd HNKA
python3.9 -m pip install -r scripts/requirements.txt
```

Normally, this installation takes about 10 to 20 minutes.

For query mapping:

```bash
python3.9 -m pip install -r scripts/requirements-mapping.txt
```

## Demo

A synthetic example is provided in [examples/](examples/).

```bash
python3.9 scripts/run_exceedance.py analyze --config examples/demo.yaml
```

The demo takes approximately 1–2 minutes on the tested system.

Example output: `outputs/demo/figures/mean_exceedance_density_acute.png`.

![Mean exceedance distributions from the synthetic demo](assets/demo_exceedance_density.png)

## Data and models

| Resource | Hugging Face repository |
| --- | --- |
| Atlas, cytokine stimulation data and exceedance reference | [HNKA](https://huggingface.co/datasets/F1Meng/HNKA) |
| scPoli mapping models | [HNKA-model](https://huggingface.co/F1Meng/HNKA-model) |
| Disease classification, COVID-19 severity and ICI response models | [NKceiver](https://huggingface.co/F1Meng/NKceiver) |

## Usage

[Mapping and exceedance analysis](scripts/README.md) · [NKceiver prediction](https://github.com/F1Meng/NKceiver)

## Citation

> Meng, F., Lin, P., Zhang, S., Li, T., Liu, Z., Ye, P., Zhong, C. & Zhou, Y. **Disease-associated NK-cell state remodeling reveals transcriptional profiles predictive of clinical phenotypes.** *bioRxiv* (2026). [doi:10.64898/2026.10.22.760478](https://doi.org/10.64898/2026.10.22.760478).

<details>
<summary>BibTeX</summary>

```bibtex
@article{meng2026hnka,
  author = {Meng, Fanyi and Lin, Peiran and Zhang, Shunjie and Li, Tianhao and Liu, Zili and Ye, Peng and Zhong, Chao and Zhou, Yuan},
  title = {Disease-associated {NK}-cell state remodeling reveals transcriptional profiles predictive of clinical phenotypes},
  journal = {bioRxiv},
  year = {2026},
  doi = {10.64898/2026.10.22.760478},
  url = {https://doi.org/10.64898/2026.10.22.760478}
}
```

</details>

## License

[MIT](LICENSE).
