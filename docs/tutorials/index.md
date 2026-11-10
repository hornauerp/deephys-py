# Tutorials

Notebooks from a raw recording to results. Each starts with a cell of parameters (paths,
metadata column names); set them to your data and run the notebook top to bottom.

| Notebook | Content |
|---|---|
| [1. Raw recordings to features](01_raw_to_features.ipynb) | Plan, configure and run the pipeline on MaxWell `.raw.h5` files; read a well's outputs |
| [2. Existing sortings](02_import_sortings.ipynb) | Import Kilosort outputs without raw data; segments and metadata |
| [3. Phenotyping](03_phenotyping.ipynb) | Feature tables, classification and regression with grouped cross-validation, dimensionality reduction, clustering, statistics |
| [4. Cell types](04_cell_types.ipynb) | Responders, seeds, label propagation, composition, cell-type-stratified features |
| [5. E/I analysis](05_ei_analysis.ipynb) | Network bursts, I/E ratios against rate-matched nulls, unit timing |
| [6. Transfer to external data](06_transfer.ipynb) | Label units from another preparation with a trained cell-type result |

To run a notebook non-interactively with other parameters (outputs are not saved unless
`--save` is given):

```bash
python docs/tutorials/run_notebook.py docs/tutorials/03_phenotyping.ipynb PROJECT="r'D:/my_project'"
```
