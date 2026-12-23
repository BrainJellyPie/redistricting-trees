# Redistricting trees

A redistricting tree is a short decision tree, or a sum of small trees, in which all possible boundaries of a feature vote on the side of each sample. Better boundaries receive more weight. This repository contains the method and the experiments that compare it with other rule-based methods.

```python
from redistricting_tree import RedistrictingTree

m = RedistrictingTree(rules=8).fit(X, y)     # y in {0, 1} is treated as classification
m.predict(X_new)
print(m.describe(feature_names))             # the rules in words
RedistrictingTree(rules=8, vote="ramp")      # compact form with two limits for each rule
```

## Files

| File in `src/` | Content |
|---|---|
| `vote.c`, `redistricting_tree.py` | the method; the C file is compiled with gcc on first use |
| `datasets.py` | list of the OpenML datasets, download and preparation |
| `comparison_methods.py`, `comparison_methods.R`, `optimal_trees.py` | comparison methods and their tuning parameters |
| `comparison_methods_extra.R`, `split_files.py` | helper functions for the methods in R and Python 3.12 |
| `run_comparison.py` | accuracy with up to 4, 8 and 16 rules, versions with one changed part |
| `run_generalization.py` | training gain and test error, stability, noise, training set size, simulations, voter turnout, bicycle rentals |
| `run_further_analyses.py` | search methods, tuning by the log loss, MARS in the generalization analyses, model size, squared bias and variance, hospital readmission |
| `summarize_scores.py` | mean scores, ranks and statistical tests |

## Requirements

Python 3.13 with the packages in `requirements.txt`, gcc, Python 3.12 with `pystreed`, and R with the packages `C50`, `partykit` and `earth`.

```bash
pip install -r requirements.txt
python3.12 -m venv py312 && py312/bin/pip install pystreed numpy scipy
export PY312=$PWD/py312/bin/python RSCRIPT=$(which Rscript)
```

## Run

```bash
cd src
python run_comparison.py
python summarize_scores.py
python run_generalization.py growth,stability,size,noise,simulation,turnout,bicycle
python run_further_analyses.py search,logloss,mars,values,sizes,variance,readmission
```

The datasets are downloaded from [OpenML](https://www.openml.org) on first use and stored in `data/`. Results are written to `results/`. FIGS breaks ties at random, and its scores can differ slightly between runs. The environment variables `DATA_DIR`, `WORK_DIR` and `WORKERS` set the folder of the datasets, the folder of temporary files and the number of parallel processes.
