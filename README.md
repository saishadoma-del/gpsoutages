# GPS Input-Output Model Sensitivity

Author: Saisha Doma, Dennies K. Bor, Edward J. Oughton, Terry W. Griffin, Robert S. Weigel, Trevor Gaunt, Pierre Cilliers, Lucy Wilkerson

This repository reproduces estimates of economic losses from disruptions to GPS services using the Leontief, Ghosh, and Inoperability Input-Output models. The implementation converts the original notebook calculations into validated Python modules, uses one matched set of dependency draws across all models, and records the configuration of each run.

## Reproduce the analysis

Install [uv](https://docs.astral.sh/uv/), clone the repository, and run:

```bash
uv sync --extra test --frozen
uv run reproduce-gps-io \
  --use-table data/source/use_tables.csv \
  --supply-table data/source/supply_tables.csv \
  --processed-dir data/processed/13sector \
  --output-dir results/reproduction \
  --figure-dir figures \
  --source-unit million_usd \
  --price-year 2023 \
  --table-vintage 2023 \
  --draws 10000 \
  --seed 42
```

The command rebuilds the canonical 13 sector tables, numerical summaries, Monte Carlo draws, figures, and a machine readable run manifest.

The 13 sector table is industry by industry. The BEA Use Table is commodity by industry, so the pipeline combines it with the Supply Table under the industry technology assumption. The allocation matrix D attributes each commodity's purchaser price value to domestic producing industries. Trade and transport margins follow the Supply Table's producer shares, including secondary producers, when they move from service commodities to purchased commodities. The direct requirements matrix is A = D B and final demand is f = D e. Industry rows are rescaled to the Use Table's output totals. The pipeline checks that gross output closes, x = A x + f, before computing either inverse. Closure is an accounting check under that rescaling. The run manifest separately records differences between source commodity totals and any allocation column sums above one. Pass `--table-construction use_direct` to reproduce the earlier construction that read the Use Table directly.

Generated outputs are written to `results/` and `figures/`. They are ignored by Git because they can be rebuilt from the tracked code and data.

The central 95% draw interval is the interval from the 2.5th to the 97.5th percentile across 10,000 Monte Carlo draws. It describes variation under the declared dependency distributions. It is not an observational confidence interval.

## Test the implementation

```bash
uv run pytest
```

The tests cover input validation, model identities, sector alignment, deterministic simulation, statistical summaries, and figure dimensions.

## Repository contents

- `gps_io/`: validated data, model, simulation, summary, and plotting modules
- `scripts/reproduce.py`: command line reproduction pipeline
- `tests/`: unit, regression, and scientific tests
- `data/source/`: compact BEA Use and Supply Tables used by the analysis
- `data/processed/`: canonical 13 sector inputs rebuilt by the pipeline
- `data/manifests/`: source provenance and checksum metadata

The source data snapshots are small enough to distribute with the code. Their origin, interpretation, and SHA-256 checksums are recorded in `data/manifests/bea-use-table.json` and `data/manifests/bea-supply-table.json`.

## Citation

Please cite the related work:

```bibtex

```
## Acknowledgements

DKB and EJO acknowledge support from the U.S. National Science Foundation (NSF) Division of Atmospheric and Geospace Sciences program under Award No. 2629145, "AI-enabled, Uncertainty-Aware Space Weather Risk Characterization and Mitigation for Satellite Operations." Any opinions, findings, conclusions, or recommendations expressed in this material are those of the authors and do not necessarily reflect the views of the National Science Foundation.

