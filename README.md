# Fault-aware action masking for V2G charger supervision

Simulation code for the paper *Fault-Aware Action Masking for Safe Vehicle-to-Grid
Charger Supervision under Departure-Time Uncertainty* (N. Karami, submitted to *Energies*).

It contains a switched model of a 20 kW bidirectional charger, an averaged session model
with a measured 62 kWh battery, a safety shield (action mask), rule-based, model-predictive
and deep-reinforcement-learning supervisors, and a CNN-LSTM fault classifier. Simulation only.

## Install

Python 3.11: `pip install -r requirements.txt`

## Data

| Input | Source | In this repository |
|---|---|---|
| Day-ahead prices 2025, TH_SP15_GEN-APND | CAISO OASIS | processed file |
| 2 m temperature 2025, Pasadena (ERA5) | Open-Meteo archive | processed file |
| Charging sessions 2019, Caltech and JPL | ACN-Data, https://ev.caltech.edu/dataset | **no**, see below |
| Battery parameters | doi:10.1109/REST54687.2022.10023130 | in `src/ev_env.py` |
| Tariff | PG&E Schedule EV2-A, Advice 7846-E | in `src/ev_env.py` |

ACN-Data sessions are not redistributed. Get your own free token from the ACN-Data site, set
it as the environment variable `ACN_TOKEN`, and download them with `fetch_acn.py`. Results per
session are left out for the same reason; `results/r1/summary.json` holds the aggregated values.

## Run (from `src/`)

| Step | Command |
|---|---|
| Sessions | `python fetch_acn.py caltech 2019`, then `python acn_sessions.py ../data/raw_acn/caltech_2019.json 2019`; the same for `jpl` with tag `jpl2019` |
| Shield property tests | `python test_shield.py` |
| Converter cases and grid-strength limits | `python converter_sim.py`, `python converter_r1.py map`, `python converter_r1.py full` |
| Train the agents (84 runs, about 4 h on 6 cores) | `python train_rl.py all`, then `V2G_EXPORT=lmp python train_rl.py` |
| Evaluate | `python eval_r1.py main info gamma soc0 param sensor hot caps fault shift jpl econ econrl`, then `V2G_EXPORT=lmp python eval_r1.py lmp lmprl` |
| Fault data and classifiers | `python fault_sim.py 3`, `python train_fdd.py`, `python fdd_r1.py <gen, genlong, train, trip, timing>` |
| Closed-loop fault | `python scenario_f.py` |
| Tables, figures and numbers of the paper | `python make_paper_assets.py` |

Random seeds are fixed in the scripts. `NPROC` sets the number of parallel processes. Set
`DP_CACHE` to an empty folder to store the plans of the MPCs and re-use them between scenarios;
the results do not change.
The trained agents (main results with a discount factor of 1, sensitivity study with 0.95 and
0.98) are in `results/rl_r1/` and the classifiers in `results/fdd/` and `results/r1/`.

## Use of AI

The code was written with Claude (Anthropic); see the paper for details.

## Licence

MIT, see `LICENSE`. The licence covers the code, not the third-party input data.
