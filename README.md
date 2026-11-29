# Autonomous research over self-supervised objectives for EHR foundation models

Code for *Autonomous research over self-supervised objectives for EHR foundation models, tested across
scales and hospitals* (Lee et al.).

A coding agent (Claude Opus 5.5 in Claude Code) writes self-supervised pretraining objectives for a fixed EHR
transformer and hill-climbs on the 14 FoMoH clinical prediction tasks. Everything else is held fixed: data, tokenizer,
backbone, compute budget, probe and tasks. Candidates are screened at 0.96M parameters. They must then keep their lead
along a scaling ladder up to 86M parameters. The selected objective is then tested at two external ICU datasets and on
a Mamba-2 backbone.

> **Internal pre-publication snapshot for co-authors.** Please do not redistribute. This repository holds code only.
> Data, checkpoints and results stay on the study workstation (see `.gitignore`).

## Repository layout

| Path | Contents |
|---|---|
| `autoresearch/` | Fixed protocol: data loading (`data.py`), transformer backbone (`model.py`), Mamba-2 backbone (`model_mamba.py`), pretraining loop with token-budget accounting (`train.py`), FoMoH evaluation (`benchmark.py`), task lists and splits (`tasks.py`), supervised count baseline (`baselines.py`). |
| `autoresearch/objectives/` | Objective interface (`base.py`), loss components (`components.py`), baseline objectives CLMBR, MOTOR and CEHR-BERT (`baselines.py`), composable objectives and the random-search space (`composed.py`, `random_search.py`), template for new objectives (`candidate.py`). |
| `autoresearch/objectives/discovered/` | Every objective the agent wrote (see `AGENT_NAMES.md`). |
| `PROTOCOL.md` | The written protocol given to the agent (Supplementary Information). |
| `AGENT_NAMES.md` | Paper names (Agent 1–50) of the agent's objectives, with file, parents, operator and hypothesis. |
| `prepare.py` | Tokenizer and preprocessing (MEDS extracts to token arrays). |
| `run.py` | Pretrain and evaluate one objective (`train`), run the full FoMoH protocol on a checkpoint (`evalckpt`), run the count baseline (`baselines`). |
| `queue_runner.py`, `tiers.py` | Fault-tolerant experiment queue; scaling-ladder promotion and the selection rule. |
| `search_random.py` | Random-search control (150 trials). |
| `preds_eval.py`, `boot.py` | Saved test predictions and the paired patient-level bootstrap (1,000 Poisson(1) weights per test patient), used for every interval and P value. |
| `utility.py`, `utility_analysis.py`, `extended_tasks.py`, `horizon_tasks.py` | Clinical-utility evaluation, extended in-stay tasks and future-incidence tasks. |
| `analyze.py`, `smoke.py` | Leaderboards; one-batch smoke test for objectives. |
| `paper/` | Scripts that build every figure and table of the manuscript (see below). |
| `data_prep/` | Empirical check of the FoMoH task definitions. |

Every run writes its scores to `results/` (not included): one row per run in `results/runs.tsv`, per-task probe
results under `results/<fidelity>/`, full-protocol results under `results/full/` and clinical-utility outputs under
`results/utility/`. The agent also keeps `results/lineage.json` and `results/agent_journal.md`.

## Paper ↔ code

| Paper item | Script (in `paper/`) | Output |
|---|---|---|
| Fig. 1–6, Table 1 | `make_figures.py` (`fig1` … `fig6`, `table1`) | `figures/fig*_*.pdf`, `generated/` |
| Extended Data Fig. 1, Extended Data Table 1 | `dataset_stats.py` | `figures/ed_datasets.pdf`, `generated/ed_table_datasets.tex` |
| Extended Data Fig. 2, 5, 6, 7, 8, 9 | `make_figures.py` (`ed_random`, `ed_ranks`, `ed_pertask`, `ed_full`, `ed_groups`, `ed_future`) | `figures/ed_*.pdf` |
| Extended Data Fig. 3 | `make_figures.py` (`fig2`) | `figures/ed_search.pdf` |
| Extended Data Fig. 4 | `analysis_alpha.py` | `figures/fig_alpha_tradeoff.pdf` |
| Extended Data Tables 2–8, Supplementary Tables 1–6 | `extended_data.py` | `generated/ed_table_*.tex`, `generated/supp_table_*.tex` |
| Extended Data Table 9, number macros in the text | `make_figures.py` (`stats_table`, `stat_macros`, `macros`), `numbers_extra.py` | `generated/` |

The scripts read `results/`, so they run only where the study's results are present. Display names (Agent *k*,
CLMBR, …) come from `paper/names.py`, which reads `results/lineage.json`.

## Names used in the paper

| Paper | Code |
|---|---|
| CLMBR, MOTOR, CEHR-BERT | `clmbr`, `motor`, `mem` |
| Agent *k* (k = 1–50) | `autoresearch/objectives/discovered/oNNN_*.py` (see `AGENT_NAMES.md`; file ids keep the agent's own numbering) |
| Selected objective (Agent 45) | `discovered.o050_wntp_bag_c2f.Candidate` |
| Agent family (Agents 44, 45 and 49) | `o049_wntp_c2f`, `o050_wntp_bag_c2f`, `o054_wntp_tte` |
| Random-search trial *k* (k = 0–149; searches 0–49, 50–99 and 100–149) | `random:<k>` |
| XS, S, Base, Large, XL | `xs`, `s`, `m`, `l`, `xl` (Mamba-2: `xs_mamba` … `xl_mamba`) |
| Search (screening) score | `--fidelity screen`, column `score_mean_auroc` |
| Scaling ladder (Tiers 1–3) | `--fidelity scale` |
| Full FoMoH protocol | `--fidelity full` / `run.py evalckpt` |

The agent wrote 51 objectives. `o017_cpc` is excluded from all analyses so that the agent's search has 50 proposals,
the same as each random-search run. Its file and runs are kept so the record is complete.

## Splits

Each site has a training, validation (`tuning`) and test (`held_out`) split of patients. Pretraining uses only the
MIMIC-IV training split. Objectives are screened, promoted along the ladder and selected on the validation split
(`autoresearch.tasks.VAL_SPLIT`), using only the MIMIC-IV FoMoH score. `run.py` writes that score to `score_val` /
`per_task_val`. The test split (`autoresearch.tasks.TEST_SPLIT`) is used only to report results.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.10 on Apple silicon (PyTorch MPS backend, bfloat16 autocast); CUDA and CPU are also supported.
Import `torch` before `scikit-learn` (libomp; see `autoresearch/__init__.py`). Pretraining all runs of the study takes about
30 GPU-hours on one workstation.

## Data

MIMIC-IV v2.2, eICU-CRD and NWICU are available through PhysioNet to credentialed users who complete the required
training and sign the data use agreements. Each site is expected as a MEDS extract with the FoMoH task labels, under
`data/` or the directory given by the environment variable `EHR_DATA`:

```
<EHR_DATA>/<site>/data/*.parquet         MEDS events (subject_id, time, code, numeric_value)
<EHR_DATA>/<site>/metadata/              codes.parquet, subject_splits.parquet (train / tuning / held_out)
<EHR_DATA>/<site>/labels/<task>.parquet  FoMoH task labels (subject_id, prediction_time, boolean_value, split)
```

`<site>` is `mimic`, `eicu` or `nwicu`. Tokenize each site once. The vocabulary is built from MIMIC-IV training
patients and reused for every site.

```bash
python prepare.py --site mimic --site eicu --site nwicu
```

## Running the study

**1. Search.** Baseline and agent objectives are screened at XS with 8M tokens:

```bash
python run.py train --objective clmbr --size xs --budget 8M --fidelity screen --seed 0
python run.py train --objective discovered.o050_wntp_bag_c2f.Candidate --size xs --budget 8M --fidelity screen
```

The agent's loop is described in `PROTOCOL.md`. A new objective is a file in `autoresearch/objectives/discovered/` that
defines a class `Candidate`. Check it with `python smoke.py discovered.<file>.Candidate`.

**2. Random-search control** (150 trials, three searches of 50):

```bash
for k in $(seq 0 149); do echo "random:$k xs 8M 0 screen random-search" >> results/queue.txt; done
python queue_runner.py
```

**3. Scaling ladder** (32M tokens, five pretraining seeds per run, `tiers.LADDER_SEEDS`; scores are averaged over seeds). Tier 1 retrains every objective at XS. Tier 2
takes the top eight agent objectives and the baselines to S and Base. Tier 3 takes the top three to Large and XL, to
8M and 128M tokens at Base, and to local pretraining at eICU-CRD and NWICU. Mamba-2 runs use the same objectives with
the `_mamba` size presets.

```bash
python tiers.py rebuild     # queue Tier 1
python queue_runner.py
python tiers.py promote     # after each tier, queue the next one
python tiers.py select      # selection rule: highest mean validation score over XS, S and Base
```

**4. Full FoMoH protocol, test predictions and clinical utility**

```bash
python run.py evalckpt --run-id <run_id>
python preds_eval.py
python utility.py <run_id>
python utility_analysis.py
```

**5. Figures and tables**

```bash
cd paper
python make_figures.py
python extended_data.py
python dataset_stats.py
python analysis_alpha.py
python numbers_extra.py
```

## Model weights

The weights of every pretrained model will be released on the Hugging Face Hub on publication. They are not kept in this repository (`checkpoints/` is ignored).

## Citation

```bibtex
@article{lee2026autonomous,
  title  = {Autonomous research over self-supervised objectives for {EHR} foundation models, tested across scales and hospitals},
  author = {Lee, Simon A. and Sha, Jiahang and Sun, Minghui and Wang, William Ke and Jeong, Moonseong and Jing, Zilin and
            Choi, Young Sang and Cornelis, Louisa and Esmaeilpour, Zeinab and Heydari, Ali and Metwally, Ahmed and
            Zhou, Hao and Xu, Xuhai and Joshi, Shalmali and Wang, Wei and Chiang, Jeffrey N.},
  year   = {2026}
}
```
