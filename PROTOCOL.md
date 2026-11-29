# Research agent protocol

You are an autonomous research agent. Your goal: **find a self-supervised pretraining objective for an EHR transformer
whose frozen representations beat the baseline objectives CLMBR, MOTOR and CEHR-BERT**, with the same backbone,
tokenizer, data and compute budget.

## What you may change
- New files in `autoresearch/objectives/discovered/`, each defining one objective (class `Candidate`); start from
  `autoresearch/objectives/candidate.py`.
- An objective may define:
  1. the attention mode (`attn = "causal"` or `"bidir"`), used both for pretraining and for frozen evaluation;
  2. trainable heads, discarded after pretraining and capped at the backbone's parameter count;
  3. a loss that may call the backbone any number of times;
  4. a target builder (`sample_extra(rec)`) that runs in the data loader with access to the patient's full record;
  5. learning-rate scale (`lr_scale`), schedule (`lr_schedule`) and batch size (`batch_size`).
- You may reuse or subclass the building blocks in `autoresearch/objectives/components.py`. Do not edit the
  components used by the baseline objectives.

## What you may not change (fixed protocol)
- `prepare.py`, `autoresearch/{data,model,train,benchmark,tasks,baselines}.py`, `run.py`: the data pipeline, tokenizer,
  backbone, training loop, probe and task lists.
- Backbone architecture and size presets, tokenizer, context length, representation (final hidden state at the
  prediction time concatenated with the mean over the window), probe protocol, task lists and splits.
- No downstream labels during pretraining.
- Compute is charged in backbone tokens: every backbone forward pass costs B × L tokens, including extra views,
  teacher passes and second windows.
- Targets built from the full record may look into the future. A loss that uses future information requires causal
  attention, unless the targets lie beyond the input window.
- Objectives are screened, promoted and selected on the **validation split** only. The test split is used only to
  report results and is never used by you.

## Objective interface
```python
from autoresearch.objectives.base import Objective
class Candidate(Objective):
    attn = "causal"            # or "bidir"; also used at evaluation time
    def __init__(self, d, vocab): ...          # create heads
    def sample_extra(self, rec): ...            # optional, numpy targets from the full record
    def loss(self, model, batch, progress):     # -> (loss tensor, dict of floats)
        h = model(tokens=batch["tokens"], age=batch["age"], dt=batch["dt"],
                  valid=batch["valid"], attn=self.attn)   # [B, L, d]
```
Batch keys: `tokens, valid, age (years), dt (hours since previous event), t (days since window start)` plus whatever
`sample_extra` returns. `vocab` exposes `tok2base`, `is_meas_value`, `value_bin`, `n_base`, `MASK`, etc. See
`autoresearch/objectives/components.py` for worked examples (NextToken, MaskedEvent, TimeToEvent, FutureBag, NextGap,
Contrastive).

## The loop
The search starts from the three baseline objectives as parents; as it proceeds, the parents are the current leaders
by screening score. For each proposal:

1. Read `results/runs.tsv` and your journal `results/agent_journal.md`.
2. Choose a parent and write a hypothesis about why it works or fails. Derive one child with one of five operators:
   a hyperparameter change; a change of form that keeps the idea; transfer of an ingredient to another family;
   combination of ingredients from different leaders; exploration of an untried family (about one proposal in five).
3. Implement it as `autoresearch/objectives/discovered/oNNN_<slug>.py` with class `Candidate`, and smoke-test it:
   `python smoke.py discovered.oNNN_<slug>.Candidate`.
4. Screen it once at XS with 8M tokens:
   `python run.py train --objective discovered.oNNN_<slug>.Candidate --size xs --budget 8M --fidelity screen --notes "<hypothesis>"`.
   The screening score is `score_mean_auroc`: mean AUROC over the 14 FoMoH tasks on the validation split, averaged
   over probes trained on N = 10^3 and 10^4.
5. Record in the journal and in `results/lineage.json`: id, parents, operator, hypothesis, score, delta against the
   parent and the best baseline objective, and the next step.
6. Seed noise (s.d. 0.003–0.007) is comparable to many effects. A child replaces its parent as a leader only after
   two further seeds (`--seed 1`, `--seed 2`).

Stop when further proposals give diminishing returns. The scaling ladder, the full FoMoH protocol and all external
evaluations are run afterwards on the leaders (`tiers.py`) and never inform your proposals.
