# Agent objective names

The paper numbers the agent's objectives **Agent 1 … Agent 50** in the order they were written. Files keep the agent's own
identifiers (`o001` … `o055`); gaps in that sequence are identifiers the agent never ran. The paper's tables print the
renumbered code `o0kk` = Agent k. `o017_cpc` (contrastive predictive coding) was written and screened but is excluded from
every analysis in the paper (the lowest-scoring agent objective, dropped so that the agent's search has 50 proposals, the
same as each random-search run); its file is kept here for completeness.

Baseline objectives: `clmbr` = CLMBR, `motor` = MOTOR, `mem` = CEHR-BERT (masked event modelling).

Selected objective: **Agent 45** (`o050_wntp_bag_c2f.py`). Agent family: Agents 44, 45, 49 (`o049`, `o050`, `o054`).

| Paper name | Paper code | File | Parent(s) | Operator | Hypothesis |
|---|---|---|---|---|---|
| Agent 1 | o001 | `o001_mem_hi.py` | CEHR-BERT | hyperparameter | higher mask ratio (40%) gives a harder, more informative reconstruction task |
| Agent 2 | o002 | `o002_mem_span.py` | CEHR-BERT | masking shape | contiguous spans prevent copying from neighbours |
| Agent 3 | o003 | `o003_mem_timestamp.py` | CEHR-BERT | masking shape | masking whole timestamps removes co-occurrence shortcuts |
| Agent 4 | o004 | `o004_value_mask.py` | CEHR-BERT | new target | inferring hidden lab values forces physiological state estimation |
| Agent 5 | o005 | `o005_suffix_mask.py` | CEHR-BERT | masking shape | masking the window suffix aligns MEM with forecasting at the readout |
| Agent 6 | o006 | `o006_mem_curriculum.py` | CEHR-BERT | curriculum | easy-to-hard mask ratio schedule |
| Agent 7 | o007 | `o007_mtp.py` | CLMBR | new target | multi-token targets require longer-horizon state |
| Agent 8 | o008 | `o008_nextday_bag.py` | CLMBR | new target | next-day code set is a less noisy target than the next token |
| Agent 9 | o009 | `o009_multihorizon_bag.py` | Agent 8 | multi-scale | multiple horizons capture acute and slower dynamics |
| Agent 10 | o010 | `o010_ntp_tte.py` | CLMBR, MOTOR | combination | token grounding plus time-to-event |
| Agent 11 | o011 | `o011_tte_dense.py` | MOTOR | hyperparameter | more codes and positions for MOTOR |
| Agent 12 | o012 | `o012_poisson_counts.py` | Agent 8 | new target | event intensities carry more information than presence |
| Agent 13 | o013 | `o013_hier_ntp.py` | CLMBR | auxiliary | coarse hierarchy levels share signal across rare codes |
| Agent 14 | o014 | `o014_hier_bag.py` | Agent 9, Agent 13 | combination | hierarchy x horizon future sets |
| Agent 15 | o015 | `o015_coarse2fine.py` | Agent 13 | curriculum | anneal the target from coarse to fine granularity |
| Agent 16 | o016 | `o016_mem_simclr.py` | CEHR-BERT | auxiliary | SimCLR view invariance on top of MEM |
| not analysed | – | `o017_cpc.py` | – | new family | contrastive predictive coding of future latent state |
| Agent 17 | o017 | `o018_patient_contrast.py` | CEHR-BERT | auxiliary | patient-identity contrast captures stable chronic state |
| Agent 18 | o018 | `o019_data2vec.py` | CEHR-BERT | new family | data2vec: regress teacher latents instead of tokens |
| Agent 19 | o019 | `o020_ijepa.py` |  | new family | I-JEPA: predict latent blocks from context |
| Agent 20 | o020 | `o021_future_jepa.py` |  | new family | temporal JEPA: forecast future latents |
| Agent 21 | o021 | `o022_tjepa_ntp.py` | Agent 20, CLMBR | combination | ground temporal JEPA with token prediction |
| Agent 22 | o022 | `o023_electra.py` |  | new family | ELECTRA replaced-event detection gives dense signal |
| Agent 23 | o023 | `o024_factorized_mem.py` | CEHR-BERT, Agent 13 | combination | hierarchical + ordinal value targets for MEM |
| Agent 24 | o024 | `o025_mem_vicreg.py` | CEHR-BERT | auxiliary | VICReg joint embedding on top of MEM |
| Agent 25 | o025 | `o026_time_mask.py` | CEHR-BERT | new target | masking time gaps teaches temporal reasoning |
| Agent 26 | o026 | `o027_ntp_bag.py` | CLMBR, Agent 8 | combination | token prediction plus next-day set |
| Agent 27 | o027 | `o028_next_set.py` | CLMBR | new target | set-valued next timestamp removes ordering artefacts |
| Agent 28 | o028 | `o030_lab_forecast.py` | MOTOR | new target | forecast next lab values (physiology) plus TTE |
| Agent 29 | o029 | `o031_bi2causal_distill.py` | CLMBR | new family | distil bidirectional hindsight into a causal student |
| Agent 30 | o030 | `o034_barlow_patient.py` | CLMBR | auxiliary | Barlow twins across windows of the same patient |
| Agent 31 | o031 | `o035_encounter_outcome.py` | CLMBR | new target | encounter outcomes (discharge dx, LOS, death) as self-supervision |
| Agent 32 | o032 | `o036_reweighted_ntp.py` | CLMBR | loss re-weighting | up-weight rare clinical codes over dominant vitals/labs |
| Agent 33 | o033 | `o037_crosstime_ntp.py` | CLMBR | new target | only supervise cross-timestamp transitions |
| Agent 34 | o034 | `o038_hjepa.py` | Agent 18 | multi-scale | latent targets at event, timestamp and day scale |
| Agent 35 | o035 | `o039_bidir_end_tte.py` | CEHR-BERT, MOTOR | readout alignment | bidirectional encoder + TTE at the window end |
| Agent 36 | o036 | `o040_bidir_end_bags.py` | CEHR-BERT, Agent 9 | readout alignment | bidirectional encoder + multi-horizon bags at the window end |
| Agent 37 | o037 | `o041_past_future_clip.py` | Agent 17 | new target | contrast past window with its future window |
| Agent 38 | o038 | `o042_window_jepa.py` | Agent 18, Agent 37 | combination | JEPA across consecutive windows |
| Agent 39 | o039 | `o044_noisy_ntp.py` | CLMBR | input corruption | denoising autoregression with masked inputs |
| Agent 40 | o040 | `o045_dual_mode.py` | CLMBR, CEHR-BERT | combination | shared weights trained causally and bidirectionally |
| Agent 41 | o041 | `o046_wntp_a075.py` | Agent 32 | hyperparameter | stronger re-weighting (alpha 0.75) |
| Agent 42 | o042 | `o047_wntp_a025.py` | Agent 32 | hyperparameter | weaker re-weighting (alpha 0.25) |
| Agent 43 | o043 | `o048_wntp_bag.py` | Agent 32, Agent 26 | combination | re-weighting + next-day set |
| Agent 44 | o044 | `o049_wntp_c2f.py` | Agent 32, Agent 15 | combination | re-weighting + coarse-to-fine hierarchy |
| Agent 45 | o045 | `o050_wntp_bag_c2f.py` | Agent 32, Agent 26, Agent 15 | combination | all three winning ingredients |
| Agent 46 | o046 | `o051_wmem_hi.py` | Agent 32, Agent 1 | transfer | re-weighting applied to 40% MEM |
| Agent 47 | o047 | `o052_wntp_domain.py` | Agent 32 | weighting form | domain-balanced weights |
| Agent 48 | o048 | `o053_focal_ntp.py` | Agent 32 | weighting form | focal loss instead of frequency weights |
| Agent 49 | o049 | `o054_wntp_tte.py` | Agent 32, MOTOR | combination | re-weighting + time-to-event |
| Agent 50 | o050 | `o055_surprisal_ntp.py` | Agent 32 | weighting form | surprisal (-log p) weights |
