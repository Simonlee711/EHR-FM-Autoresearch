"""FIXED task registry.

FoMoH tasks (Jeanselme et al., arXiv 2505.16941): 3 prognoses and 11 phenotypes, plus 6 laboratory-abnormality
tasks that are held out from search and selection.

Objectives are screened, promoted and selected on the validation (`tuning`) split of the 14 paper
(FoMoH) tasks; every reported result is on the `held_out` test split. The 6 lab-abnormality tasks
are never used for search or selection (task-transfer test).
"""
PROGNOSIS = ["mortality", "readmission", "long_los"]
PHENOTYPES = ["pheno_ami", "pheno_celiac", "pheno_cll", "pheno_htn", "pheno_ischemic_stroke",
              "pheno_masld", "pheno_osteoporosis", "pheno_pancreatic_cancer",
              "pheno_schizophrenia", "pheno_sle", "pheno_t2dm"]
LABS = ["lab_aki", "lab_anemia", "lab_hyperkalemia", "lab_hypoglycemia", "lab_hyponatremia",
        "lab_thrombocytopenia"]
PAPER_TASKS = PROGNOSIS + PHENOTYPES
ALL_TASKS = PAPER_TASKS + LABS

# used by the search agent (scored on the validation split): all 14 FoMoH paper tasks
SEARCH_TASKS = list(PAPER_TASKS)
# never seen during search (task transfer)
HELDOUT_TASKS = list(LABS)

SITES = ["mimic", "eicu", "nwicu"]

VAL_SPLIT = "tuning"     # validation split: screening, promotion and selection
TEST_SPLIT = "held_out"  # test split: reported results only

# paper: probe training sizes from 100 to 100,000, train capped at 100k, eval capped at 50k
N_TRAIN = [100, 1000, 10000, 100000]
TRAIN_CAP = 100_000
TEST_CAP = 50_000
