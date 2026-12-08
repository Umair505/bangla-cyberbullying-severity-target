# MASTER CONTEXT — Bangla Cyberbullying Severity + Target Thesis (Updated 28 Nov 2026, ninth update: dataset v3 with Original_Label, notebook v7 with 5-fold CV, ensembles, +Adj and joint decoding — complete package)

> Paste this whole file into a new AI conversation. It replaces all earlier context files.
> You are continuing an existing project. Do not start over. The latest uploaded files are the source of truth.

## 0. STANDING RULE FOR EVERY RESPONSE (must follow)
- **With every response, also give the updated version of this context file as a downloadable `.md` file** (`PROJECT_CONTEXT_UPDATED.md`), even if only a small part changed.
- Update the date in the title, Section 10 (status) and Section 11 (next steps) every time, and add any new results, decisions, files or bugs.
- Never remove verified facts; mark outdated numbers as outdated instead of silently deleting them.
- Any other deliverable (notebook, .tex, table) must also be given as a downloadable file.
- **Notebook style rule (new, 24 Nov 2026):** the Colab notebook is shown to the supervisor, so it must not contain AI-style commentary, emojis, "fix" notes or long Bangla explanations. Short English section headings in the style of the Phitron AI/ML course notebooks (`## 1. Data Loading and Initial Exploration`, one or two plain sentences under each heading, short comments above code) are the required format.

## 1. Role and communication
Act as Senior NLP Researcher, ML Engineer, Bangla annotation expert, XAI researcher, Python developer, academic mentor and IEEE LaTeX assistant.
- Explain mainly in **easy Bangla**; keep technical terms in English.
- Paper text: short, simple, professional English. Use "We/Our". No complicated vocabulary.
- Never invent annotations, Kappa values, counts, metrics, SHAP/LIME values, references or logs. Never say a planned step is done.

## 2. Research identity
- **Working title:** Explainability Severity-Aware Cyberbullying Classification Using Transformer-Based Ensemble Learning (not yet updated for Target — do not change it without telling us).
- **University:** East Delta University, Chattogram — Dept. of CSE (undergraduate thesis).
- **Authors (this order):** Mohammad Moinul Islam (moinul359@gmail.com); Mohammad Junaidul Haque (mohammadjunaidulhaque@gmail.com); Antu Chowdhury, supervisor (antu.c@eastdelta.edu.bd).
- **Goal:** one Bangla comment → predicted Severity + Target, with class probabilities for both. Compare traditional ML, single Transformers, multi-task Transformers and ensembles; explain with SHAP and LIME. No model is assumed better before experiments.
- **Course reference for notebook style:** https://github.com/phitronio/AI-ML-Batch-2-Machine-Learning and https://github.com/phitronio/Conceptual-Sessions-Code/tree/main/AI-ML-Batch-02

## 3. Label scheme
**Severity:** 0 Neutral · 1 Mild · 2 Moderate · 3 Severe (Neutral = non-bullying; 1–3 are ordinal bullying grades).
**Target:** 0 No Target · 1 Individual · 2 Group (team/organization/political group) · 3 Community (social/identity community). One primary Target per comment (not multi-label).
Rules: a mention is not an attack; judge by meaning and context, not keywords; Original_Label (Political/troll/sexual/Threat/Neutral) is content type, NOT severity, and must never be used as a model feature.
**Observed rule in Final labels:** Target = No Target ⇔ Severity = Neutral (holds for 100% of rows).

## 4. Dataset source and files
- Original: Kaggle "Bangla Cyber Bullying Dataset" (moshiurrahmanfaisal), 6,010 comments; Original_Label ≈1,200 each of 5 classes.
- Annotation master: `Bangla_Annotation_Master_6010_Audit_FILLED.xlsx` — sheets Audit_Summary, Codebook_DRAFT, Sample_Key_PRIVATE (160-sample: 120 Calibration + 40 Blind_Check, 40 per Severity_A1 class), Master_6010 (Row_ID, Description, Original_Label, Severity_A1–A3, Target_A1–A3, Final_Severity, Final_Target, Source_A2, Source_A3, Review_Status, Notes).

### 4.1 Label provenance — CRITICAL finding (verified 20 Nov 2026)
- Severity_A1 = original human-reviewed severity (3,667 / 983 / 922 / 438).
- Source_A2: "Profile estimate" 5,653 rows, "Supplied rating" 343, "Matched duplicate" 14.
- Source_A3: "Context estimate" for all 6,010 rows.
- Final_Severity and Final_Target are **exact copies of A3** (100%).
- A2 vs A3 agreement ≈ 99% (κ 0.99) → A2 and A3 are **not independent annotators**.
- Final_Severity (raw 6,010): 3,246 / 998 / 1,525 / 241. Final_Target: 3,246 / 2,227 / 335 / 202.
- Review_Status: Review ready 4,739 (= rows where A1 agrees with Final), Check labels 667, Check severity 510, Check context 51, Check target 43.
- Origin of Target_A1 is not documented (the original dataset had no Target labels) → treat it as unverified.

### 4.2 Agreement numbers (descriptive only — NOT human inter-annotator agreement)
On the 5,858 de-duplicated comments (re-confirmed in the v3 run, `table_label_agreement.csv`):
| Task | Pair | Agreement | Cohen κ | QW κ |
|---|---|---|---|---|
| Severity | A1 vs A2 | 80.6% | 0.674 | 0.783 |
| Severity | A1 vs A3 (Final) | 80.2% | 0.668 | 0.782 |
| Severity | A2 vs A3 | 99.3% | 0.989 | 0.996 |
| Target | A1 vs A3 (Final) | 89.1% | 0.799 | — |
| Target | A2 vs A3 | 99.9% | 0.999 | — |
On the 341 "Supplied rating" rows: Severity A1 vs A2 κ = 0.462 (QW 0.599); Target A1 vs A2 κ = 0.612.
Fleiss κ over A1/A2/A3 (0.778 Severity, 0.867 Target) is inflated by the near-identical A2/A3 and **must not be reported**.
**Correct paper wording now:** "Human inter-annotator agreement has not yet been measured." If A1 vs Final is reported, call it agreement between the original labels and the revised (estimated) labels.

### 4.3 Clean model-ready dataset (created 20 Nov 2026)
Files: `bangla_cyberbullying_clean.csv` (UTF-8-SIG) and `bangla_cyberbullying_clean.xlsx` (README, Clean_Data, Split_Summary with formulas, Label_Agreement, Dedup_Audit, Near_Duplicates), plus `cleaning_audit_duplicates.csv`, `near_duplicate_pairs.csv`, `prepare_clean.py`.
- Cleaning: NFC, zero-width/control characters removed, spaces collapsed; emojis, punctuation, slang, negation kept. Original Description preserved; cleaned text in `text`.
- Exact duplicates (case-insensitive after cleaning): 152 extra rows removed → **5,858 unique comments** (1 duplicate group had conflicting Severity_A1 → majority kept, logged).
- Near duplicates (char 3–5 gram TF-IDF cosine ≥ 0.90): 52 pairs (2 with different labels), 35 groups → `group_id`.
- Split: StratifiedGroupKFold (seed 42), stratified by Severity×Target, groups kept together: **train 4,103 / val 878 / test 877** (70/15/15). Verified no text overlap between splits.
- Final_Severity after dedup: Neutral 3,211 · Mild 937 · Moderate 1,470 · Severe 240. Final_Target: No Target 3,211 · Individual 2,162 · Group 295 · Community 190.
- Columns (22): Row_ID, text, Description, Original_Label, Final_Severity, Final_Target, Severity_A1, Target_A1, Severity_A2, Target_A2, Severity_A3, Target_A3, Source_A2, Source_A3, Review_Status, needs_review, a1_matches_final_sev, dup_count, dup_row_ids, group_id, near_dup_group_size, split.
- **Keep this file.** The agreement table (4.2) and the reliable-subset evaluation can only be produced from it.

### 4.4 Slim modelling dataset (created 24 Nov 2026) — the file used from v4 on
`bangla_cyberbullying_dataset.csv` (UTF-8-SIG) and `bangla_cyberbullying_dataset.xlsx`, built by `make_dataset.py` from the clean CSV. **Only 5 columns**, 5,858 rows:
`text` · `Description` · `Original_Label` · `Final_Severity` · `Final_Target`.
All annotator, provenance and bookkeeping columns were dropped on the supervisor's-view request. Checks that passed while building: no empty text, labels only in {0,1,2,3}, and Target = 0 ⇔ Severity = 0 for every row. Label counts are unchanged from 4.3.
`split_v3.csv` (one `split` column, same row order) ships with it and holds the **exact v1–v3 split**, so results stay comparable and the cached `predictions/` folder stays valid.
Consequence of dropping columns: the **label-agreement (Kappa) section and the `needs_review` reliable-subset evaluation are no longer in the notebook** — their v3 outputs are already saved in the results folder and must be taken from there for the paper.

## 5. Model code (Colab notebook)
Versions: v1 (20 Nov) → v2 (23 Nov) → v3 (`Bangla_Cyberbullying_Severity_Target_v3.ipynb`, run 23 Nov, results verified) → v4 (24 Nov, ran on a wrong split, 5.4) → v5 (24 Nov, frozen split, GPU run done, 5.7) → **v6 (`Bangla_Cyberbullying_Severity_Target_v6.ipynb`, 28 Nov, CURRENT — augmentation + 5-fold CV, not yet run on GPU, 5.8)**. The pipeline description below is v4/v5; v6 changes are listed in 5.8.
Pipeline (v4):
1. Setup and configuration.
2. Data loading and initial exploration (shape, sample, info, missing values, duplicate texts, label counts).
3. EDA: Severity/Target distribution figure, words-per-comment histogram, Severity×Target table, Original_Label×Severity table.
4. Data splitting: near-duplicate groups recomputed in the notebook (char_wb 3–5 gram TF-IDF, cosine ≥ 0.90, connected components), StratifiedGroupKFold stratified by Severity×Target; `split_v3.csv` is loaded when present so the split is identical to v1–v3; leakage assertions (no group crosses a split, no text overlap).
5. Evaluation functions (same metrics as v3).
6. Baseline TF-IDF (word 1–2 + char_wb 2–5) + LinearSVC (class_weight balanced, C tuned on val from [0.03, 0.1, 0.3, 1, 3]); raw LinearSVC predictions are reported, calibrated probabilities are only ensemble input.
7. Transformers: BanglaBERT (`csebuetnlp/banglabert`, csebuetnlp normalizer), XLM-R (`xlm-roberta-base`), mBERT (`bert-base-multilingual-cased`). Mean pooling, dropout 0.1, lr 2e-5, batch 16, max_len 128, 6 epochs, early stopping (patience 2) on val Macro-F1, warmup 10%, AdamW wd 0.01, fp16, seed 42, sqrt-inverse-frequency class weights. Single-task (Severity, Target) and multi-task (shared encoder + two 4-class heads, loss = 1.0·CE_sev + 1.0·CE_tgt).
8. Ensembles per task: Soft Voting, Weighted Soft Voting (grid step 0.1, weights from validation only, out-of-fold validation score), Stacking (LogisticRegressionCV on validation probabilities, out-of-fold validation score). Families ST-Ens, MTL-Ens, All-Ens (+ calibrated SVM).
9. Results, joint evaluation, ST vs MTL (RQ3), error analysis (`errors_test.csv`) by Original_Label and text length (RQ8).
10. XAI on the multi-task BanglaBERT: word-level LIME and SHAP for both heads, local examples, class-wise mean SHAP words (figure + CSV, `XAI_N_EXAMPLES = 150`, `SHAP_MIN_COUNT = 3`), ERASER comprehensiveness/sufficiency at 10/20/30% vs a random-word baseline, stability (LIME seed and perturbation Jaccard@5, SHAP perturbation Jaccard@5).
11. Summary JSON and blind annotation sheets H1/H2.
**New in v4:** every cached `predictions/*.npz` stores a `split_tag` (hash of the val+test texts); a cached file from a different split is ignored and that run is re-trained, so a changed split can never silently corrupt the results.
**Verified locally on CPU (24 Nov 2026):** loading, EDA, split (train 4,103 / val 878 / test 877, no overlap), evaluation functions, SVM baseline, ensembles, result tables and figures, joint evaluation, error analysis, summary and blind sheets all run without error. The SVM baseline reproduces the v3 numbers exactly (Severity test Acc 0.7970 / Macro-F1 0.7610 / Severe recall 0.7568; Target test Acc 0.7719 / Macro-F1 0.5776), which confirms the slim dataset + `split_v3.csv` reproduce the v3 pipeline. Transformer and SHAP/LIME cells were not run locally (no GPU) — they are unchanged from v3.

### 5.1 Bugs found in v2 (23 Nov 2026) and fixed in v3 (both fixes verified in the v3 output)
1. SVM baseline was reported with calibrated argmax in v2 → v3 reports raw LinearSVC predictions (Sev 0.7610, Tgt 0.5776).
2. Weighted Vote validation score was in-sample in v2 → v3 uses a 5-fold out-of-fold validation score; final test weights still come from all validation rows.
3. SHAP class-word table was unreliable (40 comments) → v3 uses 150 XAI examples and `SHAP_MIN_COUNT = 3`.
4. Dead line removed in the model-selection cell.
- Font: Bangla renders in figures but conjuncts are broken (matplotlib limitation) → use `table_shap_top_words.csv` in LaTeX, not the SHAP word figure.
- Note: no bootstrap-CI cell exists in v2/v3; the CIs quoted in 5.2 come from the v1 run.

### 5.2 Results — v1 GPU run (20 Nov 2026, single seed 42)
Severity selected BanglaBERT (ST): test Acc 0.843, Macro-F1 0.804 (bootstrap 95% CI 0.764–0.837), Severe recall 0.757 (CI 0.62–0.89).
v1 ensemble and SVM numbers are **outdated** (bugs 1–2) — use the v3 numbers below.

### 5.3 Results — v3 run (23/24 Nov 2026), verified from the uploaded `results` folder — **USE THESE**
Test n = 877, val n = 878, seed 42, LABEL_MODE 'final'. All nine transformers were re-trained in v3 and reproduced the v1/v2 numbers exactly.

| System | Sev test MF1 | Sev test Acc | Severe R | Tgt test MF1 | Tgt test Acc |
|---|---|---|---|---|---|
| BanglaBERT ST | 0.8035 | 0.8426 | 0.757 | 0.6070 | 0.8255 |
| BanglaBERT MTL | 0.7702 | 0.8278 | 0.757 | 0.6014 | 0.8255 |
| XLM-R ST | 0.7607 | 0.8141 | 0.703 | 0.5649 | 0.7526 |
| XLM-R MTL | 0.7698 | 0.8233 | 0.784 | 0.6377 | 0.8050 |
| mBERT ST | 0.7706 | 0.8347 | 0.622 | 0.5803 | 0.8062 |
| mBERT MTL | 0.7700 | 0.8392 | 0.568 | 0.5852 | 0.8050 |
| TF-IDF+SVM (raw) | 0.7610 | 0.7970 | 0.757 | 0.5776 | 0.7719 |
| All-Ens Stacking | **0.8145** | 0.8597 | 0.838 | **0.6511** | 0.8267 |
| ST-Ens SoftVote | 0.8106 | 0.8563 | 0.703 | 0.6146 | 0.8221 |
| All-Ens SoftVote | 0.8091 | 0.8586 | 0.703 | 0.6370 | 0.8381 |
| MTL-Ens SoftVote | 0.8062 | 0.8597 | 0.730 | 0.6403 | 0.8392 |

**Selection by validation Macro-F1 (the rule used):** Severity → **BanglaBERT (ST)** (val 0.7885; test MF1 0.8035, Acc 0.8426, W-F1 0.8437, Severe recall 0.757). Target → **All-Ens SoftVote** (val 0.6563; test MF1 0.6370, Acc 0.8381, W-F1 0.8360).
Note for the paper: the highest *test* Macro-F1 for both tasks is All-Ens Stacking (0.8145 / 0.6511), but it was not selected because its validation score was lower — report the selection rule honestly.
**ST vs MTL Δ (test MF1, MTL−ST):** BanglaBERT Sev −0.0333, Tgt −0.0056; XLM-R Sev +0.0091, Tgt +0.0728; mBERT Sev −0.0006, Tgt +0.0049 → mixed.
**Weighted-vote weights (test):** Sev ST-Ens 1.0 on BanglaBERT; Sev All-Ens 1.0 on BanglaBERT; Tgt ST-Ens 0.5 BanglaBERT + 0.5 mBERT; Tgt MTL-Ens 0.2/0.5/0.3 (BanglaBERT/XLM-R/mBERT); Tgt All-Ens 0.2 BanglaBERT ST + 0.1 XLM-R ST + 0.4 XLM-R MTL + 0.3 SVM.
**Joint (test):** best joint exact-match BanglaBERT MTL 0.7719; BanglaBERT ST + All-Ens SoftVote 0.7708; prediction consistency (No Target ⇔ Neutral) BanglaBERT MTL 98.75%, mBERT MTL 98.29%, BanglaBERT ST 95.32%.
**Reliable test subset (needs_review = 0, n = 702):** All-Ens SoftVote Sev MF1 0.8566 / Acc 0.9103; BanglaBERT ST Sev MF1 0.8402 / Acc 0.8875, Severe recall 0.833 → part of the remaining error is label noise.
**XAI (multi-task BanglaBERT, 150 examples):** Comprehensiveness Sev SHAP 0.6090 / LIME 0.5974 / random 0.1453; Tgt SHAP 0.5002 / LIME 0.4888 / random 0.1298. Sufficiency (lower = better) Sev SHAP 0.1215 / LIME 0.1261 / random 0.5249; Tgt SHAP 0.0656 / LIME 0.0814 / random 0.4322. Stability Jaccard@5 (15 comments per cell): Sev SHAP perturb 0.857, LIME perturb 0.858, LIME seed 0.850; Tgt SHAP perturb 0.895, LIME perturb 0.912, LIME seed 0.841.
→ Honest reading of v3: SHAP and LIME are both far more faithful than random; SHAP is slightly more faithful on both tasks, while stability is now close between the two (the earlier "SHAP clearly more stable" claim came from the 40-comment v2 run and is **outdated**).
`table_shap_top_words.csv` has 62 rows after the n ≥ 3 filter; `errors_test.csv` has 201 wrong test rows.
**Weak point (all runs):** Group/Community (test n = 43 / 29).

## 5.4 Results — v4 GPU run (23/24 Nov 2026, `results-20261124T040249Z` folder) — **SPLIT MISMATCH, DO NOT MIX WITH 5.3**
The v4 notebook ran end to end on GPU (all 9 transformer runs, ensembles, XAI, blind sheets), but `split_v3.csv` was **not present in the Colab session**, so cell 5 took the fallback branch and recomputed the split.
- `summary.json`: n_train 4,180 / n_val 838 / n_test 840, `split_id` **cca860fbeb** (v3 split is 4,103 / 878 / 877).
- Proof the split changed: TF-IDF+SVM Severity test Macro-F1 **0.7103** (v3: 0.7610), Target **0.5726** (v3: 0.5776) — the SVM is deterministic, so a different number means a different split.
- Therefore these numbers are internally consistent but **not comparable** with Section 5.3, and `table_test_reliable_subset.csv` (n = 702, old test set) and the v3 `table_label_agreement.csv` sitting in the same folder are **leftovers from the v3 run** — do not quote them next to v4 numbers.

Test numbers of this run (n = 840), for the record only:

| System | Sev MF1 | Sev Acc | Severe R | Tgt MF1 | Tgt Acc |
|---|---|---|---|---|---|
| TF-IDF+SVM (raw) | 0.7103 | 0.7845 | 0.538 | 0.5726 | 0.7798 |
| BanglaBERT ST | 0.8082 | 0.8571 | 0.769 | **0.6818** | 0.8512 |
| BanglaBERT MTL | 0.7870 | 0.8393 | 0.769 | 0.6060 | 0.8298 |
| XLM-R ST | 0.7383 | 0.8036 | 0.615 | 0.6445 | 0.7905 |
| XLM-R MTL | 0.7532 | 0.8190 | 0.744 | 0.6289 | 0.8095 |
| mBERT ST | 0.7563 | 0.8238 | 0.692 | 0.5809 | 0.7917 |
| mBERT MTL | 0.7456 | 0.8143 | 0.615 | 0.6366 | 0.8083 |
| ST-Ens WeightedVote | 0.8064 | 0.8619 | 0.769 | 0.6684 | 0.8452 |
| All-Ens WeightedVote | 0.8060 | 0.8560 | 0.718 | 0.6698 | 0.8452 |
| MTL-Ens Stacking | 0.7781 | 0.8417 | **0.821** | 0.6451 | 0.8333 |

Selected by validation Macro-F1: Severity → All-Ens WeightedVote (val 0.7946; test MF1 0.8060, Acc 0.8560); Target → ST-Ens WeightedVote (val 0.6887; test MF1 0.6684, Acc 0.8452).
XAI (150 examples): comprehensiveness Sev SHAP 0.6066 / LIME 0.5838 / random 0.1485; Tgt SHAP 0.4873 / LIME 0.4411 / random 0.0899. Sufficiency Sev SHAP 0.0685 / LIME 0.0860 / random 0.4782; Tgt SHAP −0.0015 / LIME 0.0283 / random 0.4377. Stability Jaccard@5: Sev SHAP 0.883 / LIME perturb 0.879 / LIME seed 0.810; Tgt SHAP 0.873 / LIME perturb 0.845 / LIME seed 0.801. `errors_test.csv` 183 rows, `table_shap_top_words.csv` 64 rows.

## 5.5 Results — `Thesis_Transformers.ipynb` GPU run (23 Nov 2026, `gptresults-20261124T031453Z` folder)
This is a **second, shorter notebook** (30 cells, no EDA figures, no blind sheets, no `split_used.csv`; it adds `settings.json` with library versions and `all_metrics.csv`). It ran on the **correct v3 split** (n_train 4,103 / val 878 / test 877) and reproduces TF-IDF+SVM **exactly** (Sev 0.7610 / 0.7970, Tgt 0.5776 / 0.7719) and mBERT ST exactly (Sev 0.7706, Tgt 0.5803).
BanglaBERT and XLM-R do **not** reproduce v3 exactly (BanglaBERT ST Sev 0.7966 vs 0.8035; XLM-R MTL Tgt 0.6300 vs 0.6377), and the weighted-vote weights differ from v3. Environment: torch 2.14.1+cu130, transformers 4.57.6. → **Transformer numbers are not bit-reproducible across sessions even on the same split** (GPU non-determinism + library versions). This must go in Limitations and is the strongest argument for the 3-seed run.
Test highlights (n = 877): MTL-Ens SoftVote Sev MF1 **0.8280** / Acc 0.8677 (highest Sev of all runs so far); All-Ens SoftVote Sev 0.8199; MTL-Ens SoftVote Tgt 0.6626; All-Ens SoftVote Tgt 0.6494; XLM-R ST Severe recall 0.838. Selected by validation: Sev → ST-Ens SoftVote (test 0.8136), Tgt → All-Ens WeightedVote (test 0.6114).
XAI: comprehensiveness Sev SHAP 0.6031 / LIME 0.6016 / random 0.2009; Tgt SHAP 0.4880 / LIME 0.4764 / random 0.0915. `errors_test.csv` 190 rows, `table_shap_top_words.csv` 63 rows.

## 5.6 Decision taken 24 Nov 2026 — which pipeline goes forward
- **Notebook going forward: `Bangla_Cyberbullying_Severity_Target_v5.ipynb`** (v4 plus the fixes below). It is the supervisor-facing, course-style notebook and the only one with EDA, `split_used.csv`, the blind annotation sheets and the `split_tag` cache guard. `Thesis_Transformers.ipynb` is kept only as a cross-check and is not developed further.
- **Never mix numbers from different runs.** Sections 5.3, 5.4 and 5.5 are three different runs; only one run may be quoted in the paper.

### 5.6.1 Changes in v5 (only four cells differ from v4)
| Cell | Change |
|---|---|
| 0 (title) | lists the two files that must be in the session |
| 2 (configuration) | `SPLIT_FILE = 'split_frozen_v5.csv'`, `EXPECTED_SPLIT_ID = '0721b362d1'`; results go to `results_v5/` and `predictions_v5/` so old folders cannot be overwritten; `VERSIONS` records torch / transformers / scikit-learn / shap / lime / numpy / pandas |
| 5 (splitting) | the split is **read from file only**. If the file is missing, the row count is wrong, or the split id does not match, the notebook stops with an assertion. The silent "split recomputed" branch of v4 is deleted — that branch is what produced the wrong v4 run |
| 12 (summary) | `summary.json` now also stores seed, epochs, max_len, batch_size and `VERSIONS` |
Everything else (EDA, evaluation, SVM, transformers, ensembles, joint evaluation, error analysis, SHAP/LIME, blind sheets) is byte-identical to v4.

### 5.6.2 The frozen split (`split_frozen_v5.csv`, created 24 Nov 2026)
The old `split_v3.csv` was lost when the Drive folder was cleared, so a new split was generated once, on CPU, and frozen into a file. Recipe: char_wb 3–5 gram TF-IDF, cosine ≥ 0.90, connected components → 35 near-duplicate groups; `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` stratified by Severity×Target, last 3 folds = test, previous 3 = validation.
- **train 4,102 / val 879 / test 877**, split id **0721b362d1** (v3 was 4,103 / 878 / 877 — almost the same shape, but different rows).
- Test: Neutral 480 · Mild 140 · Moderate 220 · Severe 37; No Target 480 · Individual 326 · Group 43 · Community 28.
- Checks that passed: no near-duplicate group crosses a split, no text overlap between any two splits, class proportions equal across splits to within 0.3 percentage points.
- **If `split_v3.csv` (or the `splits.json` inside `Junayed.zip`) is ever found again, prefer it**: rename it to the file name in the config cell and set `EXPECTED_SPLIT_ID = None`. That restores comparability with Sections 5.3 and 5.5 and with `table_test_reliable_subset.csv`. Otherwise all earlier numbers become historical.

### 5.6.3 v5 CPU verification (24 Nov 2026, done before handing the notebook over)
Run on the real dataset with the frozen split, without GPU: setup, data loading, exploration, EDA figures, splitting with all assertions, evaluation functions and the TF-IDF+SVM baseline all execute without error; `fig_data_distribution.png/pdf` and `split_used.csv` are written. All 43 code cells compile.
**New baseline on the frozen split (this replaces nothing in 5.3 — it is the first number of the new line):**
TF-IDF+SVM Severity test Acc 0.8130 / Macro-F1 0.7332 / Severe recall 0.5135 (val Macro-F1 0.7554, C = 0.3); Target test Acc 0.7845 / Macro-F1 0.5976 (val 0.5647, C = 0.1).
Not verified locally: the transformer, ensemble, XAI and blind-sheet cells — there is no GPU and no model download here. They are unchanged from v4, and v4 ran all of them end to end on GPU on 23 Nov, so they are known to work.

## 5.7 Results — v5 GPU run (found in `bangla_cyberbullying_thesis-20261124T052020Z-1-001.zip`, verified 28 Nov 2026)
Section 10 of the 24 Nov file still said "v5 GPU run not done", but the uploaded zip contains `results_v5/` and `predictions_v5/` from a complete v5 run. Checks: `summary.json` n_train 4,102 / val 879 / test 877, split id **0721b362d1**; `split_used.csv` is byte-identical to `split_frozen_v5.csv`; TF-IDF+SVM reproduces the CPU numbers exactly (Sev 0.7332 / Tgt 0.5976) → correct split. Versions: torch 2.14.1+cu130, **transformers 5.22.1**, scikit-learn 1.6.1, shap 0.54.1, lime 0.2.0.1, numpy 2.4.6, pandas 2.2.3.

| System | Sev val MF1 | Sev test MF1 | Sev Acc | Severe R | Tgt val MF1 | Tgt test MF1 | Tgt Acc | F1 Group | F1 Comm |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF+SVM (raw) | 0.7554 | 0.7332 | 0.8130 | 0.514 | 0.5647 | 0.5976 | 0.7845 | 0.395 | 0.391 |
| BanglaBERT ST | 0.8039 | 0.7396 | 0.8290 | 0.405 | 0.6430 | 0.6322 | 0.8301 | 0.539 | 0.273 |
| BanglaBERT MTL | 0.7708 | 0.7356 | 0.8198 | 0.595 | 0.5990 | 0.6576 | 0.8347 | 0.583 | 0.327 |
| XLM-R ST | 0.7706 | 0.7239 | 0.7993 | 0.595 | 0.6156 | 0.6167 | 0.7754 | 0.485 | 0.375 |
| XLM-R MTL | 0.7610 | 0.7301 | 0.8096 | 0.622 | 0.6488 | 0.6149 | 0.7936 | 0.488 | 0.339 |
| mBERT ST | 0.7490 | 0.7543 | 0.8301 | 0.622 | 0.6140 | 0.5819 | 0.7605 | 0.440 | 0.310 |
| mBERT MTL | 0.7534 | 0.7167 | 0.8107 | 0.460 | 0.6029 | 0.6034 | 0.7925 | 0.489 | 0.281 |
| ST-Ens WeightedVote | **0.8048** | 0.7510 | 0.8324 | 0.432 | 0.6321 | 0.6529 | 0.8381 | 0.568 | 0.318 |
| ST-Ens SoftVote | 0.7784 | 0.7616 | 0.8438 | 0.541 | 0.6531 | **0.6678** | 0.8198 | 0.528 | 0.459 |
| ST-Ens Stacking | 0.7978 | 0.7796 | 0.8461 | 0.622 | 0.6209 | 0.6572 | 0.8176 | 0.551 | 0.389 |
| All-Ens SoftVote | 0.7769 | 0.7526 | 0.8426 | 0.486 | **0.6608** | 0.6434 | 0.8369 | 0.530 | 0.316 |
| All-Ens Stacking | 0.7889 | **0.7803** | 0.8529 | 0.595 | 0.6504 | 0.6321 | 0.8084 | 0.549 | 0.280 |
| MTL-Ens Stacking | 0.7771 | 0.7504 | 0.8278 | **0.649** | 0.6532 | 0.6455 | 0.8073 | 0.577 | 0.323 |

Selected by validation Macro-F1: Severity → **ST-Ens WeightedVote** (weights BanglaBERT 0.7 / mBERT 0.3; test MF1 0.7510, Acc 0.8324, W-F1 0.8301); Target → **All-Ens SoftVote** (test MF1 0.6434, Acc 0.8369, W-F1 0.8366).
ST vs MTL Δ (test MF1, MTL−ST): BanglaBERT Sev −0.0040 / Tgt +0.0254; XLM-R Sev +0.0062 / Tgt −0.0018; mBERT Sev −0.0376 / Tgt +0.0215 → mixed again.
Joint (test): best exact-match BanglaBERT MTL 0.7719 (consistency 99.09%); ST-Ens WV + All-Ens SoftVote 0.7560.
XAI (150 examples): comprehensiveness Sev SHAP 0.5863 / LIME 0.5835 / random 0.1815; Tgt SHAP 0.4928 / LIME 0.4767 / random 0.0919. Sufficiency Sev SHAP 0.1346 / LIME 0.1557 / random 0.5102; Tgt SHAP 0.0949 / LIME 0.1172 / random 0.4707. Stability Jaccard@5 (15 per cell): Sev SHAP perturb 0.895, LIME perturb 0.785, LIME seed 0.816; Tgt SHAP perturb 0.864, LIME perturb 0.807, LIME seed 0.825.
Weak classes on test (per-class F1 of the selected systems): Severe 0.53–0.56, Community 0.27–0.32, Group 0.53–0.57; Mild is not weak (≈0.76–0.77).
**Main reading:** on the new split Severity scores dropped clearly against v3 (BanglaBERT ST 0.7396 vs 0.8035, Severe recall 0.405 vs 0.757) although the method is the same. With only 37 Severe and 28 Community test comments, one split gives very unstable numbers. This is the evidence behind the supervisor's k-fold request (5.8).

## 5.8 Supervisor's request (28 Nov 2026) and the v6 notebook
Request: (1) increase Group and Community data, (2) increase Mild and Severe data, (3) apply k-fold to reduce data bias.
Decision taken: augmentation (training folds only) + 5-fold cross-validation, in `Bangla_Cyberbullying_Severity_Target_v6.ipynb`. v6 is based on v5; data loading, EDA, transformer architecture, metrics, XAI method and blind sheets are unchanged.

### 5.8.1 Design of v6
- **Fixed test set:** the 877 test rows of `split_frozen_v5.csv` are never used for training, tuning or augmentation (`EXPECTED_SPLIT_ID` check kept).
- **5-fold CV on the development set** (train + val of the frozen split = 4,981 rows): `StratifiedGroupKFold(5, shuffle=True, random_state=42)`, stratified by Severity×Target, near-duplicate groups kept together. Folds 996/996/997/996/996; each fold has 40–42 Severe, 31–33 Community, 50–51 Group. Fold id **62d88ee080**. In round k: fold k = held-out fold, the other 4 folds = training part, of which 10% (group-stratified, `INNER_VAL_FRAC`) is the early-stopping / SVM-C part → train 3,585–3,586 | early-stop 399 | held-out 996–997. Assertions: no group and no text shared between training part, early-stop part, held-out fold and test in any round. `folds_used.csv` is saved.
- **Scores:** CV = all out-of-fold predictions of the 4,981 development rows (pooled) + mean ± std over the 5 folds; Test = mean probability of the 5 fold models on the fixed test set (this is itself a 5-model average — say so in the paper) + mean ± std of the single fold models. **Model selection: pooled CV Macro-F1** (no longer the 879-row validation set).
- **Augmentation** (`USE_AUGMENTATION = True`): copies per comment = max(`AUG_SEV` = {Mild 1, Severe 3}, `AUG_TGT` = {Group 3, Community 4}); every copy keeps its source labels. Methods in order of preference: back-translation bn→en→bn with `csebuetnlp/banglat5_nmt_bn_en` + `csebuetnlp/banglat5_nmt_en_bn` (one beam, one sampled output; only comments ≤ 60 words; kept only if char TF-IDF cosine to the source is in [0.30, 0.95]; fp32 because T5 overflows in fp16), then AEDA (random punctuation insertion; Karimi et al., 2021) and random word swap (≈10% of positions; Wei & Zou, 2019). Copies equal to any real comment, duplicated copies and copies that are near-duplicates (cosine ≥ 0.90) of a test comment are removed. The pool is built once from development rows, saved as `augmented_pool_v6.csv` (with `pool_tag`) and reused. In round k only copies whose source is in that round's training part are used → no copy of a held-out, early-stop or test comment is ever trained on.
- **Ablation:** TF-IDF+SVM is always trained with and without augmentation; `ABLATION_NO_AUG = ['BanglaBERT']` trains the three BanglaBERT configurations a second time without augmentation → `table_augmentation_effect.csv`. "[no aug]" systems are not ensemble members.
- **Ensembles** are learned from the 4,981 out-of-fold probabilities; their CV score is nested (weights / stacking model for fold k learned on the other 4 folds); test weights learned on all development rows. Stacking C is chosen with LogisticRegressionCV over the same 5 folds.
- **XAI:** multi-task BanglaBERT of round 0 (with augmentation), explained on test comments; same LIME/SHAP/faithfulness/stability code as v5.
- **New outputs:** `folds_used.csv`, `table_augmentation_counts.csv`, `fig_augmentation_counts`, `augmentation_audit_sample.xlsx` (100 random copies with source text and an empty `label_still_correct (Y/N)` column for a human check), `table_augmentation_effect.csv`, `errors_cv.csv`, `fig_cm_*_best_cv`, sheets `summary_Severity`, `summary_Target`, `fold_metrics`, `svm_C` in `all_results.xlsx`; results go to `results_v6/` and `predictions_v6/` (cached per run and fold, with a tag over split, folds, pool and settings).
- **Compute:** 12 transformer configurations × 5 folds = 60 training runs (45 if `ABLATION_NO_AUG = []`). v5 needed ≈4 min per run on T4; with ≈50% more training rows expect roughly 5–6 h in total. The per-fold cache lets the run continue across Colab sessions.

### 5.8.2 v6 CPU verification (28 Nov 2026)
Run locally without GPU, transformers replaced by a dummy function (only to test the plumbing): setup, loading, EDA, frozen-split check, fold building with all assertions, augmentation (AEDA + swap; back-translation correctly fell back because `transformers` is not installed here), augmentation tables/figure/audit sheet, SVM with and without augmentation, the training loop and cache logic, ensembles, result tables, figures, joint evaluation, error analysis, summary and blind sheets all ran without error; all 28 code cells parse. Pool cache re-load path also tested. Not verified: real transformer training, back-translation and SHAP/LIME (no GPU / no model download) — these must be checked in the first Colab run.
Augmentation pool **without back-translation** (CPU): 2,549 copies (AEDA 1,797, swap 752). Development counts before → after: Severity Neutral 2,731 → 2,731, Mild 797 → 2,035, Moderate 1,250 → 1,945 (Moderate grows because Group/Community comments are copied), Severe 203 → 819; Target No Target 2,731 → 2,731, Individual 1,836 → 2,981, Group 252 → 1,008, Community 162 → 810. On GPU the pool will differ (back-translations come first).
**Real TF-IDF+SVM 5-fold numbers (AEDA + swap pool, deterministic):**

| System | Sev CV MF1 | Sev CV mean ± std | Sev test MF1 | Sev CV Severe R | Tgt CV MF1 | Tgt CV mean ± std | Tgt test MF1 | Tgt CV F1 Group | Tgt CV F1 Comm |
|---|---|---|---|---|---|---|---|---|---|
| SVM no aug | 0.7317 | 0.7315 ± 0.0218 | 0.7107 | 0.601 | 0.5668 | 0.5650 ± 0.0324 | 0.5747 | 0.382 | 0.288 |
| SVM + aug | 0.7139 | 0.7136 ± 0.0157 | 0.7034 | 0.571 | 0.5771 | 0.5774 ± 0.0263 | 0.6201 | 0.381 | 0.346 |

Reading: for the SVM, AEDA/swap augmentation **hurts Severity** (−0.018 CV MF1, Mild F1 0.632 → 0.580) and **helps Target** (+0.010 CV, Community F1 0.288 → 0.346; test +0.045). Fold-to-fold std of Macro-F1 is 0.016–0.032 even for the deterministic SVM. SVM C chosen per round varies widely (0.03–3.0) because the early-stop part has only 399 rows. These are SVM numbers only; whether augmentation helps the transformers must come from the GPU run.

## 5.9 Supervisor's clarification (28 Nov 2026): collect new real comments from social media
The supervisor wants **new real comments taken from social media and added to the dataset** to increase Group, Community, Mild and Severe. This is the main data change; augmentation (5.8) stays only as an optional, separately reported experiment.

### 5.9.1 Plan
1. **Collect** from public posts/videos chosen because Group/Community/Severe attacks are likely there (team and political news, religion/ethnicity/region/gender news, crime and controversy news). Inside a chosen post take the comments in order, not only the abusive ones, so the new data is not "all bullying" (otherwise the model can learn a source shortcut). Keep no user names, profile links or comment ids. YouTube: official YouTube Data API v3 (`collect_youtube_comments.py`). Facebook: no general API for public comments, and scraping breaks its terms → only manual copying of public comments, if the supervisor agrees.
2. **Label** with two independent annotators (H1, H2) using Codebook_DRAFT; disagreements decided by discussion / the supervisor → Final label. This also gives the **first genuine human inter-annotator agreement** (Cohen and quadratic-weighted κ) on the new rows, which the thesis currently lacks.
3. **Merge** with `merge_new_data.py`: same text cleaning as the clean dataset (NFC, zero-width/control removed, spaces collapsed), rule check No Target ⇔ Neutral (stops if broken), exact-duplicate and near-duplicate (char 3–5 TF-IDF cosine ≥ 0.90) removal against the existing 5,858 comments, `Original_Label = 'New (social media)'`, new column `Source` (Kaggle / YouTube / Facebook).
4. **Split:** old rows keep their split. New rows: ≈1/7 to test, the rest to train (`StratifiedGroupKFold(7)`, stratified by Severity×Target, near-duplicate groups together). Output `bangla_cyberbullying_dataset_v2.csv` + `split_frozen_v6.csv`; the script prints the new split id for `EXPECTED_SPLIT_ID`. The v6 notebook runs on these files after changing only `DATA_FILE`, `SPLIT_FILE`, `EXPECTED_SPLIT_ID` (checked on CPU with dummy labelled rows: all split/fold assertions pass).
5. **Reporting:** the test set then contains old + new test rows; the paper should report test results for the old 877 rows and for the new rows separately as well, and state clearly that new rows were labelled by humans while the original Final labels are estimated (4.1).

### 5.9.2 Files delivered (28 Nov 2026)
- `new_data_collection_sheet.xlsx`: README; Collection (3,000 rows, columns New_ID, text, platform, source_url, post_topic, date_collected, collector, Severity_H1, Target_H1, Severity_H2, Target_H2, Sev_Agree, Tgt_Agree (formulas), Final_Severity, Final_Target, Notes; 0–3 drop-downs; row 2 = EXAMPLE, ignored); Progress (current counts, goals, added so far, still needed, raw agreement — formulas, recalculated without errors); Codebook_Quick (short summary, Codebook_DRAFT wins if different); Search_Plan.
- Suggested goals (yellow, editable, not decided by the supervisor yet): Group +300, Community +300, Severe +250, Mild +200 (Mild has lowest priority: v5 test F1 ≈ 0.77).
- `collect_youtube_comments.py`: video links → CSV of Bangla comments (≥ 50% Bangla letters, de-duplicated, `@handles` → `@USER`), needs a free YouTube Data API key.
- `merge_new_data.py`: tested with 300 dummy rows (1 exact and 1 near duplicate correctly removed, κ computed, split id printed). The dummy numbers are not results.

## 5.10 External dataset research (28 Nov 2026) — candidates found, not yet downloaded or merged
The supervisor wants the existing 5,858-comment dataset expanded with real Bangla social-media comments, especially Group, Community, Mild and Severe. A web review identified the following public candidates. **No external dataset has yet been downloaded, inspected row-by-row, deduplicated against the 5,858 comments, relabelled, or merged.** Counts below are publisher-reported, not verified local counts.

### 5.10.1 Highest-priority candidate: BANHATE
- Paper: Raquib et al., *BANHATE: An Up-to-Date and Fine-Grained Bangla Hate Speech Dataset* (BLP 2025). Dataset: https://huggingface.co/datasets/aplycaebous/BanHate ; paper: https://aclanthology.org/2025.banglalp-1.19.pdf
- 19,203 cleaned Bangla YouTube comments from 328 videos, collected Apr 2024–Jun 2025. Fields include Comment, H/NH, Target Group, Hate Category, video metadata and explanation.
- Seven target groups: Male, Female, Group, Organization, Country, Religion, Politics. Publisher's figure reports Group 16.4%, Organization 15.1%, Country 11.6%, Religion 8.2%, Politics 3.4% of target labels. These provide a strong candidate pool for our Group/Community labels, but mapping must follow our Codebook_DRAFT: e.g. Group/Organization may map to Group; Religion/Country may map to Community only when the comment attacks a community, not merely mentions it. Politics is not automatically a group attack.
- Seven hate categories include Abusive/Violence, Personal Offence, Political, Gender, Religious, Origin, Body Shaming and Other as shown in the paper. It has Hate/Non-Hate and target/type labels, **not our four-level Severity (0 Neutral, 1 Mild, 2 Moderate, 3 Severe)**. All selected rows must be re-labelled for Severity by H1/H2; do not infer severity directly from category.
- Four native Bangla annotators and majority voting were used. Reported Cohen's κ averages 0.78 for Hate/Non-Hate; target agreement is weaker for Group (0.66), Organization (0.69), Country (0.68), Religion (0.67), so human review is especially important. Hugging Face dataset card states MIT license; verify the repository's current license and paper citation before redistribution.
- Important technical note: Hugging Face dataset viewer currently errors while parsing the JSON, although the repository exposes `Hate Dataset.json` and `Non Hate Dataset.json`; inspect the raw files after download before using. Official paper reports its own 15,362/3,841 train/test split. Preserve source provenance and do not silently mix the source's held-out test rows into training.

### 5.10.2 Other useful candidates
1. **BanglaHarassNet (Mendeley, 2026):** https://data.mendeley.com/datasets/cw6jrvxmhf/1 — publisher reports 5,500+ Bangla/English/Banglish instances from multiple social platforms, in Hate Speech, Cyberbullying, Sexual Harassment, Trolling and Neutral spreadsheets; CC BY 4.0. Its descriptive metadata calls Hate Speech severe (3), Cyberbullying/Trolling moderate (2), Neutral (0), and Sexual Harassment extreme (4). This is not our label scheme (ours ends at 3), and the metadata contains a duplicated/garbled sentence around Sexual Harassment. Treat the spreadsheet labels as source categories only; manually re-annotate Severity and Target. Useful secondary source, especially for Group/Community and Severe candidates.
2. **Bengali Hate Speech Dataset (UCI/GitHub):** https://archive.ics.uci.edu/dataset/719/bengali+hate+speech+ ; https://github.com/rezacsedu/Bengali-Hate-Speech-Dataset — UCI lists 4,500 Bengali social-media texts; GitHub describes v1 (3,418 hate examples) and v2 with 3,000 additional labelled samples. Categories include political, personal, geopolitical, religious and gender abuse, including attacks directed at groups, religions, countries/regions and political groups. Repository has MIT license and says research use. Potential Group/Community pool, but text preprocessing may have removed proper nouns, normalized hashtags, stemmed words, emojis and duplicates; check text quality and version/overlap before use.
3. **Bangla Multilabel Cyberbully, Sexual Harassment, Threat and Spam (Mendeley, 2024):** https://data.mendeley.com/datasets/sz5558wrd4/2 — CC BY 4.0; Bangla comments with Bully, Sexual, Religious, Threat and Spam binary labels plus Gender and Profession. Religious and Threat categories may help find Community/Severe candidates, but labels do not directly encode our severity or target taxonomy; re-annotate.
4. **BanglaCAT (Mendeley, 2026):** https://data.mendeley.com/datasets/8vr3w68c7x/2 — context-aware conversational pairs. Train has 19,453 LLM-generated candidates (human spot-checked); test has 2,329 real comments from public Facebook, YouTube and news-portal threads, triple-annotated by humans. Useful as a separate context-aware external evaluation source, but do not add the test set to training; its context-pair/hierarchical labels differ from our isolated-comment four-level Severity + single Target task.
5. **Bangla cyberbullying two-stage dataset (Kaggle/Hugging Face):** https://www.kaggle.com/datasets/abirhosenashik/bangla-comments-bullying-sentiment ; https://huggingface.co/datasets/abir71/bangla-cyberbullying-two-stage — 3,150 labelled comments from Bangladeshi YouTube/Facebook pages, with three annotators; bullying (1,720), non-bullying (887), neutral (543), plus nine sentiment classes. Could supply candidates for re-labelling, but it has no direct Group/Community or ordinal Severity labels. Dataset license should be checked on Kaggle before reuse.
6. **70,000 Collected Bangla Comments (Zenodo, 2025):** https://zenodo.org/records/15230540 — raw comment collection; article says about 50,000 came from a Kaggle source and 20,000 from other public Bengali corpora. No severity/target labels; it may contain overlap with Kaggle and other corpora. Low priority until source composition and duplicates are inspected.

### 5.10.3 Important duplicate warning: 44,001-comment corpus
- The 44,001-comment Facebook cyberbullying corpus appears in the 2021 Hugging Face dataset (https://huggingface.co/datasets/faisalahmed/Bengali_Cyberbullying_Detection_Comments_Dataset) and the 2026 BenCyber Mendeley record (https://data.mendeley.com/datasets/w727tnt32v/1). Both report exactly 44,001 comments and the same broad five categories (Neutral, Harassment, Sexual Aggression/Sexual, Hate Speech/Religious, Violent Extremism/Threat/Troll variants). Treat these as likely the same underlying corpus/repackaging, not two independent sources. The 2021 research using the corpus describes the 44,001 rows as the familiar Facebook celebrity-comment dataset with Not Bully, Sexual, Troll, Religious and Threat labels. Do not add both copies. Also note the BenCyber Mendeley page is CC BY 4.0; the HF card is CC BY 4.0.

### 5.10.4 Recommended collection/curation decision
- First inspect and shortlist **BANHATE** for Group/Community and possible Severe examples; then **BanglaHarassNet** as a secondary source. Use UCI/GitHub and the 2024 multilabel dataset only if the first two do not provide enough unique, relevant comments.
- For Mild and Severe, none of the reviewed sources directly provides our exact ordinal labels. Do not automatically convert Hate/Threat/Trolling/Sexual labels into Mild/Severe. H1 and H2 must independently assign our Severity and Target labels using the existing codebook; disagreements go to adjudication.
- Preserve `Source` and `Source_ID` (or an internal row key), source URL only where permitted, and dataset citation/license details. Remove usernames, handles, profile links and other personal identifiers.
- Before merge: inspect language/script, remove non-Bangla or irrelevant rows according to the agreed scope, normalize text consistently, exact- and near-deduplicate against all existing rows and across new sources, inspect label provenance, and keep source-specific external test rows separate. Only unique comments with confirmed H1/H2 labels enter `bangla_cyberbullying_dataset_v2.csv`.
- Do not claim that an external source's original labels are our human Severity/Target annotations. In the paper, distinguish source labels from our new H1/H2 re-annotation.

## 5.11 External comments collected and merged (28 Nov 2026, fourth update) — SILVER labels, not yet human-checked
Files uploaded by the user and used: `bengali__hate_v1.0.csv` (3,418 rows, tab-separated, text+label), `bengali_hate_v2.0.csv` (5,698 rows, text+label+target; target 0 Personal, 1 Political, 2 Religious, 3 Geopolitical; no neutral rows), BanglaHarassNet zip (5 xlsx sheets, 5,782 rows, header in row 2; columns include Text_Content, Language, Platform, Harassment_Type, Target_Group, Severity_Level), BanglaCAT zip (Mendeley v2: train 19,453 LLM-generated rows → **not used**; test 2,329 real human-labelled rows, context-dependent). BANHATE was not uploaded and is not included.
Script: `build_external.py` (in the output folder). Steps: same cleaning as the clean dataset (NFC, zero-width/control removed, spaces collapsed); keep only rows with ≥ 50% Bangla letters and ≥ 2 words; exact (case-insensitive) and near (char_wb 3–5 TF-IDF cosine ≥ 0.90) duplicates removed against the existing 5,858 comments and between sources (priority BanglaHarassNet > v2 > v1 > BanglaCAT).
Audit (raw 17,227): kept 11,278; dropped not-Bangla-script 1,738, too short 300, exact dup of existing dataset 1,523, near dup of existing dataset 476, exact dup between sources 949 (v1 overlaps v2 heavily), near dup between sources 963. One BanglaCAT test cell is the literal Excel error text "#NAME?" (dropped).
**Label proposal (silver, rule + model — NOT human annotation):** neutral source rows → 0/0. Severity: calibrated TF-IDF+SVM (C 0.3, balanced) trained on all 5,858 existing rows, restricted to Mild/Moderate/Severe, multiplied by source hints (Trolling/Mockery → Mild ×1.5; Threat/Incitement/Dehumanization/Sexual Harassment → Severe ×1.5) and a violence-word hint (হত্যা, গুলি কর, জবাই, ফাঁসি দে … → Severe ×2.5). Target: Personal/Individual → 1; Religious/Geopolitical/Community/Hate Speech/Identity Attack → 3; Political + party/organization name (লীগ, বিএনপি, জামাত, শিবির, পুলিশ, দল …) → 2; Political without such a name → model chooses 1/2; v1 Gender abusive → model chooses 1/3. Every row has `Severity_Basis`, `Target_Basis`, `Severity_Confidence`. Mapping is a known departure from "judge by meaning, not keywords" — it is only a proposal for H1/H2 to check.
Collected kept rows (proposed labels) — Severity 0/1/2/3: HarassNet 814/990/1,987/89; v2 0/1,861/2,582/257; v1 0/214/399/46; BanglaCAT 816/735/463/25. Target 0/1/2/3: HarassNet 814/2,850/64/152; v2 0/2,327/295/2,078; v1 0/315/1/343; BanglaCAT 816/1,060/118/45.
**Selection for merge:** BanglaCAT excluded (external test only). From the rest, rows with proposed Target Group/Community or Severity Mild/Severe were taken in source-priority order until goals (final class size Community 800, Group 800, Severe 800, Mild 1,400) were reached or the pool ran out, plus BanglaHarassNet neutral rows equal to 25% of that number (against a "new source = bullying" shortcut). Added **2,188** rows (HarassNet 1,157, v2 984, v1 47). Group (all 360 available used) and Severe (all 392 used) **did not reach the goal**; Mild overshot (832 added) because many Community/Severe picks are also Mild.
**Merged dataset `bangla_cyberbullying_dataset_v2.csv/.xlsx` — 8,046 rows:** Severity Neutral 3,649 · Mild 1,769 · Moderate 1,996 · Severe 632; Target No Target 3,649 · Individual 2,858 · Group 655 · Community 884. Columns: the original 5 (`text, Description, Original_Label, Final_Severity, Final_Target`; first 5,858 rows identical to the old file, verified) + `Source`, `Source_Label`, `Label_Status` ("original final (estimated)" / "silver (auto-proposed, needs H1/H2 check)"), `New_ID`. New rows have `Original_Label = 'External'`. Checks passed: no exact duplicate text, Target 0 ⇔ Severity 0 everywhere.
**Collected file `external_collected_comments.csv/.xlsx` — 11,278 rows** (README, Counts with formulas, Collected with empty yellow H1/H2 columns and 0–3 drop-downs, Dropped_Audit with every removed row and reason).
Caveats for the paper: (1) new labels are silver until H1/H2 check; (2) v1/v2 text was preprocessed by its authors (punctuation/emoji partly removed) → style differs from Kaggle text, a possible shortcut; (3) no split file has been made for v2 yet — new rows should go to training only and the fixed 877-row test set should stay unchanged; (4) licenses: BanglaHarassNet and BanglaCAT CC BY 4.0, rezacsedu MIT — cite all.

### 5.11.1 Model-ready file (fifth update, now superseded by v3/v7)
`bangla_cyberbullying_model_ready_v2.csv`: 8,046 rows, columns text, Final_Severity, Final_Target, is_external. Imbalance check: Severity max/min 5.8, Target 5.6; source-label confound (external share Community 78.5%, Severe 62%).

### 5.11.2 `Junayed_New_Comments_Review_445.xlsx` (sixth update)
AI-assisted review workbook, not a dataset: 445 candidates (375 BanglaHarassNet + 70 BanglaCAT), H1/H2/Final columns empty; suggestions only for 218 rows (Cyberbullying → 2, Hate Speech → 3, never Mild). 398 of the 445 are also in `external_collected_comments`. BanglaHarassNet `Verified` is "Yes" for every row. Use as an annotation pool, not as labels.

### 5.11.3 Silver-label ablation (seventh update) — v2 silver labels
TF-IDF+SVM, StratifiedKFold(5) on the 5,858 original rows only, silver rows added to training: Severity MF1 0.7373 → 0.7411; Target MF1 0.5922 → 0.5597 (Group 0.413 → 0.358). Rule-based silver Target labels conflicted with the original convention → v2 dropped in favour of v3.

## 5.12 Dataset v3 — external comments read and labelled one by one (eighth update)
Only the four short classes (Group, Community, Mild, Severe) were taken. Candidate pool from `external_collected_comments.csv` (6,470 candidates, ≤ 60 words, seed 7). 3,091 candidates were read and labelled individually by Claude (AI) against the codebook; 983 accepted, 2 removed as near duplicates of existing comments → **981 added**. Rules: Severe = threat or call for killing, hanging, burning, mob beating, rape/sexual violence, extermination; Moderate = strong slurs, sexual insults, dehumanising abuse without a threat; Mild = name-calling, mockery, accusation, mild slur use; Group = party/wing, organisation, media house, police/BSF/army, team; Community = religion, nation/country people, ethnicity, region, women as a group, LGBT. Rejected: non-bullying, unclear, Individual+Moderate, Individual+Mild after Mild reached ≈ +350, repeats. Added: Mild 449 · Moderate 288 · Severe 244; Individual 266 · Group 323 · Community 392; sources Bengali Hate v2 667, BanglaHarassNet 107, BanglaCAT test 106, Bengali Hate v1 101. Quick check then (plain StratifiedKFold on old rows, SVM C 0.3, old-label evaluation): Severity 0.7373 → 0.7094, Target 0.5922 → 0.5793 — partly because the old labels mark much party criticism as Neutral (Political: 609 of 1,076 rows Neutral). That check is superseded by the proper v7 CV check in 5.13.

## 5.13 Complete package v7 (28 Nov 2026, ninth update) — CURRENT
User request: add `Original_Label` to the new comments, build one final notebook (Colab + VS Code) that will not need another update, aim for the best performance, deliver everything as one zip.
**Reconstruction:** the working folder was lost; the candidate pool was rebuilt with the same code and seed (6,470 rows, ids match) and the 983 accepted labels were re-entered from the review log — counts match exactly (Mild 451 / Moderate 288 / Severe 244; Individual 268 / Group 323 / Community 392 before the 2 near-duplicate removals).
**Original_Label for external rows** (`tools/orig_label.py`), following the patterns of the original data (old data: comments with মালাউন/হিন্দু/মুসলিম/নাস্তিক are mostly Threat 237/414; with ভারত/রেন্ডিয়া/পাকিস্তান mostly Political 477/503; Severe is mostly Threat): Severe → Threat; Group → Political (sports team without political words → troll); Community → sexual if sexual words, else Threat if religious words, else Political if nation/country words, else troll; Individual → sexual if sexual words, else Political if political person/party words, else troll. Result for the 981: Political 436, Threat 382, sexual 125, troll 38. Content type only, never a feature.
**`bangla_cyberbullying_dataset_v3.csv`** — 6,839 rows, columns `text, Description, Original_Label, Final_Severity, Final_Target, Source` (Source = Kaggle / BengaliHate_v2 / BengaliHate_v1 / BanglaHarassNet / BanglaCAT). Severity 3,211 / 1,386 / 1,758 / 484; Target 3,211 / 2,428 / 618 / 582.
**`split_frozen_v7.csv`** (columns `split`, `fold`; built by `tools/build_dataset_v3.py`): the v5 split of the 5,858 old rows was **reproduced exactly** (id 0721b362d1: char_wb 3–5 TF-IDF cos ≥ 0.90 groups with group id = max row index of the component, StratifiedGroupKFold(20, shuffle, 42) on Severity×4+Target, folds 17–19 test, 14–16 val). New rows get the same recipe. Test = 1,023 (877 old + 146 new; Severe 72, Group 91, Community 87). Development = 5,816 rows in 5 frozen group-aware folds (1,163–1,164 each). Split id **39c11d3944** (md5 of test texts + fold column). Note: `split_frozen_v5.csv` is therefore no longer needed.
**Notebook v7** (`Bangla_Cyberbullying_Severity_Target_v7.ipynb` + identical `.py` script): 5-fold CV on the development rows, fixed test set; inside each fold 10% group-aware early-stopping part (also used to pick SVM C). TF-IDF+SVM (reported with raw LinearSVC scores; calibrated probabilities only for ensembles), BanglaBERT (lr 3e-5), XLM-R, mBERT (2e-5), each ST-Sev, ST-Tgt, MTL; 8 epochs, patience 2, max_len 128, batch 16, sqrt-inverse class weights, fp16 on GPU. Test prediction of each system = mean of its 5 fold models. Ensembles on out-of-fold probabilities with nested-by-fold CV scores: SoftVote, greedy ensemble Select (Caruana et al., 2004), Stacking (LR on log-probs). **+Adj**: per-class additive log-probability bias tuned for Macro-F1, nested by fold, applied to every system. Selection: pooled CV Macro-F1 only. Test reported for all 1,023, old 877 and new 146. Joint decoding (best allowed Severity/Target pair under No Target ⇔ Neutral), used only if it improves CV. ST vs MTL table, error analysis by Original_Label/Source/length, SHAP/LIME on fold-0 MTL BanglaBERT (faithfulness, stability), a final MTL BanglaBERT trained on all development rows with `predict_comment()`, blind sheets (200 new + 100 old). Every fold is cached (`predictions_v7/`) → resumable across Colab sessions. Settings: `USE_NEW_DATA` (ablation), `USE_BANGLABERT_LARGE`, `SMOKE_TEST`.
**Verification (CPU, no GPU here):** the whole `.py` ran end to end with `SMOKE_TEST=1` (real BanglaBERT; XLM-R/mBERT replaced by tiny test models only because XLM-R did not fit the 7 GB RAM of this machine): 45 runs, cache reuse, ensembles, +Adj, joint decoding, SHAP/LIME, final model, blind sheets — exit 0. The `.ipynb` was also executed in a Jupyter kernel in smoke mode (see status). Smoke numbers are meaningless. Real transformer scores must come from the Colab run.
**Real TF-IDF+SVM 5-fold numbers (deterministic, full data):**
| Training data | Sev CV MF1 | Sev Test MF1 | Sev Test-old | Sev Test-new | Tgt CV MF1 | Tgt Test MF1 | Tgt Test-old | Tgt Test-new |
|---|---|---|---|---|---|---|---|---|
| with new data (v7 default) | 0.7107 | 0.7299 | 0.7123 | 0.5458 | 0.6643 | 0.6837 | 0.5878 | 0.5407 |
| without new data (`USE_NEW_DATA=False`) | 0.7315 (CV on 4,981 old rows) | 0.6687 | 0.7146 | 0.3449 | 0.5706 | 0.5416 | 0.5777 | 0.2615 |
With new data: test Group F1 0.497, Community 0.651, Severe recall 0.694 (without: 0.338 / 0.291 / 0.472). Reading: the external data does not hurt the 877 old test comments (Severity −0.002, Target +0.010) and strongly helps the small classes. +Adj on the raw SVM changes little (Sev test 0.7226, Tgt 0.6862); on calibrated SVM probabilities it added +0.02–0.04 — it is kept only where CV improves. CV mean ± std over folds (SVM with new data): Sev 0.711 ± ~0.01, Tgt 0.664 ± ~0.01.
Caveats unchanged: external labels are AI-assigned (need H1/H2 sample check and κ); v1/v2 text partly preprocessed by its authors; v3 test contains 146 AI-labelled rows → always report Test-old separately.

## 6. Research questions
RQ1 ML vs Transformer for Severity · RQ2 Target identification · RQ3 multi-task vs single-task · RQ4 ensembles vs single Transformers · RQ5 Severe and per-target performance · RQ6 influential words · RQ7 SHAP/LIME faithfulness and stability · RQ8 error-prone comment types.

## 7. Research gap position (BanTriX)
BanTriX (Hossan et al., 2025, BLP-2025 Task 1) already does Bangla hate type + target + severity with Transformer ensembles and LIME. We do **not** claim to be first. Our differences: cyberbullying dataset (Kaggle, 6,010 → 5,858 unique), four severity classes with separate Moderate, No Target/Individual/Group/Community scheme, label-provenance and agreement analysis, duplicate-aware group split, single- vs multi-task comparison, ensembles, Severe recall, SHAP + LIME with faithfulness and stability tests. Never compare scores across different datasets as if equal.

## 8. Supervisor's latest Introduction feedback (still to apply in LaTeX)
1) Natural opening, no textbook "This is often called cyberbullying." 2) Several earlier studies with citations in paragraph 1, short. 3) Fewer words. 4) Remove the detailed "In our research, we use 6,010 Bangla comments…" method paragraph; replace with an unsolved-problem paragraph **with no citations**. 5) Remove `\subsection{Contributions}`; describe direction naturally. 6) Keep "Our aim is to find out…" but update for Severity + Target.
Structure: P1 background + citations · P2 Bangla challenges · P3 unresolved problem (no citations) · P4 aim + RQs + direction.
Paper sections: I Introduction · II Related Work (Table I: Study | Bn | Sev | Target | Trf | Ens | XAI) · III Dataset Description · IV Methodology · V Results and Discussion · VI Limitations and Future Work · VII Conclusion. IEEEtran conference, two columns.

## 9. References (keys must not change)
talpur2020severity · ahmed2021cyberbullying · bhattacharjee2022banglabert · hoque2026stacking · hasan2025overview · hossan2025bantrix · raquib2026banhadex · karim2020deephate · ribeiro2016lime · lundberg2017shap · kagglecyberbullying. Possibly add a few target-classification papers (verify first). Also cite ERASER (DeYoung et al., 2020) if comprehensiveness/sufficiency are reported — verify before adding.

## 10. Exact current status (28 Nov 2026, ninth update)
Done: labels audit, clean/slim datasets, v1–v5 runs, external dataset research, external comments collected (5.10–5.11), 981 external comments labelled one by one (5.12), Original_Label added, dataset v3 + frozen split v7 (v5 split reproduced exactly), notebook v7 + script, CPU smoke test end to end, real SVM 5-fold numbers (5.13), complete zip package.
Not done: v7 GPU run on Colab (≈3–4 h on T4, resumable); H1/H2 check of the blind sheets (κ, especially for the 981 external rows); methodology/results LaTeX from `results_v7`; Introduction revision; Limitations, Conclusion, Abstract; Table I Target column.
Open questions for the supervisor: (a) accept AI-assisted labels for the external rows if a human sample agrees (κ); (b) keep Bengali Hate v1/v2 rows (partly preprocessed text) or report an ablation; (c) ethics/citation requirements for external datasets.

## 11. Next steps (in order; updated 28 Nov 2026, ninth update)
1. Upload `bangla_cyberbullying_dataset_v3.csv` + `split_frozen_v7.csv` to `MyDrive/bangla_cyberbullying_thesis/`, open the v7 notebook in Colab (T4), Run all; re-run after any disconnect until finished.
2. Optional ablation: set `USE_NEW_DATA = False` and run again (results go to `results_v7_nonew/`).
3. Give the blind sheets to H1/H2; compute κ for external and original rows.
4. Write methodology/results from `results_v7` (CV mean ± std as main numbers, test all/old/new, selection rule, +Adj, joint decoding).
5. Writing tasks (Introduction, Limitations, Conclusion, Abstract, Table I).
Older next steps below are kept for history.

1. Confirm with the supervisor which external sources are acceptable, especially BANHATE and BanglaHarassNet; confirm research-use/license requirements and whether source test partitions must remain untouched.
2. Download the selected source files, inspect columns/encoding and source labels, check for overlap with the existing 5,858 comments and with one another, then produce a candidate-only sheet. Do not merge original source labels as Severity/Target.
3. Confirm the plan and the open questions (Section 10) with the supervisor.
4. Make a list of public videos/posts per topic (Search_Plan), get a YouTube Data API key, run `collect_youtube_comments.py` in batches; paste the text into the Collection sheet.
5. Two annotators label every new row independently (H1, H2), then agree on Final labels; watch the Progress sheet and collect more batches until the goals are met.
6. Run `merge_new_data.py`; keep `new_data_report.txt` and `new_data_agreement.csv` (genuine human κ for the paper).
7. In the v6 notebook change `DATA_FILE = 'bangla_cyberbullying_dataset_v2.csv'`, `SPLIT_FILE = 'split_frozen_v6.csv'`, `EXPECTED_SPLIT_ID` = printed id; run on T4 GPU; check back-translation ran if augmentation is kept (5.8 run checks still apply, except the SVM numbers, which change with the new data).
8. Download `results_v6`; write `methodology_results_sections.tex` from it (CV mean ± std main, test as held-out check, test split by old/new rows, data-collection and annotation description).
9. Writing: Introduction changes; Limitations (estimated labels for old data vs human labels for new data, augmentation copies not new data, small classes, non-determinism, broken Bangla conjuncts in figures), Conclusion, Abstract, Table I.
Safe claims for now (re-checked 28 Nov with the v5 run): BanglaBERT ST had the best single-model *validation* Severity score in every run, but on the v5 test set mBERT ST scored higher (0.7543 vs 0.7396), so "strongest single model" must wait for the v6 CV result; ensembles give a small, consistent gain on both tasks; Group/Community stay the weak point; SHAP and LIME are both far more faithful than random, with SHAP slightly ahead on both tasks in all three runs. All of these must be re-confirmed on the v5 run before they go into the paper with numbers.