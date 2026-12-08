<div align="center">

# 🛡️ Severity and Target Aware Bangla Cyberbullying Classification

### Transformer Ensembles with SHAP and LIME Explanations

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Transformers-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/🤗-Hugging%20Face-yellow)
![Task](https://img.shields.io/badge/Task-Severity%20%2B%20Target-green)
![Language](https://img.shields.io/badge/Language-Bangla-red)
![XAI](https://img.shields.io/badge/XAI-SHAP%20%7C%20LIME-purple)

**Not just *is it bullying?* — but *how serious is it?* and *who is it aimed at?***

[Overview](#-overview) •
[Highlights](#-key-highlights) •
[Dataset](#-dataset) •
[Method](#-methodology) •
[Results](#-results) •
[Explainability](#-explainability-shap-vs-lime) •
[Usage](#-getting-started) •
[Limitations](#-limitations) •
[Citation](#-citation)

</div>

---

## 👥 Authors

| Name | Role |
|------|------|
| **Mohammad Moinul Islam** | Author |
| **Mohammad Junaidul Haque** | Author |
| **Antu Chowdhury** | Supervisor |

**Department of Computer Science and Engineering, East Delta University, Chattogram, Bangladesh**

---

## 📖 Overview

Harmful comments are common on Bangla social media, but they are **not all equally serious** and they **do not all attack the same kind of victim**. A light joke and a death threat should not land in the same moderation queue, and an attack on one person needs a different response than an attack on a whole community.

Most earlier Bangla studies only answer *"is this bullying or not?"*. This project goes further. Every comment is classified on **two tasks at once**:

| 🔥 Severity (ordered) | 🎯 Target (who is attacked) |
|---|---|
| **0 – Neutral**: not bullying | **0 – No Target** |
| **1 – Mild**: light mocking, name-calling, weak insult | **1 – Individual** |
| **2 – Moderate**: strong slur, sexual insult, dehumanising abuse (no threat) | **2 – Group**: team, organisation, political party, media house, security force |
| **3 – Severe**: threat or call for killing, beating, burning, sexual violence | **3 – Community**: religious, national, ethnic, regional or gender community |

> **Consistency rule:** *No Target ⇔ Neutral*. A comment with no target is never bullying, and a neutral comment never has a target. Our **joint decoding** enforces this on every prediction.

On top of the classifiers, the project **tests whether the explanations can be trusted**, using faithfulness (ERASER) and stability measurements for **SHAP** and **LIME**.

---

## ✨ Key Highlights

- 🧩 **Two-task design**: 4-level Severity + 4-type Target on every comment.
- 📚 **6,839 comments**: 5,858 unique Kaggle comments + 981 carefully labelled comments from four public Bangla datasets to strengthen the rare classes.
- 🧪 **Leakage-safe evaluation**: near-duplicates (char n-gram TF-IDF cosine ≥ 0.90) are grouped, and all splits use **stratified group 5-fold CV** plus a **frozen test set of 1,023 comments**.
- 🤖 **Model zoo**: TF-IDF + SVM baseline, **BanglaBERT**, **XLM-RoBERTa**, **mBERT**, each in **single-task (ST)** and **multi-task (MTL)** form (45 training runs).
- 🧮 **Ensembles**: soft voting, greedy selection, stacking, and class-bias adjustment (+Adj), all learned on out-of-fold probabilities with nested CV.
- 🔗 **Joint Severity–Target decoding**: 100% consistent output pairs.
- 🔍 **Tested explanations**: SHAP and LIME checked with ERASER comprehensiveness and sufficiency against a random-word control, plus Jaccard stability.
- 🧐 **Error analysis**: by content type, comment length and common confusions.

---

## 🏆 Headline Results

<div align="center">

| Metric (final system, 1,023 held-out test comments) | Severity | Target |
|---|:---:|:---:|
| **Macro-F1** | **0.789** | **0.766** |
| Accuracy | 0.816 | 0.817 |
| CV Macro-F1 (5-fold, after joint decoding) | 0.790 | 0.761 |
| **Severe-class recall** | **0.819** | — |
| Both labels correct | **75.9%** | |
| Prediction consistency (No Target ⇔ Neutral) | **100%** | |

</div>

> 💡 BanglaBERT is the strongest single model on both tasks. Ensembles add a small but consistent gain. SHAP-selected words reduce model confidence **4× or more** than random words when removed.

---

## 📊 Dataset

### Source

The main source is the public **Bangla Cyber Bullying Dataset** on Kaggle ([link](https://www.kaggle.com/datasets/moshiurrahmanfaisal/bangla-cyber-bullying-dataset)) with 6,010 comments. Its original content labels (Political, Troll, Sexual, Threat, Neutral) describe *topic*, not harm, and are **never used as model input**.

After NFC normalisation and removal of control and zero-width characters, 152 exact duplicates were removed, leaving **5,858 unique comments**. Emojis, punctuation, slang and negation words were kept because they carry severity information.

### Extra comments for rare classes

To enrich the rare classes (Severe, Group, Community, Mild), **981 comments** were added from four public datasets. Their original labels were **not copied**: every candidate was read and relabelled with the same Severity and Target rules.

| Source | Added |
|---|---:|
| Bengali Hate Speech v2 | 667 |
| Bengali Hate Speech v1 | 101 |
| BanglaHarassNet | 107 |
| BanglaCAT (real-comment test part) | 106 |

Filters: mostly Bangla script, 2–60 words, no exact or near copies of any other selected comment.

### Final label distribution

| Class | Kaggle | Added | **Total** |
|---|---:|---:|---:|
| **Severity** | | | |
| Neutral (0) | 3,211 | 0 | **3,211** |
| Mild (1) | 937 | 449 | **1,386** |
| Moderate (2) | 1,470 | 288 | **1,758** |
| Severe (3) | 240 | 244 | **484** |
| **Target** | | | |
| No Target (0) | 3,211 | 0 | **3,211** |
| Individual (1) | 2,162 | 266 | **2,428** |
| Group (2) | 295 | 323 | **618** |
| Community (3) | 190 | 392 | **582** |
| **Total** | 5,858 | 981 | **6,839** |

```text
Severity   Neutral  ██████████████████████████████████  3,211
           Mild     ██████████████▌                     1,386
           Moderate ██████████████████▌                 1,758
           Severe   █████▏                                484

Target     NoTarget ██████████████████████████████████  3,211
           Indiv.   █████████████████████████▌          2,428
           Group    ██████▌                               618
           Commun.  ██████▏                               582
```

### Label quality note

Kaggle labels were built over several review passes. Agreement between the first label set and the final labels (5,858 comments):

| Task | Agreement | Cohen's κ | Weighted κ |
|---|:---:|:---:|:---:|
| Severity | 80.2% | 0.668 | 0.782 |
| Target | 89.1% | 0.799 | — |

> ⚠️ This shows how much labels changed during review, **not** independent inter-annotator agreement. See [Limitations](#-limitations).

---

## 🔬 Methodology

```mermaid
flowchart TD
    A[Kaggle comments<br/>5,858 unique] --> C
    B[+981 comments from<br/>4 public sources] --> C
    C[Cleaning, duplicate and<br/>near-duplicate grouping] --> D[Severity + Target labels<br/>6,839 comments]
    D --> E[Fixed test set<br/>1,023]
    D --> F[5 group-aware CV folds<br/>5,816]
    F --> G[TF-IDF + SVM<br/>BanglaBERT · XLM-R · mBERT<br/>single-task and multi-task]
    G --> H[Ensembles on out-of-fold probabilities<br/>SoftVote · Select · Stacking · +Adj]
    H --> I[Selection by 5-fold CV Macro-F1<br/>+ Joint Severity-Target decoding]
    I --> J[Test evaluation<br/>all · Kaggle · added rows]
    J --> K[Error analysis]
    J --> L[SHAP and LIME<br/>faithfulness and stability]
```

### 1. Leakage-safe splitting
Near-duplicate comments (char_wb 3–5-gram TF-IDF, cosine ≥ 0.90) are merged into groups via connected components. Splits use **stratified group k-fold** on the Severity×Target pair, so a group never crosses a split. A **fixed test set of 1,023** comments (877 Kaggle + 146 added; 72 Severe, 91 Group, 87 Community) is never used for training, tuning or selection. Test probabilities are the average of the five fold models.

### 2. Baseline
TF-IDF (word 1–2 grams ∪ char_wb 2–5 grams) → linear SVM with balanced class weights, `C ∈ {0.03, 0.1, 0.3, 1, 3}`. A calibrated copy supplies probabilities to the ensembles.

### 3. Transformer models

| Setting | Value |
|---|---|
| Encoders | BanglaBERT, XLM-RoBERTa, mBERT |
| Pooling / head | Mean pooling → dropout 0.1 → linear |
| Max length / batch | 128 / 16 |
| Optimiser | AdamW, weight decay 0.01, 10% linear warmup, mixed precision |
| Learning rate | 3e-5 (BanglaBERT), 2e-5 (XLM-R, mBERT) |
| Epochs | ≤ 8, early stop after 2 epochs without Macro-F1 gain |
| Class weights | Inverse square root of class frequency |
| Seed | 42 |

**Multi-task loss** (shared encoder, two 4-class heads):

```
L = λs · CE(ŷs, ys) + λt · CE(ŷt, yt),   λs = λt = 1
```

3 encoders × 3 configurations (ST-Severity, ST-Target, MTL) × 5 folds = **45 runs**.

### 4. Ensembles
- **Soft voting**: mean of member probabilities.
- **Select**: greedy ensemble selection with repetition (Caruana et al.).
- **Stacking**: balanced logistic regression on member log-probabilities.
- **Families**: `ST-Ens`, `MTL-Ens`, `All-Ens` (all six Transformers + calibrated SVM).
- **+Adj**: per-class bias `b_c ∈ [−1.5, 1.5]` added to log-probabilities to maximise Macro-F1.

All ensemble parameters are learned from out-of-fold probabilities with **nested CV**, so CV scores are honest.

### 5. Joint decoding
```
(ŝ, t̂) = argmax over (s,t) ∈ A of [ log Ps(s|x) + log Pt(t|x) ],   A = { (s,t) : s = 0 ⇔ t = 0 }
```

### 6. Model selection rule
The system reported as selected is the one with the best **pooled CV Macro-F1**, chosen **before** touching the test set.

---

## 📈 Results

### Severity (selected rows)

| System | CV Macro-F1 | ±std | Severe Recall | Test Macro-F1 |
|---|:---:|:---:|:---:|:---:|
| TF-IDF + SVM | 0.7129 | 0.013 | 0.638 | 0.7205 |
| mBERT (ST) | 0.7257 | 0.013 | 0.660 | 0.7466 |
| XLM-R (ST) | 0.7341 | 0.014 | 0.733 | 0.7574 |
| **BanglaBERT (ST)** | 0.7799 | 0.014 | 0.794 | 0.7884 |
| BanglaBERT (MTL) | 0.7738 | 0.012 | 0.830 | 0.7779 |
| All-Ens SoftVote | 0.7854 | 0.017 | 0.748 | 0.8111 |
| All-Ens Stacking +Adj | 0.7850 | 0.010 | 0.833 | 0.7894 |
| **All-Ens Select ✅ (selected)** | **0.7888** | **0.009** | 0.806 | 0.7987 |

### Target (selected rows)

| System | CV Macro-F1 | ±std | F1 Group | F1 Community | Test Macro-F1 |
|---|:---:|:---:|:---:|:---:|:---:|
| TF-IDF + SVM | 0.6664 | 0.019 | 0.519 | 0.587 | 0.6720 |
| mBERT (ST) | 0.6843 | 0.014 | 0.554 | 0.615 | 0.7050 |
| XLM-R (ST) | 0.6958 | 0.008 | 0.579 | 0.623 | 0.7229 |
| **BanglaBERT (ST)** | 0.7393 | 0.019 | 0.609 | 0.678 | 0.7637 |
| All-Ens Select | 0.7535 | 0.020 | 0.642 | 0.685 | 0.7606 |
| **All-Ens Stacking +Adj ✅ (selected)** | **0.7570** | 0.022 | 0.636 | 0.707 | 0.7511 |

> Scores above are *before* joint decoding. Fold standard deviations are 0.007–0.014 for single models, so differences of about one point or less should not be read as real.

### Single-task vs multi-task

Multi-task training does **not** raise Macro-F1 (differences between −0.0149 and +0.0001 on CV, mostly noise). Its benefit is **consistency**: multi-task BanglaBERT's two heads agree on **98.6%** of predictions versus **92.0%** for single-task BanglaBERT, and it has the most stable Target score across folds (std 0.0027).

### Joint decoding effect

| System | Both correct (CV, argmax) | Both correct (CV, joint) | Consistency (argmax → joint) |
|---|:---:|:---:|:---:|
| BanglaBERT (ST) | 0.7084 | **0.7481** | 92.0% → **100%** |
| BanglaBERT (MTL) | 0.7357 | 0.7399 | 98.6% → **100%** |
| **Selected pair** | 0.7321 | **0.7615** | 93.7% → **100%** |

### Final system, per class (1,023 test comments, after joint decoding)

| Class | Test (1,023) | Test-K (877 Kaggle) | Test-A (146 added) |
|---|:---:|:---:|:---:|
| Neutral | 0.867 | 0.879 | – |
| Mild | 0.762 | 0.739 | 0.816 |
| Moderate | 0.799 | 0.803 | 0.776 |
| Severe | 0.728 | 0.587 | 0.914 |
| **Severity Macro-F1** | **0.789** | 0.752 | 0.835 |
| No Target | 0.867 | 0.879 | – |
| Individual | 0.821 | 0.825 | 0.784 |
| Group | 0.643 | 0.514 | 0.791 |
| Community | 0.733 | 0.431 | 0.904 |
| **Target Macro-F1** | **0.766** | 0.662 | 0.826 |

> ⚠️ The Kaggle test comments are the **main, harder check**. The added test comments come from the same sources as the added training comments, so the model may partly exploit source writing style.

### Confusion matrices (final system, counts)

**Severity** (rows = true, columns = predicted)

| True \ Pred | Neutral | Mild | Moderate | Severe |
|---|:---:|:---:|:---:|:---:|
| **Neutral** | 399 | 39 | 33 | 9 |
| **Mild** | 24 | 163 | 18 | 3 |
| **Moderate** | 14 | 16 | 214 | 19 |
| **Severe** | 3 | 2 | 8 | 59 |

**Target**

| True \ Pred | None | Individual | Group | Community |
|---|:---:|:---:|:---:|:---:|
| **None** | 399 | 54 | 17 | 10 |
| **Individual** | 24 | 308 | 21 | 12 |
| **Group** | 11 | 12 | 63 | 5 |
| **Community** | 6 | 11 | 4 | 66 |

---

## 🔍 Explainability: SHAP vs LIME

Explanations are computed on the **multi-task BanglaBERT (fold 1)** for both heads, using word-level LIME and SHAP on **150 test comments** of 3–40 words.

- **Faithfulness (ERASER)** averaged over k ∈ {10, 20, 30}% of words:
  - *Comprehensiveness* ↑: remove top words, probability should fall a lot.
  - *Sufficiency* ↓: keep only top words, probability should barely change.
  - Compared against a **random-word control**.
- **Stability**: Jaccard overlap of the top-5 words under (a) a different LIME seed and (b) small input perturbation.

### Faithfulness

| Task | Method | Comprehensiveness ↑ | Sufficiency ↓ |
|---|---|:---:|:---:|
| Severity | **SHAP** | **0.5005** | **0.0631** |
| Severity | LIME | 0.4934 | 0.0809 |
| Severity | Random | 0.1110 | 0.4593 |
| Target | **SHAP** | **0.4349** | **−0.0036** |
| Target | LIME | 0.4051 | 0.0652 |
| Target | Random | 0.0787 | 0.3641 |

### Stability (Jaccard, top-5 words)

| Task | Method | Change | Mean overlap |
|---|---|---|:---:|
| Severity | SHAP | perturbation | **0.978** |
| Severity | LIME | perturbation | 0.895 |
| Severity | LIME | random seed | 0.908 |
| Target | SHAP | perturbation | **0.956** |
| Target | LIME | perturbation | 0.895 |
| Target | LIME | random seed | 0.906 |

**Takeaways**

- ✅ Both methods are **far** ahead of random selection, so both point to words the model really uses.
- ✅ SHAP has a small edge in faithfulness and is more stable. LIME also changes with its own random seed.
- 🧭 Top SHAP words follow the labels sensibly: Severe is driven by words about hanging, killing and dying; Moderate by sexual slurs and animal insults; Mild by political name-calling; Group by party-related insults and plural words like "those who"; Community by country names and words like "all".
- ℹ️ Stability uses only 15 comments per cell, so read it as a direction, not a precise score. Offensive Bangla words are intentionally not printed.

---

## 🧐 Error Analysis

The final system gets at least one label wrong on **247 / 1,023** test comments (24.1%): 188 Severity errors and 187 Target errors.

| Finding | Detail |
|---|---|
| Neutral comments | Almost always right (7.7% error on both tasks), so the *bullying or not* decision is largely solved |
| Hardest for Severity | Sexual (22.6%), Threat (21.8%), Political (19.6%) |
| Hardest for Target | Political (27.8%), since party and leader are often criticised together |
| Short comments (≤ 5 words) | Lowest error (12.7% Severity, 9.7% Target) |
| Long comments (> 40 words) | Highest Target error (28.9%): mixed complaint, joke and insult |
| Severity error type | Mostly neighbouring levels; 34% skip at least one level, mostly Neutral ↔ Moderate/Severe |
| Bias toward flagging | 81 Neutral flagged as bullying vs 41 bullying missed as Neutral |
| Common Target confusion | No Target → Individual (54), Individual → No Target (24), Individual → Group (21) |

**Practical note for moderation:** Severe precision is 0.656 overall and 0.491 on the Kaggle test comments, so a Severe prediction should trigger **fast human review**, not an automatic decision.

---

## 🗂️ Repository Structure

> Adjust this section to match the actual folders and file names in this repository.

```text
bangla-cyberbullying-severity-target/
├── data/               # dataset files / links and label schema
├── notebooks/          # experiments and analysis
├── src/                # training, ensembling, joint decoding, XAI code
├── results/            # metrics, confusion matrices, figures
├── paper/              # manuscript / PDF
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

> Replace the commands below with the actual script and notebook names in this repository.

```bash
# 1. Clone
git clone https://github.com/Umair505/bangla-cyberbullying-severity-target.git
cd bangla-cyberbullying-severity-target

# 2. Environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Typical dependencies: `torch`, `transformers`, `scikit-learn`, `pandas`, `numpy`, `shap`, `lime`, `matplotlib`.

**Reproducing the pipeline (in order)**

1. Clean and deduplicate comments, build near-duplicate groups.
2. Create the frozen test set and the 5 group-aware folds.
3. Train the TF-IDF + SVM baseline.
4. Fine-tune BanglaBERT, XLM-R, mBERT (ST and MTL) on each fold.
5. Build ensembles (SoftVote, Select, Stacking, +Adj) on out-of-fold probabilities.
6. Apply joint decoding and evaluate on the test set.
7. Run SHAP and LIME faithfulness and stability tests.

**Pretrained encoders used**

- BanglaBERT: [`csebuetnlp/banglabert`](https://huggingface.co/csebuetnlp/banglabert)
- XLM-RoBERTa: [`xlm-roberta-base`](https://huggingface.co/xlm-roberta-base)
- mBERT: [`bert-base-multilingual-cased`](https://huggingface.co/bert-base-multilingual-cased)

---

## ⚠️ Limitations

1. **Label reliability**: Kaggle labels come from several review passes, and added comments were labelled by the research team. No independent double annotation with agreement score yet.
2. **Source style effect**: added comments come from four other datasets with their own collection methods; the model may partly learn source style. A run without added comments would show this directly.
3. **Small rare-class test sets**: Kaggle test has only 37 Severe, 43 Group and 28 Community comments, so per-class scores carry wide uncertainty.
4. **Single seed**: all models use seed 42; GPU training is not fully repeatable, so differences under ~1 point are not reliable.
5. **Low Severe precision** on Kaggle test (0.491): use as a signal for human review.
6. **Small explanation study**: one model, 150 comments for faithfulness, 15 per cell for stability.
7. **No conversational context**: each comment is classified alone, without the post or thread.

### 🔭 Future Work
- Add thread / post context.
- Second independent annotator with agreement score.
- Cost-sensitive training that penalises missed Severe comments more than false alarms.
- Ablation without the added comments.

---

## 🧭 Ethics and Responsible Use

- This is a **research system**, not a fully automatic moderation tool. Keep a **human in the loop**, especially for Severe predictions.
- The data contains **offensive and abusive language**. Handle it carefully and do not republish raw offensive text without need.
- Check the licence and terms of each source dataset (Kaggle, Bengali Hate Speech v1/v2, BanglaHarassNet, BanglaCAT) before redistributing data.

---

## 🙏 Acknowledgements

Thanks to the creators of the public datasets used here and to the authors of BanglaBERT, XLM-R, mBERT, ERASER, LIME and SHAP.

**Datasets**
- Bengali Cyber Bullying Dataset (Kaggle, `moshiurrahmanfaisal`)
- Bengali Hate Speech Dataset v1/v2 (Karim et al.)
- BanglaHarassNet (Rahman et al., Mendeley Data, 2026)
- BanglaCAT (Ashraf et al., Mendeley Data, 2026)

---


<div align="center">

**Supervised by Antu Chowdhury** · Department of CSE, East Delta University, Chattogram, Bangladesh

⭐ If you find this project useful, please consider giving it a star!

</div>

---
