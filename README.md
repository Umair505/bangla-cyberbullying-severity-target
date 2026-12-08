# Bangla Cyberbullying Severity + Target — Complete Package (v7, 28 Nov 2026)

## কী কী আছে

```
data/
  bangla_cyberbullying_dataset_v3.csv   মূল dataset: 6,839 comment (5,858 পুরোনো + 981 নতুন)
  bangla_cyberbullying_dataset_v3.xlsx  একই data, Excel-এ দেখার জন্য (README + counts sheet সহ)
  split_frozen_v7.csv                   fixed test set + 5টি CV fold (dataset-এর সাথে একই row order)
  new_comments_labeled.csv              শুধু নতুন 981 comment, কোন source থেকে এসেছে সহ (paper-এর জন্য)
notebook/
  Bangla_Cyberbullying_Severity_Target_v7.ipynb   Colab / Jupyter / VS Code notebook
  Bangla_Cyberbullying_Severity_Target_v7.py      একই code, সাধারণ Python script (VS Code / terminal)
tools/
  build_dataset_v3.py                   dataset v3 আর split file আবার বানানোর script
  orig_label.py                         নতুন comment-এর Original_Label দেওয়ার নিয়ম
  make_notebook.py                      notebook আর .py তৈরির script
requirements.txt                        local computer-এর জন্য library list
PROJECT_CONTEXT_UPDATED.md              পুরো project-এর আপডেটেড context
```

## Dataset v3 এর column

| Column | মানে |
|---|---|
| `text` | cleaned comment (model এটাই পড়ে) |
| `Description` | মূল comment |
| `Original_Label` | content type: Political / troll / sexual / Threat / Neutral (model-এর feature না) |
| `Final_Severity` | 0 Neutral, 1 Mild, 2 Moderate, 3 Severe |
| `Final_Target` | 0 No Target, 1 Individual, 2 Group, 3 Community |
| `Source` | Kaggle / BengaliHate_v2 / BengaliHate_v1 / BanglaHarassNet / BanglaCAT (শুধু analysis-এর জন্য, feature না) |

## Colab-এ চালানো (সবচেয়ে সহজ)

1. `notebook/Bangla_Cyberbullying_Severity_Target_v7.ipynb` Colab-এ খুলুন।
2. `Runtime -> Change runtime type -> T4 GPU`।
3. Google Drive-এ `MyDrive/bangla_cyberbullying_thesis/` folder বানিয়ে এই দুইটা file রাখুন:
   `bangla_cyberbullying_dataset_v3.csv`, `split_frozen_v7.csv`।
   (না রাখলে notebook নিজেই upload করতে বলবে।)
4. `Runtime -> Run all`।

সময়: 3 backbone x 3 setup x 5 fold = 45টি training run, T4-এ প্রায় 3–4 ঘণ্টা।
প্রতিটা fold শেষ হলেই Drive-এ save হয় (`predictions_v7/`)। Colab বন্ধ হয়ে গেলে আবার `Run all` দিন,
যেখানে থেমেছিল সেখান থেকে চলবে। শেষ হলে সব result `results_v7/` folder-এ থাকবে।

## নিজের computer / VS Code-এ চালানো

NVIDIA GPU থাকলে (কমপক্ষে 8 GB VRAM ভালো):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/Mac: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # আপনার CUDA অনুযায়ী
pip install -r requirements.txt
cd notebook
python Bangla_Cyberbullying_Severity_Target_v7.py
```

অথবা VS Code-এ `.ipynb` খুলে Python kernel বেছে `Run All`।
Data file দুটো `notebook/` folder-এ বা `data/` folder-এ থাকলেই চলবে। Result যাবে `notebook/results_v7/` তে।
শুধু CPU-তে 45টি transformer run অনেক দিন লাগবে, তাই CPU-তে না চালানোই ভালো।

Code ঠিক আছে কিনা কয়েক মিনিটে দেখতে চাইলে (ফলাফল অর্থহীন, শুধু check):
`SMOKE_TEST=1 python Bangla_Cyberbullying_Severity_Target_v7.py`
(Windows PowerShell: `$env:SMOKE_TEST="1"; python Bangla_Cyberbullying_Severity_Target_v7.py`)

## Notebook কী করে

1. Data load, EDA, frozen split check (split id `39c11d3944`)।
2. TF-IDF + Linear SVM baseline।
3. BanglaBERT, XLM-R, mBERT — single-task (Severity, Target) আর multi-task — 5-fold CV।
4. Ensemble: SoftVote, greedy Select, Stacking; আর প্রতিটা system-এর জন্য `+Adj` (class bias tuning, ছোট class যেমন Severe/Community-র জন্য)।
5. Final system বাছাই হয় শুধু CV Macro-F1 দিয়ে, test দেখে না।
6. Test result তিনভাবে: পুরো test (1,023), পুরোনো 877 (v5-এর সাথে তুলনীয়), নতুন 146।
7. Joint decoding: Severity আর Target কখনো পরস্পরবিরোধী হবে না (No Target ⇔ Neutral)।
8. SHAP + LIME, faithfulness, stability।
9. একটা final multi-task BanglaBERT model save হয়, `predict_comment("...")` দিয়ে নতুন comment-এর ফল আর probability পাওয়া যায়।
10. H1/H2 blind annotation sheet (200 নতুন + 100 পুরোনো comment) — human κ মাপার জন্য।

## Settings বদলাতে চাইলে (শুধু Section 2)

- `USE_NEW_DATA = False` → নতুন comment ছাড়া শুধু পুরোনো data দিয়ে train (ablation, result আলাদা folder-এ যায়)।
- `USE_BANGLABERT_LARGE = True` → BanglaBERT-large যোগ হয় (বেশি সময় ও GPU memory লাগে)।
- `MODELS` থেকে কোনো backbone মুছে দিলে সময় কমে।
