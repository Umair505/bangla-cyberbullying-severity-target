"""Builds Bangla_Cyberbullying_Severity_Target_v7.ipynb and the matching .py script."""
import nbformat as nbf, sys

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# Bangla Cyberbullying - Severity and Target Classification (v7)
This notebook reads one Bangla comment and predicts two things: how severe the bullying is (Severity) and who it
is aimed at (Target). It compares a TF-IDF baseline, three Transformer backbones (single-task and multi-task),
ensembles and a probability adjustment step, and explains the multi-task BanglaBERT model with SHAP and LIME.

Dataset: `bangla_cyberbullying_dataset_v3.csv` (6,839 comments = 5,858 original Kaggle comments + 981 external
comments added for the small classes Group, Community, Mild and Severe).
Split: `split_frozen_v7.csv`. The fixed test set (1,023 comments) contains the 877 test comments of v5 and 146 new
comments. The other 5,816 comments are used for 5-fold cross-validation.

| Severity | | Target | |
|---|---|---|---|
| 0 | Neutral | 0 | No Target |
| 1 | Mild | 1 | Individual |
| 2 | Moderate | 2 | Group |
| 3 | Severe | 3 | Community |

How to run on Colab: `Runtime -> Change runtime type -> T4 GPU`, upload the two data files (or put them in
`MyDrive/bangla_cyberbullying_thesis/`), then `Runtime -> Run all`. Every trained fold is saved, so if the session
stops, run all cells again and training continues from the last finished fold.
""")

md("## 1. Setup\nInstall the extra libraries and check that a GPU is available.")
code(r"""
import sys, subprocess, os
IN_COLAB = 'google.colab' in sys.modules
IN_NOTEBOOK = 'ipykernel' in sys.modules
if IN_COLAB:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                    'transformers>=4.40', 'accelerate', 'shap', 'lime', 'openpyxl', 'sentencepiece'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                    'git+https://github.com/csebuetnlp/normalizer'], check=False)
import matplotlib
if not IN_NOTEBOOK:
    matplotlib.use('Agg')            # plain script run: save figures without opening windows
import torch
print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')
try:
    display
except NameError:
    def display(x): print(x)
""")

md("## 2. Configuration\nAll settings are kept in one place. Nothing else has to be changed in the notebook.")
code(r"""
import json, random, time, re, math, hashlib, warnings
import importlib.metadata as md
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')

DATA_FILE   = 'bangla_cyberbullying_dataset_v3.csv'
SPLIT_FILE  = 'split_frozen_v7.csv'      # fixed test set + 5 frozen folds; the notebook stops if it is missing
EXPECTED_SPLIT_ID = '39c11d3944'          # set to None only if a new split file is made on purpose
N_FOLDS     = 5
ES_FRAC     = 0.10                        # part of each training fold used for early stopping and SVM C
USE_NEW_DATA = True                       # False = train only on the original Kaggle comments (ablation)

SEED        = 42
MAX_LEN     = 128
BATCH_SIZE  = 16
EPOCHS      = 8
PATIENCE    = 2
WARMUP      = 0.1
WEIGHT_DECAY= 0.01
LOSS_W      = {'sev': 1.0, 'tgt': 1.0}
USE_CLASS_WEIGHTS = True

MODELS = {                                # name: (Hugging Face checkpoint, learning rate)
    'BanglaBERT': ('csebuetnlp/banglabert', 3e-5),
    'XLM-R':      ('xlm-roberta-base', 2e-5),
    'mBERT':      ('bert-base-multilingual-cased', 2e-5),
}
USE_BANGLABERT_LARGE = False              # True adds csebuetnlp/banglabert_large (slower, needs more GPU memory)
if USE_BANGLABERT_LARGE:
    MODELS['BanglaBERT-L'] = ('csebuetnlp/banglabert_large', 1e-5)
TASK_SETUPS = [('sev',), ('tgt',), ('sev', 'tgt')]

XAI_MODEL      = 'BanglaBERT'
XAI_N_EXAMPLES = 150
SHAP_MIN_COUNT = 3
SAVE_FINAL_MODEL = True                   # train one multi-task BanglaBERT on all development rows for later use
N_BLIND        = 300

SMOKE_TEST = os.environ.get('SMOKE_TEST', '0') == '1'   # quick code check on a few rows; keep False for real runs
if SMOKE_TEST:
    EPOCHS, MAX_LEN, XAI_N_EXAMPLES, N_BLIND = 1, 48, 8, 20
    if os.environ.get('SMOKE_TINY', '0') == '1':      # small stand-ins for machines with little memory
        MODELS['XLM-R'] = ('hf-internal-testing/tiny-xlm-roberta', 2e-5)
        MODELS['mBERT'] = ('hf-internal-testing/tiny-random-bert', 2e-5)

SEV_NAMES = ['Neutral', 'Mild', 'Moderate', 'Severe']
TGT_NAMES = ['No Target', 'Individual', 'Group', 'Community']
TASK_NAME = {'sev': 'Severity', 'tgt': 'Target'}

BASE = os.environ.get('CB_BASE', '.')
if IN_COLAB:
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        BASE = '/content/drive/MyDrive/bangla_cyberbullying_thesis'
    except Exception as e:
        print('Drive not mounted, using local folder:', e)
        BASE = '/content/bangla_cyberbullying_thesis'
os.makedirs(BASE, exist_ok=True)
TAG_RUN = 'v7' + ('' if USE_NEW_DATA else '_nonew') + ('_smoke' if SMOKE_TEST else '')
RES  = os.path.join(BASE, 'results_' + TAG_RUN);     os.makedirs(RES, exist_ok=True)
PRED = os.path.join(BASE, 'predictions_' + TAG_RUN); os.makedirs(PRED, exist_ok=True)
CKPT = os.path.join(BASE, 'checkpoints_' + TAG_RUN); os.makedirs(CKPT, exist_ok=True)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def pkg_version(name):
    try: return md.version(name)
    except Exception: return 'not installed'
VERSIONS = {p: pkg_version(p) for p in ['torch', 'transformers', 'scikit-learn', 'shap', 'lime', 'numpy', 'pandas']}
CONFIG_TAG = hashlib.md5(json.dumps([MAX_LEN, BATCH_SIZE, EPOCHS, PATIENCE, WARMUP, WEIGHT_DECAY, LOSS_W,
                                     USE_CLASS_WEIGHTS, ES_FRAC, SEED, USE_NEW_DATA, SMOKE_TEST]).encode()).hexdigest()[:8]

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
set_seed()
print('Results ->', RES)
print('Versions:', VERSIONS)
""")

md("## 3. Data Loading and Initial Exploration\nLoad the dataset and look at its shape, columns, missing values and label counts.")
code(r"""
def find_file(fname):
    for p in [fname, os.path.join(BASE, fname), os.path.join('/content', fname), os.path.join('data', fname),
              os.path.join('..', 'data', fname)]:
        if os.path.exists(p): return p
    return None

if (find_file(DATA_FILE) is None or find_file(SPLIT_FILE) is None) and IN_COLAB:
    from google.colab import files
    print(f'Upload {DATA_FILE} and {SPLIT_FILE}')
    files.upload()
assert find_file(DATA_FILE), f'{DATA_FILE} not found'

df = pd.read_csv(find_file(DATA_FILE), encoding='utf-8-sig')
df['text'] = df['text'].astype(str).str.strip()
df['sev'] = df['Final_Severity'].astype(int)
df['tgt'] = df['Final_Target'].astype(int)
df['is_new'] = (df['Source'] != 'Kaggle').astype(int)
df['id'] = np.arange(len(df))
assert (df['text'].str.len() > 0).all(), 'empty text'
assert set(df.sev) <= {0, 1, 2, 3} and set(df.tgt) <= {0, 1, 2, 3}, 'invalid label'
print(df.shape, list(df.columns))
display(df.head(3))
""")
code(r"""
display(df.sample(5, random_state=SEED))
df.info()
print('missing values\n', df.isnull().sum())
print('\nexact duplicate texts:', df.text.duplicated().sum())
print('\nSource counts\n', df.Source.value_counts())
print('\nOriginal_Label counts\n', df.Original_Label.value_counts())
print('\nSeverity counts\n', df.sev.value_counts().sort_index().rename(dict(enumerate(SEV_NAMES))))
print('\nTarget counts\n', df.tgt.value_counts().sort_index().rename(dict(enumerate(TGT_NAMES))))
""")

md("""## 4. Exploratory Data Analysis
Label distribution, the Severity x Target table, comment length and where the comments come from.
Every Neutral comment has No Target, and every bullying comment has a target.""")
code(r"""
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
plt.rcParams.update({'font.size': 9, 'figure.dpi': 120})
if IN_COLAB:
    subprocess.run(['apt-get', '-qq', 'install', '-y', 'fonts-beng', 'fonts-noto-core'], check=False)
for f in fm.findSystemFonts():
    if any(x in f.lower() for x in ['notosansbengali', 'lohit-bengali', 'lohit_bn', 'mukti', 'beng']):
        try: fm.fontManager.addfont(f)
        except Exception: pass
_bn = [f.name for f in fm.fontManager.ttflist
       if any(x in f.name.lower() for x in ['noto sans bengali', 'lohit bengali', 'mukti', 'bengali'])]
if _bn:
    plt.rcParams['font.family'] = [_bn[0], 'DejaVu Sans']; print('Bangla font:', _bn[0])
else:
    print('No Bangla font found, Bangla words may show as boxes')

def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(RES, name + '.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(RES, name + '.pdf'), bbox_inches='tight')
    if IN_NOTEBOOK: plt.show()
    plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(11, 2.8))
for a, col, names, title in [(ax[0], 'sev', SEV_NAMES, 'Severity'), (ax[1], 'tgt', TGT_NAMES, 'Target')]:
    old_c = df[df.is_new == 0][col].value_counts().reindex(range(4), fill_value=0)
    new_c = df[df.is_new == 1][col].value_counts().reindex(range(4), fill_value=0)
    a.bar(names, old_c.values, color='#4C72B0', label='Original')
    a.bar(names, new_c.values, bottom=old_c.values, color='#DD8452', label='External')
    for i, v in enumerate(old_c.values + new_c.values): a.text(i, v, str(v), ha='center', va='bottom', fontsize=7)
    a.set_title(title + ' distribution'); a.tick_params(axis='x', rotation=20); a.legend(fontsize=6)
ax[2].hist(df.text.str.split().str.len(), bins=50, color='#55A868')
ax[2].set_title('Words per comment'); ax[2].set_xlim(0, 150)
savefig(fig, 'fig_data_distribution')
""")
code(r"""
display(pd.crosstab(df.sev.map(dict(enumerate(SEV_NAMES))), df.tgt.map(dict(enumerate(TGT_NAMES))), margins=True)
        .rename_axis(index='Severity', columns='Target'))
display(pd.crosstab(df.Original_Label, df.sev.map(dict(enumerate(SEV_NAMES)))))
display(pd.crosstab(df.Source, df.tgt.map(dict(enumerate(TGT_NAMES))), margins=True))
""")

md("""## 5. Data Splitting
The test set and the five cross-validation folds are read from `split_frozen_v7.csv` and never recomputed, so every
run uses the same rows. Near-duplicate comments (character TF-IDF cosine >= 0.90) are grouped and must stay in the
same part. Inside each training fold, 10% (group-aware) is kept apart for early stopping and for choosing the SVM `C`.""")
code(r"""
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

V = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True).fit_transform(df.text)
S = cosine_similarity(V, dense_output=False); S.setdiag(0); S.eliminate_zeros()
_, comp = connected_components(csr_matrix(S >= 0.90), directed=False)
df['group_id'] = pd.Series(comp).map(pd.Series(df.index).groupby(comp).max()).values
print('near-duplicate groups with more than one comment:', (pd.Series(comp).value_counts() > 1).sum())

sp = find_file(SPLIT_FILE)
assert sp is not None, f'{SPLIT_FILE} not found. Upload it before running; the split must not be recreated.'
spl = pd.read_csv(sp)
assert len(spl) == len(df), 'split file has a different number of rows than the dataset'
df['split'], df['fold'] = spl['split'].values, spl['fold'].values
SPLIT_TAG = hashlib.md5(('|'.join(df[df.split == 'test'].text) + '||' + '|'.join(map(str, df.fold))).encode()).hexdigest()[:10]
if EXPECTED_SPLIT_ID:
    assert SPLIT_TAG == EXPECTED_SPLIT_ID, f'split id {SPLIT_TAG} does not match {EXPECTED_SPLIT_ID}'
assert df.groupby('group_id')['split'].nunique().max() == 1, 'duplicate group crosses train/test'
assert df[df.split != 'test'].groupby('group_id')['fold'].nunique().max() == 1, 'duplicate group crosses folds'
assert not set(df[df.split == 'test'].text.str.lower()) & set(df[df.split != 'test'].text.str.lower())

dev = df[df.split != 'test'].reset_index(drop=True)
te  = df[df.split == 'test'].reset_index(drop=True)
if not USE_NEW_DATA:
    dev = dev[dev.is_new == 0].reset_index(drop=True)
if SMOKE_TEST:
    dev = dev.groupby('fold').sample(n=40, random_state=SEED).reset_index(drop=True)
    te = te.sample(60, random_state=SEED).reset_index(drop=True)

# early-stopping part of every training fold (group-aware, stratified, fixed seed)
FOLDS = []
for k in range(N_FOLDS):
    trn = dev[dev.fold != k]; hold = dev[dev.fold == k]
    sg = StratifiedGroupKFold(int(round(1 / ES_FRAC)), shuffle=True, random_state=SEED + k)
    _, es_idx = next(sg.split(trn, trn.sev * 4 + trn.tgt, trn.group_id))
    es = trn.iloc[es_idx]; fit = trn.drop(trn.index[es_idx])
    assert not set(fit.group_id) & set(es.group_id) and not set(fit.group_id) & set(hold.group_id)
    FOLDS.append({'fit': fit.reset_index(drop=True), 'es': es.reset_index(drop=True), 'hold_idx': hold.index.values})
    print(f'fold {k}: train {len(fit)} | early-stop {len(es)} | held-out {len(hold)}')
print(f'Development {len(dev)} (new {dev.is_new.sum()}) | Test {len(te)} (old {(te.is_new == 0).sum()}, new {te.is_new.sum()}) | split id {SPLIT_TAG}')
display(pd.crosstab(df.split.where(df.split == 'test', 'dev'), df.sev.map(dict(enumerate(SEV_NAMES))), margins=True))
display(pd.crosstab(df.split.where(df.split == 'test', 'dev'), df.tgt.map(dict(enumerate(TGT_NAMES))), margins=True))
""")

md("""## 6. Evaluation Functions
Each task is reported separately. CV scores come from the pooled out-of-fold predictions of all development comments
(and mean +- std over the five folds). Test scores are reported on the whole test set and separately on the 877
original test comments (comparable with v5) and on the new external test comments.""")
code(r"""
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
                             balanced_accuracy_score, confusion_matrix, classification_report)

def task_metrics(y, p, names, severe_idx=None):
    y, p = np.asarray(y), np.asarray(p)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average='macro', labels=range(len(names)), zero_division=0)
    out = {'Accuracy': accuracy_score(y, p), 'Macro-P': pr, 'Macro-R': rc, 'Macro-F1': f1,
           'Weighted-F1': f1_score(y, p, average='weighted', zero_division=0),
           'Balanced-Acc': balanced_accuracy_score(y, p)}
    for n, v in zip(names, f1_score(y, p, average=None, labels=range(len(names)), zero_division=0)): out[f'F1-{n}'] = v
    if severe_idx is not None:
        m = y == severe_idx
        out['Severe-Recall'] = (p[m] == severe_idx).mean() if m.any() else np.nan
        b = (y > 0) & (p > 0)
        out['Ordinal-MAE (bullying)'] = np.abs(y[b] - p[b]).mean() if b.any() else np.nan
    return {k: round(float(v), 4) for k, v in out.items()}

def joint_metrics(ys, ps, yt, pt):
    ys, ps, yt, pt = map(np.asarray, (ys, ps, yt, pt))
    cs, ct = ys == ps, yt == pt
    return {'Joint exact-match': round(float((cs & ct).mean()), 4),
            'Sev ok / Tgt wrong': round(float((cs & ~ct).mean()), 4),
            'Sev wrong / Tgt ok': round(float((~cs & ct).mean()), 4),
            'Both wrong': round(float((~cs & ~ct).mean()), 4),
            'Pred consistency': round(float(((ps == 0) == (pt == 0)).mean()), 4)}

def plot_cm(y, p, names, title, fname):
    cm = confusion_matrix(y, p, labels=range(len(names)))
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(3.4, 3))
    ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f'{cm[i,j]}\n{cmn[i,j]:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if cmn[i, j] > .6 else 'black')
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha='right')
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(title, fontsize=8)
    savefig(fig, fname)

PROBS = {}      # PROBS[system][task] = {'oof': (n_dev, 4), 'test': (n_test, 4)}
FAMILY = {}
RESULTS, FOLD_ROWS = [], []
SUBSETS = {'Test': np.ones(len(te), bool), 'Test-old': te.is_new.values == 0, 'Test-new': te.is_new.values == 1}

def evaluate(system, family, task):
    # CV (pooled out-of-fold), per-fold scores and test scores for one system and task
    names, sidx = (SEV_NAMES, 3) if task == 'sev' else (TGT_NAMES, None)
    P = PROBS[system][task]; FAMILY[system] = family
    rows = []
    po = P['oof'].argmax(1)
    rows.append(('CV', dev[task].values, po))
    for name, m in SUBSETS.items():
        if m.any(): rows.append((name, te[task].values[m], P['test'].argmax(1)[m]))
    for split, y, p in rows:
        r = {'System': system, 'Family': family, 'Task': TASK_NAME[task], 'Split': split, 'n': len(y)}
        r.update(task_metrics(y, p, names, sidx)); RESULTS.append(r)
    fold_f1 = [f1_score(dev[task].values[dev.fold.values == k], po[dev.fold.values == k], average='macro')
               for k in range(N_FOLDS)]
    FOLD_ROWS.append({'System': system, 'Task': TASK_NAME[task],
                      **{f'fold{k}': round(v, 4) for k, v in enumerate(fold_f1)},
                      'mean': round(float(np.mean(fold_f1)), 4), 'std': round(float(np.std(fold_f1)), 4)})
""")

md("""## 7. Baseline Model: TF-IDF + Linear SVM
Word (1-2 gram) and character (2-5 gram) TF-IDF features. In every fold `C` is chosen on the early-stopping part.
The baseline is reported with the raw `LinearSVC` scores; calibrated probabilities are used only as ensemble input.
The test prediction is the average of the five fold models.
`Original_Label` and `Source` are never used as features.""")
code(r"""
from sklearn.pipeline import make_union
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

def tfidf_prep(t):
    t = re.sub(r'https?://\S+', ' URL ', str(t).lower())
    return re.sub(r'\s+', ' ', t).strip()

def make_feats():
    return make_union(
        TfidfVectorizer(preprocessor=tfidf_prep, analyzer='word', ngram_range=(1, 2), min_df=2,
                        sublinear_tf=True, token_pattern=r'\S+'),
        TfidfVectorizer(preprocessor=tfidf_prep, analyzer='char_wb', ngram_range=(2, 5), min_df=2,
                        sublinear_tf=True, max_features=200000))

SVM_C, SVM_CAL = [], {}
def softmax_rows(Z):
    Z = np.exp(Z - Z.max(1, keepdims=True)); return Z / Z.sum(1, keepdims=True)
for task in ['sev', 'tgt']:
    raw_oof = np.zeros((len(dev), 4)); raw_tst = np.zeros((len(te), 4))
    cal_oof = np.zeros((len(dev), 4)); cal_tst = np.zeros((len(te), 4))
    for k, F in enumerate(FOLDS):
        feats = make_feats(); Xf = feats.fit_transform(F['fit'].text)
        Xe, Xh, Xt = feats.transform(F['es'].text), feats.transform(dev.text.iloc[F['hold_idx']]), feats.transform(te.text)
        best = max([0.03, 0.1, 0.3, 1.0, 3.0], key=lambda C: f1_score(
            F['es'][task], LinearSVC(C=C, class_weight='balanced', max_iter=5000).fit(Xf, F['fit'][task]).predict(Xe),
            average='macro'))
        SVM_C.append({'task': task, 'fold': k, 'C': best})
        raw = LinearSVC(C=best, class_weight='balanced', max_iter=5000).fit(Xf, F['fit'][task])
        raw_oof[F['hold_idx']] = raw.decision_function(Xh); raw_tst += raw.decision_function(Xt) / N_FOLDS
        cal = CalibratedClassifierCV(LinearSVC(C=best, class_weight='balanced', max_iter=5000), cv=3).fit(Xf, F['fit'][task])
        cal_oof[F['hold_idx']] = cal.predict_proba(Xh); cal_tst += cal.predict_proba(Xt) / N_FOLDS
    # reported baseline = raw LinearSVC decision (argmax of the scores); calibrated probabilities only feed the ensembles
    PROBS.setdefault('TF-IDF+SVM', {})[task] = {'oof': softmax_rows(raw_oof), 'test': softmax_rows(raw_tst)}
    SVM_CAL[task] = {'oof': cal_oof, 'test': cal_tst}
    evaluate('TF-IDF+SVM', 'Baseline', task)
display(pd.DataFrame(SVM_C).pivot(index='fold', columns='task', values='C'))
display(pd.DataFrame(RESULTS)[['System', 'Task', 'Split', 'Accuracy', 'Macro-F1']])
""")

md("""## 8. Transformer Models
One shared implementation for single-task and multi-task. Encoder (BanglaBERT / XLM-R / mBERT) with mean pooling over
the attention mask, dropout 0.1 and one linear head per task. Multi-task loss = `w_sev * CE_sev + w_tgt * CE_tgt`.
Class imbalance is handled with square-root inverse-frequency class weights. The best epoch is chosen on the
early-stopping part of the fold only, never on the held-out fold or the test set.""")
code(r"""
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging
from torch import nn
from torch.utils.data import DataLoader, Dataset
import unicodedata, gc
hf_logging.set_verbosity_error()

try:
    from normalizer import normalize as bn_normalize
    print('csebuetnlp normalizer loaded')
except Exception:
    bn_normalize = None
    print('normalizer not available, BanglaBERT input is only NFC normalized')

def prep_for(model_name, texts):
    if model_name.startswith('BanglaBERT') and bn_normalize is not None:
        return [bn_normalize(t) for t in texts]
    return [unicodedata.normalize('NFC', t) for t in texts]

class TextDS(Dataset):
    def __init__(self, enc, labels): self.enc, self.labels = enc, labels
    def __len__(self): return len(self.enc['input_ids'])
    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        for t, y in self.labels.items(): item['y_' + t] = torch.tensor(int(y[i]))
        return item

def collate(batch, pad_id):
    L = max(len(b['input_ids']) for b in batch)
    out = {}
    for k in batch[0]:
        if k.startswith('y_'): out[k] = torch.stack([b[k] for b in batch])
        else:
            pad = pad_id if k == 'input_ids' else 0
            out[k] = torch.stack([torch.cat([b[k], torch.full((L - len(b[k]),), pad, dtype=b[k].dtype)]) for b in batch])
    return out

class MultiHeadClassifier(nn.Module):
    def __init__(self, checkpoint, tasks, n_classes=4, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(checkpoint)
        h = self.encoder.config.hidden_size
        self.tasks = list(tasks)
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({t: nn.Linear(h, n_classes) for t in self.tasks})
    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kw = {'input_ids': input_ids, 'attention_mask': attention_mask}
        if token_type_ids is not None and getattr(self.encoder.config, 'type_vocab_size', 0) > 1:
            kw['token_type_ids'] = token_type_ids
        hs = self.encoder(**kw).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        pooled = self.drop((hs * m).sum(1) / m.sum(1).clamp(min=1e-6))
        return {t: self.heads[t](pooled) for t in self.tasks}

def class_weights(y, k=4):
    c = np.bincount(y, minlength=k).astype(float)
    w = 1 / np.sqrt(np.maximum(c, 1)); w = w / w.mean()
    return torch.tensor(w, dtype=torch.float)

USE_AMP = DEVICE == 'cuda'
@torch.no_grad()
def predict_probs(model, tok, texts, model_name, bs=64):
    model.eval(); out = {t: [] for t in model.tasks}
    texts = prep_for(model_name, list(texts))
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i+bs], truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt').to(DEVICE)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=USE_AMP):
            logits = model(**{k: v for k, v in enc.items() if k in ('input_ids', 'attention_mask', 'token_type_ids')})
        for t in model.tasks: out[t].append(torch.softmax(logits[t].float(), -1).cpu().numpy())
    return {t: np.concatenate(v) for t, v in out.items()}
""")
code(r"""
def train_transformer(model_name, tasks, fit, es, seed=SEED, verbose=True):
    checkpoint, lr = MODELS[model_name]
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(checkpoint)
    model = MultiHeadClassifier(checkpoint, tasks).to(DEVICE)
    enc = tok(prep_for(model_name, fit.text.tolist()), truncation=True, max_length=MAX_LEN)
    ds = TextDS(enc, {t: fit[t].values for t in tasks})
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=lambda b: collate(b, tok.pad_token_id),
                    generator=torch.Generator().manual_seed(seed))
    lossf = {t: nn.CrossEntropyLoss(weight=class_weights(fit[t].values).to(DEVICE) if USE_CLASS_WEIGHTS else None)
             for t in tasks}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    steps = len(dl) * EPOCHS
    sch = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    best, best_state, bad, log = -1, None, 0, []
    for ep in range(1, EPOCHS + 1):
        model.train(); tl, t0 = 0.0, time.time()
        for b in dl:
            b = {k: v.to(DEVICE) for k, v in b.items()}
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=USE_AMP):
                out = model(**{k: v for k, v in b.items() if k in ('input_ids', 'attention_mask', 'token_type_ids')})
                loss = sum(LOSS_W[t] * lossf[t](out[t].float(), b['y_' + t]) for t in tasks)
            opt.zero_grad(); scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); tl += loss.item()
        ep_probs = predict_probs(model, tok, es.text, model_name)
        vf = {t: f1_score(es[t], ep_probs[t].argmax(1), average='macro') for t in tasks}
        score = float(np.mean(list(vf.values())))
        log.append({'epoch': ep, 'train_loss': tl / len(dl), **{f'es_F1_{t}': round(v, 4) for t, v in vf.items()}})
        if verbose: print(f'    ep{ep} loss={tl/len(dl):.4f} early-stop Macro-F1={ {t: round(v, 4) for t, v in vf.items()} } ({time.time()-t0:.0f}s)')
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                if verbose: print('    early stop')
                break
    model.load_state_dict(best_state)
    return model, tok, pd.DataFrame(log)
""")

md("""### 8.1 Training all runs
Backbones x (single-task Severity, single-task Target, multi-task) x 5 folds. Every finished fold is saved in
`predictions_v7/`, so an interrupted run continues where it stopped. A saved fold is reused only if the split, the
fold and all training settings are the same.""")
code(r"""
def run_key(name, tasks, k): return f'{name}_{"+".join(tasks)}_fold{k}'
TRAIN_LOGS = []
t_all = time.time()
for name in MODELS:
    for tasks in TASK_SETUPS:
        family = 'Multi-task' if len(tasks) == 2 else 'Single-task'
        sysname = f'{name} ({"MTL" if len(tasks) == 2 else "ST"})'
        oof = {t: np.zeros((len(dev), 4)) for t in tasks}; tst = {t: np.zeros((len(te), 4)) for t in tasks}
        for k, F in enumerate(FOLDS):
            key = run_key(name, tasks, k); f = os.path.join(PRED, key + '.npz')
            tag = f'{SPLIT_TAG}|{CONFIG_TAG}|{MODELS[name][0]}|{MODELS[name][1]}'
            z = np.load(f, allow_pickle=True) if os.path.exists(f) else None
            if z is not None and str(z['tag']) == tag and len(z['test_' + tasks[0]]) == len(te):
                print('cached', key)
                for t in tasks: oof[t][F['hold_idx']] = z['hold_' + t]; tst[t] += z['test_' + t] / N_FOLDS
                continue
            print('training', key); t0 = time.time()
            model, tok, log = train_transformer(name, tasks, F['fit'], F['es'])
            ph = predict_probs(model, tok, dev.text.iloc[F['hold_idx']], name)
            pt = predict_probs(model, tok, te.text, name)
            if name == XAI_MODEL and len(tasks) == 2 and k == 0:
                torch.save(model.state_dict(), os.path.join(CKPT, f'{XAI_MODEL}_sev+tgt_fold0.pt'))
            np.savez(f, tag=tag, **{f'hold_{t}': ph[t] for t in tasks}, **{f'test_{t}': pt[t] for t in tasks})
            log['run'] = key; log['minutes'] = round((time.time() - t0) / 60, 1); TRAIN_LOGS.append(log)
            log.to_csv(os.path.join(RES, f'trainlog_{key}.csv'), index=False)
            for t in tasks: oof[t][F['hold_idx']] = ph[t]; tst[t] += pt[t] / N_FOLDS
            del model; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            print(f'  done in {(time.time() - t0) / 60:.1f} min')
        for t in tasks:
            PROBS.setdefault(sysname, {})[t] = {'oof': oof[t], 'test': tst[t]}
            evaluate(sysname, family, t)
print(f'all transformer runs ready ({(time.time() - t_all) / 60:.1f} min in this session)')
R = pd.DataFrame(RESULTS)
display(R[R.Split.isin(['CV', 'Test'])][['System', 'Task', 'Split', 'Accuracy', 'Macro-F1', 'Weighted-F1']])
""")
code(r"""
logs = [pd.read_csv(os.path.join(RES, f)) for f in sorted(os.listdir(RES)) if f.startswith('trainlog_') and f.endswith('fold0.csv')]
if logs:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    for lg in logs:
        ax[0].plot(lg.epoch, lg.train_loss, marker='o', ms=3, label=lg.run.iloc[0])
        ax[1].plot(lg.epoch, lg[[c for c in lg if c.startswith('es_F1')]].mean(1), marker='o', ms=3, label=lg.run.iloc[0])
    ax[0].set_title('Training loss (fold 0)'); ax[1].set_title('Early-stopping Macro-F1 (fold 0)')
    ax[0].set_xlabel('Epoch'); ax[1].set_xlabel('Epoch')
    ax[1].legend(fontsize=5, bbox_to_anchor=(1.02, 1), loc='upper left')
    savefig(fig, 'fig_training_curves')
""")

md("""## 9. Ensembles and Probability Adjustment
All ensembles are learned from the out-of-fold probabilities of the 5,816 development comments, which is far more data
than one validation set. Their CV score is nested: the weights used for fold k are learned on the other four folds.
- **SoftVote**: plain average of the members.
- **Select**: greedy ensemble selection (Caruana et al., 2004); members are added one at a time, with repetition,
  as long as the out-of-fold Macro-F1 improves; the counts become the weights.
- **Stacking**: logistic regression on the members' log-probabilities.
- **+Adj**: one additive bias per class on the log-probabilities, tuned for Macro-F1. It helps small classes such as
  Severe and Community that a model under-predicts. It is applied to every system and kept only if CV improves.""")
code(r"""
from sklearn.linear_model import LogisticRegression
EPS = 1e-6
def mf1(y, P): return f1_score(y, P.argmax(1), average='macro')
FOLD_OF = dev.fold.values

def nested(fit_fn, apply_fn, y, members_oof, members_test):
    # fit on 4 folds, apply on the 5th -> honest OOF; then fit on all folds for the test set
    oof = np.zeros_like(members_oof[0])
    for k in range(N_FOLDS):
        a, b = FOLD_OF != k, FOLD_OF == k
        prm = fit_fn([m[a] for m in members_oof], y[a])
        oof[b] = apply_fn(prm, [m[b] for m in members_oof])
    prm = fit_fn(members_oof, y)
    return oof, apply_fn(prm, members_test), prm

def select_fit(Ms, y, max_iter=25):
    counts = np.zeros(len(Ms)); cur = None; best_s = -1
    for _ in range(max_iter):
        cand = []
        for i, m in enumerate(Ms):
            avg = m if cur is None else (cur * counts.sum() + m) / (counts.sum() + 1)
            cand.append((mf1(y, avg), i, avg))
        s, i, avg = max(cand, key=lambda c: c[0])
        if s <= best_s + 1e-5 and cur is not None: break
        best_s, cur = s, avg; counts[i] += 1
    return counts / counts.sum()
def weighted_apply(w, Ms): return np.tensordot(w, np.stack(Ms), 1)

def stack_fit(Ms, y):
    X = np.hstack([np.log(m + EPS) for m in Ms])
    return LogisticRegression(C=1.0, max_iter=3000, class_weight='balanced').fit(X, y)
def stack_apply(m, Ms): return m.predict_proba(np.hstack([np.log(x + EPS) for x in Ms]))

GRID = np.linspace(-1.5, 1.5, 31)
def adj_fit(Ms, y, rounds=3):
    L = np.log(Ms[0] + EPS); b = np.zeros(L.shape[1])
    for _ in range(rounds):
        for c in range(1, L.shape[1]):
            def sc(v):
                bb = b.copy(); bb[c] = v; return mf1(y, L + bb)
            b[c] = max(GRID, key=sc)
    return b
def adj_apply(b, Ms):
    Z = np.log(Ms[0] + EPS) + b
    Z = np.exp(Z - Z.max(1, keepdims=True)); return Z / Z.sum(1, keepdims=True)

ENS_INFO = []
names_tr = [s for s in PROBS if s != 'TF-IDF+SVM']
ST  = [f'{n} (ST)' for n in MODELS]
MTL = [f'{n} (MTL)' for n in MODELS]
for task in ['sev', 'tgt']:
    y = dev[task].values
    for label, members in [('ST-Ens', ST), ('MTL-Ens', MTL), ('All-Ens', ST + MTL + ['TF-IDF+SVM'])]:
        members = [m for m in members if m in PROBS and task in PROBS[m]]
        if len(members) < 2: continue
        src = lambda m: SVM_CAL[task] if m == 'TF-IDF+SVM' else PROBS[m][task]
        Mo = [src(m)['oof'] for m in members]; Mt = [src(m)['test'] for m in members]
        PROBS.setdefault(f'{label} SoftVote', {})[task] = {'oof': np.mean(Mo, 0), 'test': np.mean(Mt, 0)}
        oof, tst, w = nested(select_fit, weighted_apply, y, Mo, Mt)
        PROBS.setdefault(f'{label} Select', {})[task] = {'oof': oof, 'test': tst}
        ENS_INFO.append({'Ensemble': f'{label} Select', 'Task': TASK_NAME[task], **dict(zip(members, w.round(2)))})
        oof, tst, _ = nested(stack_fit, stack_apply, y, Mo, Mt)
        PROBS.setdefault(f'{label} Stacking', {})[task] = {'oof': oof, 'test': tst}
for s in [k for k in PROBS if 'Ens' in k]:
    for t in PROBS[s]: evaluate(s, 'Ensemble', t)

ADJ_INFO = []
for s in [k for k in list(PROBS) if not k.endswith('+Adj')]:
    for task in list(PROBS[s]):
        y = dev[task].values; P = PROBS[s][task]
        oof, tst, b = nested(adj_fit, adj_apply, y, [P['oof']], [P['test']])
        PROBS.setdefault(s + ' +Adj', {})[task] = {'oof': oof, 'test': tst}
        ADJ_INFO.append({'System': s, 'Task': TASK_NAME[task], **{f'bias_{i}': round(v, 2) for i, v in enumerate(b)}})
        evaluate(s + ' +Adj', FAMILY[s] + ' +Adj', task)
display(pd.DataFrame(ENS_INFO))
""")

md("""## 10. Results
The final system for each task is selected on the pooled CV Macro-F1 of the development comments, never on the test
set. The test set is used once, to report the selected systems.""")
code(r"""
R = pd.DataFrame(RESULTS).drop_duplicates(['System', 'Task', 'Split'], keep='last')
FR = pd.DataFrame(FOLD_ROWS).drop_duplicates(['System', 'Task'], keep='last')
BEST = {}
for task in ['sev', 'tgt']:
    tn = TASK_NAME[task]
    cv = R[(R.Task == tn) & (R.Split == 'CV')].set_index('System')
    tst = R[(R.Task == tn) & (R.Split == 'Test')].set_index('System')
    old = R[(R.Task == tn) & (R.Split == 'Test-old')].set_index('System')
    new = R[(R.Task == tn) & (R.Split == 'Test-new')].set_index('System')
    fr = FR[FR.Task == tn].set_index('System')
    extra = (['Severe-Recall'] if task == 'sev' else ['F1-Group', 'F1-Community'])
    T = pd.DataFrame({'Family': cv.Family, 'CV Macro-F1': cv['Macro-F1'],
                      'CV fold mean': fr['mean'], 'CV fold std': fr['std'],
                      **{f'CV {c}': cv[c] for c in extra},
                      'Test Acc': tst['Accuracy'], 'Test Macro-F1': tst['Macro-F1'], 'Test W-F1': tst['Weighted-F1'],
                      **{f'Test {c}': tst[c] for c in extra},
                      'Test-old Macro-F1': old['Macro-F1'],
                      'Test-new Macro-F1': new['Macro-F1'] if len(new) else np.nan}).sort_values('CV Macro-F1', ascending=False)
    T.to_csv(os.path.join(RES, f'table_{tn.lower()}_results.csv'))
    print(f'\n=== {tn} (sorted by CV Macro-F1) ==='); display(T.round(4))
    BEST[task] = T.index[0]
print('Selected by CV Macro-F1 ->', BEST)

with pd.ExcelWriter(os.path.join(RES, 'all_results.xlsx')) as w:
    R.to_excel(w, sheet_name='all_metrics', index=False)
    FR.to_excel(w, sheet_name='fold_metrics', index=False)
    pd.DataFrame(ENS_INFO).to_excel(w, sheet_name='ensemble_weights', index=False)
    pd.DataFrame(ADJ_INFO).to_excel(w, sheet_name='adj_bias', index=False)
    pd.DataFrame(SVM_C).to_excel(w, sheet_name='svm_C', index=False)
""")
code(r"""
P = R[R.Split == 'CV'].pivot_table(index='System', columns='Task', values='Macro-F1')
P = P.loc[P.mean(1).sort_values().index]
P = P.iloc[-25:]
fig, ax = plt.subplots(figsize=(6.5, 0.26 * len(P) + 1))
yy = np.arange(len(P))
ax.barh(yy - 0.2, P['Severity'], 0.4, label='Severity', color='#4C72B0')
ax.barh(yy + 0.2, P['Target'], 0.4, label='Target', color='#DD8452')
ax.set_yticks(yy); ax.set_yticklabels(P.index, fontsize=6)
ax.set_xlabel('CV Macro-F1 (5-fold, out-of-fold)'); ax.legend(fontsize=7)
savefig(fig, 'fig_model_comparison')

fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
for a, task, names in [(ax[0], 'sev', SEV_NAMES), (ax[1], 'tgt', TGT_NAMES)]:
    row = R[(R.System == BEST[task]) & (R.Task == TASK_NAME[task]) & (R.Split == 'Test')].iloc[0]
    vals = [row[f'F1-{n}'] for n in names]
    a.bar(names, vals, color='#55A868'); a.set_ylim(0, 1); a.set_title(f'{TASK_NAME[task]}: {BEST[task]}', fontsize=8)
    for i, v in enumerate(vals): a.text(i, v + .02, f'{v:.2f}', ha='center', fontsize=7)
    a.tick_params(axis='x', rotation=20); a.set_ylabel('Test F1')
savefig(fig, 'fig_classwise_f1')

for task, names in [('sev', SEV_NAMES), ('tgt', TGT_NAMES)]:
    p = PROBS[BEST[task]][task]['test'].argmax(1)
    plot_cm(te[task], p, names, f'{TASK_NAME[task]} - {BEST[task]} (test)', f'fig_cm_{task}_best_test')
    plot_cm(dev[task], PROBS[BEST[task]][task]['oof'].argmax(1), names, f'{TASK_NAME[task]} - {BEST[task]} (CV)', f'fig_cm_{task}_best_cv')
    print(TASK_NAME[task], 'test report -', BEST[task])
    print(classification_report(te[task], p, target_names=names, digits=4, zero_division=0))
""")

md("""### 10.1 Joint evaluation and consistent decoding
Joint: Severity and Target both correct on the same comment. Prediction consistency checks the dataset rule
No Target <-> Neutral. **Joint decoding** picks the (Severity, Target) pair with the highest combined
log-probability among the pairs allowed by that rule, so the two outputs never contradict each other.""")
code(r"""
ALLOWED = [(s, t) for s in range(4) for t in range(4) if (s == 0) == (t == 0)]
def joint_decode(Ps, Pt):
    sc = np.stack([np.log(Ps[:, s] + EPS) + np.log(Pt[:, t] + EPS) for s, t in ALLOWED], 1)
    best = np.array(ALLOWED)[sc.argmax(1)]
    return best[:, 0], best[:, 1]

pairs = [(f'{n} (MTL)', f'{n} (MTL)') for n in MODELS] + [(f'{n} (ST)', f'{n} (ST)') for n in MODELS] + \
        [('TF-IDF+SVM', 'TF-IDF+SVM'), (BEST['sev'], BEST['tgt'])]
J = []
for s_sys, t_sys in pairs:
    if s_sys not in PROBS or t_sys not in PROBS: continue
    for mode in ['argmax', 'joint-decode']:
        for split, Ps, Pt, d_ in [('CV', PROBS[s_sys]['sev']['oof'], PROBS[t_sys]['tgt']['oof'], dev),
                                  ('Test', PROBS[s_sys]['sev']['test'], PROBS[t_sys]['tgt']['test'], te)]:
            ps, pt = (Ps.argmax(1), Pt.argmax(1)) if mode == 'argmax' else joint_decode(Ps, Pt)
            J.append({'Severity system': s_sys, 'Target system': t_sys, 'Decoding': mode, 'Split': split,
                      **joint_metrics(d_.sev, ps, d_.tgt, pt),
                      'Sev Macro-F1': round(f1_score(d_.sev, ps, average='macro'), 4),
                      'Tgt Macro-F1': round(f1_score(d_.tgt, pt, average='macro'), 4)})
J = pd.DataFrame(J).drop_duplicates(); display(J)
J.to_csv(os.path.join(RES, 'table_joint_eval.csv'), index=False)

# final decision rule: use joint decoding for the selected pair only if it helps on CV (never decided on test)
jc = J[(J['Severity system'] == BEST['sev']) & (J['Target system'] == BEST['tgt']) & (J.Split == 'CV')].set_index('Decoding')
USE_JOINT = bool((jc.loc['joint-decode', 'Sev Macro-F1'] + jc.loc['joint-decode', 'Tgt Macro-F1']) >
                 (jc.loc['argmax', 'Sev Macro-F1'] + jc.loc['argmax', 'Tgt Macro-F1']))
print('Use joint decoding for the final prediction:', USE_JOINT)

rq3 = []
for n in MODELS:
    for tn in ['Severity', 'Target']:
        g = R[(R.Split == 'CV') & (R.Task == tn)].set_index('System')
        gt = R[(R.Split == 'Test') & (R.Task == tn)].set_index('System')
        if f'{n} (ST)' in g.index and f'{n} (MTL)' in g.index:
            rq3.append({'Backbone': n, 'Task': tn,
                        'ST CV Macro-F1': g.loc[f'{n} (ST)', 'Macro-F1'], 'MTL CV Macro-F1': g.loc[f'{n} (MTL)', 'Macro-F1'],
                        'Delta CV (MTL-ST)': round(g.loc[f'{n} (MTL)', 'Macro-F1'] - g.loc[f'{n} (ST)', 'Macro-F1'], 4),
                        'Delta Test (MTL-ST)': round(gt.loc[f'{n} (MTL)', 'Macro-F1'] - gt.loc[f'{n} (ST)', 'Macro-F1'], 4)})
rq3 = pd.DataFrame(rq3); display(rq3)
rq3.to_csv(os.path.join(RES, 'table_rq3_st_vs_mtl.csv'), index=False)
""")

md("""### 10.2 Error analysis
Wrong test predictions of the selected systems are written to `errors_test.csv`. `Original_Label` and `Source` are
used here only for analysis, never as features.""")
code(r"""
ps, pt = PROBS[BEST['sev']]['sev']['test'].argmax(1), PROBS[BEST['tgt']]['tgt']['test'].argmax(1)
if USE_JOINT: ps, pt = joint_decode(PROBS[BEST['sev']]['sev']['test'], PROBS[BEST['tgt']]['tgt']['test'])
err = te[['id', 'text', 'Original_Label', 'Source', 'sev', 'tgt']].copy()
err['pred_sev'], err['pred_tgt'] = ps, pt
err['conf_sev'] = PROBS[BEST['sev']]['sev']['test'].max(1).round(3)
for c, names in [('sev', SEV_NAMES), ('pred_sev', SEV_NAMES), ('tgt', TGT_NAMES), ('pred_tgt', TGT_NAMES)]:
    err[c + '_name'] = err[c].map(dict(enumerate(names)))
err['sev_wrong'], err['tgt_wrong'] = err.sev != err.pred_sev, err.tgt != err.pred_tgt
err[err.sev_wrong | err.tgt_wrong].to_csv(os.path.join(RES, 'errors_test.csv'), index=False, encoding='utf-8-sig')
display(err.groupby('Original_Label')[['sev_wrong', 'tgt_wrong']].mean().round(3).rename(columns=lambda c: c + ' rate'))
display(err.groupby('Source')[['sev_wrong', 'tgt_wrong']].mean().round(3).rename(columns=lambda c: c + ' rate'))
err['len_bin'] = pd.cut(err.text.str.split().str.len(), [0, 5, 15, 40, 10000], labels=['1-5', '6-15', '16-40', '40+'])
display(err.groupby('len_bin', observed=False)[['sev_wrong', 'tgt_wrong']].mean().round(3))
print('Most common severity confusions:')
display(err[err.sev_wrong].groupby(['sev_name', 'pred_sev_name']).size().sort_values(ascending=False).head(8))
""")

md("""## 11. Explainability: SHAP and LIME
The multi-task BanglaBERT model of fold 0 is explained on test comments. Both outputs (Severity, Target) are explained
at word level (whitespace tokens), so SHAP and LIME use the same unit and can be compared.""")
code(r"""
import shap
from lime.lime_text import LimeTextExplainer

ck = os.path.join(CKPT, f'{XAI_MODEL}_sev+tgt_fold0.pt')
xai_tok = AutoTokenizer.from_pretrained(MODELS[XAI_MODEL][0])
if os.path.exists(ck):
    xai_model = MultiHeadClassifier(MODELS[XAI_MODEL][0], ('sev', 'tgt')).to(DEVICE)
    xai_model.load_state_dict(torch.load(ck, map_location=DEVICE))
else:
    print('No checkpoint found, re-training the XAI model on fold 0')
    xai_model, xai_tok, _ = train_transformer(XAI_MODEL, ('sev', 'tgt'), FOLDS[0]['fit'], FOLDS[0]['es'])
    torch.save(xai_model.state_dict(), ck)
xai_model.eval()

def make_predict(task):
    def f(texts):
        texts = [t if isinstance(t, str) else str(t) for t in list(texts)]
        texts = [t if t.strip() else '।' for t in texts]
        return predict_probs(xai_model, xai_tok, texts, XAI_MODEL)[task]
    return f
predict_fn = {'sev': make_predict('sev'), 'tgt': make_predict('tgt')}

rng = np.random.RandomState(SEED)
pv = predict_probs(xai_model, xai_tok, te.text, XAI_MODEL)
cand = te.assign(ps=pv['sev'].argmax(1), pt=pv['tgt'].argmax(1), nw=te.text.str.split().str.len())
cand = cand[(cand.nw >= 3) & (cand.nw <= 40)]
picks = []
for c in range(4):
    for correct in [True, False]:
        g = cand[(cand.sev == c) & ((cand.ps == cand.sev) == correct)]
        picks += list(g.sample(min(len(g), max(1, XAI_N_EXAMPLES // 8)), random_state=SEED).index)
XAI = cand.loc[picks].reset_index(drop=True)
print('XAI examples:', len(XAI)); display(pd.crosstab(XAI.sev, XAI.ps == XAI.sev))
""")
code(r"""
def lime_weights(text, task, label, num_samples=500, seed=SEED):
    e = LimeTextExplainer(split_expression=r'\s+', bow=False, random_state=seed)
    ex = e.explain_instance(text, predict_fn[task], labels=[label], num_features=len(text.split()), num_samples=num_samples)
    w = np.zeros(len(text.split()))
    for idx, val in ex.as_map()[label]: w[idx] = val
    return w

masker = shap.maskers.Text(r'\s+')
shap_expl = {t: shap.Explainer(predict_fn[t], masker, output_names=(SEV_NAMES if t == 'sev' else TGT_NAMES))
             for t in ['sev', 'tgt']}
def shap_weights(text, task, label, max_evals=300):
    sv = shap_expl[task]([text], max_evals=max_evals, silent=True)
    toks = [t.strip() for t in sv.data[0]]
    vals = sv.values[0][:, label]
    keep = [i for i, t in enumerate(toks) if t]
    return np.array([vals[i] for i in keep]), [toks[i] for i in keep]

EXPL = []
for i, r in XAI.iterrows():
    for task, lab_true, lab_pred in [('sev', r.sev, r.ps), ('tgt', r.tgt, r.pt)]:
        words = r.text.split()
        lw = lime_weights(r.text, task, int(lab_pred))
        sw, stoks = shap_weights(r.text, task, int(lab_pred))
        if len(stoks) != len(words): sw = None
        EXPL.append({'i': i, 'task': task, 'text': r.text, 'words': words,
                     'true': int(lab_true), 'pred': int(lab_pred), 'lime': lw, 'shap': sw})
    if i % 10 == 0: print('explained', i + 1, '/', len(XAI))
print('SHAP aligned for', sum(e['shap'] is not None for e in EXPL), 'of', len(EXPL))
""")
code(r"""
def show_local(e, k=8):
    names = SEV_NAMES if e['task'] == 'sev' else TGT_NAMES
    print(f"[{TASK_NAME[e['task']]}] true={names[e['true']]} pred={names[e['pred']]} :: {e['text'][:160]}")
    for m in ['lime', 'shap']:
        if e[m] is None: continue
        order = np.argsort(-np.abs(e[m]))[:k]
        print(f'   {m.upper():4s}:', ', '.join(f"{e['words'][j]}({e[m][j]:+.3f})" for j in order))
for task in ['sev', 'tgt']:
    for correct in [True, False]:
        ex = [e for e in EXPL if e['task'] == task and (e['true'] == e['pred']) == correct]
        if ex: show_local(ex[0])

if IN_NOTEBOOK:
    for task in ['sev', 'tgt']:
        sv = shap_expl[task]([XAI.text.iloc[0]], max_evals=300, silent=True)
        shap.plots.text(sv[0, :, int(XAI.ps.iloc[0] if task == 'sev' else XAI.pt.iloc[0])])

from collections import defaultdict
def shap_agg(task, c):
    agg = defaultdict(list)
    for e in EXPL:
        if e['task'] == task and e['pred'] == c and e['shap'] is not None:
            for w, v in zip(e['words'], e['shap']): agg[w].append(v)
    return agg

rows = []
fig, axes = plt.subplots(2, 4, figsize=(12, 5))
for row, (task, names) in enumerate([('sev', SEV_NAMES), ('tgt', TGT_NAMES)]):
    for c in range(4):
        agg = shap_agg(task, c)
        top = sorted(((np.mean(v), w) for w, v in agg.items() if len(v) >= SHAP_MIN_COUNT), reverse=True)[:10]
        ax = axes[row, c]
        if top: ax.barh([w for _, w in top][::-1], [v for v, _ in top][::-1], color='#8172B2')
        ax.set_title(f"{'Sev' if task == 'sev' else 'Tgt'} -> {names[c]}", fontsize=8); ax.tick_params(labelsize=6)
        for rank, (v, w) in enumerate(top, 1):
            rows.append({'Task': TASK_NAME[task], 'Predicted class': names[c], 'Rank': rank, 'Word': w,
                         'Mean SHAP': round(float(v), 4), 'n occurrences': len(agg[w])})
fig.suptitle(f'Top words by mean SHAP value (predicted class, word seen at least {SHAP_MIN_COUNT} times)', fontsize=9)
savefig(fig, 'fig_shap_class_words')
pd.DataFrame(rows).to_csv(os.path.join(RES, 'table_shap_top_words.csv'), index=False, encoding='utf-8-sig')
""")

md("""### 11.1 Faithfulness and stability
Comprehensiveness: drop in the predicted probability when the top-k% words are removed (higher is better).
Sufficiency: drop when only the top-k% words are kept (lower is better). Both are compared with a random-word baseline
(DeYoung et al., 2020). Stability: Jaccard overlap of the top-5 words across LIME seeds and after a small
meaning-preserving change (an added end mark).""")
code(r"""
K_FRACS = [0.1, 0.2, 0.3]
def prob_of(task, texts, label): return predict_fn[task](texts)[:, label]
def topk_idx(w, frac):
    k = max(1, int(round(frac * len(w)))); return set(np.argsort(-w)[:k])

faith = []
for e in EXPL:
    words, lab, task = e['words'], e['pred'], e['task']
    base = prob_of(task, [e['text']], lab)[0]
    for method in ['lime', 'shap', 'random']:
        w = e[method] if method != 'random' else rng.rand(len(words))
        if w is None: continue
        for f in K_FRACS:
            top = topk_idx(w, f)
            removed = ' '.join(x for j, x in enumerate(words) if j not in top)
            kept = ' '.join(x for j, x in enumerate(words) if j in top)
            p_rm, p_keep = prob_of(task, [removed, kept], lab)
            faith.append({'task': task, 'method': method, 'k': f,
                          'comprehensiveness': base - p_rm, 'sufficiency': base - p_keep})
faith = pd.DataFrame(faith)
FT = faith.groupby(['task', 'method']).mean(numeric_only=True).drop(columns='k').round(4)
display(FT); FT.to_csv(os.path.join(RES, 'table_xai_faithfulness.csv'))

def jacc(a, b): return len(a & b) / max(1, len(a | b))
stab = []
for e in EXPL[:min(len(EXPL), 30)]:
    words, lab, task = e['words'], e['pred'], e['task']
    tops = [set(np.argsort(-lime_weights(e['text'], task, lab, seed=s))[:5]) for s in [1, 2, 3]]
    stab.append({'task': task, 'method': 'lime', 'check': 'seed',
                 'jaccard@5': np.mean([jacc(tops[0], tops[1]), jacc(tops[0], tops[2]), jacc(tops[1], tops[2])])})
    pert = e['text'] + ' ।'
    lw2 = lime_weights(pert, task, lab)[:len(words)]
    stab.append({'task': task, 'method': 'lime', 'check': 'perturb',
                 'jaccard@5': jacc(set(np.argsort(-e['lime'])[:5]), set(np.argsort(-lw2)[:5]))})
    if e['shap'] is not None:
        sw2, t2 = shap_weights(pert, task, lab)
        if len(t2) >= len(words):
            stab.append({'task': task, 'method': 'shap', 'check': 'perturb',
                         'jaccard@5': jacc(set(np.argsort(-e['shap'])[:5]), set(np.argsort(-sw2[:len(words)])[:5]))})
stab = pd.DataFrame(stab)
ST_T = stab.groupby(['task', 'method', 'check'])['jaccard@5'].agg(['mean', 'std', 'count']).round(4)
display(ST_T); ST_T.to_csv(os.path.join(RES, 'table_xai_stability.csv'))
del xai_model; gc.collect()
if torch.cuda.is_available(): torch.cuda.empty_cache()
""")

md("""## 12. Final Model for New Comments
One multi-task BanglaBERT model is trained on all development comments (10% kept for early stopping) and saved, so a
new comment can be classified without re-running the notebook. `predict_comment()` returns both labels with their
class probabilities. This single model is for use after the study; the reported scores are the ones in Section 10.""")
code(r"""
FINAL_DIR = os.path.join(BASE, 'final_model_' + TAG_RUN)
if SAVE_FINAL_MODEL:
    os.makedirs(FINAL_DIR, exist_ok=True)
    wpath = os.path.join(FINAL_DIR, 'model.pt')
    if not os.path.exists(wpath):
        sg = StratifiedGroupKFold(int(round(1 / ES_FRAC)), shuffle=True, random_state=SEED)
        _, es_idx = next(sg.split(dev, dev.sev * 4 + dev.tgt, dev.group_id))
        final_model, final_tok, _ = train_transformer(XAI_MODEL, ('sev', 'tgt'), dev.drop(dev.index[es_idx]), dev.iloc[es_idx])
        torch.save(final_model.state_dict(), wpath)
        final_tok.save_pretrained(FINAL_DIR)
        json.dump({'checkpoint': MODELS[XAI_MODEL][0], 'max_len': MAX_LEN, 'sev_names': SEV_NAMES, 'tgt_names': TGT_NAMES},
                  open(os.path.join(FINAL_DIR, 'config.json'), 'w'), indent=2)
    else:
        final_tok = AutoTokenizer.from_pretrained(FINAL_DIR)
        final_model = MultiHeadClassifier(MODELS[XAI_MODEL][0], ('sev', 'tgt')).to(DEVICE)
        final_model.load_state_dict(torch.load(wpath, map_location=DEVICE))
    final_model.eval()

    def predict_comment(text):
        p = predict_probs(final_model, final_tok, [text], XAI_MODEL)
        s, t = joint_decode(p['sev'], p['tgt'])
        return {'severity': SEV_NAMES[s[0]], 'target': TGT_NAMES[t[0]],
                'severity_probs': dict(zip(SEV_NAMES, p['sev'][0].round(3).tolist())),
                'target_probs': dict(zip(TGT_NAMES, p['tgt'][0].round(3).tolist()))}
    for t in te.text.iloc[:3]: print(t[:80], '->', predict_comment(t))
    print('Final model saved in', FINAL_DIR)
""")

md("## 13. Final Summary")
code(r"""
def row_of(system, task, split):
    r = R[(R.System == system) & (R.Task == TASK_NAME[task]) & (R.Split == split)]
    return r.iloc[0][['n', 'Accuracy', 'Macro-F1', 'Weighted-F1']].to_dict() if len(r) else None
summary = {
    'dataset': DATA_FILE, 'n_dev': len(dev), 'n_test': len(te), 'n_test_old': int((te.is_new == 0).sum()),
    'n_test_new': int(te.is_new.sum()), 'use_new_data': USE_NEW_DATA, 'split_id': SPLIT_TAG, 'n_folds': N_FOLDS,
    'seed': SEED, 'epochs': EPOCHS, 'max_len': MAX_LEN, 'batch_size': BATCH_SIZE,
    'models': {k: v[0] for k, v in MODELS.items()}, 'versions': VERSIONS,
    'selected_by_cv': BEST, 'joint_decoding': USE_JOINT,
    'selected_scores': {t: {s: row_of(BEST[t], t, s) for s in ['CV', 'Test', 'Test-old', 'Test-new']} for t in BEST},
}
json.dump(summary, open(os.path.join(RES, 'summary.json'), 'w'), indent=2, default=float, ensure_ascii=False)
print(json.dumps(summary, indent=2, default=float, ensure_ascii=False))
print('\nFiles in', RES); print(sorted(os.listdir(RES)))
""")

md("""## 14. Blind Annotation Sheets
Two independent annotators label the same comments without seeing our labels. The sample contains 200 external
comments (their labels were added for this study) and 100 original comments, so human agreement (Cohen / weighted
Kappa) can be reported for both parts.""")
code(r"""
n_new = min(int(N_BLIND * 2 / 3), int(df.is_new.sum()))
blind = pd.concat([df[df.is_new == 1].sample(n_new, random_state=7),
                   df[df.is_new == 0].sample(N_BLIND - n_new, random_state=7)]).sample(frac=1, random_state=7)
blind = blind[['id', 'text']].reset_index(drop=True)
for c in ['Severity_H1', 'Target_H1', 'Reason_H1']: blind[c] = ''
blind.to_excel(os.path.join(RES, 'blind_annotation_sheet_H1.xlsx'), index=False)
blind.rename(columns=lambda c: c.replace('H1', 'H2')).to_excel(os.path.join(RES, 'blind_annotation_sheet_H2.xlsx'), index=False)
print('Saved blind_annotation_sheet_H1.xlsx and blind_annotation_sheet_H2.xlsx')
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata'] = {'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
                  'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}, 'language_info': {'name': 'python'}}
out = sys.argv[1]
nbf.write(nb, out + '.ipynb')
with open(out + '.py', 'w', encoding='utf-8') as f:
    f.write('# Bangla Cyberbullying - Severity and Target Classification (v7)\n'
            '# Script version of the notebook, for VS Code or a terminal: python ' + out.split('/')[-1] + '.py\n'
            '# Put bangla_cyberbullying_dataset_v3.csv and split_frozen_v7.csv in the same folder or in ./data\n\n')
    for c in cells:
        if c.cell_type == 'markdown':
            f.write('\n' + '\n'.join('# ' + l if l else '#' for l in c.source.split('\n')) + '\n')
        else:
            f.write('\n# %%\n' + c.source + '\n')
print('written', out)
