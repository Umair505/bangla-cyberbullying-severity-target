"""Build bangla_cyberbullying_dataset_v3.csv and split_frozen_v7.csv.

Inputs : bangla_cyberbullying_dataset.csv (5,858 original rows)
         new_comments_labeled.csv (external comments with Final_Severity, Final_Target, Original_Label, Source)
Outputs: bangla_cyberbullying_dataset_v3.csv, split_frozen_v7.csv
Old rows keep the v5 split (split id 0721b362d1). New rows get the same recipe (70/15/15).
Development rows (train + val) are cut into 5 group-aware folds for cross-validation.
"""
import sys, hashlib
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

OLD, NEW, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
COLS = ['text', 'Description', 'Original_Label', 'Final_Severity', 'Final_Target', 'Source']

old = pd.read_csv(OLD, encoding='utf-8-sig'); old['text'] = old.text.astype(str).str.strip()
old['Source'] = 'Kaggle'
new = pd.read_csv(NEW, encoding='utf-8-sig'); new['text'] = new.text.astype(str).str.strip()

def groups_of(texts):
    V = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True).fit_transform(texts)
    S = cosine_similarity(V, dense_output=False); S.setdiag(0); S.eliminate_zeros()
    _, comp = connected_components(csr_matrix(S >= 0.90), directed=False)
    return pd.Series(comp).map(pd.Series(np.arange(len(texts))).groupby(comp).max()).values, S

def make_split(texts, y, g):
    folds = list(StratifiedGroupKFold(20, shuffle=True, random_state=42).split(texts, y, g))
    split = np.array(['train'] * len(texts), dtype=object)
    for k in range(17, 20): split[folds[k][1]] = 'test'
    for k in range(14, 17): split[folds[k][1]] = 'val'
    return split

# 1. old rows: reproduce the frozen v5 split exactly
g_old, _ = groups_of(old.text)
s_old = make_split(old.text, old.Final_Severity * 4 + old.Final_Target, g_old)
sid = hashlib.md5(('|'.join(old.text[s_old == 'test']) + '||' + '|'.join(old.text[s_old == 'val'])).encode()).hexdigest()[:10]
assert sid == '0721b362d1', f'v5 split not reproduced ({sid})'

# 2. new rows: drop near duplicates of old rows, then the same split recipe
v = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True).fit(pd.concat([old.text, new.text]))
sim = (v.transform(new.text) @ v.transform(old.text).T).max(axis=1).toarray().ravel()
new = new[sim < 0.90].reset_index(drop=True)
assert not set(new.text.str.casefold()) & set(old.text.str.casefold())
g_new, _ = groups_of(new.text)
s_new = make_split(new.text, new.Final_Severity * 4 + new.Final_Target, g_new)

df = pd.concat([old[COLS], new[COLS]], ignore_index=True)
split = np.concatenate([s_old, s_new])
assert ((df.Final_Severity == 0) == (df.Final_Target == 0)).all()
assert df.text.str.casefold().duplicated().sum() == 0

# 3. near-duplicate groups over the full dataset must not cross splits
g_all, _ = groups_of(df.text)
assert pd.DataFrame({'g': g_all, 's': split}).groupby('g').s.nunique().max() == 1

# 4. five frozen CV folds on the development rows (train + val)
dev = np.where(split != 'test')[0]
fold = np.full(len(df), -1)
for k, (_, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
        dev, (df.Final_Severity * 4 + df.Final_Target).values[dev], g_all[dev])):
    fold[dev[b]] = k

df.to_csv(f'{OUT}/bangla_cyberbullying_dataset_v3.csv', index=False, encoding='utf-8-sig')
pd.DataFrame({'split': split, 'fold': fold}).to_csv(f'{OUT}/split_frozen_v7.csv', index=False)
te = df[split == 'test']; dv = df[split != 'test']
sid7 = hashlib.md5(('|'.join(te.text) + '||' + '|'.join(map(str, fold))).encode()).hexdigest()[:10]
print('rows', len(df), '| old', len(old), '| new', len(new))
print('split counts', pd.Series(split).value_counts().to_dict(), '| folds', pd.Series(fold[fold >= 0]).value_counts().sort_index().to_dict())
print('SPLIT_ID_V7 =', sid7)
