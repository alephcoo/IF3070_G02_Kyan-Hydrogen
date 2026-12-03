import sys, time
sys.path.insert(0, '.')
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from src.dtl import DecisionTreeCART
from src.prep_dtl import prepare_dtl

# ---- 1. uji sintetis: numerik+kategorikal+missing
rng = np.random.default_rng(0)
n = 600
a = rng.normal(size=n); b = rng.choice(['x', 'y', 'z'], n)
y = ((a > 0.3) ^ (b == 'y')).astype(int)
a[rng.random(n) < .1] = np.nan
b = b.astype(object); b[rng.random(n) < .1] = None
df = pd.DataFrame({'a': a, 'b': b})
m = DecisionTreeCART(max_depth=4, min_samples_leaf=5).fit(df, y)
print('sintetis acc:', accuracy_score(y, m.predict(df)))
print(m.export_text(max_depth=2))

# ---- 2. tanpa NaN & numerik murni: harus sama dengan sklearn
X = rng.normal(size=(800, 6)); yy = (X[:, 0] + X[:, 1] ** 2 + rng.normal(scale=.5, size=800) > 1).astype(int)
for d in [2, 4, 6, None]:
    ours = DecisionTreeCART(max_depth=d, min_samples_leaf=3).fit(X, yy)
    sk = DecisionTreeClassifier(criterion='gini', max_depth=d, min_samples_leaf=3, random_state=0).fit(X, yy)
    sam = (ours.predict(X) == sk.predict(X)).mean()
    print(f'depth={d}: acc ours={accuracy_score(yy, ours.predict(X)):.4f} sk={accuracy_score(yy, sk.predict(X)):.4f} '
          f'prediksi sama={sam:.4f} daun ours={ours.get_n_leaves()} sk={sk.get_n_leaves()}')
for al in [0.001, 0.01]:
    ours = DecisionTreeCART(ccp_alpha=al).fit(X, yy)
    sk = DecisionTreeClassifier(criterion='gini', ccp_alpha=al, random_state=0).fit(X, yy)
    print(f'ccp={al}: daun ours={ours.get_n_leaves()} sk={sk.get_n_leaves()}')

# ---- 3. data phishing
Xtr, ytr, Xva, yva, Xte, ids, prep = prepare_dtl('data/train.csv', 'data/test.csv')
print(Xtr.shape, Xva.shape, Xte.shape, 'NaN train:', int(Xtr.isna().sum().sum()))
for d in [3, 6, 10, 15, None]:
    t = time.time(); ours = DecisionTreeCART(max_depth=d, min_samples_leaf=5).fit(Xtr, ytr); tw = time.time() - t
    sk = DecisionTreeClassifier(criterion='gini', max_depth=d, min_samples_leaf=5, random_state=42).fit(Xtr, ytr)
    po, ps = ours.predict_proba(Xva)[:, 1], sk.predict_proba(Xva)[:, 1]
    print(f'd={d}: ours acc={accuracy_score(yva, po>.5):.4f} auc={roc_auc_score(yva, po):.4f} ({tw:.1f}s, daun={ours.get_n_leaves()}) | '
          f'sk acc={accuracy_score(yva, ps>.5):.4f} auc={roc_auc_score(yva, ps):.4f} daun={sk.get_n_leaves()}')
