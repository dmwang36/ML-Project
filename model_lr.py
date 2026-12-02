"""Model 1: TF-IDF (1-2 grams) + 5 numeric features -> Logistic Regression.

C is tuned on the validation games only; the test games are used once at the end.
Usage: python3 -I model_lr.py <out_dir>
"""
import sys
import json
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

out = sys.argv[1]
df = pd.read_csv(f"{out}/clean.csv")
NUM = ["n_chars", "n_words", "excl_ratio", "caps_ratio", "avg_word_len"]
df["n_chars"] = np.log1p(df["n_chars"])
df["n_words"] = np.log1p(df["n_words"])
tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))

tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True)
scaler = StandardScaler()
Xtr = hstack([tfidf.fit_transform(tr.text), csr_matrix(scaler.fit_transform(tr[NUM]))]).tocsr()
mk = lambda d: hstack([tfidf.transform(d.text), csr_matrix(scaler.transform(d[NUM]))]).tocsr()
Xva, Xte = mk(va), mk(te)

best = None
for C in [0.1, 0.3, 1, 3, 10]:
    m = LogisticRegression(C=C, max_iter=2000, solver="liblinear").fit(Xtr, tr.label)
    acc = accuracy_score(va.label, m.predict(Xva))
    print(f"C={C:<5} val acc={acc:.4f}")
    if best is None or acc > best[0]:
        best = (acc, C, m)
_, C, m = best
print("best C:", C)

p = m.predict_proba(Xte)[:, 1]
pred = (p >= 0.5).astype(int)
pr, rc, f1, _ = precision_recall_fscore_support(te.label, pred, average=None, labels=[0, 1])
res = {"model": "TF-IDF + LogReg", "C": C,
       "accuracy": accuracy_score(te.label, pred), "auc": roc_auc_score(te.label, p),
       "f1_neg": f1[0], "f1_pos": f1[1], "prec_neg": pr[0], "rec_neg": rc[0],
       "prec_pos": pr[1], "rec_pos": rc[1], "n_features": Xtr.shape[1]}
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, indent=1))
json.dump(res, open(f"{out}/res_lr.json", "w"))
pd.DataFrame({"app_id": te.app_id.values, "label": te.label.values, "prob": p,
              "text": te.text.values}).to_csv(f"{out}/pred_lr.csv", index=False)

# most influential words (text part only)
names = np.array(list(tfidf.get_feature_names_out()) + NUM)
order = np.argsort(m.coef_[0])
print("most negative:", list(names[order[:15]]))
print("most positive:", list(names[order[-15:]][::-1]))
print("numeric coefs:", dict(zip(NUM, m.coef_[0][-5:].round(3))))
