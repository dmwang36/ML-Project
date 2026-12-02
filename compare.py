"""Compare the two models on the test games: metrics table, confusion matrices, per-game accuracy, errors."""
import json, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve
out = sys.argv[1]
a = pd.read_csv(f"{out}/pred_lr.csv"); b = pd.read_csv(f"{out}/pred_lstm.csv")
assert (a.text == b.text).all() and (a.label == b.label).all()
y = a.label.values; pa, pb = a.prob.values, b.prob.values
ra, rb = json.load(open(f"{out}/res_lr.json")), json.load(open(f"{out}/res_lstm.json"))
tab = pd.DataFrame([ra, rb]).set_index("model")[["accuracy","auc","f1_neg","f1_pos","prec_neg","rec_neg","prec_pos","rec_pos"]].round(4)
print(tab.T.to_string()); tab.to_csv(f"{out}/metrics_table.csv")

fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for i, (n, p) in enumerate([("TF-IDF + LogReg", pa), ("BiLSTM", pb)]):
    cm = confusion_matrix(y, p >= .5)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax[i], xticklabels=["Neg","Pos"], yticklabels=["Neg","Pos"])
    ax[i].set_title(n); ax[i].set_xlabel("predicted"); ax[i].set_ylabel("true")
for n, p in [("TF-IDF + LogReg", pa), ("BiLSTM", pb)]:
    f, t, _ = roc_curve(y, p); ax[2].plot(f, t, label=n)
ax[2].plot([0,1],[0,1],"k--",lw=.8); ax[2].set_title("ROC (test games)"); ax[2].legend(); ax[2].set_xlabel("FPR"); ax[2].set_ylabel("TPR")
plt.tight_layout(); plt.savefig(f"{out}/figs/model_compare.png", dpi=150)

g = pd.DataFrame({"app_id": a.app_id, "n": 1, "lr": (pa>=.5)==y, "lstm": (pb>=.5)==y, "pos": y}).groupby("app_id").agg(n=("n","sum"), pos_rate=("pos","mean"), lr=("lr","mean"), lstm=("lstm","mean")).round(3)
print("\nper-game test accuracy:\n", g.sort_values("n", ascending=False).to_string())
agree = ((pa>=.5)==(pb>=.5)).mean()
both_wrong = (((pa>=.5)!=y)&((pb>=.5)!=y)).mean()
avg = ((pa+pb)/2>=.5)==y
print(f"\nagreement {agree:.3f} | both wrong {both_wrong:.3f} | average-ensemble acc {avg.mean():.4f}")
wl = a.assign(conf=np.abs(pa-.5)+np.abs(pb-.5))[((pa>=.5)!=y)&((pb>=.5)!=y)].copy()
pd.set_option("display.max_colwidth", 140)
print("\nconfidently wrong (both models):")
print(wl.sort_values("conf", ascending=False).head(8)[["label","text"]].to_string())
