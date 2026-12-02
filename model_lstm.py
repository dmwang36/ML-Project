"""Model 2: Bidirectional LSTM (embeddings trained from scratch) + 5 numeric features.

Architecture: Embedding(100) -> BiLSTM(64/dir) -> [max-pool || mean-pool] || numeric feats
              -> Dropout -> Linear(1).
Best epoch chosen on validation games; test games touched once at the end.
Usage: python3 -I model_lstm.py <out_dir>
"""
import sys
import json
import time
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(2)

out = sys.argv[1]
MAXLEN, VOCAB, EMB, HID, BS, EPOCHS = 128, 30000, 100, 64, 128, 6
df = pd.read_csv(f"{out}/clean.csv")
NUM = ["n_chars", "n_words", "excl_ratio", "caps_ratio", "avg_word_len"]
df["n_chars"] = np.log1p(df["n_chars"])
df["n_words"] = np.log1p(df["n_words"])
tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))

# vocabulary from training games only (0 = pad, 1 = unk)
cnt = Counter(w for t in tr.text for w in t.split())
itos = ["<pad>", "<unk>"] + [w for w, c in cnt.most_common(VOCAB - 2) if c >= 3]
stoi = {w: i for i, w in enumerate(itos)}
print("vocab size:", len(itos))


def encode(texts):
    X = np.zeros((len(texts), MAXLEN), dtype=np.int64)
    L = np.zeros(len(texts), dtype=np.int64)
    for i, t in enumerate(texts):
        ids = [stoi.get(w, 1) for w in t.split()[:MAXLEN]]
        X[i, :len(ids)] = ids
        L[i] = max(len(ids), 1)
    return torch.tensor(X), torch.tensor(L)


scaler = StandardScaler().fit(tr[NUM])
def prep(d):
    X, L = encode(d.text.tolist())
    return X, L, torch.tensor(scaler.transform(d[NUM]), dtype=torch.float32), torch.tensor(d.label.values, dtype=torch.float32)
Dtr, Dva, Dte = prep(tr), prep(va), prep(te)


class BiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(itos), EMB, padding_idx=0)
        self.lstm = nn.LSTM(EMB, HID, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(4 * HID + len(NUM), 1)

    def forward(self, x, lens, num):
        e = self.drop(self.emb(x))
        packed = nn.utils.rnn.pack_padded_sequence(e, lens.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.size(1))
        mask = (x != 0).unsqueeze(-1)
        mx = h.masked_fill(~mask, -1e9).max(1).values
        mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.fc(self.drop(torch.cat([mx, mean, num], 1))).squeeze(-1)


def batches(D, shuffle):
    n = len(D[0])
    idx = torch.randperm(n) if shuffle else torch.arange(n)
    for i in range(0, n, BS):
        b = idx[i:i + BS]
        # trim padding to longest in batch
        m = int(D[1][b].max())
        yield D[0][b][:, :m], D[1][b], D[2][b], D[3][b]


@torch.no_grad()
def predict(model, D):
    model.eval()
    return torch.cat([torch.sigmoid(model(x, l, n)) for x, l, n, _ in batches(D, False)]).numpy()


model = BiLSTM()
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
lossf = nn.BCEWithLogitsLoss()
best_acc, best_state, hist = 0, None, []
for ep in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    tot = 0
    for x, l, n, y in batches(Dtr, True):
        opt.zero_grad()
        loss = lossf(model(x, l, n), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item() * len(y)
    pv = predict(model, Dva)
    vacc = accuracy_score(Dva[3].numpy(), pv >= 0.5)
    hist.append({"epoch": ep, "train_loss": tot / len(Dtr[0]), "val_acc": vacc})
    print(f"epoch {ep} train loss {tot/len(Dtr[0]):.4f} val acc {vacc:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if vacc > best_acc:
        best_acc, best_state = vacc, {k: v.clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
p = predict(model, Dte)
y = Dte[3].numpy().astype(int)
pred = (p >= 0.5).astype(int)
pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average=None, labels=[0, 1])
res = {"model": "BiLSTM", "accuracy": accuracy_score(y, pred), "auc": roc_auc_score(y, p),
       "f1_neg": f1[0], "f1_pos": f1[1], "prec_neg": pr[0], "rec_neg": rc[0],
       "prec_pos": pr[1], "rec_pos": rc[1], "best_val_acc": best_acc,
       "params": sum(q.numel() for q in model.parameters())}
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, indent=1))
json.dump(res, open(f"{out}/res_lstm.json", "w"))
json.dump(hist, open(f"{out}/hist_lstm.json", "w"))
pd.DataFrame({"app_id": te.app_id.values, "label": y, "prob": p, "text": te.text.values}).to_csv(f"{out}/pred_lstm.csv", index=False)
