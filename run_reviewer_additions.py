import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
from src.model import QKDGatekeeperLSTM

SEEDS = [0, 1, 2, 3, 4]
WINDOW_SIZE = 50
BATCH_SIZE = 64
EPOCHS = 15
LR = 0.001
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

df = pd.read_csv("data/qkd_simulated_telemetry.csv")
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx].reset_index(drop=True)
test_df = df.iloc[split_idx:].reset_index(drop=True)

# ---------------------------------------------------------
# 1. EXACT EPISODE COUNTS IN TEST SPLIT
# ---------------------------------------------------------
def count_episodes(sub_df):
    labels = sub_df["attack_label"].to_numpy()
    stealth = sub_df["is_stealthy"].to_numpy()
    starts = np.where(np.diff(labels, prepend=0) == 1)[0]
    n_total = len(starts)
    n_stealth = sum(stealth[s] for s in starts)
    return n_total, n_stealth, n_total - n_stealth

tot_ep, st_ep, nst_ep = count_episodes(test_df)
print(f"=== TEST SPLIT DISCRETE EPISODES ===")
print(f"Total episodes in test split: {tot_ep} (Stealthy: {st_ep}, Non-stealthy: {nst_ep})\n")

# Helper to build windows for arbitrary feature subsets
def make_windows(data, cols, scaler=None, fit=False):
    X = data[cols].to_numpy()
    y = data["attack_label"].to_numpy()
    st = data["is_stealthy"].to_numpy()
    if fit:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)
    Xs, ys, sts = [], [], []
    for i in range(len(X) - WINDOW_SIZE):
        Xs.append(X[i : i + WINDOW_SIZE])
        ys.append(y[i + WINDOW_SIZE - 1])
        sts.append(st[i + WINDOW_SIZE - 1])
    return np.array(Xs), np.array(ys), np.array(sts), scaler

# Helper for recall at matched FPR
def recall_at_fpr(y_true, probs, target_fpr, subset_mask):
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    # Find largest threshold where FPR <= target_fpr
    valid = np.where(fpr <= target_fpr)[0]
    thresh = thresholds[valid[-1]] if len(valid) > 0 else 1.0
    preds = (probs >= thresh).astype(int)
    actual_fpr = ((preds == 1) & (y_true == 0)).sum() / (y_true == 0).sum()
    sub_recall = (preds[subset_mask] == 1).mean()
    overall_recall = (preds[y_true == 1] == 1).mean()
    return overall_recall, sub_recall, actual_fpr

def train_eval_lstm(X_tr, y_tr, X_te, seed, in_size):
    np.random.seed(seed)
    torch.manual_seed(seed)
    ds = torch.utils.data.TensorDataset(torch.tensor(X_tr, dtype=torch.float32),
                                        torch.tensor(y_tr, dtype=torch.float32))
    g = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, generator=g)
    model = QKDGatekeeperLSTM(input_size=in_size, hidden_dim=64, num_layers=2).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR)
    crit = nn.BCELoss()
    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        probs = model(torch.tensor(X_te, dtype=torch.float32).to(DEVICE)).cpu().numpy()
    return probs

# ---------------------------------------------------------
# 2. FEATURE ABLATION (QBER-ONLY vs ALL 3 FEATURES)
# ---------------------------------------------------------
X_tr_3, y_tr, _, sc3 = make_windows(train_df, ["qber", "jitter", "dark_counts"], fit=True)
X_te_3, y_te, st_te, _ = make_windows(test_df, ["qber", "jitter", "dark_counts"], scaler=sc3)

X_tr_1, _, _, sc1 = make_windows(train_df, ["qber"], fit=True)
X_te_1, _, _, _ = make_windows(test_df, ["qber"], scaler=sc1)

stealth_mask = (y_te == 1) & st_te

ablation_rows = []
fpr_rows = []

# QBER baselines (deterministic)
qber_raw_te = test_df["qber"].to_numpy()
qber_latest = np.array([qber_raw_te[i + WINDOW_SIZE - 1] for i in range(len(qber_raw_te) - WINDOW_SIZE)])
qber_roll = np.array([qber_raw_te[i : i + WINDOW_SIZE].mean() for i in range(len(qber_raw_te) - WINDOW_SIZE)])

for bname, bprobs in [("Latest QBER", qber_latest), ("Rolling QBER", qber_roll)]:
    for tfpr in [0.01, 0.05]:
        ov_r, st_r, act_fpr = recall_at_fpr(y_te, bprobs, tfpr, stealth_mask)
        fpr_rows.append({"model": bname, "seed": 0, "target_fpr": tfpr, "actual_fpr": act_fpr,
                         "overall_recall": ov_r, "stealth_recall": st_r})

for seed in SEEDS:
    # 3-feature LSTM
    p_lstm3 = train_eval_lstm(X_tr_3, y_tr, X_te_3, seed, in_size=3)
    # 1-feature (QBER-only) LSTM
    p_lstm1 = train_eval_lstm(X_tr_1, y_tr, X_te_1, seed, in_size=1)

    for mname, probs in [("LSTM (3-feat)", p_lstm3), ("LSTM (QBER-only)", p_lstm1)]:
        preds = (probs >= 0.5).astype(int)
        ablation_rows.append({
            "model": mname, "seed": seed,
            "auc": roc_auc_score(y_te, probs),
            "stealth_recall": (preds[stealth_mask] == 1).mean(),
            "fpr": ((preds == 1) & (y_te == 0)).sum() / (y_te == 0).sum()
        })

    # Baselines for matched FPR
    rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    rf.fit(X_tr_3.reshape(len(X_tr_3), -1), y_tr)
    p_rf = rf.predict_proba(X_te_3.reshape(len(X_te_3), -1))[:, 1]

    lr = LogisticRegression(max_iter=1000, random_state=seed)
    lr.fit(X_tr_3.reshape(len(X_tr_3), -1), y_tr)
    p_lr = lr.predict_proba(X_te_3.reshape(len(X_te_3), -1))[:, 1]

    for mname, probs in [("LSTM (3-feat)", p_lstm3), ("LSTM (QBER-only)", p_lstm1), ("RF", p_rf), ("LR", p_lr)]:
        for tfpr in [0.01, 0.05]:
            ov_r, st_r, act_fpr = recall_at_fpr(y_te, probs, tfpr, stealth_mask)
            fpr_rows.append({"model": mname, "seed": seed, "target_fpr": tfpr, "actual_fpr": act_fpr,
                             "overall_recall": ov_r, "stealth_recall": st_r})

ab_df = pd.DataFrame(ablation_rows)
print("=== FEATURE ABLATION (mean +/- SD across 5 seeds) ===")
print(ab_df.groupby("model")[["auc", "stealth_recall", "fpr"]].agg(["mean", "std"]))

fpr_df = pd.DataFrame(fpr_rows)
print("\n=== MATCHED FPR RECALL (mean +/- SD across 5 seeds) ===")
print(fpr_df.groupby(["target_fpr", "model"])[["overall_recall", "stealth_recall", "actual_fpr"]].agg(["mean", "std"]))