import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve

from src.model import QKDGatekeeperLSTM
from data_gen import generate_telemetry_dataset

SEEDS = [0, 1, 2, 3, 4]
TARGET_FPRS = [0.01, 0.05]
VALIDATION_SEED = 100

WINDOW_SIZE = 50
BATCH_SIZE = 64
EPOCHS = 15
LR = 0.001

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FEATURES = ["qber", "jitter", "dark_counts"]

# --------------------------------------------------
# 1. Prepare training, validation and testing data
# --------------------------------------------------

df = pd.read_csv("data/qkd_simulated_telemetry.csv")

split_idx = int(len(df) * 0.8)

train_df = df.iloc[:split_idx].reset_index(drop=True)
test_df = df.iloc[split_idx:].reset_index(drop=True)

# Independent dataset for threshold calibration
val_df = generate_telemetry_dataset(seed=VALIDATION_SEED)

# Fit scaler exclusively on training data
scaler = StandardScaler()
scaler.fit(train_df[FEATURES].to_numpy())


def make_windows(data):
    X = scaler.transform(data[FEATURES].to_numpy())
    y = data["attack_label"].to_numpy()
    st = data["is_stealthy"].to_numpy()

    Xs, ys, sts = [], [], []

    for i in range(len(X) - WINDOW_SIZE):
        idx = i + WINDOW_SIZE - 1

        Xs.append(X[i:i + WINDOW_SIZE])
        ys.append(y[idx])
        sts.append(st[idx])

    return (
        np.array(Xs),
        np.array(ys),
        np.array(sts, dtype=bool)
    )


X_tr, y_tr, _ = make_windows(train_df)
X_val, y_val, _ = make_windows(val_df)
X_te, y_te, st_te = make_windows(test_df)

stealth_mask = (y_te == 1) & st_te

print(f"Training windows: {len(y_tr)}")
print(f"Validation windows: {len(y_val)}")
print(f"Testing windows: {len(y_te)}")

# --------------------------------------------------
# 2. Calibrate thresholds using validation data only
# --------------------------------------------------

def calibrate_threshold(y_true, scores, target_fpr):
    fpr, tpr, thresholds = roc_curve(
        y_true, scores, drop_intermediate=False
    )

    valid = np.where(fpr <= target_fpr)[0]

    if len(valid) == 0:
        return np.inf

    return thresholds[valid[-1]]


rows = []


def evaluate_model(name, seed, val_scores, test_scores):
    val_scores = np.asarray(val_scores).reshape(-1)
    test_scores = np.asarray(test_scores).reshape(-1)

    for target in TARGET_FPRS:

        threshold = calibrate_threshold(
            y_val, val_scores, target
        )

        val_preds = val_scores >= threshold
        test_preds = test_scores >= threshold

        validation_fpr = val_preds[y_val == 0].mean()
        actual_fpr = test_preds[y_te == 0].mean()

        overall_recall = test_preds[y_te == 1].mean()
        stealth_recall = test_preds[stealth_mask].mean()

        rows.append({
            "model": name,
            "seed": seed,
            "target_fpr": target,
            "threshold": threshold,
            "validation_fpr": validation_fpr,
            "actual_fpr": actual_fpr,
            "overall_recall": overall_recall,
            "stealth_recall": stealth_recall
        })


# --------------------------------------------------
# 3. QBER threshold baselines
# --------------------------------------------------

def qber_scores(data):
    qber = data["qber"].to_numpy()

    windows = np.array([
        qber[i:i + WINDOW_SIZE]
        for i in range(len(qber) - WINDOW_SIZE)
    ])

    return windows[:, -1], windows.mean(axis=1)


val_latest, val_rolling = qber_scores(val_df)
test_latest, test_rolling = qber_scores(test_df)

evaluate_model(
    "Latest QBER", 0, val_latest, test_latest
)

evaluate_model(
    "Rolling QBER", 0, val_rolling, test_rolling
)

# --------------------------------------------------
# 4. LSTM training and prediction
# --------------------------------------------------

def train_lstm(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32)
    )

    generator = torch.Generator().manual_seed(seed)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    model = QKDGatekeeperLSTM(
        input_size=3,
        hidden_dim=64,
        num_layers=2
    ).to(DEVICE)

    optimiser = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCELoss()

    model.train()

    for epoch in range(EPOCHS):
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimiser.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimiser.step()

    return model


def predict_lstm(model, X):
    model.eval()

    loader = torch.utils.data.DataLoader(
        torch.tensor(X, dtype=torch.float32),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    scores = []

    with torch.no_grad():
        for xb in loader:
            probs = model(xb.to(DEVICE))
            scores.extend(probs.cpu().numpy().reshape(-1))

    return np.array(scores)


# --------------------------------------------------
# 5. Evaluate all ML models across five seeds
# --------------------------------------------------

X_tr_flat = X_tr.reshape(len(X_tr), -1)
X_val_flat = X_val.reshape(len(X_val), -1)
X_te_flat = X_te.reshape(len(X_te), -1)

for seed in SEEDS:

    print(f"\nRunning model seed {seed}...")

    # LSTM
    lstm = train_lstm(seed)

    evaluate_model(
        "LSTM",
        seed,
        predict_lstm(lstm, X_val),
        predict_lstm(lstm, X_te)
    )

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=seed,
        n_jobs=-1
    )

    rf.fit(X_tr_flat, y_tr)

    evaluate_model(
        "RF",
        seed,
        rf.predict_proba(X_val_flat)[:, 1],
        rf.predict_proba(X_te_flat)[:, 1]
    )

    # Logistic Regression
    lr = LogisticRegression(
        max_iter=1000,
        random_state=seed
    )

    lr.fit(X_tr_flat, y_tr)

    evaluate_model(
        "LR",
        seed,
        lr.predict_proba(X_val_flat)[:, 1],
        lr.predict_proba(X_te_flat)[:, 1]
    )

# --------------------------------------------------
# 6. Save and display results
# --------------------------------------------------

results = pd.DataFrame(rows)

results.to_csv(
    "matched_fpr_results.csv", index=False
)

metrics = [
    "validation_fpr",
    "actual_fpr",
    "overall_recall",
    "stealth_recall"
]

summary = results.groupby(
    ["target_fpr", "model"]
)[metrics].agg(["mean", "std"])

summary.to_csv("matched_fpr_summary.csv")

print("\n=== MATCHED FPR RESULTS (%) ===")

with pd.option_context(
    "display.max_columns", None,
    "display.width", 200
):
    print((summary * 100).round(3))

print("\nSaved matched_fpr_results.csv")
print("Saved matched_fpr_summary.csv")
