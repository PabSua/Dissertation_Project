import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

WINDOW_SIZE = 50
TRAIN_SPLIT = 0.8

# Load telemetry
df = pd.read_csv("data/qkd_simulated_telemetry.csv")

# Chronological split
split_idx = int(len(df) * TRAIN_SPLIT)
test_df = df.iloc[split_idx:].reset_index(drop=True)

qber_vals = test_df["qber"].to_numpy()
labels = test_df["attack_label"].to_numpy()
stealthy_vals = test_df["is_stealthy"].to_numpy()

y_test = []
is_stealthy = []
qber_latest = []
qber_rolling_mean = []

# Construct windows independently within test partition
for i in range(len(test_df) - WINDOW_SIZE):
    window = qber_vals[i:i + WINDOW_SIZE]
    target_idx = i + WINDOW_SIZE - 1

    y_test.append(labels[target_idx])
    is_stealthy.append(stealthy_vals[target_idx])
    qber_latest.append(window[-1])
    qber_rolling_mean.append(np.mean(window))

y_test = np.array(y_test)
is_stealthy = np.array(is_stealthy)
qber_latest = np.array(qber_latest)
qber_rolling_mean = np.array(qber_rolling_mean)

# Verify alignment with existing model evaluation
assert len(y_test) == len(qber_latest)
assert len(y_test) == len(qber_rolling_mean)

# Threshold-independent evaluation
auc_latest = roc_auc_score(y_test, qber_latest)
auc_rolling = roc_auc_score(y_test, qber_rolling_mean)

print("--- QBER Threshold Baseline Results ---")
print(f"Test windows: {len(y_test)}")
print(f"Latest QBER ROC-AUC:  {auc_latest:.4f}")
print(f"Rolling QBER ROC-AUC: {auc_rolling:.4f}")

# Save scores for subsequent FPR and recall analysis
results = pd.DataFrame({
    "timestep": np.arange(
        split_idx + WINDOW_SIZE - 1,
        len(df) - 1
    ),
    "attack_label": y_test,
    "is_stealthy": is_stealthy,
    "qber_latest": qber_latest,
    "qber_rolling_mean": qber_rolling_mean
})

results.to_csv("qber_baseline_scores.csv", index=False)

print("Scores saved to qber_baseline_scores.csv")
