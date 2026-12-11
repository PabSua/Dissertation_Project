import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

df = pd.read_csv("data/qkd_simulated_telemetry.csv")
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx].reset_index(drop=True)
test_df = df.iloc[split_idx:].reset_index(drop=True)

features = ["qber", "jitter", "dark_counts"]

def extract_features(data, window_size=50):
    X = data[features].to_numpy()
    y = data["attack_label"].to_numpy()
    X_seq, y_seq = [], []
    
    for i in range(0, len(X) - window_size):
        window = X[i : i + window_size]
        # Extract summary features per channel: mean, std, latest value
        mean_feat = np.mean(window, axis=0)
        std_feat = np.std(window, axis=0)
        latest_feat = window[-1, :]
        flat_summary = np.concatenate([mean_feat, std_feat, latest_feat])
        
        X_seq.append(flat_summary)
        y_seq.append(y[i + window_size - 1])
        
    return np.array(X_seq), np.array(y_seq)

X_train_eng, y_train_eng = extract_features(train_df)
X_test_eng, y_test_eng = extract_features(test_df)

scaler = StandardScaler()
X_train_eng = scaler.fit_transform(X_train_eng)
X_test_eng = scaler.transform(X_test_eng)

# Train RF and LR on engineered features
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train_eng, y_train_eng)
rf_probs = rf.predict_proba(X_test_eng)[:, 1]

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_eng, y_train_eng)
lr_probs = lr.predict_proba(X_test_eng)[:, 1]

print("--- Engineered Feature Baseline Results ---")
print(f"Engineered RF ROC-AUC:  {roc_auc_score(y_test_eng, rf_probs):.4f}")
print(f"Engineered LR ROC-AUC: {roc_auc_score(y_test_eng, lr_probs):.4f}")