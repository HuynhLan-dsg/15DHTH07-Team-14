"""Tune custom Decision Tree using CV on training split only."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from data.tien_xu_ly import load_clean_data, create_preprocessor
from models.decision_tree import DecisionTree

DEPTH_VALUES = [2, 3, 4, 5, 6, 7, 8, 10]
SEED = 42


def main():
    df = load_clean_data()
    X, y = df.drop(columns='num'), df['num'].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = {d: {'accuracy': [], 'f1': []} for d in DEPTH_VALUES}
    for tr, va in cv.split(X_train, y_train):
        pre = create_preprocessor()
        a = pre.fit_transform(X_train.iloc[tr])
        b = pre.transform(X_train.iloc[va])
        scaler = StandardScaler()
        a, b = scaler.fit_transform(a), scaler.transform(b)
        yt, yv = y_train.iloc[tr].to_numpy(), y_train.iloc[va].to_numpy()
        for depth in DEPTH_VALUES:
            tree = DecisionTree(max_depth=depth, min_samples_split=2)
            tree.fit(a, yt)
            pred = tree.predict(b)
            scores[depth]['accuracy'].append(accuracy_score(yv, pred))
            scores[depth]['f1'].append(f1_score(yv, pred, average='weighted', zero_division=0))
    rows = []
    print('===== KET QUA TUNING =====')
    for depth in DEPTH_VALUES:
        acc = float(np.mean(scores[depth]['accuracy']))
        f1 = float(np.mean(scores[depth]['f1']))
        rows.append({'max_depth': depth, 'accuracy_mean': acc, 'f1_weighted_mean': f1})
        print(f'Depth={depth} | Accuracy={acc:.4f} | F1={f1:.4f}')
    best = sorted(rows, key=lambda r: (-r['f1_weighted_mean'], r['max_depth']))[0]
    print('Best max_depth:', best['max_depth'])
    pre = create_preprocessor()
    a = pre.fit_transform(X_train)
    b = pre.transform(X_test)
    scaler = StandardScaler()
    a, b = scaler.fit_transform(a), scaler.transform(b)
    tree = DecisionTree(max_depth=best['max_depth'], min_samples_split=2)
    tree.fit(a, y_train.to_numpy())
    pred = tree.predict(b)
    print('===== KET QUA TEST CUOI CUNG =====')
    print('Best max_depth:', best['max_depth'])
    print('Accuracy:', round(accuracy_score(y_test, pred), 4))
    print('F1 Score:', round(f1_score(y_test, pred, average='weighted', zero_division=0), 4))
    print('Confusion Matrix:\n', confusion_matrix(y_test, pred, labels=[0, 1, 2, 3, 4]))
    Path('results').mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv('results/tune_decision_tree_cv.csv', index=False)


if __name__ == '__main__':
    main()
