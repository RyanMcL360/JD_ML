'''
Ryan McLister
Junior Design Final Project
Which features does the random forest actually rely on?
Uses the same train/test split as train_baselines.py.
'''

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score

from Train import WIN_TARGET, load_and_split


def main():
    train, test, current_df, feature_cols = load_and_split()

    # Trees don't need scaling, so raw features are fine here
    rf = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=20,
                                random_state=42, n_jobs=-1)
    rf.fit(train[feature_cols], train[WIN_TARGET])
    acc = accuracy_score(test[WIN_TARGET], rf.predict(test[feature_cols]))
    print(f"\nRandom forest test accuracy: {acc:.3f}")

    # Permutation importance: how much does accuracy DROP if one feature is shuffled?
    perm = permutation_importance(rf, test[feature_cols], test[WIN_TARGET],
                                  n_repeats=20, random_state=42, scoring="accuracy")
    table = pd.DataFrame({
        "feature": feature_cols,
        "impurity_importance": rf.feature_importances_,
        "permutation_drop": perm.importances_mean,
        "perm_std": perm.importances_std,
    }).sort_values("permutation_drop", ascending=False)

    print("\nFeature importance (permutation_drop = accuracy lost when feature is shuffled):")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()