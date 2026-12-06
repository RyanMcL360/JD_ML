'''
Ryan McLister
Junior Design Final Project
Validates from-scratch regression methods against scikit-learn on the same split.
'''

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error
from sklearn.preprocessing import StandardScaler

from Scratch_methods import (Reg_normalEqn_LinReg, add_bias, computeCost_LinReg,
                        costFunction_LogReg, gradFunction_LogReg,
                        gradientDescent_LinReg, normalEqn_LinReg,
                        predict_proba_LogReg)
from Training.Train import MARGIN_TARGET, WIN_TARGET, load_and_split

ALPHA = 0.1          # learning rate (features are standardized, so this is safe)
NUM_ITERS = 1000
LAMBDA = 1.0         # ridge strength
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def prepare():
    train, test, current_df, feature_cols = load_and_split()
    scaler = StandardScaler().fit(train[feature_cols])          # train stats only
    Xtr = add_bias(scaler.transform(train[feature_cols]))
    Xte = add_bias(scaler.transform(test[feature_cols]))
    return train, test, Xtr, Xte, feature_cols


def compare_linear(train, test, Xtr, Xte):
    print("\n=== LINEAR REGRESSION (margin): scratch vs sklearn ===")
    ytr = train[MARGIN_TARGET].to_numpy(dtype=float)
    yte = test[MARGIN_TARGET].to_numpy(dtype=float)

    # sklearn reference (bias column is already in X, so no second intercept)
    sk = LinearRegression(fit_intercept=False).fit(Xtr, ytr)
    theta_sk = sk.coef_

    theta_gd, cost_hist = gradientDescent_LinReg(Xtr, ytr, np.zeros(Xtr.shape[1]),
                                                 ALPHA, NUM_ITERS)
    theta_ne = normalEqn_LinReg(Xtr, ytr)
    theta_ridge = Reg_normalEqn_LinReg(Xtr, ytr, LAMBDA)

    rows = [("sklearn", theta_sk), ("gradient descent", theta_gd),
            ("normal equation", theta_ne), (f"ridge (lambda={LAMBDA})", theta_ridge)]
    print(f"{'method':<22}{'max |theta - sklearn|':>24}{'test MAE':>12}")
    for name, th in rows:
        diff = np.max(np.abs(th - theta_sk))
        mae = mean_absolute_error(yte, Xte @ th)
        print(f"{name:<22}{diff:>24.6f}{mae:>12.3f}")

    print(f"\nFinal GD training cost: {cost_hist[-1]:.4f} | "
          f"normal-eqn training cost: {computeCost_LinReg(Xtr, ytr, theta_ne):.4f}")

    plt.figure(figsize=(6, 4))
    plt.plot(cost_hist)
    plt.xlabel("Iteration")
    plt.ylabel("Cost J")
    plt.title("Linear regression: gradient descent cost")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "linreg_cost.png", dpi=150)


def compare_logistic(train, test, Xtr, Xte):
    print("\n=== LOGISTIC REGRESSION (winner): scratch vs sklearn ===")
    ytr = train[WIN_TARGET].to_numpy(dtype=float)
    yte = test[WIN_TARGET].to_numpy(dtype=float)

    # sklearn reference with (essentially) no regularization to match unregularized cost
    sk = LogisticRegression(C=1e10, fit_intercept=False, max_iter=5000).fit(Xtr, ytr)
    theta_sk = sk.coef_[0]

    res = minimize(costFunction_LogReg, np.zeros(Xtr.shape[1]), args=(Xtr, ytr),
                   jac=gradFunction_LogReg, method="BFGS")
    theta_sc = res.x
    print(f"Optimizer converged: {res.success} | final cost: {res.fun:.5f}")

    print(f"{'method':<14}{'max |theta - sklearn|':>24}{'accuracy':>11}{'log loss':>11}")
    for name, th in [("sklearn", theta_sk), ("scratch", theta_sc)]:
        p = predict_proba_LogReg(th, Xte)
        acc = accuracy_score(yte, (p >= 0.5).astype(int))
        ll = log_loss(yte, p)
        diff = np.max(np.abs(th - theta_sk))
        print(f"{name:<14}{diff:>24.6f}{acc:>11.3f}{ll:>11.4f}")


if __name__ == "__main__":
    train, test, Xtr, Xte, feature_cols = prepare()
    compare_linear(train, test, Xtr, Xte)
    compare_logistic(train, test, Xtr, Xte)
    print(f"\nCost plot saved to {FIG_DIR / 'linreg_cost.png'}")
    plt.show()