import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def predict_proba_linear(X, coef, intercept):
    logits = X @ coef + intercept
    prob = sigmoid(logits)
    return np.vstack([1 - prob, prob]).T

def sklearn_lr_params_to_nd(coef_, intercept_):
    coef = coef_.ravel().astype(float)
    intercept = float(intercept_.ravel()[0])
    return coef, intercept

def nd_params_to_sklearn_lr(model, coef, intercept):
    model.coef_ = coef.reshape(1, -1)
    model.intercept_ = np.array([intercept])
    model.classes_ = np.array([0, 1])

def fedavg_params(param_list, weights):
    total = float(sum(weights))
    avg_coef = sum(w * p[0] for p, w in zip(param_list, weights)) / total
    avg_intercept = sum(w * p[1] for p, w in zip(param_list, weights)) / total
    return avg_coef, avg_intercept
