"""Метрики и интерпретация: OOB, энтропия/Джини/информационный выигрыш, MDI и permutation importance, G-mean."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, roc_auc_score


def g_mean_score(y_true, y_pred):
    """G-mean = sqrt(Recall(+) * Recall(-)): полнота класса 1 на полноту класса 0."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall_pos = tp / (tp + fn) if (tp + fn) else 0.0   # recall класса "поддельная"
    recall_neg = tn / (tn + fp) if (tn + fp) else 0.0   # recall класса "подлинная" (специфичность)
    return float(np.sqrt(recall_pos * recall_neg))


def oob_roc_auc(forest, y_train):
    """ROC-AUC по out-of-bag предсказаниям леса (нужны bootstrap=True и oob_score=True)."""
    return float(roc_auc_score(y_train, forest.oob_decision_function_[:, 1]))


def entropy(y):
    """Энтропия Шеннона H = -sum(p_i * log2(p_i)) для вектора меток."""
    _, counts = np.unique(np.asarray(y), return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def gini(y):
    """Индекс Джини G = 1 - sum(p_k^2) для вектора меток."""
    _, counts = np.unique(np.asarray(y), return_counts=True)
    p = counts / counts.sum()
    return float(1.0 - (p ** 2).sum())


def information_gain(y, mask, impurity=entropy):
    """Информационный выигрыш разбиения: I(родитель) - взвешенная сумма I(потомков).

    mask - булев массив: True уходит в левый узел, False - в правый.
    """
    y = np.asarray(y)
    mask = np.asarray(mask, dtype=bool)
    left, right = y[mask], y[~mask]
    if len(left) == 0 or len(right) == 0:
        return 0.0
    w_left, w_right = len(left) / len(y), len(right) / len(y)
    return float(impurity(y) - w_left * impurity(left) - w_right * impurity(right))


def mdi_importances(model, feature_names):
    """Встроенная важность (feature_importances_) в виде таблицы, отсортированной по убыванию.

    Для Extra Trees это MDI, для XGBoost - доля gain, для CatBoost - PredictionValuesChange
    (нормируем, чтобы сумма была равна 1 и модели можно было сравнивать).
    """
    imp = np.asarray(model.feature_importances_, dtype=float)
    assert len(imp) == len(feature_names), f"Несовпадение: {len(imp)} важностей vs {len(feature_names)} имён"
    imp = imp / imp.sum()
    return (pd.DataFrame({"feature": feature_names, "importance": imp})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def permutation_importance_table(pipe, X, y, scoring="roc_auc", n_repeats=10, seed=42):
    """Permutation importance по исходным признакам (pipeline целиком): падение метрики при перемешивании."""
    res = permutation_importance(pipe, X, y, scoring=scoring, n_repeats=n_repeats,
                                 random_state=seed, n_jobs=1)
    return (pd.DataFrame({"feature": X.columns, "importance": res.importances_mean,
                          "std": res.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))
