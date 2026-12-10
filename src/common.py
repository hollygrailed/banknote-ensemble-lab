"""Общие функции для ЛР № 6 (вариант 6): загрузка данных, разбиение, предобработка, оценка, графики."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

from metrics import g_mean_score

SEED = 42                                            # фиксируем генератор случайных чисел
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "banknote_authentication.csv"
FIG_DIR = ROOT / "figures"
TARGET = "class"                                     # 0 - подлинная, 1 - поддельная банкнота
FEATURES = ["variance", "skewness", "curtosis", "entropy"]
CLASS_NAMES = ["Подлинная", "Поддельная"]


def load_data(path=DATA_PATH, drop_duplicates=True):
    """Читает csv. Полные дубликаты строк удаляются до разбиения,
    иначе одна и та же банкнота может попасть и в train, и в test (утечка)."""
    df = pd.read_csv(path)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df


def get_feature_lists(df):
    """Все 4 признака числовые (статистики вейвлет-преобразования изображения), категориальных нет."""
    features = [c for c in df.columns if c != TARGET]
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if c not in numeric]
    return numeric, categorical


def make_preprocessor(numeric_cols, categorical_cols=()):
    """Числовые признаки передаются как есть: деревьям масштаб не важен.
    ColumnTransformer оставлен, чтобы предобработка и модель жили в одном Pipeline."""
    transformers = [("num", "passthrough", list(numeric_cols))]
    if categorical_cols:
        from sklearn.preprocessing import OneHotEncoder
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                             list(categorical_cols)))
    return ColumnTransformer(transformers=transformers, verbose_feature_names_out=False)


def split_data(df, test_size=0.2, seed=SEED):
    """Сначала разбиение train/test (stratify=y), и только потом любая предобработка."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def split_train_val(X_train, y_train, val_size=0.25, seed=SEED):
    """Из обучающей части выделяет validation-выборку для подбора гиперпараметров."""
    return train_test_split(X_train, y_train, test_size=val_size, stratify=y_train, random_state=seed)


def evaluate(model, X, y):
    """Метрики классификации (класс 1 = поддельная банкнота)."""
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_proba),
        "pr_auc": average_precision_score(y, y_proba),
        "g_mean": g_mean_score(y, y_pred),
    }


def get_feature_names(preprocessor):
    """Имена признаков в том же порядке, что и после ColumnTransformer."""
    return list(preprocessor.get_feature_names_out())


def save_fig(name, dpi=150):
    """Сохраняет текущий график в figures/ (папка не коммитится)."""
    FIG_DIR.mkdir(exist_ok=True)
    plt.savefig(FIG_DIR / f"{name}.png", dpi=dpi, bbox_inches="tight")


def plot_confusion(model, X, y, title="Матрица ошибок", ax=None):
    """Матрица ошибок для обученной модели (pipeline или оценщик)."""
    disp = ConfusionMatrixDisplay.from_estimator(model, X, y, display_labels=CLASS_NAMES,
                                                 cmap="Blues", values_format="d", ax=ax, colorbar=False)
    disp.ax_.set_title(title)
    disp.ax_.grid(False)
    return disp


def plot_decision_tree(tree, feature_names, title="Дерево решений", figsize=(20, 8), fontsize=10):
    """Визуализация дерева через sklearn.tree.plot_tree с подписями признаков и классов."""
    plt.figure(figsize=figsize)
    plot_tree(tree, feature_names=list(feature_names), class_names=CLASS_NAMES,
              filled=True, rounded=True, fontsize=fontsize)
    plt.title(title)


def plot_top_importances(importances_df, title, top_n=15, figsize=(8, 3.6), xlabel="Важность признака"):
    """Горизонтальная столбчатая диаграмма топ-N признаков (таблица: feature, importance)."""
    import seaborn as sns
    fi = importances_df.head(top_n).iloc[::-1]       # разворачиваем, чтобы топ был сверху
    plt.figure(figsize=figsize)
    ax = sns.barplot(data=fi, x="importance", y="feature", hue="feature", palette="viridis", legend=False)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.4f", padding=3, fontsize=9)
    ax.set_xlim(0, fi["importance"].max() * 1.18)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Признак")
    plt.tight_layout()
    return fi.iloc[::-1].reset_index(drop=True)


def make_pipeline_dt(preprocessor, **tree_params):
    """Pipeline: предобработка + DecisionTreeClassifier."""
    params = dict(random_state=SEED)
    params.update(tree_params)
    return Pipeline([("prep", clone(preprocessor)), ("clf", DecisionTreeClassifier(**params))])
