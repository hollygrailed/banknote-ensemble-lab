"""Ансамблевые модели варианта 6: Extra Trees, XGBoost, CatBoost (+ мягкое голосование трёх моделей)."""
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.pipeline import Pipeline

SEED = 42
N_JOBS = 2


def build_et(**params):
    """Extra Trees (Extremely Randomized Trees).

    Как и Random Forest - бэггинг деревьев, но порог разбиения в каждом узле выбирается случайно
    (лучший из случайных порогов по случайному подмножеству признаков). По умолчанию в sklearn
    bootstrap=False; здесь bootstrap=True, чтобы получить out-of-bag оценку качества.
    """
    base = dict(n_estimators=300, bootstrap=True, oob_score=True, n_jobs=N_JOBS, random_state=SEED)
    base.update(params)
    return ExtraTreesClassifier(**base)


def build_xgb(**params):
    """XGBoost: градиентный бустинг с регуляризацией (L1/L2 на веса листьев) и гистограммным поиском порогов."""
    from xgboost import XGBClassifier
    base = dict(n_estimators=300, learning_rate=0.1, max_depth=3, subsample=0.9, colsample_bytree=1.0,
                reg_lambda=1.0, objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                n_jobs=N_JOBS, random_state=SEED)
    base.update(params)
    return XGBClassifier(**base)


def build_cb(**params):
    """CatBoost: бустинг на симметричных (oblivious) деревьях с упорядоченным бустингом."""
    from catboost import CatBoostClassifier
    base = dict(iterations=300, learning_rate=0.1, depth=4, l2_leaf_reg=3.0, loss_function="Logloss",
                random_seed=SEED, verbose=0, allow_writing_files=False, thread_count=N_JOBS)
    base.update(params)
    return CatBoostClassifier(**base)


def build_voting(et_params=None, xgb_params=None, cb_params=None):
    """Дополнительно: мягкое голосование (усреднение вероятностей) трёх ансамблей варианта."""
    et_params = dict(et_params or {}, oob_score=False)      # OOB внутри голосования не нужен
    return VotingClassifier(
        estimators=[("et", build_et(**et_params)), ("xgb", build_xgb(**(xgb_params or {}))),
                    ("cb", build_cb(**(cb_params or {})))],
        voting="soft", n_jobs=1)


def make_pipeline(preprocessor, clf):
    """Предобработка + модель в одном Pipeline (предобработка обучается только на train)."""
    return Pipeline([("prep", clone(preprocessor)), ("clf", clf)])
