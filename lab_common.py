# -*- coding: utf-8 -*-
"""
Общие утилиты для лабораторных работ 1-5.

Содержит:
  * загрузку выбранных датасетов (Gesture Phase — классификация, Elevators — регрессия);
  * фиксацию разбиения train/test (одинакового во всех лабораторных);
  * функции расчёта метрик качества;
  * сохранение результатов каждого алгоритма в results/*.json
    для итогового сравнения всех алгоритмов.

Датасеты выбраны уникальными — они не используются другими студентами
в сводной таблице курса.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Глобальные константы: seed и пути
# ---------------------------------------------------------------------------
SEED = 42                      # общий random_state для всех лабораторных
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")

# Признаки Gesture Phase (UCI id 302): 32 числовые характеристики движения —
# скорости и ускорения кистей и запястий в данных motion capture
GESTURE_FEATURES = [f"v{i}" for i in range(1, 33)]


def load_gesture():
    """Загружает датасет Gesture Phase Segmentation (классификация фаз жестов).

    Возвращает (X, y): 9873 кадра × 32 признака движения рук, 5 классов
    фаз жеста: R (покой), P (подготовка), S (штрих), H (удержание), D (отведение).
    """
    path = os.path.join(DATA_DIR, "gesture_phase.csv")
    df = pd.read_csv(path)
    df.columns = GESTURE_FEATURES + ["Phase"]
    X = df[GESTURE_FEATURES].copy()
    y = df["Phase"].copy()
    return X, y


def load_elevators():
    """Загружает датасет Elevators (OpenML id 216, регрессия).

    Возвращает (X, y): 16599 объектов, 18 телеметрических признаков
    бортового вычислителя (FCU), цель 'Goal' — радиолокационная высота полёта.
    """
    path = os.path.join(DATA_DIR, "elevators.csv")
    df = pd.read_csv(path)
    y = df["Goal"].copy()
    X = df.drop(columns=["Goal"]).copy()
    return X, y


def make_split(X, y, task):
    """Единое разбиение train/test 80/20 для всех лабораторных.

    Для классификации используется стратификация по классам,
    чтобы сохранить пропорции редких классов в обеих выборках.
    """
    stratify = y if task == "clf" else None
    return train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=stratify
    )


# ---------------------------------------------------------------------------
# Метрики качества
# ---------------------------------------------------------------------------
def clf_metrics(y_true, y_pred):
    """Метрики классификации: accuracy, macro-F1 (главная, из-за дисбаланса
    классов) и weighted-F1."""
    from sklearn.metrics import accuracy_score, f1_score

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
    }


def reg_metrics(y_true, y_pred):
    """Метрики регрессии: R^2, RMSE, MAE."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def evaluate(task, model, X_test, y_test):
    """Оценивает обученную модель по метрикам соответствующей задачи."""
    y_pred = model.predict(X_test)
    if task == "clf":
        return clf_metrics(y_test, y_pred), y_pred
    return reg_metrics(y_test, y_pred), y_pred


# ---------------------------------------------------------------------------
# Сохранение результатов для итогового сравнения (final_comparison.ipynb)
# ---------------------------------------------------------------------------
def save_results(lab_no, algo, task, variant, params, metrics):
    """Дописывает результат одного запуска в results/lab{N}.json.

    lab_no  — номер лабораторной работы (1..5);
    algo    — название алгоритма ('KNN', 'Logistic/Linear Regression', ...);
    task    — 'clf' (классификация/Yeast) или 'reg' (регрессия/Elevators);
    variant — 'baseline' | 'improved' | 'own' | 'own_improved';
    params  — строка с гиперпараметрами модели;
    metrics — словарь метрик из clf_metrics/reg_metrics.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"lab{lab_no}.json")
    runs = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            runs = json.load(f)
    # убираем дубликаты при повторном запуске ячейки
    runs = [r for r in runs if not (r["lab"] == lab_no and r["algo"] == algo
                                    and r["task"] == task and r["variant"] == variant)]
    run = {
        "lab": lab_no,
        "algo": algo,
        "task": task,
        "variant": variant,
        "params": params,
    }
    run.update(metrics)
    runs.append(run)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(runs, f, ensure_ascii=False, indent=2)
    return run


def metric_row(task, metrics):
    """Форматирует метрики в короткую строку для таблиц сравнения."""
    if task == "clf":
        return (f"accuracy={metrics['accuracy']:.3f}, "
                f"f1_macro={metrics['f1_macro']:.3f}, "
                f"f1_weighted={metrics['f1_weighted']:.3f}")
    return (f"R2={metrics['r2']:.3f}, "
            f"RMSE={metrics['rmse']:.4f}, "
            f"MAE={metrics['mae']:.4f}")


def grid_select(make_model, grid, X_tr, y_tr, task, val_size=0.25):
    """Подбор гиперпараметров для собственных моделей на отложенной валидации.

    Перебирает сетку параметров: каждая модель обучается на части train и
    оценивается на валидационной части (макро-F1 для классификации, R^2 для
    регрессии). Возвращает (best_params, best_score).
    Разбиение стратифицированное для классификации, seed фиксирован.
    """
    from sklearn.metrics import f1_score, r2_score

    strat = y_tr if task == "clf" else None
    Xa, Xb, ya, yb = train_test_split(
        np.asarray(X_tr, dtype=float), np.asarray(y_tr),
        test_size=val_size, random_state=SEED, stratify=strat)
    best_score, best_params = -np.inf, None
    for params in grid:
        model = make_model(**params)
        model.fit(Xa, ya)
        pred = model.predict(Xb)
        # расходящиеся конфигурации (NaN/inf в предсказаниях) просто проигрывают отбор;
        # проверяем только численные предсказания (регрессия)
        if task == "reg" and not np.isfinite(np.asarray(pred, dtype=float)).all():
            continue
        score = (f1_score(yb, pred, average="macro") if task == "clf"
                 else r2_score(yb, pred))
        if score > best_score:
            best_score, best_params = score, params
    return best_params, best_score
