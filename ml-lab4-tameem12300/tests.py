import math
import time

import pytest
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.figure

from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    BaggingClassifier,
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.utils.validation import check_is_fitted

from conftest import DATASETS

RANDOM_STATE = 42

# Характеристики датасетов (проверены загрузкой через ucimlrepo):
# (число строк, число признаков, доля класса 1)
DATASET_INFO = {
    'spambase': (4601, 57, 0.3940),
    'magic_gamma': (19020, 10, 0.6484),
    'rice': (3810, 7, 0.4278),
    'german_credit': (1000, 20, 0.3000),
    'wine_quality': (6497, 11, 0.1966),
    'breast_cancer': (569, 30, 0.3726),
}


# ===========================================================================
# Вспомогательные функции
# ===========================================================================

def get_var(module, name):
    """Возвращает переменную студента; падает, если её нет или она равна None."""
    assert hasattr(module, name), f"Переменная {name} не определена"
    value = getattr(module, name)
    assert value is not None, f"{name} равна None — задание не выполнено"
    return value


def get_bonus_var(module, name):
    """Возвращает переменную бонусного задания; пропускает тест, если её нет."""
    value = getattr(module, name, None)
    if value is None:
        pytest.skip(f"Бонус: {name} не определена")
    return value


def check_figure(fig, name, axis_labels=True):
    """Проверяет тип фигуры, заголовок и (по желанию) подписи осей."""
    assert isinstance(fig, matplotlib.figure.Figure), \
        f"{name} должна быть matplotlib.figure.Figure, получено {type(fig)}"
    main_axes = [ax for ax in fig.axes if ax.get_subplotspec() is not None] or fig.axes
    assert len(main_axes) > 0, f"{name}: на фигуре нет осей"
    suptitle = fig._suptitle.get_text() if fig._suptitle is not None else ''
    assert suptitle != '' or any(ax.get_title() != '' for ax in main_axes), \
        f"{name}: у графика нет заголовка"
    if axis_labels:
        for i, ax in enumerate(main_axes):
            assert ax.get_xlabel() != '', f"{name}: у подграфика {i + 1} нет подписи оси X"
            assert ax.get_ylabel() != '', f"{name}: у подграфика {i + 1} нет подписи оси Y"


def proba1(model, X):
    """Вероятность класса 1 из predict_proba."""
    return np.asarray(model.predict_proba(X))[:, 1]


@pytest.fixture(scope='module')
def data(student_module):
    """Выборки студента в виде DataFrame / numpy."""
    X_train = get_var(student_module, 'X_train')
    X_test = get_var(student_module, 'X_test')
    y_train = get_var(student_module, 'y_train')
    y_test = get_var(student_module, 'y_test')
    return {
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'Xtr': np.asarray(X_train, dtype=float), 'Xte': np.asarray(X_test, dtype=float),
        'ytr': np.asarray(y_train).astype(int), 'yte': np.asarray(y_test).astype(int),
    }


@pytest.fixture(scope='module')
def full_tree(data):
    """Полное дерево sklearn — точка отсчёта для ансамблей."""
    return DecisionTreeClassifier(random_state=RANDOM_STATE).fit(data['X_train'], data['y_train'])


# ===========================================================================
# Блок 0: Настройка варианта
# ===========================================================================

class TestTask0_Variant:
    """Задание 0: Student_ID и переменные варианта"""

    def test_student_id(self, student_module):
        sid = get_var(student_module, 'Student_ID')
        assert isinstance(sid, int), f"Student_ID должен быть int, получено {type(sid)}"
        assert sid >= 1, f"Student_ID должен быть >= 1, получено {sid}"

    def test_variant_vars(self, student_module):
        for var in ['DATASET_NAME', 'UCI_ID', 'TARGET_COL', 'POSITIVE_CLASS', 'DATASET_DESC']:
            get_var(student_module, var)
        sid = student_module.Student_ID
        expected = DATASETS[(sid - 1) % len(DATASETS)]
        got = (student_module.DATASET_NAME, student_module.UCI_ID,
               student_module.TARGET_COL, student_module.POSITIVE_CLASS)
        assert got == expected[:4], \
            f"Переменные варианта не соответствуют Student_ID={sid}: ожидалось {expected[:4]}, получено {got}"


# ===========================================================================
# Блок 1: Данные
# ===========================================================================

class TestTask1_1_Data:
    """Задание 1.1: Загрузка и подготовка данных"""

    def test_prepare_data(self, student_module):
        X = get_var(student_module, 'X')
        y = get_var(student_module, 'y')
        name = student_module.DATASET_NAME
        n_rows, n_cols, share = DATASET_INFO[name]

        assert isinstance(X, pd.DataFrame), f"X должен быть pd.DataFrame, получено {type(X)}"
        non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        assert not non_numeric, f"В X есть нечисловые столбцы: {non_numeric[:5]}"
        n_nan = int(X.isna().sum().sum())
        assert n_nan == 0, f"X содержит {n_nan} пропусков"

        assert isinstance(y, pd.Series), f"y должен быть pd.Series, получено {type(y)}"
        values = set(np.unique(np.asarray(y)).tolist())
        assert values <= {0, 1}, f"y должен содержать только 0 и 1, получено {sorted(values)[:5]}"
        assert len(X) == len(y), f"Длины X ({len(X)}) и y ({len(y)}) не совпадают"

        assert len(X) >= 0.75 * n_rows, \
            f"В X слишком мало строк: {len(X)} (в датасете {n_rows})"
        assert X.shape[1] >= n_cols, \
            f"В X {X.shape[1]} признаков, ожидалось не меньше {n_cols}"
        assert abs(float(np.mean(y)) - share) < 0.01, \
            (f"Доля класса 1 равна {float(np.mean(y)):.4f}, ожидалось около {share:.4f}. "
             f"Проверьте, какие значения {student_module.TARGET_COL} относятся к классу 1")

        comment = get_var(student_module, 'prep_comment')
        assert isinstance(comment, str), "prep_comment должен быть строкой"
        assert len(comment.strip()) > 50, \
            f"prep_comment слишком короткий ({len(comment.strip())} симв.), ожидается > 50"


class TestTask1_2_Split:
    """Задание 1.2: Разделение на выборки"""

    def test_train_test_split(self, student_module):
        X = get_var(student_module, 'X')
        y = get_var(student_module, 'y')
        X_train = get_var(student_module, 'X_train')
        X_test = get_var(student_module, 'X_test')
        y_train = get_var(student_module, 'y_train')
        y_test = get_var(student_module, 'y_test')

        for name, val, t in [('X_train', X_train, pd.DataFrame), ('X_test', X_test, pd.DataFrame),
                             ('y_train', y_train, pd.Series), ('y_test', y_test, pd.Series)]:
            assert isinstance(val, t), f"{name} должен быть {t.__name__}, получено {type(val)}"

        assert len(X_train) == len(y_train), "Длины X_train и y_train не совпадают"
        assert len(X_test) == len(y_test), "Длины X_test и y_test не совпадают"
        assert len(X_train) + len(X_test) == len(X), \
            f"train + test = {len(X_train) + len(X_test)}, а в X {len(X)} строк"
        test_share = len(X_test) / len(X)
        assert abs(test_share - 0.25) < 0.01, f"Доля тестовой выборки {test_share:.3f}, ожидалось 0.25"

        y_mean = float(np.mean(y))
        assert abs(float(np.mean(y_train)) - y_mean) < 0.01 and abs(float(np.mean(y_test)) - y_mean) < 0.01, \
            "Доли классов в выборках отличаются от исходной — используйте stratify=y"
        overlap = set(X_train.index) & set(X_test.index)
        assert not overlap, f"Обучающая и тестовая выборки пересекаются ({len(overlap)} объектов)"


# ===========================================================================
# Блок 2: Решающее дерево вручную
# ===========================================================================

class TestTask2_1_Impurity:
    """Задание 2.1: Критерии неоднородности"""

    def test_gini_impurity(self, student_module):
        f = get_var(student_module, 'gini_impurity')
        cases = [([0, 0, 1, 1], 0.5), ([1, 1, 1], 0.0), ([0, 1, 1, 1], 0.375), ([0, 1, 2], 2 / 3)]
        for y, expected in cases:
            got = f(np.array(y))
            assert isinstance(got, (float, np.floating)), \
                f"gini_impurity должна возвращать float, получено {type(got)}"
            assert math.isclose(got, expected, abs_tol=1e-9), \
                f"gini_impurity({y}) = {got}, ожидалось {expected}"
        got = f(np.array([], dtype=int))
        assert math.isclose(got, 0.0, abs_tol=1e-9), f"gini_impurity([]) = {got}, ожидалось 0"
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 50)
        assert math.isclose(f(y), f(rng.permutation(y)), abs_tol=1e-9), \
            "gini_impurity зависит от порядка меток"

    def test_entropy_impurity(self, student_module):
        f = get_var(student_module, 'entropy_impurity')
        cases = [([0, 0, 1, 1], 1.0), ([1, 1, 1], 0.0), ([0, 1, 1, 1], 0.8112781244591328),
                 ([0, 1, 2], math.log2(3))]
        for y, expected in cases:
            got = f(np.array(y))
            assert got is not None and not np.isnan(got), \
                f"entropy_impurity({y}) вернула {got}; слагаемое при p=0 считается нулём"
            assert math.isclose(got, expected, abs_tol=1e-9), \
                f"entropy_impurity({y}) = {got}, ожидалось {expected:.6f}"
        got = f(np.array([], dtype=int))
        assert math.isclose(got, 0.0, abs_tol=1e-9), f"entropy_impurity([]) = {got}, ожидалось 0"


class TestTask2_2_BestSplit:
    """Задание 2.2: Поиск лучшего разбиения"""

    def test_best_split_synthetic(self, student_module):
        f = get_var(student_module, 'best_split')
        rng = np.random.default_rng(1)
        y = np.repeat([0, 1], 50)
        X = np.column_stack([rng.random(100), y + 0.1 * rng.random(100)])

        for criterion, gain_expected in [('gini', 0.5), ('entropy', 1.0)]:
            j, t, gain = f(X, y, criterion=criterion)
            assert j == 1, f"[{criterion}] выбран признак {j}, ожидался разделяющий признак 1"
            assert 0.1 < t < 1.0, f"[{criterion}] порог {t} не разделяет классы (ожидается между 0.1 и 1.0)"
            assert math.isclose(gain, gain_expected, abs_tol=1e-6), \
                f"[{criterion}] прирост информации {gain}, ожидалось {gain_expected}"
            left = (X[:, j] <= t).sum()
            assert 0 < left < len(y), "Одна из частей разбиения пуста"

        res = f(np.ones((10, 2)), np.array([0, 1] * 5))
        assert res[0] is None and res[1] is None and math.isclose(res[2], 0.0, abs_tol=1e-12), \
            f"Для постоянных признаков ожидалось (None, None, 0.0), получено {res}"

    def test_best_split_matches_sklearn(self, student_module, data):
        f = get_var(student_module, 'best_split')
        Xtr, ytr = data['Xtr'], data['ytr']
        for criterion in ['gini', 'entropy']:
            start = time.perf_counter()
            j, t, gain = f(Xtr, ytr, criterion=criterion)
            elapsed = time.perf_counter() - start
            assert elapsed < 10, \
                f"best_split работает {elapsed:.1f} с на обучающей выборке — векторизуйте перебор порогов"

            root = DecisionTreeClassifier(max_depth=1, criterion=criterion,
                                          random_state=RANDOM_STATE).fit(Xtr, ytr).tree_
            n = root.n_node_samples
            sk_gain = root.impurity[0] - (n[1] * root.impurity[1] + n[2] * root.impurity[2]) / n[0]
            assert j is not None, f"[{criterion}] best_split не нашёл разбиения на данных варианта"
            assert math.isclose(gain, sk_gain, abs_tol=1e-6), \
                f"[{criterion}] прирост информации {gain:.6f}, у корня DecisionTreeClassifier {sk_gain:.6f}"
            if j == root.feature[0]:
                assert math.isclose(t, root.threshold[0], abs_tol=1e-6), \
                    f"[{criterion}] порог {t}, у DecisionTreeClassifier {root.threshold[0]}"


class TestTask2_3_TreeManual:
    """Задание 2.3: Класс DecisionTreeManual"""

    def test_tree_manual_synthetic(self, student_module):
        cls = get_var(student_module, 'DecisionTreeManual')
        g = np.linspace(0.025, 0.975, 20)
        X = np.array([[a, b] for a in g for b in g])
        y = ((X[:, 0] > 0.5) & (X[:, 1] > 0.5)).astype(int)

        model = cls(max_depth=2)
        assert model.fit(X, y) is model, "fit должен возвращать self"
        acc = np.mean(model.predict(X) == y)
        assert acc == 1.0, f"Дерево глубины 2 должно безошибочно разделить данные, accuracy = {acc}"

        stump = cls(max_depth=1).fit(X, y)
        n_unique = len(np.unique(np.round(stump.predict_proba(X)[:, 1], 12)))
        assert n_unique <= 2, f"У дерева глубины 1 не больше двух листьев, получено {n_unique} разных вероятностей"

        rng = np.random.default_rng(2)
        Xr = rng.random((60, 3))
        yr = rng.integers(0, 2, 60)
        full = cls(max_depth=None).fit(Xr, yr)
        assert np.mean(full.predict(Xr) == yr) == 1.0, \
            "Дерево без ограничения глубины должно безошибочно классифицировать обучающую выборку"

        leaf = cls(min_samples_split=len(yr) + 1).fit(Xr, yr)
        p = leaf.predict_proba(Xr)[:, 1]
        assert np.allclose(p, yr.mean(), atol=1e-9), \
            "При min_samples_split > n дерево — один лист с вероятностью, равной доле класса 1"

    def test_tree_manual_proba(self, student_module):
        cls = get_var(student_module, 'DecisionTreeManual')
        rng = np.random.default_rng(3)
        X = rng.random((200, 4))
        y = (X[:, 0] + 0.3 * rng.random(200) > 0.6).astype(int)
        for criterion in ['gini', 'entropy']:
            model = cls(max_depth=3, criterion=criterion).fit(X, y)
            proba = np.asarray(model.predict_proba(X))
            assert proba.shape == (200, 2), f"predict_proba должна возвращать (n, 2), получено {proba.shape}"
            assert np.all((proba >= 0) & (proba <= 1)), "Вероятности вне [0, 1]"
            assert np.allclose(proba.sum(axis=1), 1, atol=1e-9), "Сумма вероятностей по строке не равна 1"
            pred = np.asarray(model.predict(X))
            assert set(np.unique(pred)) <= {0, 1}, "predict должен возвращать 0 и 1"
            assert np.array_equal(pred, (proba[:, 1] > 0.5).astype(int)), \
                "predict не согласован с predict_proba (класс 1 при вероятности > 0.5)"

    def test_tree_manual_variant(self, student_module, data):
        cls = get_var(student_module, 'DecisionTreeManual')
        start = time.perf_counter()
        model = cls(max_depth=4).fit(data['Xtr'], data['ytr'])
        elapsed = time.perf_counter() - start
        assert elapsed < 30, f"Обучение дерева глубины 4 заняло {elapsed:.1f} с (ожидается < 30 с)"
        acc_manual = accuracy_score(data['yte'], np.asarray(model.predict(data['Xte'])))
        sk = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE).fit(data['Xtr'], data['ytr'])
        acc_sk = accuracy_score(data['yte'], sk.predict(data['Xte']))
        assert abs(acc_manual - acc_sk) <= 0.03, \
            f"Доля верных ответов: ваше дерево {acc_manual:.4f}, DecisionTreeClassifier {acc_sk:.4f}"


class TestTask2_4_Compare:
    """Задание 2.4: Сравнение с DecisionTreeClassifier"""

    def test_manual_vs_sklearn(self, student_module, data):
        cls = get_var(student_module, 'DecisionTreeManual')
        tm = get_var(student_module, 'tree_manual')
        ts = get_var(student_module, 'tree_sklearn')
        agreement = get_var(student_module, 'manual_vs_sklearn_agreement')

        assert isinstance(tm, cls), f"tree_manual должен быть DecisionTreeManual, получено {type(tm)}"
        assert tm.max_depth == 4, f"tree_manual.max_depth = {tm.max_depth}, ожидалось 4"
        assert isinstance(ts, DecisionTreeClassifier), \
            f"tree_sklearn должен быть DecisionTreeClassifier, получено {type(ts)}"
        assert ts.get_params()['max_depth'] == 4, "tree_sklearn должен иметь max_depth=4"
        check_is_fitted(ts)

        expected = float(np.mean(np.asarray(tm.predict(data['X_test'])) == ts.predict(data['X_test'])))
        assert math.isclose(float(agreement), expected, abs_tol=1e-9), \
            f"manual_vs_sklearn_agreement = {agreement}, пересчёт даёт {expected}"
        assert agreement >= 0.95, \
            f"Согласие с DecisionTreeClassifier {agreement:.3f} < 0.95 — проверьте выбор порогов"


# ===========================================================================
# Блок 3: Переобучение решающего дерева
# ===========================================================================

class TestTask3_1_Depth:
    """Задание 3.1: Зависимость качества от глубины"""

    def test_depth_scores(self, student_module, data):
        ds = get_var(student_module, 'depth_scores')
        assert isinstance(ds, pd.DataFrame), f"depth_scores должен быть DataFrame, получено {type(ds)}"
        missing = {'max_depth', 'train_accuracy', 'cv_accuracy'} - set(ds.columns)
        assert not missing, f"В depth_scores нет столбцов: {missing}"
        assert list(ds['max_depth']) == list(range(1, 21)), "max_depth должен принимать значения 1..20 по порядку"
        for col in ['train_accuracy', 'cv_accuracy']:
            assert ds[col].between(0, 1).all(), f"Значения {col} вне [0, 1]"
        assert (np.diff(ds['train_accuracy'].to_numpy()) >= -0.01).all(), \
            "Доля верных ответов на обучающей выборке должна расти с глубиной"
        last = ds[ds['max_depth'] == 20].iloc[0]
        assert last['train_accuracy'] >= last['cv_accuracy'], \
            "При глубине 20 качество на обучении должно быть не ниже качества на кросс-валидации"

        cv3 = cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
                              data['X_train'], data['y_train'], cv=5).mean()
        got = float(ds.loc[ds['max_depth'] == 3, 'cv_accuracy'].iloc[0])
        assert math.isclose(got, cv3, abs_tol=1e-6), \
            f"cv_accuracy при max_depth=3 равна {got:.6f}, cross_val_score(cv=5) даёт {cv3:.6f}"

        comment = get_var(student_module, 'depth_comment')
        assert isinstance(comment, str) and len(comment.strip()) > 100, \
            "depth_comment должен быть строкой длиннее 100 символов"

    def test_plot_depth_curve(self, student_module):
        f = get_var(student_module, 'plot_depth_curve')
        ds = get_var(student_module, 'depth_scores')
        check_figure(f(ds), 'plot_depth_curve')
        check_figure(get_var(student_module, 'fig_depth'), 'fig_depth')


class TestTask3_2_GridSearch:
    """Задание 3.2: Подбор гиперпараметров дерева"""

    def test_grid_search_tree(self, student_module, data):
        best = get_var(student_module, 'best_tree')
        params = get_var(student_module, 'best_tree_params')
        assert isinstance(best, DecisionTreeClassifier), \
            f"best_tree должен быть DecisionTreeClassifier, получено {type(best)}"
        check_is_fitted(best)
        assert set(params) == {'max_depth', 'min_samples_leaf', 'ccp_alpha'}, \
            f"Ключи best_tree_params: {set(params)}, ожидались max_depth, min_samples_leaf, ccp_alpha"
        grid = {'max_depth': [3, 5, 8, 12, None], 'min_samples_leaf': [1, 5, 20],
                'ccp_alpha': [0.0, 0.001, 0.01]}
        for k, values in grid.items():
            assert params[k] in values, f"{k}={params[k]} не входит в сетку {values}"
            assert best.get_params()[k] == params[k], \
                f"У best_tree {k}={best.get_params()[k]}, а в best_tree_params {params[k]}"

        cv_best = cross_val_score(clone(best), data['X_train'], data['y_train'], cv=5).mean()
        cv_full = cross_val_score(DecisionTreeClassifier(random_state=RANDOM_STATE),
                                  data['X_train'], data['y_train'], cv=5).mean()
        assert cv_best >= cv_full - 1e-9, \
            (f"Качество best_tree на кросс-валидации {cv_best:.4f} ниже, чем у полного дерева "
             f"{cv_full:.4f} — проверьте GridSearchCV")


class TestTask3_3_PlotTree:
    """Задание 3.3: Визуализация дерева"""

    def test_plot_tree_top(self, student_module, data):
        f = get_var(student_module, 'plot_tree_top')
        model = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE).fit(data['X_train'], data['y_train'])
        check_figure(f(model, list(data['X_train'].columns), depth=2), 'plot_tree_top', axis_labels=False)
        check_figure(get_var(student_module, 'fig_tree'), 'fig_tree', axis_labels=False)


# ===========================================================================
# Блок 4: Ансамбли деревьев
# ===========================================================================

class TestTask4_1_Bagging:
    """Задание 4.1: Бэггинг"""

    def test_bagging(self, student_module, data, full_tree):
        bag = get_var(student_module, 'bagging')
        oob = get_var(student_module, 'bagging_oob')
        assert isinstance(bag, BaggingClassifier), f"bagging должен быть BaggingClassifier, получено {type(bag)}"
        check_is_fitted(bag)
        assert bag.n_estimators == 100, f"n_estimators = {bag.n_estimators}, ожидалось 100"
        assert bag.oob_score is True, "Задайте oob_score=True"
        assert isinstance(bag.estimators_[0], DecisionTreeClassifier), \
            "Базовая модель бэггинга должна быть DecisionTreeClassifier"
        assert math.isclose(float(oob), bag.oob_score_, abs_tol=1e-9), \
            f"bagging_oob = {oob}, а bagging.oob_score_ = {bag.oob_score_}"
        acc_bag = bag.score(data['X_test'], data['y_test'])
        acc_tree = full_tree.score(data['X_test'], data['y_test'])
        assert acc_bag >= acc_tree - 0.01, \
            f"Бэггинг ({acc_bag:.4f}) хуже одиночного дерева ({acc_tree:.4f})"


class TestTask4_2_RandomForest:
    """Задание 4.2: Случайный лес"""

    def test_random_forest(self, student_module):
        curve = get_var(student_module, 'rf_curve')
        rf = get_var(student_module, 'rf')
        assert isinstance(curve, dict), f"rf_curve должен быть словарём, получено {type(curve)}"
        assert set(curve) == {10, 25, 50, 100, 200}, \
            f"Ключи rf_curve: {sorted(curve)}, ожидались 10, 25, 50, 100, 200"
        assert all(0 <= v <= 1 for v in curve.values()), "OOB-оценки должны лежать в [0, 1]"
        assert curve[200] >= curve[10] - 0.01, \
            f"OOB-оценка при 200 деревьях ({curve[200]:.4f}) ниже, чем при 10 ({curve[10]:.4f})"
        assert isinstance(rf, RandomForestClassifier), f"rf должен быть RandomForestClassifier, получено {type(rf)}"
        check_is_fitted(rf)
        assert rf.n_estimators == 200, f"rf.n_estimators = {rf.n_estimators}, ожидалось 200"

    def test_plot_n_estimators_curve(self, student_module):
        f = get_var(student_module, 'plot_n_estimators_curve')
        check_figure(f(get_var(student_module, 'rf_curve')), 'plot_n_estimators_curve')
        check_figure(get_var(student_module, 'fig_rf'), 'fig_rf')


class TestTask4_3_GradientBoosting:
    """Задание 4.3: Градиентный бустинг"""

    def test_gradient_boosting(self, student_module, data):
        gb = get_var(student_module, 'gb')
        errors = get_var(student_module, 'gb_test_errors')
        best_n = get_var(student_module, 'gb_best_n_estimators')

        assert isinstance(gb, GradientBoostingClassifier), \
            f"gb должен быть GradientBoostingClassifier, получено {type(gb)}"
        check_is_fitted(gb)
        p = gb.get_params()
        assert math.isclose(p['learning_rate'], 0.1) and p['n_estimators'] == 200 and p['max_depth'] == 3, \
            "gb: ожидались learning_rate=0.1, n_estimators=200, max_depth=3"

        assert isinstance(errors, dict), f"gb_test_errors должен быть словарём, получено {type(errors)}"
        keys = {round(float(k), 6) for k in errors}
        assert keys == {0.1, 0.5}, f"Ключи gb_test_errors: {sorted(keys)}, ожидались 0.1 и 0.5"
        by_lr = {round(float(k), 6): np.asarray(v, dtype=float) for k, v in errors.items()}
        for lr, err in by_lr.items():
            assert err.shape == (200,), f"gb_test_errors[{lr}]: размерность {err.shape}, ожидалось (200,)"
            assert np.all((err >= 0) & (err <= 1)), f"gb_test_errors[{lr}]: значения вне [0, 1]"

        expected = np.array([1 - accuracy_score(data['y_test'], pr) for pr in gb.staged_predict(data['X_test'])])
        assert np.allclose(by_lr[0.1], expected, atol=1e-9), \
            "gb_test_errors[0.1] не совпадает с долей ошибок staged_predict модели gb на X_test"
        assert int(best_n) == int(np.argmin(by_lr[0.1])) + 1, \
            f"gb_best_n_estimators = {best_n}, а минимум ошибки при {int(np.argmin(by_lr[0.1])) + 1} деревьях"
        check_figure(get_var(student_module, 'fig_gb_staged'), 'fig_gb_staged')


class TestTask4_4_AdaHGB:
    """Задание 4.4: AdaBoost и HistGradientBoosting"""

    def test_adaboost_hgb(self, student_module):
        ada = get_var(student_module, 'ada')
        hgb = get_var(student_module, 'hgb')
        assert isinstance(ada, AdaBoostClassifier), f"ada должен быть AdaBoostClassifier, получено {type(ada)}"
        check_is_fitted(ada)
        assert ada.get_params()['n_estimators'] == 200, "ada: ожидалось n_estimators=200"
        depths = {e.get_depth() for e in ada.estimators_}
        assert max(depths) <= 1, f"Базовые деревья AdaBoost должны быть пнями (глубина 1), получено {depths}"
        assert isinstance(hgb, HistGradientBoostingClassifier), \
            f"hgb должен быть HistGradientBoostingClassifier, получено {type(hgb)}"
        check_is_fitted(hgb)


class TestTask4_5_Compare:
    """Задание 4.5: Сводное сравнение моделей"""

    def test_compare_models_function(self, student_module, data):
        f = get_var(student_module, 'compare_models')
        a = DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE)
        b = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)
        res = f({'A': a, 'B': b}, data['X_train'], data['y_train'], data['X_test'], data['y_test'])

        assert isinstance(res, pd.DataFrame), f"compare_models должна возвращать DataFrame, получено {type(res)}"
        assert set(res.index) == {'A', 'B'}, f"Строки результата: {list(res.index)}, ожидались имена моделей"
        missing = {'Accuracy', 'F1', 'ROC-AUC', 'fit_time'} - set(res.columns)
        assert not missing, f"Нет столбцов: {missing}"
        assert not hasattr(a, 'tree_') and not hasattr(b, 'tree_'), \
            "compare_models обучает переданные модели на месте — используйте clone"

        ref = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE).fit(data['X_train'], data['y_train'])
        pred = ref.predict(data['X_test'])
        expected = {'Accuracy': accuracy_score(data['y_test'], pred),
                    'F1': f1_score(data['y_test'], pred),
                    'ROC-AUC': roc_auc_score(data['y_test'], proba1(ref, data['X_test']))}
        for col, val in expected.items():
            got = float(res.loc['B', col])
            assert math.isclose(got, val, abs_tol=1e-6), f"{col} модели B = {got:.6f}, ожидалось {val:.6f}"
        assert (res['fit_time'].astype(float) >= 0).all(), "fit_time должно быть неотрицательным"

    def test_results_df(self, student_module, data):
        res = get_var(student_module, 'results_df')
        hgb = get_var(student_module, 'hgb')
        names = {'Tree', 'Bagging', 'RandomForest', 'AdaBoost', 'GradBoost', 'HistGB'}
        assert isinstance(res, pd.DataFrame), f"results_df должен быть DataFrame, получено {type(res)}"
        assert set(res.index) == names, f"Строки results_df: {sorted(res.index)}, ожидались {sorted(names)}"
        for col in ['Accuracy', 'F1', 'ROC-AUC']:
            assert col in res.columns, f"В results_df нет столбца {col}"
            assert res[col].astype(float).between(0, 1).all(), f"Значения {col} вне [0, 1]"
        assert 'fit_time' in res.columns and (res['fit_time'].astype(float) >= 0).all(), \
            "В results_df нет корректного столбца fit_time"

        auc = res['ROC-AUC'].astype(float)
        assert auc.drop('Tree').max() >= auc['Tree'], \
            "Ни один ансамбль не превзошёл одиночное дерево по ROC-AUC — проверьте обучение моделей"
        expected = roc_auc_score(data['y_test'], proba1(hgb, data['X_test']))
        assert math.isclose(auc['HistGB'], expected, abs_tol=1e-6), \
            (f"ROC-AUC HistGB в results_df {auc['HistGB']:.6f}, у модели hgb {expected:.6f}. "
             "Проверьте, что у hgb задан random_state")

        comment = get_var(student_module, 'ensembles_comment')
        assert isinstance(comment, str) and len(comment.strip()) > 100, \
            "ensembles_comment должен быть строкой длиннее 100 символов"


# ===========================================================================
# Блок 5: Бонусные задания
# ===========================================================================

class TestBonus1:
    """Бонус 5.1: Случайный лес вручную"""

    def test_rf_manual(self, student_module, data):
        model = get_bonus_var(student_module, 'rf_manual')
        cls = get_var(student_module, 'RandomForestManual')
        tree_cls = get_var(student_module, 'DecisionTreeManual')
        assert isinstance(model, cls), f"rf_manual должен быть RandomForestManual, получено {type(model)}"
        assert len(model.estimators_) == 30 and len(model.features_) == 30, \
            "Ожидалось 30 деревьев в estimators_ и 30 наборов признаков в features_"
        d = data['Xtr'].shape[1]
        k = int(np.sqrt(d))
        for cols in model.features_:
            cols = np.asarray(cols)
            assert len(cols) == k, f"Каждому дереву нужно {k} признаков (floor(sqrt({d}))), получено {len(cols)}"
            assert len(np.unique(cols)) == k and cols.max() < d, "Индексы признаков должны быть уникальны и < d"
        assert all(isinstance(t, tree_cls) for t in model.estimators_), \
            "estimators_ должны быть экземплярами DecisionTreeManual"
        differ = (len({tuple(np.sort(c)) for c in model.features_}) > 1)
        assert differ, "Все деревья обучены на одних и тех же признаках"

        proba = np.asarray(model.predict_proba(data['Xte']))
        assert proba.shape == (len(data['Xte']), 2), f"predict_proba: размерность {proba.shape}"
        assert np.allclose(proba.sum(axis=1), 1, atol=1e-9), "Сумма вероятностей по строке не равна 1"

        tree = tree_cls(max_depth=6).fit(data['Xtr'], data['ytr'])
        auc_rf = roc_auc_score(data['yte'], proba[:, 1])
        auc_tree = roc_auc_score(data['yte'], np.asarray(tree.predict_proba(data['Xte']))[:, 1])
        assert auc_rf >= auc_tree - 0.02, \
            f"ROC-AUC случайного леса {auc_rf:.4f} ниже, чем у одного дерева глубины 6 ({auc_tree:.4f})"


def _reference_gb_auc(Xtr, ytr, Xte, yte, n_estimators=100, lr=0.1, max_depth=3):
    """Эталонная реализация алгоритма из задания 5.2."""
    y = ytr.astype(float)
    p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    F, Ft = np.full(len(y), np.log(p0 / (1 - p0))), np.full(len(Xte), np.log(p0 / (1 - p0)))
    for _ in range(n_estimators):
        t = DecisionTreeRegressor(max_depth=max_depth, random_state=RANDOM_STATE).fit(Xtr, y - 1 / (1 + np.exp(-F)))
        F += lr * t.predict(Xtr)
        Ft += lr * t.predict(Xte)
    return roc_auc_score(yte, 1 / (1 + np.exp(-Ft)))


class TestBonus2:
    """Бонус 5.2: Градиентный бустинг вручную"""

    def test_gb_manual(self, student_module, data):
        model = get_bonus_var(student_module, 'gb_manual')
        cls = get_var(student_module, 'GradientBoostingManual')
        assert isinstance(model, cls), f"gb_manual должен быть GradientBoostingManual, получено {type(model)}"
        assert model.n_estimators == 100, f"n_estimators = {model.n_estimators}, ожидалось 100"

        loss = np.asarray(model.loss_history, dtype=float)
        assert loss.shape == (100,), f"loss_history: размерность {loss.shape}, ожидалось (100,)"
        assert np.all(np.diff(loss) <= 1e-9), "Функция потерь на обучении должна убывать с каждым деревом"
        p = data['ytr'].mean()
        const_loss = -(p * np.log(p) + (1 - p) * np.log(1 - p))
        assert loss[0] < const_loss, \
            f"После первого дерева потери {loss[0]:.4f} не ниже потерь константы {const_loss:.4f}"

        proba = np.asarray(model.predict_proba(data['Xte']))
        assert proba.shape == (len(data['Xte']), 2), f"predict_proba: размерность {proba.shape}"
        assert np.all((proba >= 0) & (proba <= 1)), "Вероятности вне [0, 1]"
        assert np.allclose(proba.sum(axis=1), 1, atol=1e-9), "Сумма вероятностей по строке не равна 1"

        auc = roc_auc_score(data['yte'], proba[:, 1])
        auc_ref = _reference_gb_auc(data['Xtr'], data['ytr'], data['Xte'], data['yte'])
        assert abs(auc - auc_ref) <= 0.01, \
            f"ROC-AUC {auc:.4f} отличается от реализации алгоритма из задания ({auc_ref:.4f})"
        check_figure(get_bonus_var(student_module, 'fig_gb_manual_loss'), 'fig_gb_manual_loss')


class TestBonus3:
    """Бонус 5.3: XGBoost или CatBoost"""

    def test_boost_lib(self, student_module, data):
        model = get_bonus_var(student_module, 'boost_lib_model')
        auc = get_bonus_var(student_module, 'boost_lib_auc')
        module = type(model).__module__
        assert module.startswith('xgboost') or module.startswith('catboost'), \
            f"boost_lib_model должна быть моделью XGBoost или CatBoost, получено {type(model)}"
        try:
            p = proba1(model, data['X_test'])
        except Exception:
            p = proba1(model, data['X_test'].values)
        expected = roc_auc_score(data['y_test'], p)
        assert 0 <= float(auc) <= 1, f"boost_lib_auc = {auc} вне [0, 1]"
        assert math.isclose(float(auc), expected, abs_tol=1e-6), \
            f"boost_lib_auc = {auc}, пересчёт по boost_lib_model даёт {expected:.6f}"

        res = getattr(student_module, 'results_df', None)
        if isinstance(res, pd.DataFrame) and 'Tree' in res.index:
            tree_auc = float(res.loc['Tree', 'ROC-AUC'])
        else:
            ref = DecisionTreeClassifier(random_state=RANDOM_STATE).fit(data['X_train'], data['y_train'])
            tree_auc = roc_auc_score(data['y_test'], proba1(ref, data['X_test']))
        assert float(auc) >= tree_auc, \
            f"ROC-AUC библиотечного бустинга {float(auc):.4f} ниже, чем у дерева ({tree_auc:.4f})"
