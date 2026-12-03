import pytest
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.figure


# ===========================================================================
# Блок 0: Настройка варианта
# ===========================================================================

class TestTask0_Variant:
    """Задание 0: Student_ID и переменные варианта"""

    def test_student_id(self, student_module):
        assert hasattr(student_module, 'Student_ID'), \
            "Переменная Student_ID не определена"
        sid = student_module.Student_ID
        assert sid is not None, "Student_ID равен None"
        assert isinstance(sid, int), \
            f"Student_ID должен быть int, получено {type(sid)}"
        assert sid >= 1, \
            f"Student_ID должен быть >= 1, получено {sid}"

    def test_variant_vars(self, student_module):
        valid_datasets = ['bank_marketing', 'credit_default', 'htru2', 'adult', 'online_shoppers']
        valid_uci_ids = [222, 350, 372, 2, 468]

        for var in ['DATASET_NAME', 'UCI_ID', 'TARGET_COL', 'DATASET_DESC']:
            assert hasattr(student_module, var), f"Переменная {var} не определена"

        dn = student_module.DATASET_NAME
        uid = student_module.UCI_ID
        tc = student_module.TARGET_COL

        assert dn in valid_datasets, \
            f"DATASET_NAME должен быть одним из {valid_datasets}, получено '{dn}'"
        assert uid in valid_uci_ids, \
            f"UCI_ID должен быть одним из {valid_uci_ids}, получено {uid}"
        assert isinstance(tc, str) and len(tc) > 0, \
            f"TARGET_COL должен быть непустой строкой, получено {tc!r}"


# ===========================================================================
# Блок 1: Обработка данных
# ===========================================================================

class TestTask1_1_EDA:
    """Задание 1.1: Разведочный анализ данных"""

    def test_plot_eda(self, student_module):
        # --- df ---
        assert hasattr(student_module, 'df'), "Переменная df не определена"
        df = student_module.df
        assert df is not None, "df равен None"
        assert isinstance(df, pd.DataFrame), \
            f"df должен быть pd.DataFrame, получено {type(df)}"
        assert len(df) > 1000, \
            f"df слишком мал: {len(df)} строк (ожидается > 1000)"
        tc = student_module.TARGET_COL
        assert tc in df.columns, \
            f"Целевая переменная '{tc}' отсутствует в df"

        # --- функция plot_eda ---
        func = getattr(student_module, 'plot_eda', None)
        assert func is not None, "Функция plot_eda не определена"
        assert callable(func), "plot_eda должна быть вызываемой"

        try:
            fig = func(df, tc)
        except Exception as e:
            pytest.fail(f"plot_eda завершилась с ошибкой: {e}")

        assert isinstance(fig, matplotlib.figure.Figure), \
            f"plot_eda должна возвращать matplotlib.figure.Figure, получено {type(fig)}"
        # Считаем только основные оси (не colorbar-оси, которые не имеют SubplotSpec)
        main_axes = [ax for ax in fig.axes if ax.get_label() != '<colorbar>']
        assert len(main_axes) == 2, \
            f"Ожидалось ровно 2 основных подграфика, получено {len(main_axes)}"
        for i, ax in enumerate(main_axes):
            assert ax.get_title() != '', \
                f"Подграфик {i + 1} не имеет заголовка"

        # --- fig_eda ---
        assert hasattr(student_module, 'fig_eda'), "Переменная fig_eda не определена"
        assert student_module.fig_eda is not None, "fig_eda равен None"
        assert isinstance(student_module.fig_eda, matplotlib.figure.Figure), \
            "fig_eda должен быть matplotlib.figure.Figure"

        # --- eda_comment ---
        assert hasattr(student_module, 'eda_comment'), "Переменная eda_comment не определена"
        ec = student_module.eda_comment
        assert ec is not None, "eda_comment равен None"
        assert isinstance(ec, str) and len(ec) > 0, \
            "eda_comment должен быть непустой строкой"
        assert len(ec) > 50, \
            f"eda_comment слишком короткий ({len(ec)} симв.), ожидается > 50"


class TestTask1_2_BasePrep:
    """Задание 1.2: Базовая предобработка"""

    def test_df_base(self, student_module):
        assert hasattr(student_module, 'df_base'), "Переменная df_base не определена"
        df_base = student_module.df_base
        assert df_base is not None, "df_base равен None"
        assert isinstance(df_base, pd.DataFrame), \
            f"df_base должен быть pd.DataFrame, получено {type(df_base)}"
        assert len(df_base) > 0, "df_base пустой"

        nan_count = df_base.isnull().sum().sum()
        assert nan_count == 0, \
            f"df_base содержит {nan_count} NaN-значений"

        non_numeric = [c for c in df_base.columns
                       if not pd.api.types.is_numeric_dtype(df_base[c])]
        assert len(non_numeric) == 0, \
            f"В df_base есть нечисловые столбцы: {non_numeric}"

        df = student_module.df
        assert len(df_base) >= 0.5 * len(df), \
            (f"df_base слишком мал: {len(df_base)} строк "
             f"(ожидается >= 50% от исходного {len(df)})")


class TestTask1_3_AdvancedPrep:
    """Задание 1.3: Расширенная предобработка"""

    def test_df_processed(self, student_module):
        assert hasattr(student_module, 'df_processed'), \
            "Переменная df_processed не определена"
        df_processed = student_module.df_processed
        assert df_processed is not None, "df_processed равен None"
        assert isinstance(df_processed, pd.DataFrame), \
            f"df_processed должен быть pd.DataFrame, получено {type(df_processed)}"
        assert len(df_processed) > 0, "df_processed пустой"

        nan_count = df_processed.isnull().sum().sum()
        assert nan_count == 0, \
            f"df_processed содержит {nan_count} NaN-значений"

        non_numeric = [c for c in df_processed.columns
                       if not pd.api.types.is_numeric_dtype(df_processed[c])]
        assert len(non_numeric) == 0, \
            f"В df_processed есть нечисловые столбцы: {non_numeric}"

        df_base = student_module.df_base
        assert not df_processed.equals(df_base), \
            ("df_processed идентичен df_base — необходимо выполнить "
             "хотя бы один дополнительный шаг предобработки")

        assert hasattr(student_module, 'preprocessing_comment'), \
            "Переменная preprocessing_comment не определена"
        pc = student_module.preprocessing_comment
        assert pc is not None, "preprocessing_comment равен None"
        assert isinstance(pc, str) and len(pc) > 0, \
            "preprocessing_comment должен быть непустой строкой"
        assert len(pc) > 50, \
            f"preprocessing_comment слишком короткий ({len(pc)} симв.), ожидается > 50"


class TestTask1_4_Split:
    """Задание 1.4: Разделение на выборки"""

    def test_train_val_test_split(self, student_module):
        for var in ['X_train', 'X_val', 'X_test', 'y_train', 'y_val', 'y_test']:
            assert hasattr(student_module, var), f"Переменная {var} не определена"
            assert getattr(student_module, var) is not None, f"{var} равен None"

        X_train = student_module.X_train
        X_val = student_module.X_val
        X_test = student_module.X_test
        y_train = student_module.y_train
        y_val = student_module.y_val
        y_test = student_module.y_test
        df_processed = student_module.df_processed

        total = len(X_train) + len(X_val) + len(X_test)
        assert total == len(df_processed), \
            (f"Суммарный размер выборок {total} не совпадает "
             f"с размером df_processed ({len(df_processed)})")

        assert len(X_train) == len(y_train), \
            f"X_train и y_train разной длины: {len(X_train)} vs {len(y_train)}"
        assert len(X_val) == len(y_val), \
            f"X_val и y_val разной длины: {len(X_val)} vs {len(y_val)}"
        assert len(X_test) == len(y_test), \
            f"X_test и y_test разной длины: {len(X_test)} vs {len(y_test)}"

        assert len(X_train) > 0, "X_train пустой"
        assert len(X_val) > 0, "X_val пустой"
        assert len(X_test) > 0, "X_test пустой"

        # Стратификация: доля класса 1 в каждой части близка к общей
        y_all = pd.concat([y_train, y_val, y_test])
        y_mean = float(y_all.mean())
        assert abs(float(y_train.mean()) - y_mean) < 0.05, \
            (f"Доля позитивного класса в y_train ({y_train.mean():.3f}) "
             f"сильно отличается от общей ({y_mean:.3f}), "
             f"используйте stratify=y при разделении")
        assert abs(float(y_test.mean()) - y_mean) < 0.05, \
            (f"Доля позитивного класса в y_test ({y_test.mean():.3f}) "
             f"сильно отличается от общей ({y_mean:.3f}), "
             f"используйте stratify=y при разделении")

        # Нет пересечения индексов train/test
        if hasattr(X_train, 'index') and hasattr(X_test, 'index'):
            overlap = len(set(X_train.index) & set(X_test.index))
            assert overlap == 0, \
                f"X_train и X_test пересекаются по {overlap} индексам"


# ===========================================================================
# Блок 2: Ручная реализация метрик
# ===========================================================================

class TestTask2_1_ClassificationMetrics:
    """Задание 2.1: accuracy, precision, recall, f1 — ручная реализация"""

    Y_TRUE_STD = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    Y_PRED_STD = np.array([1, 0, 0, 1, 0, 1, 1, 0])
    Y_TRUE_ZEROS = np.array([0, 0, 0, 0])
    Y_PRED_ZEROS = np.array([0, 0, 0, 0])
    Y_TRUE_CORRECT = np.array([1, 0, 1, 0])
    Y_PRED_CORRECT = np.array([1, 0, 1, 0])

    def test_accuracy_manual(self, student_module):
        func = getattr(student_module, 'accuracy_manual', None)
        assert func is not None, "Функция accuracy_manual не определена"
        assert callable(func), "accuracy_manual должна быть вызываемой"

        result = func(self.Y_TRUE_STD, self.Y_PRED_STD)
        assert isinstance(result, (float, np.floating)), \
            f"accuracy_manual должна возвращать float, получено {type(result)}"
        assert abs(result - 0.75) < 1e-6, \
            f"accuracy_manual на стандартном примере: ожидалось 0.75, получено {result}"
        assert 0.0 <= result <= 1.0, \
            f"accuracy_manual должна возвращать значение в [0, 1], получено {result}"

        result_all = func(self.Y_TRUE_CORRECT, self.Y_PRED_CORRECT)
        assert abs(result_all - 1.0) < 1e-6, \
            f"accuracy_manual на полностью верных предсказаниях: ожидалось 1.0, получено {result_all}"

    def test_precision_manual(self, student_module):
        func = getattr(student_module, 'precision_manual', None)
        assert func is not None, "Функция precision_manual не определена"

        result = func(self.Y_TRUE_STD, self.Y_PRED_STD)
        assert isinstance(result, (float, np.floating)), \
            f"precision_manual должна возвращать float, получено {type(result)}"
        assert abs(result - 0.75) < 1e-6, \
            f"precision_manual на стандартном примере: ожидалось 0.75, получено {result}"

        try:
            result_zero = func(self.Y_TRUE_ZEROS, self.Y_PRED_ZEROS)
        except ZeroDivisionError:
            pytest.fail("precision_manual бросает ZeroDivisionError при TP+FP=0 — верните 0.0")
        assert result_zero == 0.0, \
            f"precision_manual при TP+FP=0 должна возвращать 0.0, получено {result_zero}"

    def test_recall_manual(self, student_module):
        func = getattr(student_module, 'recall_manual', None)
        assert func is not None, "Функция recall_manual не определена"

        result = func(self.Y_TRUE_STD, self.Y_PRED_STD)
        assert isinstance(result, (float, np.floating)), \
            f"recall_manual должна возвращать float, получено {type(result)}"
        assert abs(result - 0.75) < 1e-6, \
            f"recall_manual на стандартном примере: ожидалось 0.75, получено {result}"

        try:
            result_zero = func(self.Y_TRUE_ZEROS, self.Y_PRED_ZEROS)
        except ZeroDivisionError:
            pytest.fail("recall_manual бросает ZeroDivisionError при TP+FN=0 — верните 0.0")
        assert result_zero == 0.0, \
            f"recall_manual при TP+FN=0 должна возвращать 0.0, получено {result_zero}"

    def test_f1_manual(self, student_module):
        func = getattr(student_module, 'f1_manual', None)
        assert func is not None, "Функция f1_manual не определена"

        result = func(self.Y_TRUE_STD, self.Y_PRED_STD)
        assert isinstance(result, (float, np.floating)), \
            f"f1_manual должна возвращать float, получено {type(result)}"
        assert abs(result - 0.75) < 1e-6, \
            f"f1_manual на стандартном примере: ожидалось 0.75, получено {result}"

        try:
            result_zero = func(self.Y_TRUE_ZEROS, self.Y_PRED_ZEROS)
        except ZeroDivisionError:
            pytest.fail("f1_manual бросает ZeroDivisionError при P+R=0 — верните 0.0")
        assert result_zero == 0.0, \
            f"f1_manual при P+R=0 должна возвращать 0.0, получено {result_zero}"

    def test_confusion_matrix_manual(self, student_module):
        func = getattr(student_module, 'confusion_matrix_manual', None)
        assert func is not None, "Функция confusion_matrix_manual не определена"
        assert callable(func), "confusion_matrix_manual должна быть вызываемой"

        try:
            result = func(self.Y_TRUE_STD, self.Y_PRED_STD)
        except Exception as e:
            pytest.fail(f"confusion_matrix_manual завершилась с ошибкой: {e}")

        assert isinstance(result, tuple), \
            f"confusion_matrix_manual должна возвращать tuple, получено {type(result)}"
        assert len(result) == 4, \
            f"Ожидался кортеж из 4 элементов (TP, FP, FN, TN), получено {len(result)}"

        for i, val in enumerate(result):
            assert isinstance(val, (int, np.integer)), \
                f"Элемент {i} должен быть int, получено {type(val)}"
            assert val >= 0, \
                f"Элемент {i} должен быть неотрицательным, получено {val}"

        assert result == (3, 1, 1, 3), \
            (f"confusion_matrix_manual на стандартном примере: "
             f"ожидалось (3, 1, 1, 3), получено {result}")

        assert sum(result) == len(self.Y_TRUE_STD), \
            (f"Сумма элементов матрицы {sum(result)} "
             f"должна равняться числу объектов {len(self.Y_TRUE_STD)}")


class TestTask2_2_PRCurve:
    """Задание 2.2: PR-кривая вручную"""

    Y_TRUE = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0])
    Y_SCORE = np.array([0.9, 0.1, 0.8, 0.7, 0.3, 0.2, 0.6, 0.4, 0.85, 0.15])

    def test_precision_recall_curve_manual(self, student_module):
        func = getattr(student_module, 'precision_recall_curve_manual', None)
        assert func is not None, "Функция precision_recall_curve_manual не определена"
        assert callable(func), "precision_recall_curve_manual должна быть вызываемой"

        try:
            result = func(self.Y_TRUE, self.Y_SCORE)
        except Exception as e:
            pytest.fail(f"precision_recall_curve_manual завершилась с ошибкой: {e}")

        assert isinstance(result, tuple), \
            f"Ожидался tuple, получено {type(result)}"
        assert len(result) == 3, \
            f"Ожидался кортеж из 3 элементов, получено {len(result)}"

        precision, recall, thresholds = result

        for name, arr in [('precision', precision), ('recall', recall), ('thresholds', thresholds)]:
            assert isinstance(arr, np.ndarray), \
                f"{name} должен быть np.ndarray, получено {type(arr)}"

        assert len(precision) == len(recall), \
            f"precision и recall разной длины: {len(precision)} vs {len(recall)}"
        assert len(thresholds) >= 1, "thresholds пустой"

        assert (precision >= 0).all() and (precision <= 1).all(), \
            "Значения precision должны быть в [0, 1]"
        assert (recall >= 0).all() and (recall <= 1).all(), \
            "Значения recall должны быть в [0, 1]"

        # Сравнение с sklearn через интерполяцию по общей сетке recall
        from sklearn.metrics import precision_recall_curve
        sk_precision, sk_recall, _ = precision_recall_curve(self.Y_TRUE, self.Y_SCORE)

        sort_idx = np.argsort(recall)
        recall_sorted = recall[sort_idx]
        precision_sorted = precision[sort_idx]

        sk_sort_idx = np.argsort(sk_recall)
        sk_recall_sorted = sk_recall[sk_sort_idx]
        sk_precision_sorted = sk_precision[sk_sort_idx]

        common_recalls = np.linspace(0.2, 0.8, 7)
        student_interp = np.interp(common_recalls, recall_sorted, precision_sorted)
        sk_interp = np.interp(common_recalls, sk_recall_sorted, sk_precision_sorted)

        max_diff = np.abs(student_interp - sk_interp).max()
        assert max_diff < 0.05, \
            (f"PR-кривая значительно отличается от sklearn: "
             f"максимальное расхождение precision = {max_diff:.3f} (ожидается < 0.05)")


class TestTask2_3_ROC:
    """Задание 2.3: ROC-кривая и AUC вручную"""

    Y_TRUE = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0])
    Y_SCORE = np.array([0.9, 0.1, 0.8, 0.7, 0.3, 0.2, 0.6, 0.4, 0.85, 0.15])

    def test_roc_curve_manual(self, student_module):
        func = getattr(student_module, 'roc_curve_manual', None)
        assert func is not None, "Функция roc_curve_manual не определена"
        assert callable(func), "roc_curve_manual должна быть вызываемой"

        try:
            result = func(self.Y_TRUE, self.Y_SCORE)
        except Exception as e:
            pytest.fail(f"roc_curve_manual завершилась с ошибкой: {e}")

        assert isinstance(result, tuple) and len(result) == 3, \
            f"roc_curve_manual должна возвращать кортеж из 3 элементов, получено {type(result)}"

        fpr, tpr, thresholds = result
        for name, arr in [('fpr', fpr), ('tpr', tpr), ('thresholds', thresholds)]:
            assert isinstance(arr, np.ndarray), \
                f"{name} должен быть np.ndarray, получено {type(arr)}"

        assert len(fpr) == len(tpr), \
            f"fpr и tpr разной длины: {len(fpr)} vs {len(tpr)}"

        assert abs(fpr[0]) < 1e-9 and abs(tpr[0]) < 1e-9, \
            f"ROC-кривая должна начинаться в (0, 0), получено ({fpr[0]:.4f}, {tpr[0]:.4f})"
        assert abs(fpr[-1] - 1.0) < 1e-9 and abs(tpr[-1] - 1.0) < 1e-9, \
            f"ROC-кривая должна заканчиваться в (1, 1), получено ({fpr[-1]:.4f}, {tpr[-1]:.4f})"

        assert (fpr >= 0).all() and (fpr <= 1).all(), \
            "fpr должен содержать значения в [0, 1]"
        assert (tpr >= 0).all() and (tpr <= 1).all(), \
            "tpr должен содержать значения в [0, 1]"

    def test_roc_auc_manual(self, student_module):
        roc_func = getattr(student_module, 'roc_curve_manual', None)
        auc_func = getattr(student_module, 'roc_auc_manual', None)
        assert auc_func is not None, "Функция roc_auc_manual не определена"
        assert callable(auc_func), "roc_auc_manual должна быть вызываемой"

        if roc_func is None:
            pytest.skip("roc_curve_manual не определена — пропускаем тест AUC")

        fpr, tpr, _ = roc_func(self.Y_TRUE, self.Y_SCORE)

        try:
            auc_val = auc_func(fpr, tpr)
        except Exception as e:
            pytest.fail(f"roc_auc_manual завершилась с ошибкой: {e}")

        assert isinstance(auc_val, (float, np.floating)), \
            f"roc_auc_manual должна возвращать float, получено {type(auc_val)}"
        assert 0.0 <= auc_val <= 1.0, \
            f"AUC должен быть в [0, 1], получено {auc_val}"
        assert abs(auc_val - 0.96) < 0.05, \
            f"AUC на тестовых данных: ожидалось ~0.96, получено {auc_val:.4f}"


# ===========================================================================
# Блок 3: Классификация
# ===========================================================================

class TestTask3_1_LogRegBaseline:
    """Задание 3.1: Бейзлайн — логистическая регрессия"""

    def test_logreg_baseline(self, student_module):
        from sklearn.linear_model import LogisticRegression
        from sklearn.utils.validation import check_is_fitted

        assert hasattr(student_module, 'logreg'), "Переменная logreg не определена"
        logreg = student_module.logreg
        assert logreg is not None, "logreg равен None"
        assert isinstance(logreg, LogisticRegression), \
            f"logreg должен быть LogisticRegression, получено {type(logreg)}"

        try:
            check_is_fitted(logreg)
        except Exception:
            pytest.fail("logreg не обучена (check_is_fitted failed)")

        assert logreg.random_state == 42, \
            f"logreg.random_state должен быть 42, получено {logreg.random_state}"
        assert logreg.max_iter >= 100, \
            f"logreg.max_iter должен быть >= 100, получено {logreg.max_iter}"

        assert hasattr(student_module, 'y_score_logreg'), \
            "Переменная y_score_logreg не определена"
        y_score = student_module.y_score_logreg
        assert y_score is not None, "y_score_logreg равен None"
        assert isinstance(y_score, np.ndarray), \
            f"y_score_logreg должен быть np.ndarray, получено {type(y_score)}"
        assert y_score.ndim == 1, \
            f"y_score_logreg должен быть одномерным, получено ndim={y_score.ndim}"
        assert len(y_score) == len(student_module.X_test), \
            (f"Длина y_score_logreg ({len(y_score)}) не совпадает "
             f"с len(X_test) ({len(student_module.X_test)})")
        assert (y_score >= 0).all() and (y_score <= 1).all(), \
            "y_score_logreg должен содержать вероятности в [0, 1]"


class TestTask3_2_KNN:
    """Задание 3.2: KNN"""

    def test_knn(self, student_module):
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.utils.validation import check_is_fitted

        assert hasattr(student_module, 'knn'), "Переменная knn не определена"
        knn = student_module.knn
        assert knn is not None, "knn равен None"
        assert isinstance(knn, KNeighborsClassifier), \
            f"knn должен быть KNeighborsClassifier, получено {type(knn)}"

        try:
            check_is_fitted(knn)
        except Exception:
            pytest.fail("knn не обучен (check_is_fitted failed)")

        assert hasattr(student_module, 'best_k'), "Переменная best_k не определена"
        best_k = student_module.best_k
        assert isinstance(best_k, int), \
            f"best_k должен быть int, получено {type(best_k)}"
        assert 1 <= best_k <= 21, \
            f"best_k должен быть в диапазоне [1, 21], получено {best_k}"
        assert best_k % 2 == 1, \
            f"best_k должен быть нечётным, получено {best_k}"
        assert knn.n_neighbors == best_k, \
            f"knn.n_neighbors={knn.n_neighbors} не совпадает с best_k={best_k}"

        assert hasattr(student_module, 'y_score_knn'), \
            "Переменная y_score_knn не определена"
        y_score = student_module.y_score_knn
        assert isinstance(y_score, np.ndarray) and y_score.ndim == 1, \
            "y_score_knn должен быть одномерным np.ndarray"
        assert len(y_score) == len(student_module.X_test), \
            (f"Длина y_score_knn ({len(y_score)}) не совпадает "
             f"с len(X_test) ({len(student_module.X_test)})")
        assert (y_score >= 0).all() and (y_score <= 1).all(), \
            "y_score_knn должен содержать вероятности в [0, 1]"


class TestTask3_3_GNB:
    """Задание 3.3: Наивный байесовский классификатор"""

    def test_gnb(self, student_module):
        from sklearn.naive_bayes import GaussianNB
        from sklearn.utils.validation import check_is_fitted

        assert hasattr(student_module, 'gnb'), "Переменная gnb не определена"
        gnb = student_module.gnb
        assert gnb is not None, "gnb равен None"
        assert isinstance(gnb, GaussianNB), \
            f"gnb должен быть GaussianNB, получено {type(gnb)}"

        try:
            check_is_fitted(gnb)
        except Exception:
            pytest.fail("gnb не обучен (check_is_fitted failed)")

        assert hasattr(student_module, 'y_score_gnb'), \
            "Переменная y_score_gnb не определена"
        y_score = student_module.y_score_gnb
        assert isinstance(y_score, np.ndarray) and y_score.ndim == 1, \
            "y_score_gnb должен быть одномерным np.ndarray"
        assert len(y_score) == len(student_module.X_test), \
            (f"Длина y_score_gnb ({len(y_score)}) не совпадает "
             f"с len(X_test) ({len(student_module.X_test)})")
        assert (y_score >= 0).all() and (y_score <= 1).all(), \
            "y_score_gnb должен содержать вероятности в [0, 1]"


class TestTask3_4_SVM:
    """Задание 3.4: Метод опорных векторов"""

    def test_svm(self, student_module):
        from sklearn.svm import SVC
        from sklearn.utils.validation import check_is_fitted

        assert hasattr(student_module, 'svm'), "Переменная svm не определена"
        svm = student_module.svm
        assert svm is not None, "svm равен None"
        assert isinstance(svm, SVC), \
            f"svm должен быть SVC, получено {type(svm)}"

        try:
            check_is_fitted(svm)
        except Exception:
            pytest.fail("svm не обучен (check_is_fitted failed)")

        assert svm.probability is True, \
            "svm.probability должен быть True"

        assert hasattr(student_module, 'best_C'), "Переменная best_C не определена"
        best_C = student_module.best_C
        assert isinstance(best_C, (float, int)), \
            f"best_C должен быть float или int, получено {type(best_C)}"
        assert best_C > 0, \
            f"best_C должен быть положительным, получено {best_C}"
        assert best_C in [0.01, 0.1, 1, 10, 100], \
            f"best_C должен быть из сетки [0.01, 0.1, 1, 10, 100], получено {best_C}"
        assert svm.C == best_C, \
            f"svm.C={svm.C} не совпадает с best_C={best_C}"

        assert hasattr(student_module, 'y_score_svm'), \
            "Переменная y_score_svm не определена"
        y_score = student_module.y_score_svm
        assert isinstance(y_score, np.ndarray) and y_score.ndim == 1, \
            "y_score_svm должен быть одномерным np.ndarray"
        assert len(y_score) == len(student_module.X_test), \
            (f"Длина y_score_svm ({len(y_score)}) не совпадает "
             f"с len(X_test) ({len(student_module.X_test)})")
        assert (y_score >= 0).all() and (y_score <= 1).all(), \
            "y_score_svm должен содержать вероятности в [0, 1]"


class TestTask3_5_RocPrViz:
    """Задание 3.5: Визуализация ROC и PR кривых"""

    def test_plot_roc_pr(self, student_module):
        func = getattr(student_module, 'plot_roc_pr', None)
        assert func is not None, "Функция plot_roc_pr не определена"
        assert callable(func), "plot_roc_pr должна быть вызываемой"

        for var in ['y_score_logreg', 'y_score_knn', 'y_score_gnb', 'y_score_svm']:
            if not hasattr(student_module, var) or getattr(student_module, var) is None:
                pytest.skip(f"{var} не определён — задание 3.5 требует все 4 y_score_*")

        scores_dict = {
            'LogReg':     student_module.y_score_logreg,
            'KNN':        student_module.y_score_knn,
            'GaussianNB': student_module.y_score_gnb,
            'SVM':        student_module.y_score_svm,
        }

        try:
            fig = func(scores_dict, student_module.y_test)
        except Exception as e:
            pytest.fail(f"plot_roc_pr завершилась с ошибкой: {e}")

        assert isinstance(fig, matplotlib.figure.Figure), \
            f"plot_roc_pr должна возвращать matplotlib.figure.Figure, получено {type(fig)}"
        main_axes = [ax for ax in fig.axes if ax.get_label() != '<colorbar>']
        assert len(main_axes) == 2, \
            f"Ожидалось ровно 2 основных подграфика, получено {len(main_axes)}"
        for i, ax in enumerate(main_axes):
            assert ax.get_title() != '', \
                f"Подграфик {i + 1} не имеет заголовка"
            assert ax.get_legend() is not None, \
                f"Подграфик {i + 1} не имеет легенды"

        assert hasattr(student_module, 'fig_roc_pr'), "Переменная fig_roc_pr не определена"
        assert student_module.fig_roc_pr is not None, "fig_roc_pr равен None"
        assert isinstance(student_module.fig_roc_pr, matplotlib.figure.Figure), \
            "fig_roc_pr должен быть matplotlib.figure.Figure"

        assert hasattr(student_module, 'roc_pr_comment'), \
            "Переменная roc_pr_comment не определена"
        rc = student_module.roc_pr_comment
        assert rc is not None, "roc_pr_comment равен None"
        assert isinstance(rc, str) and len(rc) > 50, \
            (f"roc_pr_comment должен быть строкой длиной > 50 симв., "
             f"получено {len(rc) if isinstance(rc, str) else 0}")


class TestTask3_6_CompareModels:
    """Задание 3.6: Подбор порога и сводная таблица"""

    EXPECTED_MODELS = {'LogReg', 'KNN', 'GaussianNB', 'SVM'}
    EXPECTED_COLS = {'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'}

    def test_compare_models(self, student_module):
        func = getattr(student_module, 'compare_models', None)
        assert func is not None, "Функция compare_models не определена"
        assert callable(func), "compare_models должна быть вызываемой"

        # --- thresholds ---
        assert hasattr(student_module, 'thresholds'), "Переменная thresholds не определена"
        thresholds = student_module.thresholds
        assert thresholds is not None, "thresholds равен None"
        assert isinstance(thresholds, dict), \
            f"thresholds должен быть dict, получено {type(thresholds)}"
        assert set(thresholds.keys()) == self.EXPECTED_MODELS, \
            (f"thresholds должен содержать ключи {self.EXPECTED_MODELS}, "
             f"получено {set(thresholds.keys())}")
        for name, val in thresholds.items():
            assert 0 < val < 1, \
                f"Порог '{name}' должен быть в (0, 1), получено {val}"

        # --- results_df ---
        assert hasattr(student_module, 'results_df'), "Переменная results_df не определена"
        results_df = student_module.results_df
        assert results_df is not None, "results_df равен None"
        assert isinstance(results_df, pd.DataFrame), \
            f"results_df должен быть pd.DataFrame, получено {type(results_df)}"
        assert results_df.shape == (4, 5), \
            f"results_df должен иметь форму (4, 5), получено {results_df.shape}"
        assert set(results_df.columns) == self.EXPECTED_COLS, \
            (f"Столбцы results_df должны быть {self.EXPECTED_COLS}, "
             f"получено {set(results_df.columns)}")
        assert set(results_df.index) == self.EXPECTED_MODELS, \
            (f"Индексы results_df должны быть {self.EXPECTED_MODELS}, "
             f"получено {set(results_df.index)}")
        assert results_df.values.min() >= 0 and results_df.values.max() <= 1, \
            "Все значения в results_df должны быть в [0, 1]"

        # --- вызов compare_models на тестовых данных ---
        for var in ['y_score_logreg', 'y_score_knn', 'y_score_gnb', 'y_score_svm']:
            if not hasattr(student_module, var) or getattr(student_module, var) is None:
                pytest.skip(f"{var} не определён — пропускаем вызов compare_models")

        models_dict = {
            'LogReg':     student_module.y_score_logreg,
            'KNN':        student_module.y_score_knn,
            'GaussianNB': student_module.y_score_gnb,
            'SVM':        student_module.y_score_svm,
        }

        try:
            df_result = func(models_dict, student_module.y_test, thresholds)
        except Exception as e:
            pytest.fail(f"compare_models завершилась с ошибкой: {e}")

        assert isinstance(df_result, pd.DataFrame), \
            f"compare_models должна возвращать pd.DataFrame, получено {type(df_result)}"
        assert len(df_result) == 4, \
            f"compare_models должна вернуть 4 строки (по числу моделей), получено {len(df_result)}"
        assert set(df_result.columns) == self.EXPECTED_COLS, \
            f"Столбцы результата compare_models должны быть {self.EXPECTED_COLS}"

    def test_plot_confusion_matrices(self, student_module):
        func = getattr(student_module, 'plot_confusion_matrices', None)
        assert func is not None, "Функция plot_confusion_matrices не определена"
        assert callable(func), "plot_confusion_matrices должна быть вызываемой"

        for var in ['y_score_logreg', 'y_score_knn', 'y_score_gnb', 'y_score_svm']:
            if not hasattr(student_module, var) or getattr(student_module, var) is None:
                pytest.skip(f"{var} не определён — пропускаем вызов plot_confusion_matrices")

        assert hasattr(student_module, 'thresholds') and student_module.thresholds is not None, \
            "thresholds не определён — plot_confusion_matrices требует подобранные пороги"

        models_dict = {
            'LogReg':     student_module.y_score_logreg,
            'KNN':        student_module.y_score_knn,
            'GaussianNB': student_module.y_score_gnb,
            'SVM':        student_module.y_score_svm,
        }

        # Если confusion_matrix_manual не реализована — ожидаем NotImplementedError (не skip)
        try:
            fig = func(models_dict, student_module.y_test, student_module.thresholds)
        except NotImplementedError:
            raise
        except Exception as e:
            pytest.fail(f"plot_confusion_matrices завершилась с ошибкой: {e}")

        assert isinstance(fig, matplotlib.figure.Figure), \
            f"plot_confusion_matrices должна возвращать Figure, получено {type(fig)}"

        main_axes = [ax for ax in fig.axes if ax.get_label() != '<colorbar>']
        assert len(main_axes) == 4, \
            f"Ожидалось 4 подграфика (по одному на модель), получено {len(main_axes)}"
        for i, ax in enumerate(main_axes):
            assert ax.get_title() != '', \
                f"Подграфик {i + 1} не имеет заголовка"

        # --- fig_confusion ---
        assert hasattr(student_module, 'fig_confusion'), \
            "Переменная fig_confusion не определена"
        assert student_module.fig_confusion is not None, "fig_confusion равен None"
        assert isinstance(student_module.fig_confusion, matplotlib.figure.Figure), \
            "fig_confusion должен быть matplotlib.figure.Figure"


# ===========================================================================
# Блок 4: Бонусные задания
# ===========================================================================

class TestBonus1_ClassBalance:
    """[Бонус 4.1] Работа с дисбалансом классов"""

    def test_class_balance(self, student_module):
        if not hasattr(student_module, 'logreg_balanced') \
                or student_module.logreg_balanced is None:
            pytest.skip("Бонусное задание 4.1 не выполнено")

        from sklearn.linear_model import LogisticRegression
        from sklearn.utils.validation import check_is_fitted

        logreg_bal = student_module.logreg_balanced
        assert isinstance(logreg_bal, LogisticRegression), \
            f"logreg_balanced должен быть LogisticRegression, получено {type(logreg_bal)}"
        try:
            check_is_fitted(logreg_bal)
        except Exception:
            pytest.fail("logreg_balanced не обучен (check_is_fitted failed)")

        assert hasattr(student_module, 'y_score_logreg_balanced'), \
            "Переменная y_score_logreg_balanced не определена"
        y_score_bal = student_module.y_score_logreg_balanced
        assert isinstance(y_score_bal, np.ndarray) and y_score_bal.ndim == 1, \
            "y_score_logreg_balanced должен быть одномерным np.ndarray"
        assert len(y_score_bal) == len(student_module.X_test), \
            (f"Длина y_score_logreg_balanced ({len(y_score_bal)}) не совпадает "
             f"с len(X_test) ({len(student_module.X_test)})")
        assert (y_score_bal >= 0).all() and (y_score_bal <= 1).all(), \
            "y_score_logreg_balanced должен содержать вероятности в [0, 1]"

        assert hasattr(student_module, 'fig_balance'), \
            "Переменная fig_balance не определена"
        fig_balance = student_module.fig_balance
        assert isinstance(fig_balance, matplotlib.figure.Figure), \
            f"fig_balance должен быть matplotlib.figure.Figure, получено {type(fig_balance)}"
        main_axes_bal = [ax for ax in fig_balance.axes if ax.get_label() != '<colorbar>']
        assert len(main_axes_bal) == 2, \
            f"fig_balance должна содержать 2 основных подграфика, получено {len(main_axes_bal)}"

        assert hasattr(student_module, 'balance_comment'), \
            "Переменная balance_comment не определена"
        bc = student_module.balance_comment
        assert isinstance(bc, str) and len(bc) > 50, \
            (f"balance_comment должен быть строкой длиной > 50 симв., "
             f"получено {len(bc) if isinstance(bc, str) else 0}")

        # Проверяем plot_class_distribution
        func = getattr(student_module, 'plot_class_distribution', None)
        assert func is not None, "Функция plot_class_distribution не определена"
        y_before = np.array([0, 0, 0, 0, 0, 1, 1])
        y_after = np.array([0, 0, 0, 1, 1, 1, 1])
        try:
            fig = func(y_before, y_after)
        except Exception as e:
            pytest.fail(f"plot_class_distribution завершилась с ошибкой: {e}")
        assert isinstance(fig, matplotlib.figure.Figure), \
            f"plot_class_distribution должна возвращать Figure, получено {type(fig)}"
        main_axes_cd = [ax for ax in fig.axes if ax.get_label() != '<colorbar>']
        assert len(main_axes_cd) == 2, \
            f"plot_class_distribution должна содержать 2 основных подграфика, получено {len(main_axes_cd)}"


class TestBonus2_ManualLogReg:
    """[Бонус 4.2] Логистическая регрессия с нуля"""

    def test_logreg_manual(self, student_module):
        if not hasattr(student_module, 'LogisticRegressionManual'):
            pytest.skip("Бонусное задание 4.2 не выполнено")

        LRM = student_module.LogisticRegressionManual
        model = LRM()
        if not callable(getattr(model, 'fit', None)):
            pytest.skip("LogisticRegressionManual не имеет метода fit")

        np.random.seed(42)
        X_demo = np.random.randn(200, 5)
        y_demo = (X_demo[:, 0] + X_demo[:, 1] > 0).astype(int)

        try:
            result = model.fit(X_demo, y_demo, lr=0.1, n_epochs=200, tau=0.01)
        except Exception as e:
            pytest.fail(f"LogisticRegressionManual.fit завершился с ошибкой: {e}")

        assert result is model, "fit() должен возвращать self"

        assert isinstance(model.theta, np.ndarray), \
            f"theta должен быть np.ndarray, получено {type(model.theta)}"
        assert model.theta.shape == (5,), \
            f"theta должен иметь форму (5,), получено {model.theta.shape}"

        assert isinstance(model.theta_0, (float, np.floating)), \
            f"theta_0 должен быть float, получено {type(model.theta_0)}"

        assert isinstance(model.loss_history, np.ndarray), \
            "loss_history должен быть np.ndarray"
        assert model.loss_history.shape == (200,), \
            f"loss_history должен иметь форму (200,), получено {model.loss_history.shape}"
        assert model.loss_history[-1] <= model.loss_history[0], \
            (f"loss_history должен убывать: "
             f"loss[-1]={model.loss_history[-1]:.4f} > loss[0]={model.loss_history[0]:.4f}")

        assert callable(getattr(model, 'predict_proba', None)), \
            "LogisticRegressionManual не имеет метода predict_proba"

        try:
            proba = model.predict_proba(X_demo)
        except Exception as e:
            pytest.fail(f"predict_proba завершилась с ошибкой: {e}")

        assert isinstance(proba, np.ndarray), \
            f"predict_proba должна возвращать np.ndarray, получено {type(proba)}"
        assert proba.shape == (200, 2), \
            f"predict_proba должна возвращать форму (200, 2), получено {proba.shape}"
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6), \
            "Сумма вероятностей по строкам должна равняться 1.0"
        assert (proba >= 0).all() and (proba <= 1).all(), \
            "Вероятности должны быть в [0, 1]"

        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_demo, proba[:, 1])
        assert auc >= 0.6, \
            f"ROC-AUC ручной реализации должен быть >= 0.6, получено {auc:.4f}"

        # plot_loss_curve
        func = getattr(student_module, 'plot_loss_curve', None)
        assert func is not None, "Функция plot_loss_curve не определена"
        try:
            fig = func(model.loss_history)
        except Exception as e:
            pytest.fail(f"plot_loss_curve завершилась с ошибкой: {e}")
        assert isinstance(fig, matplotlib.figure.Figure), \
            f"plot_loss_curve должна возвращать Figure, получено {type(fig)}"
        assert len(fig.axes) >= 1, "plot_loss_curve должна содержать хотя бы один подграфик"
        assert fig.axes[0].get_title() != '', \
            "График потерь должен иметь заголовок"

        # Переменные верхнего уровня
        for var_name in ('theta', 'theta_0', 'loss_history'):
            assert hasattr(student_module, var_name), \
                f"Переменная {var_name} не определена на верхнем уровне ноутбука"
            assert getattr(student_module, var_name) is not None, \
                f"{var_name} равен None на верхнем уровне ноутбука"

        assert hasattr(student_module, 'fig_loss'), "Переменная fig_loss не определена"
        assert student_module.fig_loss is not None, "fig_loss равен None"
        assert isinstance(student_module.fig_loss, matplotlib.figure.Figure), \
            "fig_loss должен быть matplotlib.figure.Figure"
