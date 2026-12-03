import pytest
import numpy as np
from sklearn.metrics import mean_absolute_percentage_error


# ===========================================================================
# Задание 0: Подготовка данных (20 баллов)
# ===========================================================================

class TestDataPreparation:
    def test_df_loaded(self, student_module):
        """df загружен и не пуст"""
        df = getattr(student_module, 'df', None)
        assert df is not None, "Переменная df не определена"
        assert len(df) > 0, "Датафрейм df пуст"

    def test_df_base_no_nan(self, student_module):
        """df_base создан, не пуст, не содержит NaN"""
        df_base = getattr(student_module, 'df_base', None)
        assert df_base is not None, "Переменная df_base не определена"
        assert len(df_base) > 0, "Датафрейм df_base пуст"
        assert not df_base.isnull().any().any(), \
            "df_base содержит NaN — необходимо обработать пропуски"

    def test_df_processed_no_nan(self, student_module):
        """df_processed создан, не пуст, не содержит NaN"""
        df_processed = getattr(student_module, 'df_processed', None)
        assert df_processed is not None, "Переменная df_processed не определена"
        assert len(df_processed) > 0, "Датафрейм df_processed пуст"
        assert not df_processed.isnull().any().any(), \
            "df_processed содержит NaN — необходимо обработать пропуски"


# ===========================================================================
# Задание 1: Линейная регрессия (sklearn) (30 баллов)
# ===========================================================================

class TestSklearnModel:
    def test_train_val_test_split(self, student_module):
        """Все переменные train/val/test определены и не пусты"""
        required = [
            'X_train_processed', 'X_val_processed', 'X_test_processed',
            'y_train_processed', 'y_val_processed', 'y_test_processed',
            'X_train_base', 'X_test_base', 'y_train_base', 'y_test_base',
        ]
        for name in required:
            val = getattr(student_module, name, None)
            assert val is not None, f"Переменная {name} не определена"
            assert len(val) > 0, f"Массив {name} пуст"

    def test_test_size(self, student_module):
        """Размер тестовой выборки соответствует варианту задания (±2%)"""
        datasets = getattr(student_module, 'datasets', None)
        dataset_id = getattr(student_module, 'dataset_id', None)
        df_processed = getattr(student_module, 'df_processed', None)
        X_test_processed = getattr(student_module, 'X_test_processed', None)

        assert datasets is not None, "Переменная datasets не определена"
        assert dataset_id is not None, "Переменная dataset_id не определена"
        assert df_processed is not None, "Переменная df_processed не определена"
        assert X_test_processed is not None, "Переменная X_test_processed не определена"

        test_pct = datasets[dataset_id][4]
        expected = int(len(df_processed) * test_pct / 100)

        assert expected * 0.98 <= len(X_test_processed) <= expected * 1.02, (
            f"Размер тестовой выборки ({len(X_test_processed)}) не соответствует "
            f"требуемым {test_pct}% (ожидается ~{expected})"
        )

    def test_baseline_predictions(self, student_module):
        """y_pred_base определён и совпадает по размеру с y_test_base"""
        y_pred_base = getattr(student_module, 'y_pred_base', None)
        y_test_base = getattr(student_module, 'y_test_base', None)

        assert y_pred_base is not None, "Переменная y_pred_base не определена"
        assert y_test_base is not None, "Переменная y_test_base не определена"
        assert len(y_pred_base) == len(y_test_base), \
            "y_pred_base и y_test_base имеют разные размеры"

    def test_model_performance(self, student_module):
        """Улучшенная модель (y_pred_processed) лучше базовой по MAPE"""
        y_pred_base = getattr(student_module, 'y_pred_base', None)
        y_test_base = getattr(student_module, 'y_test_base', None)
        y_pred_processed = getattr(student_module, 'y_pred_processed', None)
        y_test_processed = getattr(student_module, 'y_test_processed', None)

        assert y_pred_processed is not None, "Переменная y_pred_processed не определена"
        assert y_test_processed is not None, "Переменная y_test_processed не определена"

        mape_base = mean_absolute_percentage_error(y_test_base, y_pred_base)
        mape_proc = mean_absolute_percentage_error(y_test_processed, y_pred_processed)

        assert mape_proc < mape_base, (
            f"Улучшенная модель (MAPE={mape_proc:.4f}) не лучше базовой "
            f"(MAPE={mape_base:.4f}). Попробуйте улучшить предобработку или "
            f"подобрать гиперпараметры на val-выборке."
        )


# ===========================================================================
# Задание 2: Реализация SGD (15 баллов)
# ===========================================================================

class TestCustomSGD:
    def test_sgd_step(self, student_module):
        """CustomSGD обновляет параметры после вызова step()"""
        CustomSGD = getattr(student_module, 'CustomSGD', None)
        assert CustomSGD is not None, "Класс CustomSGD не определён"

        W = np.ones((2, 1))
        b = np.zeros(1)
        params = [W, b]
        sgd = CustomSGD(params, lr=0.01)

        assert hasattr(sgd, 'lr'), "CustomSGD не имеет атрибута lr"
        assert sgd.lr > 0, "Атрибут lr должен быть > 0"

        # Данные, для которых градиент гарантированно ненулевой
        x_batch = np.array([[1.0, 2.0], [3.0, 4.0]])
        y_batch = np.array([0.5, 1.5])

        w_before = params[0].copy()
        try:
            sgd.step(x_batch, y_batch)
        except Exception as e:
            pytest.fail(f"CustomSGD.step() завершился с ошибкой: {e}")

        assert not np.allclose(params[0], w_before), (
            "CustomSGD не обновил параметры после вызова step(). "
            "Убедитесь, что step() изменяет params in-place."
        )


# ===========================================================================
# Задание 3: Линейная регрессия (numpy) + МНК (15 баллов)
# ===========================================================================

class TestCustomLinearRegression:
    def test_custom_predictions(self, student_module):
        """y_pred_custom определён и MAPE не хуже базовой более чем на 10%"""
        y_pred_custom = getattr(student_module, 'y_pred_custom', None)
        y_test_processed = getattr(student_module, 'y_test_processed', None)
        y_pred_base = getattr(student_module, 'y_pred_base', None)
        y_test_base = getattr(student_module, 'y_test_base', None)

        assert y_pred_custom is not None, "Переменная y_pred_custom не определена"
        assert y_test_processed is not None, "Переменная y_test_processed не определена"

        mape_custom = mean_absolute_percentage_error(y_test_processed, y_pred_custom)
        mape_base = mean_absolute_percentage_error(y_test_base, y_pred_base)

        assert mape_custom <= mape_base * 1.1, (
            f"Кастомная модель (MAPE={mape_custom:.4f}) значительно хуже базовой "
            f"(MAPE={mape_base:.4f}). Допустимо до +10% от базовой метрики. "
            f"Проверьте реализацию SGD и корректность вычисления градиента."
        )

    def test_least_squares(self, student_module):
        """CustomLinearRegression(solver='MNK') обучает модель аналитически"""
        CustomLinearRegression = getattr(student_module, 'CustomLinearRegression', None)
        assert CustomLinearRegression is not None, \
            "Класс CustomLinearRegression не определён"

        X_train = getattr(student_module, 'X_train_processed', None)
        y_train = getattr(student_module, 'y_train_processed', None)
        X_test = getattr(student_module, 'X_test_processed', None)
        y_test = getattr(student_module, 'y_test_processed', None)
        y_pred_base = getattr(student_module, 'y_pred_base', None)
        y_test_base = getattr(student_module, 'y_test_base', None)

        assert X_train is not None, "Переменная X_train_processed не определена"

        try:
            model = CustomLinearRegression(solver='MNK')
            model.fit(X_train, y_train)
            y_pred_mnk = model.predict(X_test)
        except Exception as e:
            pytest.fail(
                f"CustomLinearRegression(solver='MNK') завершился с ошибкой: {e}. "
                f"Убедитесь, что __init__ принимает solver='MNK' и реализует "
                f"аналитическое решение w = (X^T X)^(-1) X^T y."
            )

        assert y_pred_mnk is not None, "МНК не вернул предсказания"
        assert len(y_pred_mnk) == len(y_test), \
            "Размер предсказаний МНК не совпадает с тестовой выборкой"

        mape_mnk = mean_absolute_percentage_error(y_test, y_pred_mnk)
        mape_base = mean_absolute_percentage_error(y_test_base, y_pred_base)

        assert mape_mnk <= mape_base * 1.2, (
            f"МНК модель (MAPE={mape_mnk:.4f}) значительно хуже базовой "
            f"(MAPE={mape_base:.4f})"
        )


# ===========================================================================
# Бонус *: Регуляризация Ridge и LASSO (+10 баллов)
# ===========================================================================

class TestBonusRegularization:
    def test_regularization(self, student_module):
        """Бонус *: CustomLinearRegression поддерживает Ridge и LASSO регуляризацию"""
        CustomLinearRegression = getattr(student_module, 'CustomLinearRegression', None)
        if CustomLinearRegression is None:
            pytest.skip("CustomLinearRegression не определён")

        X_train = getattr(student_module, 'X_train_processed', None)
        y_train = getattr(student_module, 'y_train_processed', None)
        X_test = getattr(student_module, 'X_test_processed', None)
        y_test = getattr(student_module, 'y_test_processed', None)
        y_pred_base = getattr(student_module, 'y_pred_base', None)
        y_test_base = getattr(student_module, 'y_test_base', None)

        if X_train is None:
            pytest.skip("Данные для обучения не определены")

        mape_base = mean_absolute_percentage_error(y_test_base, y_pred_base)

        # Ridge (L2)
        try:
            model_ridge = CustomLinearRegression(
                solver='SGD', regularization='ridge', tau=0.01
            )
            model_ridge.fit(X_train, y_train)
            y_pred_ridge = model_ridge.predict(X_test)
        except Exception as e:
            pytest.fail(
                f"CustomLinearRegression(regularization='ridge') завершился с ошибкой: {e}"
            )

        assert y_pred_ridge is not None, "Ridge не вернул предсказания"
        mape_ridge = mean_absolute_percentage_error(y_test, y_pred_ridge)
        assert mape_ridge <= mape_base * 1.3, (
            f"Ridge модель (MAPE={mape_ridge:.4f}) значительно хуже базовой "
            f"(MAPE={mape_base:.4f})"
        )

        # LASSO (L1)
        try:
            model_lasso = CustomLinearRegression(
                solver='SGD', regularization='lasso', tau=0.01
            )
            model_lasso.fit(X_train, y_train)
            y_pred_lasso = model_lasso.predict(X_test)
        except Exception as e:
            pytest.fail(
                f"CustomLinearRegression(regularization='lasso') завершился с ошибкой: {e}"
            )

        assert y_pred_lasso is not None, "LASSO не вернул предсказания"
        mape_lasso = mean_absolute_percentage_error(y_test, y_pred_lasso)
        assert mape_lasso <= mape_base * 1.3, (
            f"LASSO модель (MAPE={mape_lasso:.4f}) значительно хуже базовой "
            f"(MAPE={mape_base:.4f})"
        )


# ===========================================================================
# Бонус **: Оптимизатор Adam (+20 баллов)
# ===========================================================================

class TestBonusAdam:
    def test_adam_predictions(self, student_module):
        """Бонус **: y_pred_adam определён и MAPE разумный"""
        y_pred_adam = getattr(student_module, 'y_pred_adam', None)
        if y_pred_adam is None:
            pytest.skip(
                "Переменная y_pred_adam не определена — бонусное задание не выполнено"
            )

        y_test_processed = getattr(student_module, 'y_test_processed', None)
        y_pred_base = getattr(student_module, 'y_pred_base', None)
        y_test_base = getattr(student_module, 'y_test_base', None)

        assert y_test_processed is not None, "Переменная y_test_processed не определена"
        assert len(y_pred_adam) == len(y_test_processed), \
            "Размер y_pred_adam не совпадает с y_test_processed"

        mape_adam = mean_absolute_percentage_error(y_test_processed, y_pred_adam)
        mape_base = mean_absolute_percentage_error(y_test_base, y_pred_base)

        assert mape_adam <= mape_base * 1.2, (
            f"Adam модель (MAPE={mape_adam:.4f}) значительно хуже базовой "
            f"(MAPE={mape_base:.4f})"
        )
