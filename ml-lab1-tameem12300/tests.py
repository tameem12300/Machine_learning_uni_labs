"""
AUTOTESTS — Лабораторная работа №1 (EDA)
"""

import pytest
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.figure

from conftest import DATASET_COLUMNS, import_student_notebook

exercises = import_student_notebook()


# ---------------------------------------------------------------------------
# Задание 1. Загрузка и осмотр данных
# ---------------------------------------------------------------------------

class TestDatasetLoading:
    """Задание 1: загрузка датасета и первичный осмотр"""

    def test_student_id_set(self):
        """Student_ID задан и является положительным целым числом"""
        assert hasattr(exercises, 'Student_ID'), "Переменная Student_ID не найдена"
        assert exercises.Student_ID is not None, "Student_ID не должен быть None"
        assert isinstance(exercises.Student_ID, int), "Student_ID должен быть целым числом (int)"
        assert exercises.Student_ID > 0, "Student_ID должен быть положительным"

    def test_dataset_id_calculated(self):
        """dataset_id вычислен корректно"""
        assert hasattr(exercises, 'dataset_id'), "Переменная dataset_id не найдена"
        assert exercises.dataset_id is not None, "dataset_id не должен быть None"
        assert isinstance(exercises.dataset_id, int), "dataset_id должен быть целым числом"
        assert 0 <= exercises.dataset_id < 8, "dataset_id должен быть в диапазоне [0, 7]"
        assert exercises.dataset_id == (exercises.Student_ID - 1) % 8, \
            "dataset_id должен равняться (Student_ID - 1) % 8"

    def test_dataframe_loaded(self):
        """df загружен, непустой"""
        assert hasattr(exercises, 'df'), "Переменная df не найдена"
        assert isinstance(exercises.df, pd.DataFrame), "df должен быть pandas.DataFrame"
        assert not exercises.df.empty, "DataFrame df не должен быть пустым"
        assert len(exercises.df) > 0, "df должен содержать строки"
        assert len(exercises.df.columns) > 0, "df должен содержать столбцы"

    def test_columns_lowercase(self):
        """Все названия столбцов приведены к нижнему регистру и соответствуют датасету варианта"""
        assert hasattr(exercises, 'columns'), "Переменная columns не найдена"
        assert exercises.columns is not None, "columns не должен быть None"
        assert isinstance(exercises.columns, list), "columns должен быть списком"
        for col in exercises.columns:
            assert col == col.lower(), \
                f"Столбец '{col}' не в нижнем регистре — выполните df.columns = df.columns.str.lower()"
        # Проверяем соответствие ожидаемым столбцам варианта
        assert hasattr(exercises, 'dataset_id'), "Переменная dataset_id не найдена (нужна для проверки columns)"
        expected = DATASET_COLUMNS[exercises.dataset_id]
        actual = set(exercises.columns)
        missing = set(expected) - actual
        assert len(missing) == 0, \
            f"В columns отсутствуют ожидаемые столбцы датасета: {sorted(missing)}"

    def test_df_dropna_created(self):
        """df_dropna создан, не содержит пропусков, не совпадает с df"""
        assert hasattr(exercises, 'df_dropna'), "Переменная df_dropna не найдена"
        assert isinstance(exercises.df_dropna, pd.DataFrame), "df_dropna должен быть DataFrame"
        assert exercises.df_dropna.isnull().sum().sum() == 0, \
            "df_dropna не должен содержать пропущенных значений"
        assert exercises.df_dropna is not exercises.df, \
            "df_dropna должен быть новым объектом, а не ссылкой на df"
        assert len(exercises.df_dropna) <= len(exercises.df), \
            "df_dropna не может содержать больше строк, чем исходный df"
        assert len(exercises.df_dropna) >= 0.5 * len(exercises.df), \
            (f"df_dropna содержит менее 50% строк от df "
             f"({len(exercises.df_dropna)} из {len(exercises.df)}) — "
             f"проверьте, не удалили ли вы лишние строки")

    def test_reflections_task1(self):
        """Рефлексии задания 1 заполнены строками достаточной длины"""
        for var in ('reflection_1_missing', 'reflection_1_mean_median'):
            assert hasattr(exercises, var), f"Переменная {var} не найдена"
            val = getattr(exercises, var)
            assert val is not None, f"{var} не должна быть None"
            assert isinstance(val, str), f"{var} должна быть строкой (str)"
            assert len(val.strip()) > 0, f"{var} не должна быть пустой строкой"
            word_count = len(val.split())
            assert word_count >= 20, \
                f"{var} слишком короткая ({word_count} сл.) — напишите развёрнутый ответ (не менее 20 слов)"


# ---------------------------------------------------------------------------
# Задание 2. Работа с числовыми признаками
# ---------------------------------------------------------------------------

class TestNumericFeatures:
    """Задание 2: числовые признаки, статистики, корреляции, стандартизация"""

    def test_numeric_features_identified(self):
        """numeric_features — непустой список имён столбцов из df_dropna"""
        assert hasattr(exercises, 'numeric_features'), "Переменная numeric_features не найдена"
        assert isinstance(exercises.numeric_features, list), "numeric_features должен быть списком"
        assert len(exercises.numeric_features) > 0, \
            "numeric_features не должен быть пустым — определите числовые признаки"
        for feature in exercises.numeric_features:
            assert feature in exercises.df_dropna.columns, \
                f"Признак '{feature}' из numeric_features отсутствует в столбцах df_dropna"

    def test_df_numeric_created(self):
        """df_numeric содержит только числовые столбцы и то же число строк, что df_dropna"""
        assert hasattr(exercises, 'df_numeric'), "Переменная df_numeric не найдена"
        assert isinstance(exercises.df_numeric, pd.DataFrame), "df_numeric должен быть DataFrame"
        for col in exercises.df_numeric.columns:
            assert pd.api.types.is_numeric_dtype(exercises.df_numeric[col]), \
                f"Столбец '{col}' в df_numeric не является числовым — проверьте df_numeric.info()"
        assert len(exercises.df_numeric) == len(exercises.df_dropna), \
            "df_numeric должен иметь то же число строк, что и df_dropna"

    def test_distributions_figure_created(self):
        """fig_numeric_distributions — объект matplotlib Figure"""
        assert hasattr(exercises, 'fig_numeric_distributions'), \
            "Переменная fig_numeric_distributions не найдена"
        assert isinstance(exercises.fig_numeric_distributions, matplotlib.figure.Figure), \
            "fig_numeric_distributions должен быть объектом matplotlib.figure.Figure"

    def test_correlations_computed(self):
        """corr_pearson и corr_spearman вычислены и являются DataFrame"""
        for var in ('corr_pearson', 'corr_spearman'):
            assert hasattr(exercises, var), f"Переменная {var} не найдена"
            val = getattr(exercises, var)
            assert val is not None, f"{var} не должна быть None"
            assert isinstance(val, pd.DataFrame), f"{var} должна быть pandas.DataFrame"
            n = len(exercises.df_numeric.columns)
            assert val.shape == (n, n), \
                f"{var} должна иметь форму ({n}, {n}) — по числу числовых признаков"
        # Значения Пирсона в диапазоне [-1, 1]
        assert (exercises.corr_pearson.abs() <= 1.0 + 1e-9).all().all(), \
            "Значения corr_pearson должны быть в диапазоне [-1, 1]"
        # Диагональ corr_pearson должна быть единицами
        diag = np.diag(exercises.corr_pearson.values)
        assert np.allclose(diag, 1.0, atol=1e-9), \
            f"Диагональ corr_pearson должна состоять из единиц, получено: {diag}"

    def test_heatmap_figures_created(self):
        """fig_heatmap_pearson и fig_heatmap_spearman — объекты matplotlib Figure"""
        for var in ('fig_heatmap_pearson', 'fig_heatmap_spearman'):
            assert hasattr(exercises, var), f"Переменная {var} не найдена"
            assert isinstance(getattr(exercises, var), matplotlib.figure.Figure), \
                f"{var} должна быть объектом matplotlib.figure.Figure"

    def test_statistics_computed(self):
        """means, medians, stds — словари с числовыми значениями для каждого признака"""
        assert hasattr(exercises, 'means'), "Переменная means не найдена"
        assert hasattr(exercises, 'medians'), "Переменная medians не найдена"
        assert hasattr(exercises, 'stds'), "Переменная stds не найдена"
        assert isinstance(exercises.means, dict), "means должен быть словарём (dict)"
        assert isinstance(exercises.medians, dict), "medians должен быть словарём (dict)"
        assert isinstance(exercises.stds, dict), "stds должен быть словарём (dict)"

        for feature in exercises.numeric_features:
            assert feature in exercises.means, f"Среднее не вычислено для признака '{feature}'"
            assert feature in exercises.medians, f"Медиана не вычислена для признака '{feature}'"
            assert feature in exercises.stds, f"Стд. откл. не вычислено для признака '{feature}'"
            assert isinstance(exercises.means[feature], (int, float, np.number)), \
                f"means['{feature}'] должно быть числом"
            assert isinstance(exercises.medians[feature], (int, float, np.number)), \
                f"medians['{feature}'] должно быть числом"
            assert isinstance(exercises.stds[feature], (int, float, np.number)), \
                f"stds['{feature}'] должно быть числом"
            assert exercises.stds[feature] >= 0, \
                f"stds['{feature}'] не может быть отрицательным"
            # Значения должны совпадать с фактическими
            expected_mean = float(exercises.df_numeric[feature].mean())
            expected_median = float(exercises.df_numeric[feature].median())
            expected_std = float(exercises.df_numeric[feature].std())
            assert abs(exercises.means[feature] - expected_mean) < 1e-6, \
                f"means['{feature}'] = {exercises.means[feature]:.6f}, ожидалось {expected_mean:.6f}"
            assert abs(exercises.medians[feature] - expected_median) < 1e-6, \
                f"medians['{feature}'] = {exercises.medians[feature]:.6f}, ожидалось {expected_median:.6f}"
            assert abs(exercises.stds[feature] - expected_std) < 1e-6, \
                f"stds['{feature}'] = {exercises.stds[feature]:.6f}, ожидалось {expected_std:.6f}"

    def test_standardization(self):
        """df_standart: форма совпадает с df_numeric, среднее ≈ 0, стд ≈ 1"""
        assert hasattr(exercises, 'df_standart'), "Переменная df_standart не найдена"
        assert isinstance(exercises.df_standart, pd.DataFrame), "df_standart должен быть DataFrame"
        assert exercises.df_standart.shape == exercises.df_numeric.shape, \
            "df_standart должен иметь ту же форму, что и df_numeric"
        for col in exercises.df_standart.columns:
            mean_val = exercises.df_standart[col].mean()
            std_val = exercises.df_standart[col].std()
            assert abs(mean_val) < 1e-9, \
                f"Среднее стандартизированного столбца '{col}' должно быть ≈ 0, получено {mean_val:.6f}"
            assert abs(std_val - 1.0) < 1e-9, \
                f"Стд. откл. стандартизированного столбца '{col}' должно быть ≈ 1, получено {std_val:.6f}"

    def test_standardized_distributions_figure(self):
        """fig_standart_distributions — объект matplotlib Figure"""
        assert hasattr(exercises, 'fig_standart_distributions'), \
            "Переменная fig_standart_distributions не найдена"
        assert isinstance(exercises.fig_standart_distributions, matplotlib.figure.Figure), \
            "fig_standart_distributions должна быть объектом matplotlib.figure.Figure"

    def test_reflections_task2(self):
        """Рефлексии задания 2 заполнены строками достаточной длины"""
        for var in ('reflection_2_distributions', 'reflection_3_pearson',
                    'reflection_3_difference', 'reflection_5_standardization'):
            assert hasattr(exercises, var), f"Переменная {var} не найдена"
            val = getattr(exercises, var)
            assert val is not None, f"{var} не должна быть None"
            assert isinstance(val, str), f"{var} должна быть строкой (str)"
            assert len(val.strip()) > 0, f"{var} не должна быть пустой строкой"
            word_count = len(val.split())
            assert word_count >= 20, \
                f"{var} слишком короткая ({word_count} сл.) — напишите развёрнутый ответ (не менее 20 слов)"


# ---------------------------------------------------------------------------
# Задание 3. Работа с категориальными признаками
# ---------------------------------------------------------------------------

class TestCategoricalFeatures:
    """Задание 3: категориальные признаки, визуализация, OHE"""

    def test_categorical_features_identified(self):
        """cat_features — непустой список имён столбцов из df_dropna"""
        assert hasattr(exercises, 'cat_features'), "Переменная cat_features не найдена"
        assert isinstance(exercises.cat_features, list), "cat_features должен быть списком"
        assert len(exercises.cat_features) > 0, \
            "cat_features не должен быть пустым — определите категориальные признаки"
        for feature in exercises.cat_features:
            assert feature in exercises.df_dropna.columns, \
                f"Признак '{feature}' из cat_features отсутствует в столбцах df_dropna"

    def test_numeric_and_cat_features_disjoint(self):
        """numeric_features и cat_features не пересекаются"""
        overlap = set(exercises.numeric_features) & set(exercises.cat_features)
        assert len(overlap) == 0, \
            f"Признаки {overlap} присутствуют одновременно в numeric_features и cat_features"

    def test_df_cat_created(self):
        """df_cat содержит только cat_features, то же число строк, что df_dropna"""
        assert hasattr(exercises, 'df_cat'), "Переменная df_cat не найдена"
        assert isinstance(exercises.df_cat, pd.DataFrame), "df_cat должен быть DataFrame"
        for col in exercises.cat_features:
            assert col in exercises.df_cat.columns, \
                f"Столбец '{col}' из cat_features отсутствует в df_cat"
        assert len(exercises.df_cat) == len(exercises.df_dropna), \
            "df_cat должен иметь то же число строк, что и df_dropna"

    def test_cat_distributions_figure(self):
        """fig_cat_distributions — объект matplotlib Figure"""
        assert hasattr(exercises, 'fig_cat_distributions'), \
            "Переменная fig_cat_distributions не найдена"
        assert isinstance(exercises.fig_cat_distributions, matplotlib.figure.Figure), \
            "fig_cat_distributions должна быть объектом matplotlib.figure.Figure"

    def test_one_hot_encoding(self):
        """df_ohe: число столбцов >= числа cat_features, строк столько же, значения 0/1"""
        assert hasattr(exercises, 'df_ohe'), "Переменная df_ohe не найдена"
        assert isinstance(exercises.df_ohe, pd.DataFrame), "df_ohe должен быть DataFrame"
        assert len(exercises.df_ohe.columns) >= len(exercises.df_cat.columns), \
            "df_ohe должен иметь не меньше столбцов, чем df_cat (после OHE их становится больше)"
        assert len(exercises.df_ohe) == len(exercises.df_cat), \
            "df_ohe должен иметь то же число строк, что и df_cat"
        for col in exercises.df_ohe.columns:
            unique_vals = set(exercises.df_ohe[col].unique())
            assert unique_vals.issubset({0, 1, 0.0, 1.0, True, False}), \
                f"Столбец '{col}' в df_ohe должен содержать только значения 0 и 1"
        # В каждой строке ровно одна единица на группу признаков (корректность OHE).
        # Ожидаемые колонки определяем через pd.get_dummies на каждом признаке отдельно,
        # чтобы избежать ложных срабатываний при пересекающихся префиксах
        # (например, 'neighbourhood' и 'neighbourhood_group' в NYC Airbnb).
        for cat_col in exercises.cat_features:
            expected_ohe_cols = set(
                pd.get_dummies(exercises.df_cat[[cat_col]].astype(str),
                               prefix=cat_col, prefix_sep='_').columns
            )
            ohe_cols = [c for c in exercises.df_ohe.columns if c in expected_ohe_cols]
            if len(ohe_cols) > 1:
                row_sums = exercises.df_ohe[ohe_cols].sum(axis=1)
                assert (row_sums == 1).all(), \
                    (f"Для признака '{cat_col}' в каждой строке df_ohe должна быть ровно одна 1 "
                     f"среди столбцов {ohe_cols} — проверьте корректность OHE")

    def test_reflections_task3(self):
        """Рефлексии задания 3 заполнены строками достаточной длины"""
        for var in ('reflection_3_cat_imbalance', 'reflection_3_ohe'):
            assert hasattr(exercises, var), f"Переменная {var} не найдена"
            val = getattr(exercises, var)
            assert val is not None, f"{var} не должна быть None"
            assert isinstance(val, str), f"{var} должна быть строкой (str)"
            assert len(val.strip()) > 0, f"{var} не должна быть пустой строкой"
            word_count = len(val.split())
            assert word_count >= 20, \
                f"{var} слишком короткая ({word_count} сл.) — напишите развёрнутый ответ (не менее 20 слов)"


# ---------------------------------------------------------------------------
# Задание 4. Поиск и удаление выбросов
# ---------------------------------------------------------------------------

class TestOutlierDetection:
    """Задание 4: метод 3σ, фильтрация, объединение"""

    def test_df_standart_f_created(self):
        """df_standart_f создан и является подмножеством df_standart"""
        assert hasattr(exercises, 'df_standart_f'), "Переменная df_standart_f не найдена"
        assert isinstance(exercises.df_standart_f, pd.DataFrame), \
            "df_standart_f должен быть DataFrame"
        assert len(exercises.df_standart_f) <= len(exercises.df_standart), \
            "df_standart_f должен иметь не больше строк, чем df_standart"
        assert exercises.df_standart_f is not exercises.df_standart, \
            "df_standart_f должен быть новым объектом, а не ссылкой на df_standart"

    def test_df_ohe_f_created(self):
        """df_ohe_f создан с той же маской выбросов, что df_standart_f"""
        assert hasattr(exercises, 'df_ohe_f'), "Переменная df_ohe_f не найдена"
        assert isinstance(exercises.df_ohe_f, pd.DataFrame), "df_ohe_f должен быть DataFrame"
        assert len(exercises.df_ohe_f) == len(exercises.df_standart_f), \
            "df_ohe_f должен иметь то же число строк, что и df_standart_f"
        assert exercises.df_ohe_f is not exercises.df_ohe, \
            "df_ohe_f должен быть новым объектом, а не ссылкой на df_ohe"

    def test_df_filtered_created(self):
        """df_filtered создан объединением df_standart_f и df_ohe_f"""
        assert hasattr(exercises, 'df_filtered'), "Переменная df_filtered не найдена"
        assert isinstance(exercises.df_filtered, pd.DataFrame), "df_filtered должен быть DataFrame"
        assert len(exercises.df_filtered) <= len(exercises.df_dropna), \
            "df_filtered не может иметь больше строк, чем df_dropna"
        expected_cols = len(exercises.df_standart_f.columns) + len(exercises.df_ohe_f.columns)
        assert len(exercises.df_filtered.columns) == expected_cols, \
            (f"df_filtered должен иметь {expected_cols} столбцов "
             f"(числовые + OHE), получено {len(exercises.df_filtered.columns)}")

    def test_no_extreme_outliers_after_filtering(self):
        """В df_filtered нет значений |z| > 3 в числовых столбцах"""
        numeric_cols = [col for col in exercises.df_filtered.columns
                        if col in exercises.df_standart_f.columns]
        for col in numeric_cols:
            max_abs = exercises.df_filtered[col].abs().max()
            assert max_abs <= 3.0, \
                f"Столбец '{col}' в df_filtered содержит |z| = {max_abs:.3f} > 3 — выброс не удалён"

    def test_original_dataframes_unchanged(self):
        """df_standart и df_ohe не были перезаписаны"""
        assert hasattr(exercises, 'df_standart'), "df_standart исчез — не перезаписывайте его"
        assert hasattr(exercises, 'df_ohe'), "df_ohe исчез — не перезаписывайте его"
        assert exercises.df_filtered is not exercises.df_standart, \
            "df_filtered не должен быть тем же объектом, что df_standart"
        assert exercises.df_filtered is not exercises.df_ohe, \
            "df_filtered не должен быть тем же объектом, что df_ohe"

    def test_reflection_task4(self):
        """Рефлексия задания 4 заполнена строкой достаточной длины"""
        assert hasattr(exercises, 'reflection_4_outliers'), \
            "Переменная reflection_4_outliers не найдена"
        val = exercises.reflection_4_outliers
        assert val is not None, "reflection_4_outliers не должна быть None"
        assert isinstance(val, str), "reflection_4_outliers должна быть строкой (str)"
        assert len(val.strip()) > 0, "reflection_4_outliers не должна быть пустой строкой"
        word_count = len(val.split())
        assert word_count >= 20, \
            f"reflection_4_outliers слишком короткая ({word_count} сл.) — напишите развёрнутый ответ (не менее 20 слов)"


# ---------------------------------------------------------------------------
# Бонусные задания
# ---------------------------------------------------------------------------

class TestBonus:
    """Бонусные задания (не обязательны)"""

    def test_bonus_df_fillna(self):
        """[Бонус *] df_fillna создан и не содержит пропусков"""
        if not hasattr(exercises, 'df_fillna') or exercises.df_fillna is None:
            pytest.skip("Бонусное задание * не выполнено")
        assert isinstance(exercises.df_fillna, pd.DataFrame), "df_fillna должен быть DataFrame"
        assert exercises.df_fillna.isnull().sum().sum() == 0, \
            "df_fillna не должен содержать пропущенных значений"
        assert exercises.df_fillna.shape == exercises.df.shape, \
            "df_fillna должен иметь ту же форму, что и df (строки не удалялись)"

    def test_bonus_df_filtered_kmeans(self):
        """[Бонус **] df_filtered_kmeans создан и имеет меньше строк, чем df_standart"""
        if not hasattr(exercises, 'df_filtered_kmeans') or exercises.df_filtered_kmeans is None:
            pytest.skip("Бонусное задание ** не выполнено")
        assert isinstance(exercises.df_filtered_kmeans, pd.DataFrame), \
            "df_filtered_kmeans должен быть DataFrame"
        assert len(exercises.df_filtered_kmeans) < len(exercises.df_standart), \
            "df_filtered_kmeans должен иметь меньше строк, чем df_standart (выбросы удалены)"


# ---------------------------------------------------------------------------
# Качество рефлексий и визуализаций
# ---------------------------------------------------------------------------

class TestQuality:
    """Дополнительные проверки качества: рефлексии, визуализации, выбросы"""

    _REFLECTION_VARS = (
        'reflection_1_missing', 'reflection_1_mean_median',
        'reflection_2_distributions', 'reflection_3_pearson',
        'reflection_3_difference', 'reflection_5_standardization',
        'reflection_3_cat_imbalance', 'reflection_3_ohe',
        'reflection_4_outliers',
    )
    _STUBS = {'...', 'нет', 'не знаю', 'todo', 'текст', 'ответ', '-', 'n/a',
              'нет ответа', 'заполните', 'здесь', 'тут', 'tbd'}

    def test_reflections_no_stubs(self):
        """Рефлексии не содержат типичных заглушек-однословников"""
        for var in self._REFLECTION_VARS:
            if not hasattr(exercises, var):
                continue
            val = getattr(exercises, var)
            if not isinstance(val, str):
                continue
            assert val.strip().lower() not in self._STUBS, \
                f"{var} содержит заглушку '{val.strip()}' — напишите содержательный ответ"

    def test_reflections_unique(self):
        """Все рефлексии уникальны — студент не скопировал один текст в несколько полей"""
        seen = {}
        for var in self._REFLECTION_VARS:
            if not hasattr(exercises, var):
                continue
            val = getattr(exercises, var)
            if not isinstance(val, str) or len(val.strip()) == 0:
                continue
            normalized = val.strip().lower()
            assert normalized not in seen, \
                (f"{var} содержит тот же текст, что и {seen[normalized]} — "
                 f"рефлексии должны быть уникальными")
            seen[normalized] = var

    def test_numeric_distributions_figure_has_subplots(self):
        """fig_numeric_distributions содержит не менее одного субплота на каждый признак"""
        if not hasattr(exercises, 'fig_numeric_distributions') or \
                not hasattr(exercises, 'numeric_features'):
            pytest.skip("fig_numeric_distributions или numeric_features не найдены")
        fig = exercises.fig_numeric_distributions
        n_axes = len(fig.axes)
        n_features = len(exercises.numeric_features)
        assert n_axes >= n_features, \
            (f"fig_numeric_distributions содержит {n_axes} субплотов, "
             f"ожидалось не менее {n_features} (по числу числовых признаков)")

    def test_cat_distributions_figure_has_subplots(self):
        """fig_cat_distributions содержит не менее одного субплота на каждый признак"""
        if not hasattr(exercises, 'fig_cat_distributions') or \
                not hasattr(exercises, 'cat_features'):
            pytest.skip("fig_cat_distributions или cat_features не найдены")
        fig = exercises.fig_cat_distributions
        n_axes = len(fig.axes)
        n_features = len(exercises.cat_features)
        assert n_axes >= n_features, \
            (f"fig_cat_distributions содержит {n_axes} субплотов, "
             f"ожидалось не менее {n_features} (по числу категориальных признаков)")

    def test_outlier_filtering_reasonable(self):
        """Фильтрация выбросов удалила разумное число строк (от 0% до 30%)"""
        if not hasattr(exercises, 'df_standart_f') or \
                not hasattr(exercises, 'df_standart'):
            pytest.skip("df_standart_f или df_standart не найдены")
        n_before = len(exercises.df_standart)
        n_after = len(exercises.df_standart_f)
        removed_frac = (n_before - n_after) / n_before
        assert removed_frac <= 0.30, \
            (f"Фильтрация удалила {removed_frac:.0%} строк ({n_before - n_after} из {n_before}) — "
             f"это подозрительно много; проверьте логику фильтрации выбросов")


# ---------------------------------------------------------------------------
# Общая целостность данных
# ---------------------------------------------------------------------------

class TestDataIntegrity:
    """Общие проверки: нет inf, типы корректны"""

    def test_no_infinite_values(self):
        """Ни один из ключевых DataFrame не содержит бесконечных значений"""
        df_names = ['df', 'df_dropna', 'df_numeric', 'df_standart',
                    'df_standart_f', 'df_ohe', 'df_ohe_f', 'df_filtered']
        for df_name in df_names:
            if not hasattr(exercises, df_name):
                continue
            df = getattr(exercises, df_name)
            if not isinstance(df, pd.DataFrame):
                continue
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                assert not df[col].isin([np.inf, -np.inf]).any(), \
                    f"DataFrame '{df_name}', столбец '{col}' содержит бесконечные значения (inf)"

    def test_df_dropna_is_subset_of_df(self):
        """Индекс df_dropna является подмножеством индекса df"""
        assert set(exercises.df_dropna.index).issubset(set(exercises.df.index)), \
            "Индекс df_dropna должен быть подмножеством индекса df"

    def test_row_counts_consistent(self):
        """Число строк убывает по цепочке: df >= df_dropna >= df_filtered"""
        assert len(exercises.df) >= len(exercises.df_dropna), \
            "df не может иметь меньше строк, чем df_dropna"
        if hasattr(exercises, 'df_filtered') and isinstance(exercises.df_filtered, pd.DataFrame):
            assert len(exercises.df_dropna) >= len(exercises.df_filtered), \
                "df_dropna не может иметь меньше строк, чем df_filtered"
