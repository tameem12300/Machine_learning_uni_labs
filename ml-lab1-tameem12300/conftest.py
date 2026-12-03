import subprocess
import builtins
import os
import time
import sys
import types


class DummyIPython:
    def system(self, cmd):
        """Эмуляция !<shell command> с логированием"""
        print(f"[conftest] Выполняем shell-команду: !{cmd}")
        return subprocess.run(cmd, shell=True, check=True).returncode

    def magic(self, cmd):
        """Эмуляция %<magic command> с логированием"""
        print(f"[conftest] Вызов магии: %{cmd}")
        parts = cmd.strip().split(maxsplit=1)
        name = parts[0] if parts else ""
        arg = parts[1] if len(parts) > 1 else ""

        if name == "pwd":
            cwd = os.getcwd()
            print(cwd)
            return cwd

        if name == "cd":
            os.chdir(arg)
            return

        if name == "ls":
            print("\n".join(os.listdir(arg or ".")))
            return

        if name in {"who", "whos"}:
            print("[conftest] Магия %who/%whos проигнорирована")
            return

        if name == "time":
            start = time.time()
            try:
                exec(arg, globals(), locals())
            except Exception as e:
                print(f"[conftest] Ошибка при %time: {e}")
            print(f"[conftest] Время выполнения: {time.time() - start:.4f} сек")
            return

        if name == "timeit":
            N = 5
            times = []
            for _ in range(N):
                start = time.time()
                try:
                    exec(arg, globals(), locals())
                except Exception as e:
                    print(f"[conftest] Ошибка при %timeit: {e}")
                times.append(time.time() - start)
            print(f"[conftest] Среднее время выполнения: {sum(times)/N:.6f} сек")
            return

        if name == "matplotlib":
            print("[conftest] Игнорируем %matplotlib (визуализация отключена)")
            return

        if name == "reset":
            print("[conftest] Игнорируем %reset (сброс переменных отключён)")
            return

        print(f"[conftest] Неизвестная магия: %{cmd} (игнорируем)")

    def run_line_magic(self, name, arg):
        """Эмуляция line-магий (например, %matplotlib inline) с логированием

        Этот метод нужен, потому что nbconvert при конвертации ноутбука в Python
        генерирует код вида: get_ipython().run_line_magic('matplotlib', 'inline')
        вместо прямого вызова magic(). Метод просто перенаправляет вызов в magic().
        """
        cmd = f"{name} {arg}" if arg else name
        return self.magic(cmd)

    def run_cell_magic(self, name, line, cell):
        """Эмуляция cell-магий с логированием"""
        print(f"[conftest] Вызов cell-магии %%{name} с аргументом: {line}")

        if name == "bash":
            print("[conftest] Исполняем %%bash как shell-скрипт")
            return subprocess.run(cell, shell=True, check=True).returncode

        if name == "time":
            import inspect
            caller_frame = inspect.currentframe().f_back
            start = time.time()
            try:
                exec(cell, caller_frame.f_globals)
            except Exception as e:
                print(f"[conftest] Ошибка при %%time: {e}")
            elapsed = time.time() - start
            print(f"[conftest] CPU times: user {elapsed:.2f} s")
            return

        if name == "timeit":
            import inspect
            caller_frame = inspect.currentframe().f_back
            N = 5
            times = []
            for _ in range(N):
                start = time.time()
                try:
                    exec(cell, caller_frame.f_globals)
                except Exception as e:
                    print(f"[conftest] Ошибка при %%timeit: {e}")
                times.append(time.time() - start)
            avg_time = sum(times) / N
            std_dev = (max(times) - min(times)) / 2
            print(f"[conftest] {avg_time*1000:.2f} ms ± {std_dev*1000:.2f} ms per loop "
                  f"(mean ± std. dev. of {N} runs)")
            return

        print(f"[conftest] Неизвестная cell-магия %%{name} (игнорируем)")


def get_ipython():
    return DummyIPython()


def fake_input(prompt=""):
    """Эмуляция функции input()"""
    print(f"[conftest] Вызван input с подсказкой: {prompt!r}")
    return "test_value"


def fake_display(*args, **kwargs):
    """Эмуляция функции display()"""
    print("[conftest] Вызов display():")
    for obj in args:
        print(obj)
    return args[0] if args else None


builtins.input = fake_input
builtins.display = fake_display
fake_mod = types.ModuleType("IPython.display")
fake_mod.display = fake_display
sys.modules["IPython.display"] = fake_mod

builtins.get_ipython = get_ipython


# ============================================================================
# СИСТЕМА ПОДСЧЁТА БАЛЛОВ ДЛЯ ЛАБОРАТОРНОЙ РАБОТЫ
# ============================================================================

import importlib.util

# Маппинг тестов на баллы
TEST_POINTS = {
    # Задание 1: Загрузка и осмотр данных (12 баллов)
    'test_student_id_set': 1,
    'test_dataset_id_calculated': 2,
    'test_dataframe_loaded': 2,
    'test_columns_lowercase': 2,
    'test_df_dropna_created': 3,
    'test_reflections_task1': 2,

    # Задание 2: Числовые признаки (22 балла)
    'test_numeric_features_identified': 2,
    'test_df_numeric_created': 2,
    'test_distributions_figure_created': 2,
    'test_correlations_computed': 4,
    'test_heatmap_figures_created': 1,
    'test_statistics_computed': 5,
    'test_standardization': 4,
    'test_standardized_distributions_figure': 1,
    'test_reflections_task2': 1,

    # Задание 3: Категориальные признаки (14 баллов)
    'test_categorical_features_identified': 2,
    'test_numeric_and_cat_features_disjoint': 2,
    'test_df_cat_created': 2,
    'test_cat_distributions_figure': 2,
    'test_one_hot_encoding': 4,
    'test_reflections_task3': 2,

    # Задание 4: Выбросы (17 баллов)
    'test_df_standart_f_created': 2,
    'test_df_ohe_f_created': 2,
    'test_df_filtered_created': 4,
    'test_no_extreme_outliers_after_filtering': 5,
    'test_original_dataframes_unchanged': 2,
    'test_reflection_task4': 2,

    # Общая целостность (5 баллов)
    'test_no_infinite_values': 2,
    'test_df_dropna_is_subset_of_df': 1,
    'test_row_counts_consistent': 2,

    # Качество рефлексий и визуализаций (0 баллов — штрафные проверки)
    'test_reflections_no_stubs': 0,
    'test_reflections_unique': 0,
    'test_numeric_distributions_figure_has_subplots': 0,
    'test_cat_distributions_figure_has_subplots': 0,
    'test_outlier_filtering_reasonable': 0,

    # Бонусные задания (+10/+20 баллов)
    'test_bonus_df_fillna': 10,
    'test_bonus_df_filtered_kmeans': 20,
}

# Группировка тестов по блокам для итогового отчёта
TEST_BLOCKS = {
    'Задание 1: Загрузка данных': [
        'test_student_id_set',
        'test_dataset_id_calculated',
        'test_dataframe_loaded',
        'test_columns_lowercase',
        'test_df_dropna_created',
        'test_reflections_task1',
    ],
    'Задание 2: Числовые признаки': [
        'test_numeric_features_identified',
        'test_df_numeric_created',
        'test_distributions_figure_created',
        'test_correlations_computed',
        'test_heatmap_figures_created',
        'test_statistics_computed',
        'test_standardization',
        'test_standardized_distributions_figure',
        'test_reflections_task2',
    ],
    'Задание 3: Категориальные признаки': [
        'test_categorical_features_identified',
        'test_numeric_and_cat_features_disjoint',
        'test_df_cat_created',
        'test_cat_distributions_figure',
        'test_one_hot_encoding',
        'test_reflections_task3',
    ],
    'Задание 4: Выбросы': [
        'test_df_standart_f_created',
        'test_df_ohe_f_created',
        'test_df_filtered_created',
        'test_no_extreme_outliers_after_filtering',
        'test_original_dataframes_unchanged',
        'test_reflection_task4',
    ],
    'Целостность данных': [
        'test_no_infinite_values',
        'test_df_dropna_is_subset_of_df',
        'test_row_counts_consistent',
    ],
    'Качество работы': [
        'test_reflections_no_stubs',
        'test_reflections_unique',
        'test_numeric_distributions_figure_has_subplots',
        'test_cat_distributions_figure_has_subplots',
        'test_outlier_filtering_reasonable',
    ],
    'Бонусные задания': [
        'test_bonus_df_fillna',
        'test_bonus_df_filtered_kmeans',
    ],
}

# Список датасетов из ноутбука (индекс = dataset_id = Student_ID % 8)
DATASETS = [
    ('US Air Carrier Market 2019',
     'https://raw.githubusercontent.com/markpolyak/datasets/refs/heads/main/data/aircarrier_market_us_2019.zip'),
    ('Video Game Sales with Ratings',
     'https://www.kaggle.com/datasets/rush4ratio/video-game-sales-with-ratings'),
    ('Titanic',
     'https://www.kaggle.com/datasets/yasserh/titanic-dataset'),
    ('Adult Income (Census Income)',
     'https://www.kaggle.com/datasets/uciml/adult-census-income'),
    ('Spotify Tracks Dataset',
     'https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset'),
    ('Melbourne Housing Market',
     'https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market'),
    ('NYC Airbnb Listings',
     'https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data'),
    ('Airline Passenger Satisfaction',
     'https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction'),
]

# Ожидаемые столбцы датасетов (в нижнем регистре, индекс = dataset_id)
DATASET_COLUMNS = [
    # 0: US Air Carrier Market 2019
    ['passengers', 'freight', 'mail', 'distance', 'unique_carrier', 'airline_id',
     'unique_carrier_name', 'unique_carrier_entity', 'region', 'carrier', 'carrier_name',
     'carrier_group', 'carrier_group_new', 'origin_airport_id', 'origin_airport_seq_id',
     'origin_city_market_id', 'origin', 'origin_city_name', 'origin_state_abr',
     'origin_state_fips', 'origin_state_nm', 'origin_country', 'origin_country_name',
     'origin_wac', 'dest_airport_id', 'dest_airport_seq_id', 'dest_city_market_id',
     'dest', 'dest_city_name', 'dest_state_abr', 'dest_state_fips', 'dest_state_nm',
     'dest_country', 'dest_country_name', 'dest_wac', 'year', 'quarter', 'month',
     'distance_group', 'class', 'data_source'],
    # 1: Video Game Sales with Ratings
    ['name', 'platform', 'year_of_release', 'genre', 'publisher', 'na_sales', 'eu_sales',
     'jp_sales', 'other_sales', 'global_sales', 'critic_score', 'critic_count',
     'user_score', 'user_count', 'developer', 'rating'],
    # 2: Titanic
    ['passengerid', 'survived', 'pclass', 'name', 'sex', 'age', 'sibsp', 'parch',
     'ticket', 'fare', 'cabin', 'embarked'],
    # 3: Adult Income (Census Income)
    ['age', 'workclass', 'fnlwgt', 'education', 'education.num', 'marital.status',
     'occupation', 'relationship', 'race', 'sex', 'capital.gain', 'capital.loss',
     'hours.per.week', 'native.country', 'income'],
    # 4: Spotify Tracks Dataset
    ['track_id', 'artists', 'album_name', 'track_name', 'popularity', 'duration_ms',
     'explicit', 'danceability', 'energy', 'key', 'loudness', 'mode', 'speechiness',
     'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo',
     'time_signature', 'track_genre'],
    # 5: Melbourne Housing Market
    ['suburb', 'address', 'rooms', 'type', 'price', 'method', 'sellerg', 'date',
     'distance', 'postcode', 'bedroom2', 'bathroom', 'car', 'landsize',
     'buildingarea', 'yearbuilt', 'councilarea', 'lattitude', 'longtitude',
     'regionname', 'propertycount'],
    # 6: NYC Airbnb Listings
    ['id', 'name', 'host_id', 'host_name', 'neighbourhood_group', 'neighbourhood',
     'latitude', 'longitude', 'room_type', 'price', 'minimum_nights',
     'number_of_reviews', 'last_review', 'reviews_per_month',
     'calculated_host_listings_count', 'availability_365'],
    # 7: Airline Passenger Satisfaction
    ['unnamed: 0', 'id', 'gender', 'customer type', 'age', 'type of travel',
     'class', 'flight distance', 'inflight wifi service',
     'departure/arrival time convenient', 'ease of online booking',
     'gate location', 'food and drink', 'online boarding', 'seat comfort',
     'inflight entertainment', 'on-board service', 'leg room service',
     'baggage handling', 'checkin service', 'inflight service', 'cleanliness',
     'departure delay in minutes', 'arrival delay in minutes', 'satisfaction'],
]

# Глобальное хранилище результатов тестов
test_results = {}

# Кэш для импортированного модуля студента (избегаем повторного выполнения)
_cached_student_module = None


def import_student_notebook(notebook_path='exercises.py'):
    """Импортирует конвертированный ноутбук студента как модуль (с кэшированием)"""
    global _cached_student_module
    if _cached_student_module is not None:
        return _cached_student_module

    # Если tests.py уже импортировал exercises, переиспользуем этот модуль
    # и не выполняем код ноутбука повторно.
    if 'exercises' in sys.modules:
        _cached_student_module = sys.modules['exercises']
        return _cached_student_module

    spec = importlib.util.spec_from_file_location("exercises_for_report", notebook_path)
    student = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(student)
    _cached_student_module = student
    return student


def pytest_runtest_makereport(item, call):
    """Hook для сохранения результатов каждого теста"""
    if call.when == 'call':
        test_name = item.name
        # Убираем суффикс параметризации, если есть
        base_name = test_name.split('[')[0]
        if base_name in TEST_POINTS:
            test_results[base_name] = {
                'passed': call.excinfo is None,
                'skipped': False,
                'points': TEST_POINTS[base_name],
            }
    elif call.when == 'setup' and call.excinfo is not None:
        test_name = item.name
        base_name = test_name.split('[')[0]
        if base_name in TEST_POINTS:
            test_results[base_name] = {
                'passed': False,
                'skipped': True,
                'points': TEST_POINTS[base_name],
            }


def pytest_sessionfinish(session, exitstatus):
    """Hook для вывода итогового отчёта после всех тестов"""
    print("\n")
    print("=" * 70)
    print("              ИТОГОВЫЙ ОТЧЁТ — Лабораторная работа №1 (EDA)")
    print("=" * 70)

    # Информация о студенте и датасете
    try:
        student = import_student_notebook()
        student_id = getattr(student, 'Student_ID', None)
        if student_id is not None:
            dataset_id = (student_id - 1) % len(DATASETS)
            dataset_name, dataset_url = DATASETS[dataset_id]
            print(f"\n  Студент №{student_id}")
            print(f"  Вариант {dataset_id + 1}: {dataset_name}")
            print(f"  URL: {dataset_url}")
            print(f"  TASKID is {dataset_id + 1}")
        else:
            print("\n  Student_ID не указан!")
    except Exception as e:
        print(f"\n  Ошибка при загрузке информации о студенте: {e}")

    print("\n" + "-" * 70)
    print("  РЕЗУЛЬТАТЫ ПО ЗАДАНИЯМ:")
    print("-" * 70)

    total_earned = 0
    total_possible = 0
    bonus_earned = 0
    bonus_possible = 0

    for block_name, tests in TEST_BLOCKS.items():
        block_earned = 0
        block_possible = 0
        is_bonus = 'Бонус' in block_name

        for test_name in tests:
            points = TEST_POINTS.get(test_name, 0)
            result = test_results.get(test_name, {'passed': False, 'skipped': False})

            if is_bonus:
                bonus_possible += points
                if result['passed']:
                    bonus_earned += points
            else:
                block_possible += points
                if result['passed']:
                    block_earned += points

        if not is_bonus:
            total_earned += block_earned
            total_possible += block_possible
            if block_earned == block_possible:
                status = "✓ OK"
            elif block_earned > 0:
                status = "~ ЧАСТИЧНО"
            else:
                status = "✗ НЕ ВЫПОЛНЕНО"
            print(f"  {block_name:35} {block_earned:3}/{block_possible:3} баллов  [{status}]")
        else:
            status = f"+{bonus_earned}" if bonus_earned > 0 else "---"
            print(f"  {block_name:35} +{bonus_earned:2}/{bonus_possible:2} баллов  [{status}]")

    print("-" * 70)
    print(f"\n  ОСНОВНЫЕ ЗАДАНИЯ:  {total_earned}/{total_possible} баллов")
    print(f"  БОНУСНЫЕ ЗАДАНИЯ:  +{bonus_earned}/{bonus_possible} баллов")
    print(f"\n  {'='*45}")
    print(f"  ИТОГО: {total_earned + bonus_earned} баллов из {total_possible} (+{bonus_possible} бонус)")
    print(f"  ПРЕДВАРИТЕЛЬНАЯ ОЦЕНКА В ЖУРНАЛ: {(total_earned + bonus_earned) / 10:.1f}")
    print(f"  {'='*45}")
    print("=" * 70)
