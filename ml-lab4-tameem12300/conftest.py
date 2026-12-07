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
import pytest

# Маппинг тестов на баллы
# Основные задания: 100 баллов, бонусные: до +20 баллов
TEST_POINTS = {
    # Блок 0: Настройка варианта (0 баллов)
    'test_student_id': 0,
    'test_variant_vars': 0,

    # Блок 1: Данные (10 баллов)
    'test_prepare_data': 6,
    'test_train_test_split': 4,

    # Блок 2: Дерево вручную (36 баллов)
    'test_gini_impurity': 3,
    'test_entropy_impurity': 3,
    'test_best_split_synthetic': 5,
    'test_best_split_matches_sklearn': 5,
    'test_tree_manual_synthetic': 7,
    'test_tree_manual_proba': 4,
    'test_tree_manual_variant': 3,
    'test_manual_vs_sklearn': 6,

    # Блок 3: Переобучение дерева (20 баллов)
    'test_depth_scores': 5,
    'test_plot_depth_curve': 3,
    'test_grid_search_tree': 7,
    'test_plot_tree_top': 5,

    # Блок 4: Ансамбли (34 балла)
    'test_bagging': 5,
    'test_random_forest': 5,
    'test_plot_n_estimators_curve': 2,
    'test_gradient_boosting': 8,
    'test_adaboost_hgb': 5,
    'test_compare_models_function': 4,
    'test_results_df': 5,

    # Бонусные задания (+20 баллов)
    'test_rf_manual': 7,     # Бонус 5.1
    'test_gb_manual': 7,     # Бонус 5.2
    'test_boost_lib': 6,     # Бонус 5.3
}

# Группировка тестов по блокам для итогового отчёта
TEST_BLOCKS = {
    'Блок 0: Настройка варианта': [
        'test_student_id',
        'test_variant_vars',
    ],
    'Блок 1: Данные': [
        'test_prepare_data',
        'test_train_test_split',
    ],
    'Блок 2: Дерево вручную': [
        'test_gini_impurity',
        'test_entropy_impurity',
        'test_best_split_synthetic',
        'test_best_split_matches_sklearn',
        'test_tree_manual_synthetic',
        'test_tree_manual_proba',
        'test_tree_manual_variant',
        'test_manual_vs_sklearn',
    ],
    'Блок 3: Переобучение дерева': [
        'test_depth_scores',
        'test_plot_depth_curve',
        'test_grid_search_tree',
        'test_plot_tree_top',
    ],
    'Блок 4: Ансамбли': [
        'test_bagging',
        'test_random_forest',
        'test_plot_n_estimators_curve',
        'test_gradient_boosting',
        'test_adaboost_hgb',
        'test_compare_models_function',
        'test_results_df',
    ],
    'Бонусные задания': [
        'test_rf_manual',
        'test_gb_manual',
        'test_boost_lib',
    ],
}

# Список датасетов из ноутбука (индекс = dataset_id = (Student_ID - 1) % len(DATASETS))
# Формат: (dataset_name, uci_id, target_col, positive_class, description)
DATASETS = [
    (
        'spambase',
        94,
        'Class',
        1,
        'Spambase (UCI id=94): является ли письмо спамом, '
        'https://archive.ics.uci.edu/dataset/94/spambase',
    ),
    (
        'magic_gamma',
        159,
        'class',
        'g',
        'MAGIC Gamma Telescope (UCI id=159): гамма-квант (g) или адронный фон (h), '
        'https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope',
    ),
    (
        'rice',
        545,
        'Class',
        'Cammeo',
        'Rice (Cammeo and Osmancik) (UCI id=545): сорт риса по форме зерна, '
        'https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik',
    ),
    (
        'german_credit',
        144,
        'class',
        2,
        'Statlog German Credit (UCI id=144): кредитный риск заёмщика (2 — плохой), '
        'https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data',
    ),
    (
        'wine_quality',
        186,
        'quality',
        7,
        'Wine Quality (UCI id=186): высокое качество вина (quality >= 7), '
        'https://archive.ics.uci.edu/dataset/186/wine+quality',
    ),
    (
        'breast_cancer',
        17,
        'Diagnosis',
        'M',
        'Breast Cancer Wisconsin Diagnostic (UCI id=17): злокачественная опухоль (M), '
        'https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic',
    ),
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


@pytest.fixture(scope='session')
def student_module():
    """Фикстура pytest: загружает ноутбук студента один раз на всю сессию"""
    return import_student_notebook()


def pytest_sessionfinish(session, exitstatus):
    """Hook для вывода итогового отчёта после всех тестов"""
    print("\n")
    print("=" * 70)
    print("    ИТОГОВЫЙ ОТЧЁТ — Лабораторная работа №4 (Деревья и ансамбли)")
    print("=" * 70)

    # Информация о студенте и датасете
    try:
        student = import_student_notebook()
        student_id = getattr(student, 'Student_ID', None)
        if student_id is not None:
            dataset_id = (student_id - 1) % len(DATASETS)
            dataset_name, uci_id, target_col, positive_class, dataset_desc = DATASETS[dataset_id]
            print(f"\n  Студент №{student_id}")
            print(f"  Вариант {dataset_id + 1}: {dataset_name}")
            print(f"  Датасет: {dataset_desc}")
            print(f"  Целевая переменная: {target_col}")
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
