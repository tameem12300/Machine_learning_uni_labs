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
# Основные задания: 80 баллов, бонусные: до +30 баллов
TEST_POINTS = {
    # Задание 0: Подготовка данных (20 баллов)
    'test_df_loaded': 5,
    'test_df_base_no_nan': 10,
    'test_df_processed_no_nan': 5,

    # Задание 1: Линейная регрессия sklearn (30 баллов)
    'test_train_val_test_split': 5,
    'test_test_size': 5,
    'test_baseline_predictions': 5,
    'test_model_performance': 15,

    # Задание 2: Реализация SGD (15 баллов)
    'test_sgd_step': 15,

    # Задание 3: Линейная регрессия numpy + МНК (15 баллов)
    'test_custom_predictions': 10,
    'test_least_squares': 5,

    # Бонусные задания (+30 баллов)
    'test_regularization': 10,   # Бонус *
    'test_adam_predictions': 20,  # Бонус **
}

# Группировка тестов по блокам для итогового отчёта
TEST_BLOCKS = {
    'Задание 0: Подготовка данных': [
        'test_df_loaded',
        'test_df_base_no_nan',
        'test_df_processed_no_nan',
    ],
    'Задание 1: Линейная регрессия (sklearn)': [
        'test_train_val_test_split',
        'test_test_size',
        'test_baseline_predictions',
        'test_model_performance',
    ],
    'Задание 2: Реализация SGD': [
        'test_sgd_step',
    ],
    'Задание 3: Линейная регрессия (numpy)': [
        'test_custom_predictions',
        'test_least_squares',
    ],
    'Бонусные задания': [
        'test_regularization',
        'test_adam_predictions',
    ],
}

# Список датасетов из ноутбука (индекс = dataset_id = Student_ID % 7)
DATASETS = [
    ('Combined Cycle Power Plant',
     'https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant',
     'PE', 85, 15),
    ('Beijing PM2.5',
     'https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data',
     'pm2.5', 80, 20),
    ('Airfoil Self-Noise',
     'https://archive.ics.uci.edu/dataset/291/airfoil+self+noise',
     'scaled-sound-pressure', 90, 10),
    ('Energy Efficiency',
     'https://archive.ics.uci.edu/dataset/242/energy+efficiency',
     'Y1, Y2', 90, 10),
    ('Bike Sharing',
     'https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset',
     'cnt', 90, 10),
    ('Forest Fires',
     'https://archive.ics.uci.edu/dataset/162/forest+fires',
     'area', 90, 10),
    ('Concrete Compressive Strength',
     'https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength',
     'Concrete compressive strength', 90, 10),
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
    print("    ИТОГОВЫЙ ОТЧЁТ — Лабораторная работа №2 (Линейная регрессия)")
    print("=" * 70)

    # Информация о студенте и датасете
    try:
        student = import_student_notebook()
        student_id = getattr(student, 'Student_ID', None)
        if student_id is not None:
            dataset_id = (student_id - 1) % len(DATASETS)
            dataset_name, dataset_url, target, *_ = DATASETS[dataset_id]
            print(f"\n  Студент №{student_id}")
            print(f"  Вариант {dataset_id + 1}: {dataset_name}")
            print(f"  Целевая переменная: {target}")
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
