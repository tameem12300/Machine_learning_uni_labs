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
# Основные задания: 80 баллов, бонусные: до +20 баллов
TEST_POINTS = {
    # Блок 0: Настройка варианта (0 баллов)
    'test_student_id': 0,
    'test_variant_vars': 0,

    # Блок 1: Обработка данных (20 баллов)
    'test_plot_eda': 5,
    'test_df_base': 5,
    'test_df_processed': 5,
    'test_train_val_test_split': 5,

    # Блок 2: Ручные метрики (26 баллов)
    'test_accuracy_manual': 2,
    'test_precision_manual': 2,
    'test_recall_manual': 2,
    'test_f1_manual': 2,
    'test_confusion_matrix_manual': 2,
    'test_precision_recall_curve_manual': 8,
    'test_roc_curve_manual': 5,
    'test_roc_auc_manual': 3,

    # Блок 3: Классификация (34 балла)
    'test_logreg_baseline': 4,
    'test_knn': 7,
    'test_gnb': 4,
    'test_svm': 7,
    'test_plot_roc_pr': 4,
    'test_compare_models': 6,
    'test_plot_confusion_matrices': 2,

    # Бонусные задания (+20 баллов)
    'test_class_balance': 10,   # Бонус 4.1
    'test_logreg_manual': 10,   # Бонус 4.2
}

# Группировка тестов по блокам для итогового отчёта
TEST_BLOCKS = {
    'Блок 0: Настройка варианта': [
        'test_student_id',
        'test_variant_vars',
    ],
    'Блок 1: Обработка данных': [
        'test_plot_eda',
        'test_df_base',
        'test_df_processed',
        'test_train_val_test_split',
    ],
    'Блок 2: Ручные метрики': [
        'test_accuracy_manual',
        'test_precision_manual',
        'test_recall_manual',
        'test_f1_manual',
        'test_confusion_matrix_manual',
        'test_precision_recall_curve_manual',
        'test_roc_curve_manual',
        'test_roc_auc_manual',
    ],
    'Блок 3: Классификация': [
        'test_logreg_baseline',
        'test_knn',
        'test_gnb',
        'test_svm',
        'test_plot_roc_pr',
        'test_compare_models',
        'test_plot_confusion_matrices',
    ],
    'Бонусные задания': [
        'test_class_balance',
        'test_logreg_manual',
    ],
}

# Список датасетов из ноутбука (индекс = dataset_id = (Student_ID - 1) % len(DATASETS))
# Формат: (dataset_name, uci_id, target_col, description)
DATASETS = [
    (
        'bank_marketing',
        222,
        'y',
        'Bank Marketing (UCI id=222): подписка клиента на срочный вклад, '
        'https://archive.ics.uci.edu/dataset/222/bank+marketing',
    ),
    (
        'credit_default',
        350,
        'default payment next month',
        'Default of Credit Card Clients (UCI id=350): дефолт по кредитной карте, '
        'https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients',
    ),
    (
        'htru2',
        372,
        'class',
        'HTRU2 (UCI id=372): классификация кандидатов в пульсары, '
        'https://archive.ics.uci.edu/dataset/372/htru2',
    ),
    (
        'adult',
        2,
        'income',
        'Adult / Census Income (UCI id=2): доход физического лица выше $50K, '
        'https://archive.ics.uci.edu/dataset/2/adult',
    ),
    (
        'online_shoppers',
        468,
        'Revenue',
        'Online Shoppers Purchasing Intention (UCI id=468): намерение совершить покупку, '
        'https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset',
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
    print("    ИТОГОВЫЙ ОТЧЁТ — Лабораторная работа №3 (Классификация)")
    print("=" * 70)

    # Информация о студенте и датасете
    try:
        student = import_student_notebook()
        student_id = getattr(student, 'Student_ID', None)
        if student_id is not None:
            dataset_id = (student_id - 1) % len(DATASETS)
            dataset_name, uci_id, target_col, dataset_desc = DATASETS[dataset_id]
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
