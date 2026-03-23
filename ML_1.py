import pandas as pd
import numpy as np
import os

print("="*70)
print("ЛАБОРАТОРНАЯ РАБОТА №1: ПРЕДОБРАБОТКА ДАННЫХ")
print("Датасет: E-commerce Events History in Cosmetics Shop (тестовый)")
print("="*70)


print("\n" + "="*70)
print("ЧАСТЬ 1: ПОДГОТОВКА ДАННЫХ")
print("="*70)

# Проверяем, есть ли уже файл
file_name = '2020-Jan.csv'

if os.path.exists(file_name):
    print(f"✓ Файл найден: {file_name}")
    # Загружаем существующий файл
    try:
        df = pd.read_csv(file_name, nrows=50000)  # Первые 50к строк
        print(f"  Загружено: {len(df)} строк, {len(df.columns)} столбцов")
    except:
        df = pd.read_csv(file_name)
        print(f"  Загружено: {len(df)} строк, {len(df.columns)} столбцов")



print("\n" + "="*70)
print("ЧАСТЬ 2: АНАЛИЗ ИСХОДНЫХ ДАННЫХ")
print("="*70)

print(f" ОБЩАЯ ИНФОРМАЦИЯ:")
print(f"   Количество строк: {df.shape[0]:,}")
print(f"   Количество столбцов: {df.shape[1]}")
print(f"   Использование памяти: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")

print(f"\n СТОЛБЦЫ И ТИПЫ ДАННЫХ:")
for i, (col, dtype) in enumerate(zip(df.columns, df.dtypes), 1):
    print(f"   {i:2d}. {col:25} : {dtype}")

print(f"\n ПРОПУЩЕННЫЕ ЗНАЧЕНИЯ:")
missing = df.isnull().sum()
missing_percent = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    'Пропущено': missing,
    '%': missing_percent.round(2)
})
print(missing_df[missing_df['Пропущено'] > 0])

print(f"\n СТАТИСТИКА ЧИСЛОВЫХ СТОЛБЦОВ:")
numeric_cols = df.select_dtypes(include=[np.number]).columns
if len(numeric_cols) > 0:
    print(df[numeric_cols].describe().round(2))
else:
    print("   Числовых столбцов не найдено")

print(f"\n УНИКАЛЬНЫЕ ЗНАЧЕНИЯ В КАТЕГОРИАЛЬНЫХ СТОЛБЦАХ:")
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols[:5]:  # Первые 5 категориальных столбцов
    nunique = df[col].nunique()
    print(f"   {col:20} : {nunique} уникальных значений")

print(f"\n ПРИМЕР ДАННЫХ (первые 3 строки):")
print(df.head(3))


print("\n" + "="*70)
print("ЧАСТЬ 3: ОБРАБОТКА ДАННЫХ")
print("="*70)

# Создаем копию для обработки
dataset = df.copy()
print(f"Начало обработки. Исходный размер: {dataset.shape}")

print("\n ТРЕБОВАНИЕ 4: Удаление незначимых данных")

# 4.1 Удаляем столбцы с большим количеством пропусков (>50%)
missing_percent = (dataset.isnull().sum() / len(dataset)) * 100
columns_to_drop_missing = missing_percent[missing_percent > 50].index.tolist()

if columns_to_drop_missing:
    print(f"     Удаляем столбцы с >50% пропусков: {columns_to_drop_missing}")
    dataset = dataset.drop(columns=columns_to_drop_missing)

# 4.2 Удаляем столбцы с одним значением
uninformative_cols = []
for col in dataset.columns:
    if dataset[col].nunique() <= 1:
        uninformative_cols.append(col)

if uninformative_cols:
    print(f"     Удаляем неинформативные столбцы: {uninformative_cols}")
    dataset = dataset.drop(columns=uninformative_cols)

# 4.3 Удаляем полностью пустые строки
initial_rows = len(dataset)
dataset = dataset.dropna(how='all')
removed_empty = initial_rows - len(dataset)
if removed_empty > 0:
    print(f"     Удалено полностью пустых строк: {removed_empty}")

print(f"   После очистки: {dataset.shape}")

print("\n ТРЕБОВАНИЕ 2: Факторизация строковых значений")

string_columns = dataset.select_dtypes(include=['object']).columns.tolist()
print(f"    Найдено строковых столбцов: {len(string_columns)}")

for col in string_columns:
    nunique = dataset[col].nunique()
    
    # Факторизуем только если разумное количество уникальных значений
    if 2 <= nunique <= 50:
        print(f"    Факторизация '{col}' ({nunique} уникальных значений)")
        
        # Сохраняем оригинальные значения для отчета
        original_values = dataset[col].unique()
        
        # Выполняем факторизацию
        dataset[f'{col}_code'] = pd.factorize(dataset[col])[0]
        
        # Создаем маппинг для отчета
        mapping = {i: val for i, val in enumerate(original_values)}
        print(f"       Маппинг (первые 5): {dict(list(mapping.items())[:5])}")
        
        # Удаляем оригинальный столбец (опционально)
        # dataset = dataset.drop(col, axis=1)

# ----------------------------------------------------------------------------
# ТРЕБОВАНИЕ 1: Преобразование значений в числовой тип
# ----------------------------------------------------------------------------
print("\n ТРЕБОВАНИЕ 1: Преобразование в числовой тип")

# 1.1 Обрабатываем столбец price (если он есть)
if 'price' in dataset.columns and dataset['price'].dtype == 'object':
    print(f"    Обработка 'price'...")
    # Удаляем символы валют и пробелы
    dataset['price'] = dataset['price'].astype(str).str.replace(r'[^\d.]', '', regex=True)
    dataset['price'] = pd.to_numeric(dataset['price'], errors='coerce')
    print(f"      Преобразовано в числовой тип")

# 1.2 Обрабатываем столбцы с денежными значениями (total_raised, valuation)
money_pattern = r'[\$\€\£]|M|B|None'

for money_col in ['total_raised', 'valuation']:
    if money_col in dataset.columns and dataset[money_col].dtype == 'object':
        print(f"    Обработка '{money_col}'...")
        
        # Создаем временную копию
        temp_col = dataset[money_col].copy()
        
        # Заменяем None на 0
        temp_col = temp_col.replace('None', '0')
        
        # Удаляем символы валют
        temp_col = temp_col.astype(str).str.replace(r'[\$\€\£]', '', regex=True)
        
        # Конвертируем M (миллионы) и B (миллиарды)
        def convert_money(value):
            if isinstance(value, str):
                value = value.strip()
                if 'B' in value:
                    return float(value.replace('B', '')) * 1000  # миллиарды в миллионы
                elif 'M' in value:
                    return float(value.replace('M', ''))
                elif value == '' or value.lower() == 'nan':
                    return np.nan
                else:
                    try:
                        return float(value)
                    except:
                        return np.nan
            return value
        
        dataset[f'{money_col}_numeric'] = temp_col.apply(convert_money)
        print(f"      Преобразовано {dataset[f'{money_col}_numeric'].notna().sum()} значений")

# 1.3 Преобразуем другие потенциально числовые столбцы
potential_numeric = []
for col in dataset.select_dtypes(include=['object']).columns:
    # Пропускаем уже обработанные
    if '_code' not in col and '_numeric' not in col:
        # Пробуем преобразовать выборку
        try:
            sample = dataset[col].dropna().head(100)
            if len(sample) > 0:
                # Удаляем нецифровые символы и пробуем преобразовать
                clean_sample = sample.astype(str).str.replace(r'[^\d.-]', '', regex=True)
                pd.to_numeric(clean_sample)
                potential_numeric.append(col)
        except:
            pass

if potential_numeric:
    print(f"    Обнаружены потенциально числовые столбцы: {potential_numeric}")
    for col in potential_numeric[:3]:  # Обрабатываем первые 3
        print(f"      Преобразование '{col}'...")
        dataset[col] = dataset[col].astype(str).str.replace(r'[^\d.-]', '', regex=True)
        dataset[col] = pd.to_numeric(dataset[col], errors='coerce')

print("\n ОБРАБОТКА ПРОПУЩЕННЫХ ЗНАЧЕНИЙ")

for col in dataset.columns:
    null_count = dataset[col].isnull().sum()
    if null_count > 0:
        dtype = dataset[col].dtype
        
        if np.issubdtype(dtype, np.number):
            # Для числовых - заполняем медианой
            fill_value = dataset[col].median()
            dataset[col] = dataset[col].fillna(fill_value)
            print(f"    '{col}': заполнено {null_count} пропусков медианой ({fill_value:.2f})")
        elif dtype == 'object':
            # Для категориальных - заполняем модой или 'Unknown'
            if not dataset[col].mode().empty:
                fill_value = dataset[col].mode()[0]
            else:
                fill_value = 'Unknown'
            dataset[col] = dataset[col].fillna(fill_value)
            print(f"    '{col}': заполнено {null_count} пропусков значением '{fill_value}'")


print("\n ТРЕБОВАНИЕ 3: Сброс индексов")

dataset.reset_index(drop=True, inplace=True)
print(f"   � Индексы сброшены. Диапазон: 0..{len(dataset)-1}")
print(f"   Проверка: первые 5 индексов - {list(dataset.index[:5])}")

# Удаление дубликатов
print("\n УДАЛЕНИЕ ДУБЛИКАТОВ")
initial_count = len(dataset)
dataset = dataset.drop_duplicates()
removed_duplicates = initial_count - len(dataset)
if removed_duplicates > 0:
    print(f"     Удалено дубликатов: {removed_duplicates}")

print(f"\n ОБРАБОТКА ЗАВЕРШЕНА!")
print(f"   Итоговый размер: {dataset.shape}")


print("\n" + "="*70)
print("ЧАСТЬ 4: АНАЛИЗ ОБРАБОТАННЫХ ДАННЫХ")
print("="*70)

print(f" ИТОГОВАЯ СТАТИСТИКА:")
print(f"   Строк: {len(dataset):,}")
print(f"   Столбцов: {len(dataset.columns)}")

print(f"\n ТИПЫ ДАННЫХ ПОСЛЕ ОБРАБОТКИ:")
type_counts = dataset.dtypes.value_counts()
for dtype, count in type_counts.items():
    cols = dataset.dtypes[dataset.dtypes == dtype].index.tolist()
    print(f"   {dtype}: {count} столбцов")
    if count <= 5:  # Показываем названия если мало столбцов
        print(f"      {cols}")



print(f"\n СТАТИСТИКА ЧИСЛОВЫХ СТОЛБЦОВ ПОСЛЕ ОБРАБОТКИ:")
final_numeric_cols = dataset.select_dtypes(include=[np.number]).columns
if len(final_numeric_cols) > 0:
    print(dataset[final_numeric_cols].describe().round(2))

print(f"\n ПРИМЕР ОБРАБОТАННЫХ ДАННЫХ (первые 3 строки):")
print(dataset.head(3))


for line in knowledge_areas:
    print(line)


print("\n" + "="*70)
print("ЧАСТЬ 6: СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
print("="*70)

# Создаем папку для результатов
results_dir = 'lab1_results'
os.makedirs(results_dir, exist_ok=True)

# 6.1 Сохраняем обработанные данные в CSV
csv_path = os.path.join(results_dir, 'processed_ecommerce_data.csv')
dataset.to_csv(csv_path, index=False, encoding='utf-8')
csv_size = os.path.getsize(csv_path) / (1024*1024)
print(f" 1. Обработанные данные сохранены в CSV:")
print(f"   Файл: {csv_path}")
print(f"   Размер: {csv_size:.2f} MB")
print(f"   Строк: {len(dataset):,}, Столбцов: {len(dataset.columns)}")

# 6.2 Сохраняем в Excel
excel_path = os.path.join(results_dir, 'processed_ecommerce_data.xlsx')
dataset.to_excel(excel_path, index=False, sheet_name='Processed_Data')
excel_size = os.path.getsize(excel_path) / (1024*1024)
print(f"\n 2. Данные сохранены в Excel:")
print(f"   Файл: {excel_path}")
print(f"   Размер: {excel_size:.2f} MB")

# 6.3 Сохраняем образец данных (первые 100 строк)
sample_path = os.path.join(results_dir, 'data_sample.csv')
dataset.head(100).to_csv(sample_path, index=False, encoding='utf-8')
print(f"\n 3. Образец данных сохранен:")
print(f"   Файл: {sample_path}")
print(f"   Строк: 100")

# 6.4 Создаем отчет о обработке
report_path = os.path.join(results_dir, 'processing_report.txt')

report_content = f"""
ОТЧЕТ ПО ПРЕДОБРАБОТКЕ ДАННЫХ
============================

ДАТАСЕТ: E-commerce Events History in Cosmetics Shop
ДАТА ОБРАБОТКИ: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
ФАЙЛ ИСТОЧНИКА: {file_name}

ИСХОДНЫЕ ДАННЫЕ:
----------------
- Строк: {len(df):,}
- Столбцов: {len(df.columns)}
- Пропущенных значений: {df.isnull().sum().sum():,}

ВЫПОЛНЕННАЯ ОБРАБОТКА:
----------------------
1. УДАЛЕНИЕ НЕЗНАЧИМЫХ ДАННЫХ:
   - Удалено столбцов с >50% пропусков: {len(columns_to_drop_missing) if 'columns_to_drop_missing' in locals() else 0}
   - Удалено неинформативных столбцов: {len(uninformative_cols) if 'uninformative_cols' in locals() else 0}
   - Удалено полностью пустых строк: {removed_empty}
   - Удалено дубликатов: {removed_duplicates}

2. ПРЕОБРАЗОВАНИЕ ДАННЫХ:
   - Факторизовано строковых столбцов: {len(encoded_cols)}
   - Преобразовано в числовой тип: {len(potential_numeric) if 'potential_numeric' in locals() else 0} столбцов
   - Обработано денежных значений: 2 столбца (total_raised, valuation)

3. ОБРАБОТКА ПРОПУСКОВ:
   - Все пропущенные значения заполнены

ИТОГОВЫЕ ДАННЫЕ:
----------------
- Строк: {len(dataset):,}
- Столбцов: {len(dataset.columns)}
- Типы данных после обработки:
"""

for dtype, count in type_counts.items():
    report_content += f"  {dtype}: {count} столбцов\n"



with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report_content)

print(f"\n 4. Отчет о обработке сохранен:")
print(f"   Файл: {report_path}")

# 6.5 Создаем файл метаданных
metadata_path = os.path.join(results_dir, 'metadata.json')

metadata = {
    'dataset_name': 'E-commerce Events History in Cosmetics Shop',
    'processing_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
    'original_file': file_name,
    'original_shape': {'rows': len(df), 'columns': len(df.columns)},
    'processed_shape': {'rows': len(dataset), 'columns': len(dataset.columns)},
    'processing_steps': {
        'missing_data_removal': removed_empty,
        'duplicates_removed': removed_duplicates,
        'columns_encoded': len(encoded_cols),
        'columns_converted_to_numeric': len(potential_numeric) if 'potential_numeric' in locals() else 0
    },
    'output_files': [
        'processed_ecommerce_data.csv',
        'processed_ecommerce_data.xlsx',
        'data_sample.csv',
        'processing_report.txt',
        'metadata.json'
    ]
}

import json
with open(metadata_path, 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print(f"\n 5. Метаданные сохранены:")
print(f"   Файл: {metadata_path}")
