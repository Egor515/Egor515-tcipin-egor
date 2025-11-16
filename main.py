from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import f1_score, classification_report, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# === ПУТИ ===
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

# Создаем папки если их нет
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUB_PATH = DATA_DIR / "sample_submission.csv"
SUBMISSION_PATH = RESULTS_DIR / "submission.csv"
MODEL_PATH = RESULTS_DIR / "model.joblib"

# === КОЛОНКИ ===
ID_COL = "id"
TARGET_COL = "visit"
SEGMENT_COL = "segment"

ACTION_MAPPING = {
    "p_mens_email": "Mens E-Mail",
    "p_womens_email": "Womens E-Mail", 
    "p_no_email": "No E-Mail",
}

RANDOM_STATE = 42
N_JOBS = -1


def check_data_files():
    """Проверяем наличие всех необходимых файлов"""
    print("=== Проверка файлов данных ===")
    files_to_check = [TRAIN_PATH, TEST_PATH, SAMPLE_SUB_PATH]
    missing_files = []
    
    for file_path in files_to_check:
        if file_path.exists():
            print(f"✓ {file_path.name} найден")
        else:
            print(f"✗ {file_path.name} отсутствует")
            missing_files.append(file_path.name)
    
    if missing_files:
        raise FileNotFoundError(f"Отсутствуют файлы: {missing_files}")
    
    print("Все файлы найдены!\n")


def create_features(df):
    """Создание новых признаков"""
    df = df.copy()
    
    # Пример создания фичей (адаптируйте под ваши данные)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Убираем ID и target из числовых колонок для создания фичей
    if ID_COL in numeric_cols:
        numeric_cols.remove(ID_COL)
    if TARGET_COL in numeric_cols:
        numeric_cols.remove(TARGET_COL)
    
    # Создаем взаимодействия между числовыми признаками
    if len(numeric_cols) >= 2:
        for i, col1 in enumerate(numeric_cols):
            for col2 in numeric_cols[i+1:]:
                df[f'{col1}_ratio_{col2}'] = df[col1] / (df[col2] + 1e-8)
                df[f'{col1}_mul_{col2}'] = df[col1] * df[col2]
    
    return df


def build_preprocessor(X):
    """Препроцессор для признаков"""
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    # Убираем ID
    if ID_COL in numeric_features:
        numeric_features.remove(ID_COL)
    if ID_COL in categorical_features:
        categorical_features.remove(ID_COL)

    print(f"Числовые признаки ({len(numeric_features)}): {numeric_features}")
    print(f"Категориальные признаки ({len(categorical_features)}): {categorical_features}")

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])

    return preprocessor


def normalize_probabilities(df):
    """Нормализует вероятности так, чтобы сумма по строкам была равна 1"""
    row_sums = df.sum(axis=1)
    
    zero_sum_rows = row_sums == 0
    if zero_sum_rows.any():
        print(f"Предупреждение: {zero_sum_rows.sum()} строк имеют сумму вероятностей 0. Заменяем на равномерное распределение.")
        df.loc[zero_sum_rows] = 1.0 / len(df.columns)
        row_sums = df.sum(axis=1)
    
    df_normalized = df.div(row_sums, axis=0)
    
    check_sums = df_normalized.sum(axis=1)
    assert all(check_sums.round(10) == 1), "Ошибка нормализации"
    
    return df_normalized


def load_and_validate_data():
    """Загрузка и проверка данных"""
    print("=== Загружаем данные ===")
    
    check_data_files()
    
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sample_sub = pd.read_csv(SAMPLE_SUB_PATH)

    # Базовые проверки
    assert ID_COL in train.columns, f"В train нет колонки {ID_COL}"
    assert ID_COL in test.columns, f"В test нет колонки {ID_COL}"
    assert ID_COL in sample_sub.columns, f"В sample_submission нет колонки {ID_COL}"
    assert TARGET_COL in train.columns, f"В train нет колонки {TARGET_COL}"

    for sub_col in ACTION_MAPPING.keys():
        assert sub_col in sample_sub.columns, f"В sample_submission нет колонки {sub_col}"

    print(f"Размер train: {train.shape}")
    print(f"Размер test: {test.shape}")
    print(f"Размер sample_sub: {sample_sub.shape}")
    
    # Анализ целевой переменной
    print(f"\nРаспределение целевой переменной:")
    target_dist = train[TARGET_COL].value_counts(normalize=True)
    print(target_dist)
    
    return train, test, sample_sub


def create_submission():
    """Создает submission с указанной моделью RandomForest"""
    train, test, sample_sub = load_and_validate_data()

    # Синхронизация ID
    print("=== Синхронизируем порядок test с sample_submission по id ===")
    
    test_ids = set(test[ID_COL])
    sample_sub_ids = set(sample_sub[ID_COL])
    
    if test_ids != sample_sub_ids:
        print(f"Предупреждение: Наборы id в test и sample_submission отличаются")
        common_ids = test_ids & sample_sub_ids
        test = test[test[ID_COL].isin(common_ids)].copy()
        sample_sub = sample_sub[sample_sub[ID_COL].isin(common_ids)].copy()
        print(f"Используем {len(common_ids)} общих id")
    
    test = test.set_index(ID_COL)
    test = test.reindex(sample_sub[ID_COL])
    test = test.reset_index()

    # Создание фичей
    print("=== Создание дополнительных признаков ===")
    train_featured = create_features(train)
    test_featured = create_features(test)
    
    print(f"После создания признаков - train: {train_featured.shape}, test: {test_featured.shape}")

    # Фичи и таргет
    feature_cols = [c for c in train_featured.columns if c not in [ID_COL, TARGET_COL]]
    X = train_featured[feature_cols].copy()
    y = train_featured[TARGET_COL].copy()

    print(f"\nИспользуем {len(feature_cols)} признаков")

    # Разделение на train/valid
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Построение препроцессора
    preprocessor = build_preprocessor(X)
    
    # ТОЧНАЯ МОДЕЛЬ КАК ВЫ ЗАПРОСИЛИ
    model = RandomForestClassifier(
        n_estimators=300,      # именно 300 деревьев
        max_depth=None,        # без ограничения глубины
        min_samples_leaf=1,    # листья могут быть маленькие
        max_features="sqrt",   # стандартный режим для классификации
        random_state=42,
        n_jobs=-1              # все ядра
        # ВАЖНО: class_weight НЕ использовался!
    )
    
    print("\n=== Обучаем RandomForest с указанными параметрами ===")
    print("Параметры модели:")
    print(f"- n_estimators: 300")
    print(f"- max_depth: None (без ограничений)")
    print(f"- min_samples_leaf: 1")
    print(f"- max_features: 'sqrt'")
    print(f"- class_weight: не используется")
    
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    # Обучение
    pipe.fit(X_train, y_train)

    # Предсказания на валидации
    y_pred_valid = pipe.predict(X_valid)
    y_pred_proba_valid = pipe.predict_proba(X_valid)[:, 1]
    
    # Метрики
    f1 = f1_score(y_valid, y_pred_valid)
    auc = roc_auc_score(y_valid, y_pred_proba_valid)
    
    print(f"\n=== Результаты на валидации ===")
    print(f"F1-score: {f1:.4f}")
    print(f"AUC-ROC: {auc:.4f}")
    
    # Детальный отчет
    print("\n=== Детальный отчет по классификации ===")
    print(classification_report(y_valid, y_pred_valid))

    # Анализ порога для улучшения F1
    from sklearn.metrics import precision_recall_curve
    
    precision, recall, thresholds = precision_recall_curve(y_valid, y_pred_proba_valid)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    best_threshold = thresholds[np.argmax(f1_scores[:-1])]
    y_pred_optimized = (y_pred_proba_valid > best_threshold).astype(int)
    optimized_f1 = f1_score(y_valid, y_pred_optimized)
    
    print(f"Лучший порог для F1: {best_threshold:.3f}")
    print(f"F1 с оптимизированным порогом: {optimized_f1:.4f}")

    # Дообучение на полных данных
    print("\n=== Переобучаем модель на всём train ===")
    pipe.fit(X, y)
    
    # Сохраняем модель
    joblib.dump(pipe, MODEL_PATH)
    print(f"Модель сохранена в {MODEL_PATH}")

    # Предсказания для всех действий
    print("\n=== Строим предсказания на test для всех действий ===")
    base_test = test_featured.copy()
    preds_for_actions = {}

    for sub_col, action_label in ACTION_MAPPING.items():
        print(f"  -> считаем P(visit=1) для действия: {action_label}")
        df_action = base_test.copy()
        
        if SEGMENT_COL in feature_cols:
            df_action[SEGMENT_COL] = action_label
        
        X_test_action = df_action[feature_cols]
        proba = pipe.predict_proba(X_test_action)[:, 1]
        preds_for_actions[sub_col] = proba

    probs_df = pd.DataFrame(preds_for_actions)

    # Нормализация вероятностей
    print("\n=== Нормализуем вероятности ===")
    probs_df_normalized = normalize_probabilities(probs_df)
    
    # Проверка нормализации
    row_sums = probs_df_normalized.sum(axis=1)
    print(f"Суммы по строкам: min={row_sums.min():.6f}, max={row_sums.max():.6f}")

    # Формирование submission
    print("\n=== Формируем submission ===")
    sub = sample_sub.copy()

    for sub_col in ACTION_MAPPING.keys():
        sub[sub_col] = probs_df_normalized[sub_col].astype(float).values

    # Финальные проверки
    assert len(sub) == len(sample_sub), "Размер submission не совпадает"
    assert list(sub.columns) == list(sample_sub.columns), "Колонки не совпадают"
    
    for col in ACTION_MAPPING.keys():
        assert sub[col].between(0, 1).all(), f"Вероятности в {col} не в диапазоне [0, 1]"
    
    row_sums_final = sub[list(ACTION_MAPPING.keys())].sum(axis=1)
    assert all(row_sums_final.round(10) == 1), "Суммы вероятностей по строкам не равны 1"

    sub.to_csv(SUBMISSION_PATH, index=False)
    print(f"submission.csv сохранён в {SUBMISSION_PATH}")
    
    # Статистика
    print("\n=== Статистика предсказаний ===")
    for col in ACTION_MAPPING.keys():
        stats = sub[col]
        print(f"{col}: min={stats.min():.3f}, max={stats.max():.3f}, mean={stats.mean():.3f}")
    
    print("\n=== Первые 5 строк submission ===")
    print(sub.head())
    
    # Важная информация для анализа
    print(f"\n=== Важная информация ===")
    print(f"Исходное распределение таргета: 0 - {target_dist[0]:.3f}, 1 - {target_dist[1]:.3f}")
    print(f"Рекомендуется: если F1 < 0.3, попробуйте модель с class_weight='balanced'")


def main():
    print("============================================================")
    print("RandomForest с указанными параметрами")
    print("============================================================")
    
    try:
        create_submission()
        print("\n✅ Готово! Модель успешно обучена и submission создан.")
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()