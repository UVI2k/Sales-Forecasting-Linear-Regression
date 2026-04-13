import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RAW_DATA_PATH = Path('data/sales_data.csv')
TRAIN_PATH = Path('data/train_processed.csv')
TEST_PATH = Path('data/test_processed.csv')
TARGET_COLUMN = 'item_outlet_sales'


def load_raw_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.lower()
    return df


def split_dataset(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f'Expected target column {TARGET_COLUMN!r} not found in dataset.')

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, shuffle=True)


def fill_missing_values(X_train: pd.DataFrame, X_test: pd.DataFrame):
    X_train = X_train.copy()
    X_test = X_test.copy()

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

    for col in numeric_cols:
        mean_value = X_train[col].mean()
        X_train[col] = X_train[col].fillna(mean_value)
        X_test[col] = X_test[col].fillna(mean_value)

    for col in categorical_cols:
        if not X_train[col].mode().empty:
            mode_value = X_train[col].mode()[0]
            X_train[col] = X_train[col].fillna(mode_value)
            X_test[col] = X_test[col].fillna(mode_value)

    if 'item_visibility' in X_train.columns:
        visibility_median = X_train.loc[X_train['item_visibility'] > 0, 'item_visibility'].median()
        X_train['item_visibility'] = X_train['item_visibility'].replace(0, visibility_median)
        X_test['item_visibility'] = X_test['item_visibility'].replace(0, visibility_median)

    return X_train, X_test


def normalize_categories(X_train: pd.DataFrame, X_test: pd.DataFrame):
    X_train = X_train.copy()
    X_test = X_test.copy()

    if 'item_fat_content' in X_train.columns:
        fat_map = {
            'LF': 'Low Fat',
            'low fat': 'Low Fat',
            'reg': 'Regular',
            'Low Fat': 'Low Fat',
            'Regular': 'Regular',
        }
        X_train['item_fat_content'] = X_train['item_fat_content'].replace(fat_map)
        X_test['item_fat_content'] = X_test['item_fat_content'].replace(fat_map)

    return X_train, X_test


def drop_unused_columns(X_train: pd.DataFrame, X_test: pd.DataFrame):
    X_train = X_train.copy()
    X_test = X_test.copy()

    for col in ['item_identifier', 'outlet_identifier', 'outlet_type']:
        if col in X_train.columns:
            X_train.drop(columns=[col], inplace=True)
        if col in X_test.columns:
            X_test.drop(columns=[col], inplace=True)

    return X_train, X_test


def encode_categorical_columns(X_train: pd.DataFrame, X_test: pd.DataFrame):
    X_train = X_train.copy()
    X_test = X_test.copy()

    for col in ['item_fat_content', 'item_type']:
        if col in X_train.columns:
            X_train = pd.get_dummies(X_train, columns=[col], prefix=[col], drop_first=False)
            X_test = pd.get_dummies(X_test, columns=[col], prefix=[col], drop_first=False)

    if 'outlet_size' in X_train.columns:
        size_order = ['Small', 'Medium', 'High']
        size_map = {label: i for i, label in enumerate(size_order)}
        X_train['outlet_size'] = X_train['outlet_size'].map(size_map)
        X_test['outlet_size'] = X_test['outlet_size'].map(size_map)
        X_test['outlet_size'].fillna(-1, inplace=True)

    if 'outlet_location_type' in X_train.columns:
        location_labels = sorted(X_train['outlet_location_type'].dropna().unique())
        location_map = {label: idx for idx, label in enumerate(location_labels)}
        X_train['outlet_location_type'] = X_train['outlet_location_type'].map(location_map)
        X_test['outlet_location_type'] = X_test['outlet_location_type'].map(location_map)
        X_test['outlet_location_type'].fillna(-1, inplace=True)

    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    for df in [X_train, X_test]:
        bool_cols = df.select_dtypes(include='bool').columns.tolist()
        if bool_cols:
            df[bool_cols] = df[bool_cols].astype(int)

    return X_train, X_test


def standardize_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    X_train = X_train.copy()
    X_test = X_test.copy()

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        scaler = StandardScaler()
        X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
        X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    return X_train, X_test


def build_processed_frames(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series):
    train_processed = pd.concat([X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1)
    test_processed = pd.concat([X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1)
    return train_processed, test_processed


def save_processed_data(train_df: pd.DataFrame, test_df: pd.DataFrame, train_path: Path, test_path: Path):
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)


def preprocess(raw_path: Path = RAW_DATA_PATH, train_path: Path = TRAIN_PATH, test_path: Path = TEST_PATH):
    raw_df = load_raw_data(raw_path)
    X_train, X_test, y_train, y_test = split_dataset(raw_df)
    X_train, X_test = fill_missing_values(X_train, X_test)
    X_train, X_test = normalize_categories(X_train, X_test)
    X_train, X_test = drop_unused_columns(X_train, X_test)
    X_train, X_test = encode_categorical_columns(X_train, X_test)
    X_train, X_test = standardize_features(X_train, X_test)
    train_processed, test_processed = build_processed_frames(X_train, X_test, y_train, y_test)
    save_processed_data(train_processed, test_processed, train_path, test_path)
    return train_processed, test_processed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess sales forecasting training data.')
    parser.add_argument('--raw', type=str, default=str(RAW_DATA_PATH), help='Path to raw CSV file.')
    parser.add_argument('--train', type=str, default=str(TRAIN_PATH), help='Path to save processed train CSV.')
    parser.add_argument('--test', type=str, default=str(TEST_PATH), help='Path to save processed test CSV.')
    args = parser.parse_args()

    train_df, test_df = preprocess(Path(args.raw), Path(args.train), Path(args.test))
    print('Preprocessing complete.')
    print('Train shape:', train_df.shape)
    print('Test shape:', test_df.shape)
