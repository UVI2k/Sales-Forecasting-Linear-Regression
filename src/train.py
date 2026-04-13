import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt
import joblib

TARGET_COLUMN = 'item_outlet_sales'
DEFAULT_TRAIN_PATH = Path('data/train_processed.csv')
DEFAULT_TEST_PATH = Path('data/test_processed.csv')
DEFAULT_MODEL_PATH = Path('models/sales_forecast_model.pkl')
DEFAULT_PLOT_PATH = Path('models/prediction_plot.png')


def load_processed_data(train_path: Path, test_path: Path):
    """Load preprocessed training and test datasets from CSV files."""
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Processed files not found. Run preprocess.py or notebooks/preprocess.ipynb first.\n"
            f"Expected: {train_path} and {test_path}"
        )
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def prepare_data(train_df: pd.DataFrame, test_df: pd.DataFrame, target_column: str = TARGET_COLUMN):
    """Separate features and target, then align test columns to train columns."""
    if target_column not in train_df.columns or target_column not in test_df.columns:
        raise ValueError(f"Target column '{target_column}' not found in processed data.")

    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column]
    X_test = test_df.drop(columns=[target_column])
    y_test = test_df[target_column]

    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    return X_train, X_test, y_train, y_test


def build_model(degree: int = 1):
    """Create a regression pipeline with optional polynomial features."""
    if degree == 1:
        return Pipeline([('model', LinearRegression())])

    return Pipeline([
        ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
        ('model', LinearRegression())
    ])


def cross_validate_model(model, X, y, cv: int = 5):
    """Evaluate the model with cross-validation."""
    neg_mse_scores = cross_val_score(model, X, y, scoring='neg_mean_squared_error', cv=cv, n_jobs=-1)
    r2_scores = cross_val_score(model, X, y, scoring='r2', cv=cv, n_jobs=-1)
    mse_scores = -neg_mse_scores
    return {
        'mse_mean': mse_scores.mean(),
        'mse_std': mse_scores.std(),
        'r2_mean': r2_scores.mean(),
        'r2_std': r2_scores.std(),
    }


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series):
    """Evaluate the model performance on the test set."""
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mse)
    return mse, rmse, r2, y_pred


def save_model(model, model_path: Path):
    """Save the trained model."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)


def plot_results(y_test: pd.Series, predictions: list[tuple[str, np.ndarray]], plot_path: Path):
    """Plot actual versus predicted values for multiple models in a grid and save the figure."""
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    
    n_models = len(predictions)
    if n_models <= 2:
        rows, cols = 1, n_models
    elif n_models <= 4:
        rows, cols = 2, 2
    else:
        rows, cols = (n_models + 2) // 3, 3
    
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = axes.flatten() if n_models > 1 else [axes]

    for idx, (label, y_pred) in enumerate(predictions):
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        axes[idx].scatter(y_test, y_pred, alpha=0.6, s=30)
        range_min = min(y_test.min(), y_pred.min())
        range_max = max(y_test.max(), y_pred.max())
        axes[idx].plot([range_min, range_max], [range_min, range_max], 'r--', lw=2, label='Perfect Fit')
        axes[idx].set_xlabel('Actual Sales', fontsize=10)
        axes[idx].set_ylabel('Predicted Sales', fontsize=10)
        axes[idx].set_title(f'{label}\nR²={r2:.4f}, RMSE={rmse:.0f}', fontsize=11, fontweight='bold')
        axes[idx].grid(True, alpha=0.3)
        axes[idx].legend(loc='upper left')

    # Hide unused subplots
    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=100, bbox_inches='tight')
    plt.show()


def main(train_path: Path, test_path: Path, model_path: Path, plot_path: Path, degree: int, cv: int):
    train_df, test_df = load_processed_data(train_path, test_path)
    X_train, X_test, y_train, y_test = prepare_data(train_df, test_df)

    model = build_model(degree)
    print(f"Training {'polynomial' if degree > 1 else 'linear'} regression (degree={degree})")

    if cv > 1:
        cv_results = cross_validate_model(model, X_train, y_train, cv=cv)
        print('Cross-validation results:')
        print(f"  MSE mean: {cv_results['mse_mean']:.2f} ± {cv_results['mse_std']:.2f}")
        print(f"  R² mean: {cv_results['r2_mean']:.4f} ± {cv_results['r2_std']:.4f}")

    model.fit(X_train, y_train)

    mse, rmse, r2, y_pred = evaluate_model(model, X_test, y_test)
    print('Test set results:')
    print(f'  MSE: {mse:.2f}')
    print(f'  RMSE: {rmse:.2f}')
    print(f'  R²: {r2:.4f}')

    save_model(model, model_path)
    print(f'Model saved to {model_path}')

    # Compare degree 1 and 2 predictions in the same plot.
    print('\nGenerating comparison plots for degrees 1-2...')
    predictions = []
    for deg in [1, 2]:
        print(f'  Training degree {deg} model...')
        deg_model = build_model(deg)
        deg_model.fit(X_train, y_train)
        _, _, _, y_pred_deg = evaluate_model(deg_model, X_test, y_test)
        predictions.append((f'Degree {deg}', y_pred_deg))

    plot_results(y_test, predictions, plot_path)
    print(f'Prediction plot saved to {plot_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train polynomial regression on preprocessed sales data.')
    parser.add_argument('--train', type=Path, default=DEFAULT_TRAIN_PATH, help='Path to preprocessed training CSV.')
    parser.add_argument('--test', type=Path, default=DEFAULT_TEST_PATH, help='Path to preprocessed test CSV.')
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL_PATH, help='Path to save trained model.')
    parser.add_argument('--plot', type=Path, default=DEFAULT_PLOT_PATH, help='Path to save prediction plot.')
    parser.add_argument('--degree', type=int, default=2, help='Polynomial degree for regression.')
    parser.add_argument('--cv', type=int, default=5, help='Number of cross-validation folds.')
    args = parser.parse_args()

    main(args.train, args.test, args.model, args.plot, args.degree, args.cv)
