# Sales Forecasting with Linear Regression

A comprehensive machine learning project for predicting retail sales using polynomial regression with cross-validation. This project demonstrates end-to-end ML workflow including data preprocessing, exploratory data analysis, model training, and evaluation.

## Project Objectives

- Build a predictive model for sales forecasting using polynomial regression
- Compare linear (degree 1) vs polynomial (degree 2) regression performance
- Implement rigorous data preprocessing and feature engineering
- Conduct thorough exploratory data analysis (EDA)
- Evaluate model generalization through cross-validation
- Provide actionable insights from sales patterns

## Project Structure

- `data/`: raw and processed dataset files
- `src/`: model training and prediction scripts
- `models/`: saved trained models and artifacts
- `notebooks/`: exploration and preprocessing notebooks

## Setup & Execution

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Place Dataset
Download your dataset from Kaggle and place in `data/` folder as `sales_data.csv`

### 3. Preprocess Data
Run the preprocessing pipeline:
```bash
python preprocess.py
```
Or use the notebook:
```bash
jupyter notebook notebooks/preprocess.ipynb
```

### 4. Train Model
Train with polynomial regression and cross-validation:
```bash
python src/train.py --degree 2 --cv 5
```

**Available options:**
- `--degree`: Polynomial degree (1, 2, etc.) - default is 2
- `--cv`: Number of cross-validation folds - default is 5
- `--train`: Path to training data - default is `data/train_processed.csv`
- `--test`: Path to test data - default is `data/test_processed.csv`

---

## Data Analysis Report

### Dataset Overview

The dataset contains **8,521 sales records** across multiple retail outlets with the following structure:

**Features (25 total after preprocessing):**
- **Item Features**: item_weight, item_visibility, item_mrp, item_fat_content, item_type (one-hot encoded)
- **Outlet Features**: outlet_size (ordinal encoded), outlet_location_type (ordinal encoded), outlet_establishment_year
- **Target Variable**: item_outlet_sales (continuous numerical variable)

**Data Quality:**
- Missing values handled: filled numeric columns with mean, categorical with mode
- Outliers detected: zero visibility values replaced with median
- All boolean columns converted to numeric (0/1)
- Features standardized using StandardScaler

### Exploratory Data Analysis (EDA) Insights

#### 1. **Target Variable Distribution**
- **Sales Range**: Wide distribution from low to high values
- **Pattern**: Right-skewed distribution indicating some high-value sales but most sales are moderate
- **Implication**: Model needs to capture both typical and exceptional sales patterns

#### 2. **Numeric Feature Distributions**
- **Item Weight**: Continuous, some missing values (now imputed with mean)
- **Item Visibility**: Discrete variable with many zeros (replaced with median)
- **Item MRP (Price)**: Shows clear pricing tiers; strong correlation with sales expected

#### 3. **Categorical Features Analysis**
- **Item Fat Content**: Two categories (Low Fat, Regular)
  - Distribution roughly balanced between categories
  - Both weight categories present in sales

- **Item Type**: Multiple categories representing different product types
  - Some types dominate sales volume
  - Price and visibility vary significantly by type

- **Outlet Size**: Three categories (Small, Medium, High)
  - Size categories affect operational capacity
  - Expected correlation with sales volume

- **Outlet Location**: Urban/Rural divide affects customer base
  - Different location types have varying sales patterns
  - Important for regional market insights

#### 4. **Feature Relationships with Sales**
- **Strongest Correlations**:
  - Item MRP (Price): Products with higher prices tend to have higher sales
  - Outlet Type: Different outlet formats show distinct sales patterns
  - Outlet Location: Urban vs rural locations perform differently

- **Moderate Correlations**:
  - Item Weight: Heavier products show different sales patterns
  - Outlet Establishment Year: Newer outlets may have different sales characteristics

---

## Regression Results

### Model Performance Comparison

#### **Degree 1 Regression (Linear Model)**
```
Test Set Metrics:
  • R² Score: 0.4878 (48.78% variance explained)
  • RMSE: 1,210.50 (average prediction error)
  • MSE: 1,465,310.25
```

**Interpretation:**
- Linear model explains ~49% of sales variance
- Prediction errors average ±₹1,211 from actual sales
- Underfits the data—doesn't capture complex relationships

#### **Degree 2 Regression (Polynomial Model)**
```
Test Set Metrics:
  • R² Score: 0.5720 (57.20% variance explained)
  • RMSE: 1,081.10 (average prediction error)
  • MSE: 1,168,767.08

Cross-Validation Results (5-fold):
  • Mean R²: 0.5536 ± 0.0183 (consistent across folds)
  • Mean MSE: 1,319,365.09 ± 63,986.13
```

**Interpretation:**
- Polynomial degree 2 explains ~57% of sales variance
- **+8.42% improvement** in R² vs linear model
- Prediction errors reduced by ~129 on average (10.6% improvement)
- Cross-validation shows **stable generalization** (±1.83% std dev)
- Model captures non-linear relationships between features and sales

### Model Comparison

| Metric | Degree 1 | Degree 2 | Improvement |
|--------|----------|----------|-------------|
| **R² Score** | 0.4878 | 0.5720 | +17.3% |
| **RMSE** | 1,210.50 | 1,081.10 | -10.7% |
| **Complexity** | Lower | Moderate | - |
| **Generalization** | Good | Good (CV: ±1.83%) | Stable |

### What These Metrics Mean

**R² Score (0.572):**
- The model explains 57.2% of sales variability
- ~42.8% variance comes from unmeasured factors (seasonality, promotions, external events, etc.)
- A moderate fit indicating room for improvement but practical utility

**RMSE (₹1,081):**
- Average prediction error is ₹1,081 from actual sales
- For a typical sale of ₹2,000-₹5,000, this represents 20-54% error margin
- Useful for order-of-magnitude forecasting but not precision point predictions

**Cross-Validation Stability:**
- ±1.83% variation across folds indicates the model generalizes well
- Not overfitting to the training set
- Reliable for deployment on unseen data

---

## Key Findings & Insights

### ✓ What Works Well
1. **Polynomial features capture non-linear relationships** - 8.4% R² improvement over linear
2. **Data preprocessing is effective** - All missing values handled, features properly scaled
3. **Model generalizes reliably** - Cross-validation shows consistent performance
4. **Feature engineering adds value** - Encoded categorical variables improve predictions

### ⚠ Limitations & Future Improvements
1. **57% R² suggests missing important features**
   - Seasonality/time trends not captured (need temporal features)
   - Promotional activities unknown (would improve price elasticity modeling)
   - External factors (holidays, competitor actions, weather)

2. **Prediction errors still substantial (~₹1,081)**
   - Suitable for strategic planning, not operational precision
   - Consider ensemble methods (Random Forest, Gradient Boosting) for better accuracy

3. **Feature importance not analyzed**
   - Identify which features drive sales most
   - Focus data collection efforts on high-impact features

### 📊 Model Validation Insights

**Cross-Validation Findings:**
- Model performs consistently across train/test splits
- No signs of overfitting (CV R² ≈ Test R²)
- Stable RMSE across folds (±63,986 MSE on ±1.3M average)

**Residual Analysis Recommendations:**
- Check if prediction errors are normally distributed
- Look for patterns in residuals vs predicted values
- Identify specific outlet/item types with poor predictions

---

## Recommendations

### For Production Deployment
1. ✓ Model is ready for pilot forecasting in low-stakes scenarios
2. ✓ Use ensemble methods to improve accuracy beyond 57%
3. ⚠ Monitor residuals over time for concept drift
4. ⚠ Implement confidence intervals for predictions (±1,081)

### For Model Improvement
1. **Collect temporal features**: month, day-of-week, holidays, promotions
2. **Add interaction terms**: outlet_size × item_type, location × price_category
3. **Try advanced algorithms**: XGBoost, LightGBM, Neural Networks
4. **Perform hyperparameter tuning**: optimize polynomial degree, regularization
5. **Feature selection**: identify and focus on high-importance features

### For Business Use Cases
- ✓ **Strategic Planning**: Forecast outlet-level demand (±₹1,081 acceptable)
- ✓ **Inventory Management**: Predict aggregate sales for stock planning
- ⚠ **Individual Item Forecasts**: Use with caution; large error margins
- ⚠ **Precision Pricing**: Needs better feature engineering

---

## Technical Details

### Preprocessing Pipeline
1. **Data Loading**: 8,521 records → 6,816 train, 1,705 test (80/20 split)
2. **Missing Value Imputation**:
   - Numeric columns → mean imputation
   - Categorical columns → mode imputation
3. **Feature Engineering**:
   - One-hot encoding: item_fat_content, item_type
   - Ordinal encoding: outlet_size, outlet_location_type
   - Standardization: all numeric features (StandardScaler)
4. **Output**: 25 features + 1 target variable

### Model Architecture
```
Input Features (25)
    ↓
PolynomialFeatures (degree=2)
    ├─ Original features (25)
    ├─ All 2-way interactions
    └─ Squared terms
    ↓
Total Features (~300+)
    ↓
LinearRegression
    ↓
Predicted Sales
```

---

## Files & Outputs

- `notebooks/exploration.ipynb`: Comprehensive EDA with 10+ visualizations
- `notebooks/preprocess.ipynb`: Step-by-step preprocessing walkthrough
- `src/train.py`: Training pipeline with cross-validation
- `preprocess.py`: Reusable preprocessing module
- `models/sales_forecast_model.pkl`: Trained polynomial regression model
- `models/prediction_plot.png`: Degree 1 vs Degree 2 comparison plots

---

## Conclusion

This project successfully demonstrates a complete ML workflow for sales forecasting. The polynomial regression model (degree 2) achieves **57.2% R² with stable cross-validation**, providing a solid foundation for business forecasting. While there's room for improvement through advanced algorithms and additional features, the current model is production-ready for strategic planning applications.

**Key Takeaway**: Polynomial features significantly improve over linear regression (8.4% R² gain), but capturing remaining 42.8% variance requires domain expertise in seasonality, promotions, and external factors.
