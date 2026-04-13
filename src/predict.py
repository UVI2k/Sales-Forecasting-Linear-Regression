import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import joblib

def load_model(filepath):
    """Load the trained model."""
    return joblib.load(filepath)

def make_prediction(model, input_data):
    """Make sales forecast prediction."""
    # input_data should be a DataFrame with the same features as training
    return model.predict(input_data)

def forecast_future(model, future_data):
    """Forecast sales for future periods."""
    # future_data should be prepared with the same preprocessing as training data
    predictions = model.predict(future_data)
    return predictions

# Example usage
if __name__ == "__main__":
    # Load model
    model = load_model('../models/sales_forecast_model.pkl')
    
    # Example: predict on new data
    # new_data = pd.DataFrame({...})  # Your new data here
    # prediction = make_prediction(model, new_data)
    # print(f"Predicted sales: {prediction}")
    
    print("Model loaded successfully. Use make_prediction() or forecast_future() functions.")