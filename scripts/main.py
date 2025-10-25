# main.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

# -------------------------------
# Setup paths (robust across machines)
# -------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, '..', 'data', 'house_prices.csv')
model_path = os.path.join(script_dir, '..', 'models', 'linear_model.pkl')
plot_dir = os.path.join(script_dir, '..', 'reports', 'plots')
plot_path = os.path.join(plot_dir, 'actual_vs_predicted.png')

# Ensure necessary directories exist
os.makedirs(os.path.dirname(model_path), exist_ok=True)
os.makedirs(plot_dir, exist_ok=True)

# -------------------------------
# Load dataset
# -------------------------------
data = pd.read_csv(data_path)

print("Dataset info:")
print(data.info())
print("\nMissing values per column:")
print(data.isnull().sum())
print("\nStatistical summary:")
print(data.describe())

# -------------------------------
# Preprocessing
# -------------------------------
numeric_features = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']
categorical_features = ['mainroad', 'guestroom', 'basement', 'hotwaterheating',
                        'airconditioning', 'prefarea', 'furnishingstatus']

# Convert categorical variables to dummy/indicator variables
data_encoded = pd.get_dummies(data[numeric_features + categorical_features], drop_first=True)

# Target variable
target = 'price'
y = data[target]

# Features
X = data_encoded

# -------------------------------
# Train-test split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# Train Linear Regression model
# -------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# Save the model
joblib.dump(model, model_path)

# -------------------------------
# Evaluate model
# -------------------------------
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R^2 Score: {r2:.4f}  (proportion of variance explained)")

# -------------------------------
# Plot actual vs predicted
# -------------------------------
plt.figure(figsize=(8,6))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Actual vs Predicted House Prices')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linestyle='--')
plt.savefig(plot_path)
plt.show()

# -------------------------------
# Display coefficients
# -------------------------------
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
}).sort_values(by='Coefficient', ascending=False)

print("\nModel Coefficients:")
print(coefficients)
