
# Install libraries
# pip install pandas scikit-learn matplotlib

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Download dataset
data = fetch_openml(data_id=42165, as_frame=True)
df = data.frame

# 2. Select features and target
df = df[['GrLivArea', 'BedroomAbvGr', 'SalePrice']].dropna()

X = df[['GrLivArea', 'BedroomAbvGr']]
y = df['SalePrice']

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Predict
y_pred = model.predict(X_test)

# 6. Evaluate
print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

# 7. Predict new house price
new_house = pd.DataFrame({
    'GrLivArea': [2000],
    'BedroomAbvGr': [3]
})

price = model.predict(new_house)

print("House Area: 2000 sq.ft")
print("Bedrooms: 3")
print("Predicted House Price: $", round(price[0], 2))

# 8. Display regression coefficients
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
