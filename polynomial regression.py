
# Install: pip install pandas scikit-learn matplotlib

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

# 1. Download dataset
data = fetch_openml(data_id=42165, as_frame=True)
df = data.frame[['GrLivArea', 'BedroomAbvGr', 'SalePrice']].dropna()

# 2. Select features and target
X = df[['GrLivArea', 'BedroomAbvGr']]
y = df['SalePrice']

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Standard Linear Regression
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

linear_pred = linear_model.predict(X_test)
linear_r2 = r2_score(y_test, linear_pred)

# 5. Polynomial Regression (degree 2)
poly_model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    StandardScaler(),
    LinearRegression()
)

poly_model.fit(X_train, y_train)

poly_pred = poly_model.predict(X_test)
poly_r2 = r2_score(y_test, poly_pred)

# 6. Compare R2 scores
print("Linear Regression R2 Score:", linear_r2)
print("Polynomial Regression R2 Score:", poly_r2)

# 7. Comparison graph
models = ['Linear Regression', 'Polynomial Regression']
scores = [linear_r2, poly_r2]

plt.bar(models, scores, color=['blue', 'orange'])
plt.ylabel("R2 Score")
plt.title("Linear vs Polynomial Regression")
plt.ylim(0, 1)
plt.show()

# 8. Best model
if poly_r2 > linear_r2:
    print("Polynomial Regression performs better")
else:
    print("Linear Regression performs better")
