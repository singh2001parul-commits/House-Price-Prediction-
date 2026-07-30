import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
df = pd.read_csv("kc_house_data.csv")

# print(df.columns)

# Remove original text date column

df.drop('date', axis=1, inplace=True)
df.drop('id', axis=1, inplace=True)

X = df[["sqft_living", "bedrooms", "bathrooms", "floors", "sqft_living15"]]
y = df["price"]

print(X.dtypes)
print(y.dtype)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

joblib.dump(model, "house_price_model.pkl")

print("Model Saved Successfully")