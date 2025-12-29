from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression

def get_xgboost_model():
    """
    Retorna el modelo XGBoost configurado con los mejores hiperparámetros encontrados.
    Hyperparámetros según el informe:
    - n_estimators = 150
    - learning_rate = 0.1
    - max_depth = 3
    """
    model = XGBRegressor(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=3,
        random_state=42,
        objective='reg:squarederror'
    )
    return model

def get_linear_model():
    """
    Retorna un modelo de Regresión Lineal simple como baseline.
    """
    return LinearRegression()
