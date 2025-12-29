import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from dataset import load_data
from preprocess import preprocess_data
from models import get_xgboost_model, get_linear_model

def evaluate_model(model, X_test, y_test, model_name="Modelo"):
    """
    Evalúa el modelo y muestra las métricas.
    """
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"\n--- Resultados para {model_name} ---")
    print(f"R2 Score: {r2:.4f}")
    print(f"MAE (Error Medio Absoluto): {mae:.2f}")
    print(f"RMSE (Raíz del Error Cuadrático Medio): {rmse:.2f}")
    
    return r2, mae, rmse

def main():
    print("Iniciando proceso de entrenamiento...")
    
    # 1. Carga de datos
    try:
        df = load_data('insurance.csv')
    except FileNotFoundError as e:
        print(e)
        return

    # 2. Preprocesamiento
    print("Preprocesando datos...")
    X_train, X_test, y_train, y_test = preprocess_data(df)
    
    # 3. Entrenamiento y Evaluación - Linear Regression (Baseline)
    lr_model = get_linear_model()
    print("\nEntrenando Regresión Lineal...")
    lr_model.fit(X_train, y_train)
    evaluate_model(lr_model, X_test, y_test, "Regresión Lineal")
    
    # 4. Entrenamiento y Evaluación - XGBoost (Modelo Ganador)
    xgb_model = get_xgboost_model()
    print("\nEntrenando XGBoost...")
    xgb_model.fit(X_train, y_train)
    evaluate_model(xgb_model, X_test, y_test, "XGBoost")
    
    print("\n¡Entrenamiento finalizado!")

if __name__ == "__main__":
    main()
