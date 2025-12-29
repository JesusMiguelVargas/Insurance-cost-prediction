import pandas as pd
import numpy as np
from models import get_xgboost_model
from preprocess import preprocess_data
from dataset import load_data

def make_prediction(new_data):
    """
    Ejemplo de cómo hacer una predicción con nuevos datos.
    Nota: En un entorno de producción, cargaríamos el modelo entrenado desde un archivo .pkl
    en lugar de re-entrenarlo cada vez.
    """
    # 1. Cargar y entrenar (para este ejemplo didáctico)
    print("Cargando modelo...")
    df = load_data('insurance.csv')
    X_train, X_test, y_train, y_test = preprocess_data(df)
    
    model = get_xgboost_model()
    model.fit(X_train, y_train)
    
    # 2. Preparar nuevos datos (esto idealmente iría en preprocess.py como función separada)
    # Aquí asumimos que new_data ya viene con el formato correcto o similar al X_train
    # Para simplificar este script de ejemplo, usaremos una fila del test set
    
    sample_input = X_test.iloc[0:1]
    real_value = y_test.iloc[0]
    
    # 3. Predecir
    prediction = model.predict(sample_input)
    
    print(f"\n--- Predicción de Prueba ---")
    print(f"Datos de entrada:\n{sample_input}")
    print(f"\nValor Real: ${real_value:.2f}")
    print(f"Predicción Modelo: ${prediction[0]:.2f}")
    print(f"Diferencia: ${abs(real_value - prediction[0]):.2f}")

if __name__ == "__main__":
    # Simulación de predicción
    make_prediction(None)
