import pandas as pd
import os

def load_data(filepath='insurance.csv'):
    """
    Carga el dataset de seguros desde un archivo CSV.
    """
    if not os.path.exists(filepath):
      
        if os.path.exists(os.path.join('.', filepath)):
            filepath = os.path.join('.', filepath)
        else:
            raise FileNotFoundError(f"No se encontró el archivo: {filepath}")
            
    df = pd.read_csv(filepath)
    print(f"Datos cargados exitosamente. Dimensiones: {df.shape}")
    return df
