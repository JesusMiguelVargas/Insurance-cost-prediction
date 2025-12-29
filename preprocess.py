import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def preprocess_data(df):
    """
    Realiza la limpieza y preprocesamiento de datos:
    1. Elimina duplicados
    2. Codifica variables categóricas (LabelEncoder para binarias, OneHot para nominales)
    3. Divide en train y test
    """
    data = df.copy()
    
    # 1. Eliminar duplicados
    data.drop_duplicates(inplace=True)
    
    # 2. Encoding
    le = LabelEncoder()
    # Variables binarias
    if 'sex' in data.columns:
        data['sex'] = le.fit_transform(data['sex'])
    if 'smoker' in data.columns:
        data['smoker'] = le.fit_transform(data['smoker'])
        
    # Variables nominales (Region) - One Hot Encoding
    if 'region' in data.columns:
        data = pd.get_dummies(data, columns=['region'], drop_first=True)
        # Nota: drop_first=True evita la multicolinealidad perfecta
    
    # Definir X e y
    X = data.drop('charges', axis=1)
    y = data['charges']
    
    # 3. Split
    # Usando random_state=42 para reproducibilidad como en el notebook
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    return X_train, X_test, y_train, y_test
