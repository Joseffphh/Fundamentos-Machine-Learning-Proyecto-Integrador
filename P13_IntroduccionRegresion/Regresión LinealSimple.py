# Importamos Pandas para manipular y analizar estructuras de datos en forma de tablas (DataFrames).
import pandas as pd

# Importamos NumPy para realizar operaciones matemáticas y vectoriales sobre arreglos numéricos.
import numpy as np

# Desde scikit-learn, importamos LinearRegression para entrenar el modelo de Regresión Lineal Simple.
from sklearn.linear_model import LinearRegression

# Importamos las métricas de evaluación de error desde scikit-learn.
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error


# 1. Carga y preparación de los datos

# Creamos el DataFrame con las horas de estudio (variable independiente X) y la puntuación obtenida (variable dependiente Y).
df = pd.read_excel("Tres Tristes Tigres 1.xlsx", sheet_name="Hoja1")[['Horas de Estudio', 'Puntuación']].dropna().reset_index(drop=True)
# Imprimimos la tabla original para verificar que los datos se cargaron correctamente.
print("Datos originales:")
print(df)


# VERSIÓN 1: PROCEDIMIENTO MANUAL SIN LIBRERÍAS (Mínimos Cuadrados Ordinarios)
print("\n--- Versión manual sin usar librerías ---")

# Extraemos las columnas como arreglos de NumPy para realizar los cálculos paso a paso.
x = df['Horas de Estudio'].to_numpy(dtype=float)
y_real = df['Puntuación'].to_numpy(dtype=float)
n = len(x)

# Paso 1: Encontrar el centro de gravedad de los datos (promedios de X y Y).
x_promedio = sum(x) / n
y_promedio = sum(y_real) / n

print(f"Paso 1 -> Promedio de Horas (x_barra): {x_promedio:.4f}")
print(f"Paso 1 -> Promedio de Puntuación (y_barra): {y_promedio:.4f}")

# Paso 2: Medir la dispersión respecto al promedio y calcular la pendiente (b1).
# Calculamos las desviaciones (xi - x_promedio) y (yi - y_promedio).
desv_x = x - x_promedio
desv_y = y_real - y_promedio

# Calculamos el numerador: sumatoria de (xi - x_promedio) * (yi - y_promedio).
numerador = sum(desv_x * desv_y)

# Calculamos el denominador: sumatoria de (xi - x_promedio)^2.
denominador = sum(desv_x ** 2)

# Dividimos ambas sumatorias para obtener la pendiente b1.
b1 = numerador / denominador

print(f"Paso 2 -> Sumatoria (xi - x)(yi - y): {numerador:.4f}")
print(f"Paso 2 -> Sumatoria (xi - x)^2: {denominador:.4f}")
print(f"Paso 2 -> Pendiente (b1): {b1:.4f}")

# Paso 3: Fijar el punto de partida u ordenada al origen (b0).
# Fórmula: b0 = y_promedio - (b1 * x_promedio)
b0 = y_promedio - (b1 * x_promedio)

print(f"Paso 3 -> Intercepto (b0): {b0:.4f}")
print(f"Ecuación de la recta: y = {b0:.4f} + {b1:.4f}x")

# Paso 4: Calcular los valores proyectados (predicciones y_pred) y métricas de error.
y_pred_manual = b0 + (b1 * x)

# Calculamos MSE (Error Cuadrático Medio) y RMSE (Raíz del Error Cuadrático Medio).
mse_manual = sum((y_real - y_pred_manual) ** 2) / n
rmse_manual = np.sqrt(mse_manual)

# Calculamos MAE (Error Absoluto Medio) y MAPE (Error Porcentual Absoluto Medio).
mae_manual = sum(abs(y_real - y_pred_manual)) / n
mape_manual = (sum(abs((y_real - y_pred_manual) / y_real)) / n) * 100

# Guardamos la comparación en una tabla de Pandas para visualizar cada registro.
tabla_resultados = pd.DataFrame({
    'Horas_Estudio': x,
    'Puntuacion_Real': y_real,
    'Puntuacion_Predicha': np.round(y_pred_manual, 4),
    'Error_Absoluto': np.round(abs(y_real - y_pred_manual), 4)
})

print("\nTabla de predicciones (Manual):")
print(tabla_resultados)

print(f"\nMSE calculado a mano:  {mse_manual:.4f}")
print(f"RMSE calculado a mano: {rmse_manual:.4f}")
print(f"MAE calculado a mano:  {mae_manual:.4f}")
print(f"MAPE calculado a mano: {mape_manual:.4f}%")


# VERSIÓN 2: IMPLEMENTACIÓN CON LIBRERÍA SCIKIT-LEARN

print("\n--- Versión con librería scikit-learn ---")

# scikit-learn requiere que la variable independiente X tenga formato bidimensional (matriz de 2D).
# Usamos doble corchete [['Horas de Estudio']] para obtener un DataFrame de 2 dimensiones.
X = df[['Horas de Estudio']]
y = df['Puntuación']

# Instanciamos el modelo de Regresión Lineal Simple.
modelo_lineal = LinearRegression()

# Entrenamos el modelo con .fit() para encontrar automáticamente b0 y b1.
modelo_lineal.fit(X, y)

# Extraemos el intercepto (b0) y la pendiente (b1) calculados por la librería.
b0_sklearn = modelo_lineal.intercept_
b1_sklearn = modelo_lineal.coef_[0]

print(f"Intercepto (b0) librería: {b0_sklearn:.4f}")
print(f"Pendiente (b1) librería:  {b1_sklearn:.4f}")

# Generamos las predicciones sobre los datos usando .predict().
y_pred_sklearn = modelo_lineal.predict(X)

# Calculamos las métricas de error usando las funciones integradas de scikit-learn.
mse_sklearn = mean_squared_error(y, y_pred_sklearn)
rmse_sklearn = np.sqrt(mse_sklearn)
mae_sklearn = mean_absolute_error(y, y_pred_sklearn)
mape_sklearn = mean_absolute_percentage_error(y, y_pred_sklearn) * 100

print(f"MSE (librería):  {mse_sklearn:.4f}")
print(f"RMSE (librería): {rmse_sklearn:.4f}")
print(f"MAE (librería):  {mae_sklearn:.4f}")
print(f"MAPE (librería): {mape_sklearn:.4f}%")

# Ejemplo de predicción para un caso nuevo (por ejemplo, estudiar 7 horas).
horas_nuevas = pd.DataFrame({'Horas de Estudio': [7]})
prediccion_nueva = modelo_lineal.predict(horas_nuevas)[0]
print(f"\nPredicción para 7 horas de estudio: {prediccion_nueva:.4f} puntos")