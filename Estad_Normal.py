# Importamos Pandas para manipular y analizar estructuras de datos en forma de tablas (DataFrames).
import pandas as pd

# Importamos NumPy para realizar operaciones matemáticas avanzadas en arreglos multidimensionales.
import numpy as np

# Desde scikit-learn, importamos MinMaxScaler (para normalizar) y StandardScaler (para estandarizar).
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Importamos train_test_split para dividir nuestros datos en conjuntos de entrenamiento (Train) y de prueba (Test).
from sklearn.model_selection import train_test_split


# Carga y limpieza de datos.

# pd.read_csv carga el archivo CSV "dataset_musica_generado.csv" y lo almacena como un objeto DataFrame llamado 'df'.
df = pd.read_csv("dataset_musica_generado.csv")

# Definimos una función que toma una cadena con formato de tiempo "MM:SS" y la convierte a segundos totales.
def mm_ss_a_segundos(tiempo_str):
    # .split(':') divide la cadena en una lista de dos elementos usando los dos puntos como separador.
    partes = tiempo_str.split(':')
    # Convertimos los minutos a enteros, los multiplicamos por 60 y sumamos los segundos (también convertidos a enteros).
    return int(partes[0]) * 60 + int(partes[1])

# .apply() ejecuta nuestra función "mm_ss_a_segundos" en cada celda de la columna 'Duración' y guarda el resultado numérico en 'Duracion_Segundos'.
df['Duracion_Segundos'] = df['Duración'].apply(mm_ss_a_segundos)

# .str.replace(',', '') elimina las comas de miles del texto de la columna 'Reproducciones'.
# .astype(int) convierte ese texto limpio a tipo de datos numérico entero (int).
df['Reproducciones_Num'] = df['Reproducciones'].str.replace(',', '').astype(int)


# Filtrado de variables numericas.

# Creamos un nuevo DataFrame 'df_num' que contiene únicamente las dos columnas numéricas que queremos escalar.
df_num = df[['Duracion_Segundos', 'Reproducciones_Num']]

# Imprimimos en consola las primeras 5 filas (usando .head()) del nuevo DataFrame numérico para verificar que este correcto.
print("Variables numéricas listas para escalar:\n", df_num.head())


# Normalizacion MinMax scaling.

# Instanciamos el objeto de normalización MinMaxScaler, el cual escala los datos al rango predeterminado de [0, 1].
scaler_minmax = MinMaxScaler()

# .fit_transform calcula el valor mínimo y máximo de cada columna (fit) y aplica la fórmula de escalado a los datos (transform).
# Retorna un arreglo bidimensional de NumPy (ndarray).
df_normalizado_np = scaler_minmax.fit_transform(df_num)

# Reconvertimos el arreglo de NumPy en un DataFrame de Pandas para mantener el formato de tabla y conservar los nombres de las columnas originales.
df_normalizado = pd.DataFrame(df_normalizado_np, columns=df_num.columns)

# Imprimimos las primeras 5 filas del dataset normalizado para comprobar que todos los valores están ahora en el rango de 0 a 1.
print("\nDataset Normalizado (Rango 0 a 1):\n", df_normalizado.head())


# Estandarización Z-Score scaling.

# Instanciamos el objeto StandardScaler para realizar el centrado y escalado de los datos.
scaler_standard = StandardScaler()

# fit_transform calcula la media y la desviación estándar de cada columna (fit) y luego resta la media y divide por la desviación (transform).
df_estandarizado_np = scaler_standard.fit_transform(df_num)

# Convertimos el resultado de NumPy de nuevo a un DataFrame de Pandas utilizando los mismos nombres de columnas.
df_estandarizado = pd.DataFrame(df_estandarizado_np, columns=df_num.columns)

# Imprimimos las primeras 5 filas para observar que los datos ahora tienen valores positivos y negativos distribuidos alrededor de una media de 0.
print("\nDataset Estandarizado:\n", df_estandarizado.head())


