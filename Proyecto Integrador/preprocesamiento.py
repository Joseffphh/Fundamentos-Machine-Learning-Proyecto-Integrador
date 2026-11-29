# ============================================================
# PREPROCESAMIENTO DEL DATASET DE MÚSICA
# las validaciones y requisitos de entrada de Main_musica.py:
#   1. Sin valores vacíos, nulos o infinitos.
#   2. Todos los atributos predictivos (X) en formato numérico.
#   3. La variable objetivo (y) ubicada en la última columna.
# ============================================================

import numpy as np
import pandas as pd

# ------------------------------------------------------------
# 1. CONFIGURACIÓN DE RUTAS
# ------------------------------------------------------------
ruta_entrada = "dataset_musica_generado_completo.csv"
ruta_salida = "dataset_musica_preprocesado.csv"

# ------------------------------------------------------------
# 2. CARGA Y VALIDACIÓN INICIAL
# ------------------------------------------------------------
df = pd.read_csv(ruta_entrada, dtype=str, keep_default_na=False)

if df.empty:
    raise ValueError("El archivo de entrada está vacío.")

columnas_esperadas = [
    "Nombre",
    "Artista",
    "Género",
    "Duración",
    "Reproducciones",
    "Idioma",
    "Instrumental",
    "Grupo/Solista",
    "TonosVariados",
]

faltantes = [c for c in columnas_esperadas if c not in df.columns]
if faltantes:
    raise ValueError(f"Faltan columnas esperadas en el dataset: {faltantes}")

# Eliminar espacios accidentales en todas las celdas
for col in df.columns:
    df[col] = df[col].str.strip()
    if (df[col] == "").any():
        raise ValueError(f"La columna '{col}' contiene celdas vacías.")

print(f"Registros cargados: {len(df)}")
print(f"Columnas originales ({df.shape[1]}): {list(df.columns)}")

# ------------------------------------------------------------
# 3. SELECCIÓN Y LIMPIEZA DE VARIABLES
# ------------------------------------------------------------
# Separar la variable objetivo (clase) que debe ir al final
y = df["TonosVariados"].copy()

# Descartar identificadores de alta cardinalidad ('Nombre' y 'Artista'):
# Casi cada fila tiene un título o artista distinto (~100 categorías en 125 filas),
# lo que introduciría ruido y sobreajuste sin aportar capacidad de generalización.
# La naturaleza del artista ya queda resumida en 'Grupo/Solista'.
X_raw = df.drop(columns=["Nombre", "Artista", "TonosVariados"]).copy()

# ------------------------------------------------------------
# 4. TRANSFORMACIÓN DE VARIABLES NUMÉRICAS
# ------------------------------------------------------------
# 4.1 Duración ("MM:SS") -> Duracion_Segundos (entero)
def convertir_duracion_a_segundos(valor: str) -> int:
    partes = valor.split(":")
    if len(partes) != 2:
        raise ValueError(f"Formato de duración inválido: {valor!r} (se esperaba MM:SS)")
    minutos, segundos = int(partes[0]), int(partes[1])
    return minutos * 60 + segundos

X_num = pd.DataFrame(index=df.index)
X_num["Duracion_Segundos"] = X_raw["Duración"].apply(convertir_duracion_a_segundos)

# 4.2 Reproducciones ("46,414,283") -> Reproducciones (float) y Log_Reproducciones
# Se eliminan las comas de miles y se aplica log1p para reducir la fuerte asimetría
# positiva (rango de ~2 mil a >46 millones de reproducciones).
reproducciones_limpias = (
    X_raw["Reproducciones"]
    .str.replace(",", "", regex=False)
    .astype(float)
)
X_num["Log_Reproducciones"] = np.log1p(reproducciones_limpias)

# ------------------------------------------------------------
# 5. CODIFICACIÓN DE VARIABLES CATEGÓRICAS
# ------------------------------------------------------------
# 5.1 Variables binarias -> 0 / 1
mapa_instrumental = {"No": 0, "Sí": 1}
if not set(X_raw["Instrumental"]).issubset(mapa_instrumental.keys()):
    raise ValueError(f"Valores inesperados en 'Instrumental': {X_raw['Instrumental'].unique()}")
X_num["Instrumental"] = X_raw["Instrumental"].map(mapa_instrumental).astype(int)

mapa_grupo = {"Solista": 0, "Grupo": 1}
if not set(X_raw["Grupo/Solista"]).issubset(mapa_grupo.keys()):
    raise ValueError(f"Valores inesperados en 'Grupo/Solista': {X_raw['Grupo/Solista'].unique()}")
X_num["Es_Grupo"] = X_raw["Grupo/Solista"].map(mapa_grupo).astype(int)

# 5.2 Variables nominales multiclase -> One-Hot Encoding (0 / 1)
# Evita imponer un orden artificial entre géneros o idiomas en KNN, RL y RNA.
dummies_genero = pd.get_dummies(X_raw["Género"], prefix="Genero", dtype=int)
dummies_idioma = pd.get_dummies(X_raw["Idioma"], prefix="Idioma", dtype=int)

X_final = pd.concat([X_num, dummies_genero, dummies_idioma], axis=1)

# ------------------------------------------------------------
# 6. VERIFICACIÓN FINAL DE INTEGRIDAD NUMÉRICA
# ------------------------------------------------------------
for col in X_final.columns:
    valores = X_final[col].to_numpy(dtype=float)
    if not np.isfinite(valores).all():
        raise ValueError(f"El atributo procesado '{col}' contiene valores no finitos.")

# Ensamblar dataset final con 'TonosVariados' como última columna
df_preprocesado = X_final.copy()
df_preprocesado["TonosVariados"] = y

# ------------------------------------------------------------
# 7. EXPORTACIÓN DEL DATASET LISTO PARA MODELADO
# ------------------------------------------------------------
df_preprocesado.to_csv(ruta_salida, index=False, encoding="utf-8")

print(f"\nPreprocesamiento completado exitosamente -> '{ruta_salida}'")
print(f"Dimensiones finales: {df_preprocesado.shape[0]} filas x {df_preprocesado.shape[1]} columnas")
print(f"Atributos numéricos generados: {X_final.shape[1]}")
print(f"Variable objetivo (última columna): '{df_preprocesado.columns[-1]}'")
print("\nDistribución de la clase objetivo:")
print(df_preprocesado["TonosVariados"].value_counts())