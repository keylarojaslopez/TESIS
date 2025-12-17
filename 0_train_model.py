# 0_train_model.py
import pandas as pd
import numpy as np
import joblib
import time
import os
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Librerías para mis pruebas estadísticas (validación rigurosa)
from statsmodels.stats.diagnostic import het_breuschpagan
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Librerías de Machine Learning
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
# Métricas de evaluación (incluyendo MAPE)
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Intento cargar XGBoost
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

# Configuro esto para que la consola no se llene de advertencias
warnings.filterwarnings('ignore')

# --- Configuración de mis rutas de archivos ---
FILE_NAME = "BASE DE DATOS.xlsx"
OUTPUT_DATA = "BASE_DE_DATOS_DEPURADA.csv"
MODEL_FILE = "nn_model.joblib"
METRICS_FILE = "training_metrics.joblib"

def cargar_y_limpiar_datos():
    print("--- 1. CARGA Y DEPURACIÓN DE MI BASE DE DATOS ---")
    if not os.path.exists(FILE_NAME):
        raise FileNotFoundError(f"No encuentro el archivo {FILE_NAME}")
    
    # Leo mi Excel original
    df = pd.read_excel(FILE_NAME, engine='openpyxl')
    
    # Limpieza básica
    df = df.dropna(axis=1, how='all')
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    
    # Verifico si tengo datos faltantes e imputo con la mediana
    missing = df.isnull().mean() * 100
    if missing.sum() > 0:
        print(f"\n[Nota] Encontré valores nulos. Procedo a imputar con la mediana:\n{missing[missing > 0]}")
        imputer = SimpleImputer(strategy='median')
        df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
        df = df_imputed

    # Recalculo la relación A/C para asegurar consistencia física
    print("   ...Verificando consistencia física de la relación Agua/Cemento...")
    if 'Agua (l/m3)' in df.columns and 'Cemento (kg/m3)' in df.columns:
        df['A/C'] = df['Agua (l/m3)'] / df['Cemento (kg/m3)']
    
    # Guardo el CSV limpio
    df.to_csv(OUTPUT_DATA, index=False)
    return df

def analisis_exploratorio(df):
    print("\n--- 2. MI ANÁLISIS EXPLORATORIO DE DATOS (EDA) ---")
    
    # Genero la tabla de estadísticos descriptivos
    desc = df.describe().T
    desc['skewness'] = df.skew()
    desc['kurtosis'] = df.kurt()
    print("\n>> Resumen estadístico de mis variables:")
    print(desc[['mean', '50%', 'std', 'min', 'max', 'skewness', 'kurtosis']])
    
    # Evalúo la normalidad con Shapiro-Wilk
    print("\n>> Pruebas de Normalidad (Shapiro-Wilk):")
    for col in df.columns:
        stat, p = stats.shapiro(df[col])
        estado = "Normal" if p > 0.05 else "No Normal"
        print(f"   Variable '{col}': p={p:.4f} -> {estado}")
        
    # Verifico la multicolinealidad con VIF
    print("\n>> Análisis de Colinealidad (Factor VIF):")
    X_vif = sm.add_constant(df.drop(columns=['f’c obtenida (kg/cm²)']))
    vif_data = pd.DataFrame()
    vif_data["Variable"] = X_vif.columns
    vif_data["VIF"] = [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
    print(vif_data[vif_data["Variable"] != "const"])

def entrenar_modelos(df):
    print("\n--- 3. MODELADO Y EXPERIMENTOS ---")
    
    target = 'f’c obtenida (kg/cm²)'
    features = [c for c in df.columns if c != target]
    
    X = df[features]
    y = df[target]
    
    # Separo mis datos: 80% para entrenar y 20% para prueba ciega
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Defino los modelos que voy a comparar
    modelos = {
        "Regresión Lineal": LinearRegression(),
        "Random Forest": RandomForestRegressor(random_state=42),
        "Red Neuronal (MLP)": MLPRegressor(
            random_state=42, 
            max_iter=5000, 
            early_stopping=True, 
            n_iter_no_change=20
        )
    }
    if XGBRegressor:
        modelos["XGBoost"] = XGBRegressor(random_state=42, verbosity=0)
        
    resultados = []
    mi_mejor_red = None
    
    # Utilizo un Pipeline con StandardScaler
    scaler = StandardScaler()
    
    print("\n>> Entrenando modelos y optimizando hiperparámetros...")
    
    for nombre, modelo_base in modelos.items():
        inicio = time.time()
        
        pipeline = Pipeline([
            ('scaler', scaler),
            ('model', modelo_base)
        ])
        
        # Optimización de hiperparámetros para mi Red Neuronal
        if nombre == "Red Neuronal (MLP)":
            print(f"   ...Optimizando la arquitectura de la {nombre}...")
            # Defino el espacio de búsqueda. 
            # Incluyo 'lbfgs' nuevamente porque me da mejores resultados de R2 en mis pruebas
            param_grid = {
                'model__hidden_layer_sizes': [(100,), (100, 50), (50, 50)],
                'model__activation': ['relu', 'tanh'],
                'model__solver': ['lbfgs', 'adam'], 
                'model__alpha': [0.0001, 0.001, 0.01],
                'model__learning_rate_init': [0.001, 0.0001],
                'model__max_iter': [5000]
            }
            # Uso RandomizedSearchCV
            search = RandomizedSearchCV(pipeline, param_grid, n_iter=15, cv=5, 
                                      scoring='neg_mean_squared_error', random_state=42, n_jobs=-1)
            search.fit(X_train, y_train)
            pipeline = search.best_estimator_
            mi_mejor_red = pipeline
            print(f"      > Mejores parámetros encontrados: {search.best_params_}")
        else:
            pipeline.fit(X_train, y_train)
            
        tiempo_entreno = time.time() - inicio
        
        # Valido con Cross-Validation (k=10)
        scores_r2 = cross_val_score(pipeline, X_train, y_train, cv=10, scoring='r2')
        
        # Calculo métricas finales en el conjunto de prueba
        y_pred = pipeline.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        mape = mean_absolute_percentage_error(y_test, y_pred)
        
        # Nota: No extraigo loss_curve_ aquí porque si el mejor modelo es lbfgs, no existirá.

        resultados.append({
            "Modelo": nombre,
            "R2 (CV Medio)": scores_r2.mean(),
            "R2 (Test)": r2,
            "RMSE": rmse,
            "MAE": mae,
            "MAPE": mape,
            "Tiempo (s)": tiempo_entreno
        })

    # Imprimo la tabla comparativa
    df_resultados = pd.DataFrame(resultados)
    print("\n>> Tabla Comparativa de Modelos:")
    print(df_resultados.to_string(index=False))
    
    print(f"\n>> Guardando mi modelo final seleccionado en {MODEL_FILE}")
    joblib.dump(mi_mejor_red, MODEL_FILE)
    
    return mi_mejor_red, X_test, y_test, X, y

def reportar_metricas_por_edad(modelo, X_test, y_test):
    # Desglose de resultados por días de curado
    print("\n--- 4. DESGLOSE DE MÉTRICAS POR EDAD DE CURADO ---")
    y_pred = modelo.predict(X_test)
    
    df_eval = X_test.copy()
    df_eval['Real'] = y_test
    df_eval['Predicho'] = y_pred
    
    edades = sorted(df_eval['Días de curado'].unique())
    for edad in edades:
        subset = df_eval[df_eval['Días de curado'] == edad]
        if len(subset) > 0:
            r2 = r2_score(subset['Real'], subset['Predicho'])
            rmse = np.sqrt(mean_squared_error(subset['Real'], subset['Predicho']))
            mape = mean_absolute_percentage_error(subset['Real'], subset['Predicho'])
            print(f"   > Edad {int(edad)} días (n={len(subset)}): R2={r2:.4f} | RMSE={rmse:.4f} | MAPE={mape:.4f}")

def prueba_robustez(modelo, X, y):
    # Pruebo la estabilidad de mi modelo cambiando la semilla aleatoria 30 veces
    print("\n--- 5. PRUEBA DE ROBUSTEZ (SENSIBILIDAD A LA SEMILLA) ---")
    r2_scores = []
    seeds = [np.random.randint(0, 10000) for _ in range(30)] 
    
    print("   Evaluando variabilidad con 30 particiones de datos aleatorias...")
    for seed in seeds:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
        modelo.fit(X_tr, y_tr)
        pred = modelo.predict(X_te)
        r2_scores.append(r2_score(y_te, pred))
        
    mean_r2 = np.mean(r2_scores)
    std_r2 = np.std(r2_scores)
    
    print(f"   > R2 Promedio: {mean_r2:.4f}")
    print(f"   > Desviación Estándar R2: {std_r2:.4f}")
    
    if std_r2 < 0.05:
        print("   > Conclusión: Mi modelo es ROBUSTO (baja variabilidad ante cambios en los datos).")
    else:
        print("   > Conclusión: El modelo muestra cierta sensibilidad a la partición de datos.")

def validacion_estadistica(modelo, X_test, y_test):
    print("\n--- 6. VALIDACIÓN ESTADÍSTICA DE RESULTADOS ---")
    y_pred = modelo.predict(X_test)
    residuos = y_test - y_pred
    
    # 1. Evalúo si mis residuos son normales
    stat, p_norm = stats.shapiro(residuos)
    tipo_dist = "Normal" if p_norm > 0.05 else "No Normal"
    print(f"   > Normalidad de Residuos (Shapiro): p={p_norm:.4f} ({tipo_dist})")
    
    # 2. Test Comparativo: Selecciono el test adecuado según la normalidad
    if p_norm > 0.05:
        stat_test, p_val = stats.ttest_rel(y_test, y_pred)
        nombre_test = "T-test Pareado"
    else:
        stat_test, p_val = stats.wilcoxon(y_test, y_pred)
        nombre_test = "Wilcoxon Signed-Rank"
        
    print(f"   > Comparación Real vs Predicho ({nombre_test}): p={p_val:.4f}")
    if p_val > 0.05:
        print("     (p > 0.05: No hay diferencia significativa, mi modelo valida correctamente)")
    else:
        print("     (p < 0.05: Existe diferencia estadística significativa)")

    # 3. Test de Heterocedasticidad para verificar la varianza del error
    exog = sm.add_constant(X_test)
    lm, lm_p, fvalue, f_p = het_breuschpagan(residuos, exog)
    print(f"   > Homocedasticidad (Breusch-Pagan): p={f_p:.4f}")
    
    # 4. Análisis de Importancia de Variables (Física del problema)
    perm_importance = permutation_importance(modelo, X_test, y_test, n_repeats=10, random_state=42)
    importancia = pd.DataFrame({
        'Variable': X_test.columns,
        'Importancia': perm_importance.importances_mean
    }).sort_values(by='Importancia', ascending=False)
    
    # Guardo todas las métricas para mostrarlas en mi App
    datos_app = {
        "y_test": y_test.values,
        "y_pred": y_pred,
        "residuos": residuos.values,
        "r2_test": r2_score(y_test, y_pred),
        "importancia": importancia
    }
    joblib.dump(datos_app, METRICS_FILE)
    print(f"\n>> Métricas exportadas exitosamente a {METRICS_FILE}.")

# --- Bloque Principal ---
if __name__ == "__main__":
    # Ejecuto todo el flujo de mi tesis
    df_procesado = cargar_y_limpiar_datos()
    analisis_exploratorio(df_procesado)
    
    # Entreno y selecciono el mejor modelo
    mi_modelo, X_test, y_test, X_full, y_full = entrenar_modelos(df_procesado)
    
    # Genero los reportes específicos solicitados
    reportar_metricas_por_edad(mi_modelo, X_test, y_test)
    prueba_robustez(mi_modelo, X_full, y_full)
    
    # Realizo la validación estadística final
    validacion_estadistica(mi_modelo, X_test, y_test)