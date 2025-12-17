# app.py
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Configuración inicial de mi página
st.set_page_config(
    page_title="Predicción f'c - Tesis",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Sistema de Predicción de Resistencia del Concreto")
st.markdown("**Modelo basado en Redes Neuronales Artificiales (MLP)**")
st.markdown("---")

# Carga de mis recursos entrenados
@st.cache_resource
def cargar_recursos():
    try:
        # Cargo mi modelo y las métricas que generé previamente
        modelo = joblib.load('nn_model.joblib')
        metricas = joblib.load('training_metrics.joblib')
        df = pd.read_csv('BASE_DE_DATOS_DEPURADA.csv')
        return modelo, metricas, df
    except FileNotFoundError:
        return None, None, None

modelo, metricas, df = cargar_recursos()

if modelo is None:
    st.error("⚠️ Error: No encuentro los archivos del modelo. Debo ejecutar '0_train_model.py' primero.")
    st.stop()

# --- PANEL LATERAL: Ingreso de mis datos ---
st.sidebar.header("Parámetros de Diseño")
st.sidebar.markdown("Ingresa las proporciones de la mezcla:")

def capturar_input():
    # Defino los límites según mi base de datos experimental
    cemento = st.sidebar.number_input('Cemento (kg/m³)', min_value=100.0, max_value=800.0, value=350.0)
    agua = st.sidebar.number_input('Agua (l/m³)', min_value=50.0, max_value=400.0, value=180.0)
    
    # Calculo A/C automáticamente para facilitar el uso
    ac = agua / cemento if cemento > 0 else 0.0
    st.sidebar.info(f"Relación A/C calculada: **{ac:.3f}**")
    
    fino = st.sidebar.number_input('Agregado Fino (kg/m³)', min_value=0.0, max_value=1500.0, value=750.0)
    grueso = st.sidebar.number_input('Agregado Grueso (kg/m³)', min_value=0.0, max_value=2000.0, value=1000.0)
    
    # La edad es un factor crítico
    dias = st.sidebar.selectbox('Edad de Curado (Días)', [7, 14, 28])
    
    data = {
        'Cemento (kg/m3)': cemento,
        'Agua (l/m3)': agua,
        'Agregado fino (kg/m3)': fino,
        'Agregado grueso (kg/m3)': grueso,
        'A/C': ac,
        'Días de curado': dias
    }
    return pd.DataFrame(data, index=[0])

input_df = capturar_input()

# --- PESTAÑAS DE ANÁLISIS ---
tab1, tab2, tab3 = st.tabs(["Predicción", "Análisis Exploratorio (EDA)", "Validación del Modelo"])

# PESTAÑA 1: Calculadora de Resistencia
with tab1:
    col1, col2 = st.columns([1, 1.5])
    
    with col1:
        st.subheader("Datos Ingresados")
        st.dataframe(input_df.T, use_container_width=True)
        
        if st.button("Predecir Resistencia (f'c)", type="primary"):
            prediccion = modelo.predict(input_df)[0]
            
            st.markdown("---")
            st.markdown(f"""
            <div style="text-align: center; padding: 15px; border: 2px solid #007bff; border-radius: 10px; background-color: #f8f9fa;">
                <h4 style="margin:0; color: #333;">Resistencia Estimada:</h4>
                <h1 style="margin:0; color: #007bff;">{prediccion:.2f} kg/cm²</h1>
            </div>
            """, unsafe_allow_html=True)
            
            r2_val = metricas['r2_test']
            st.caption(f"Precisión global del modelo (R²): {r2_val:.4f}")

    with col2:
        st.subheader("Análisis de Importancia")
        st.markdown("Influencia de cada variable en el resultado según mi modelo:")
        df_imp = metricas['importancia']
        fig_imp = px.bar(df_imp, x='Importancia', y='Variable', orientation='h', color='Importancia', color_continuous_scale='Blues')
        fig_imp.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_imp, use_container_width=True)

# PESTAÑA 2: EDA (Datos Experimentales)
with tab2:
    st.header("Exploración de mi Base de Datos")
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Estadísticos Descriptivos")
        st.dataframe(df.describe().T[['mean', 'std', 'min', 'max']], use_container_width=True)
    
    with c2:
        st.subheader("Matriz de Correlación")
        fig_corr = px.imshow(df.corr(), text_auto=True, color_continuous_scale='RdBu_r', aspect='auto')
        st.plotly_chart(fig_corr, use_container_width=True)
        
    st.subheader("Distribución de Variables")
    var_hist = st.selectbox("Selecciona una variable para visualizar:", df.columns)
    fig_hist = px.histogram(df, x=var_hist, nbins=30, marginal="box", title=f"Histograma de {var_hist}")
    st.plotly_chart(fig_hist, use_container_width=True)

# PESTAÑA 3: Validación Técnica
with tab3:
    st.header("Validación Estadística y Diagnóstico")
    
    y_test = metricas['y_test']
    y_pred = metricas['y_pred']
    residuos = metricas['residuos']
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.subheader("Predicho vs Real")
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        
        fig_vs = go.Figure()
        fig_vs.add_trace(go.Scatter(x=y_test, y=y_pred, mode='markers', name='Datos Test'))
        fig_vs.add_trace(go.Scatter(x=[min_val, max_val], y=[min_val, max_val], mode='lines', name='Identidad', line=dict(dash='dash', color='red')))
        fig_vs.update_layout(xaxis_title="f'c Experimental", yaxis_title="f'c Predicho")
        st.plotly_chart(fig_vs, use_container_width=True)
        
    with col_b:
        st.subheader("Análisis de Residuos")
        fig_res = px.scatter(x=y_pred, y=residuos, labels={'x':'Valor Predicho', 'y':'Residuo'})
        fig_res.add_hline(y=0, line_dash="dash", line_color="red")
        st.plotly_chart(fig_res, use_container_width=True)
        
    st.subheader("Gráfico de Bland-Altman")
    promedios = (y_test + y_pred) / 2
    diferencias = y_test - y_pred
    mean_diff = np.mean(diferencias)
    std_diff = np.std(diferencias)
    
    fig_ba = go.Figure()
    fig_ba.add_trace(go.Scatter(x=promedios, y=diferencias, mode='markers', name='Diferencias'))
    fig_ba.add_hline(y=mean_diff, line_color='blue', annotation_text=f"Sesgo: {mean_diff:.2f}")
    fig_ba.add_hline(y=mean_diff + 1.96*std_diff, line_color='red', line_dash='dash', annotation_text="+1.96 SD")
    fig_ba.add_hline(y=mean_diff - 1.96*std_diff, line_color='red', line_dash='dash', annotation_text="-1.96 SD")
    fig_ba.update_layout(xaxis_title="Promedio", yaxis_title="Diferencia (Real - Predicho)")
    st.plotly_chart(fig_ba, use_container_width=True)