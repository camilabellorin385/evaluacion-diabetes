
import streamlit as st
import pandas as pd
import joblib

# Configuración de la página
st.set_page_config(
    page_title="Predicción de diabetes",
    page_icon="🩺",
    layout="centered"
)

# Cargar modelo comprimido
artefacto = joblib.load("modelo_diabetes_comprimido.pkl")
modelo = artefacto["modelo"]
umbral = artefacto["umbral"]
columnas = artefacto["columnas"]

# Título
st.title("🩺 Sistema de predicción de diabetes")

st.write(
    "Complete los datos solicitados para obtener una "
    "predicción del modelo de aprendizaje automático."
)

st.warning(
    "Esta aplicación tiene fines exclusivamente académicos "
    "y no reemplaza una evaluación ni un diagnóstico médico."
)

# Traducción de las variables
etiquetas = {
    "HighBP": "Presión arterial alta",
    "HighChol": "Colesterol alto",
    "CholCheck": "Control de colesterol en los últimos 5 años",
    "BMI": "Índice de masa corporal (IMC)",
    "Smoker": "¿Ha fumado al menos 100 cigarrillos en su vida?",
    "Stroke": "Antecedentes de accidente cerebrovascular",
    "HeartDiseaseorAttack": "Enfermedad cardíaca o infarto",
    "PhysActivity": "Actividad física",
    "Fruits": "Consumo de frutas",
    "Veggies": "Consumo de verduras",
    "HvyAlcoholConsump": "Consumo elevado de alcohol",
    "AnyHealthcare": "¿Tiene cobertura de salud?",
    "NoDocbcCost": "¿No pudo acudir al médico por el costo?",
    "GenHlth": "Estado general de salud",
    "MentHlth": "Días con mala salud mental (últimos 30 días)",
    "PhysHlth": "Días con mala salud física (últimos 30 días)",
    "DiffWalk": "Dificultad para caminar o subir escaleras",
    "Sex": "Sexo (0 = mujer, 1 = hombre)",
    "Age": "Grupo de edad (1 a 13)",
    "Education": "Nivel educativo (1 a 6)",
    "Income": "Nivel de ingresos (1 a 8)"
}

# Formulario de entrada
st.subheader("Datos de entrada")

with st.form("formulario_diabetes"):

    datos = {}

    for columna in columnas:

        etiqueta = etiquetas.get(columna, columna)

        if columna == "BMI":
            datos[columna] = st.number_input(
                etiqueta,
                min_value=12.0,
                max_value=98.0,
                value=28.0,
                step=1.0
            )

        elif columna in ["MentHlth", "PhysHlth"]:
            datos[columna] = st.number_input(
                etiqueta,
                min_value=0,
                max_value=30,
                value=0,
                step=1
            )

        elif columna == "Age":
            datos[columna] = st.selectbox(
                etiqueta,
                list(range(1, 14)),
                index=7
            )

        elif columna == "Education":
            datos[columna] = st.selectbox(
                etiqueta,
                list(range(1, 7)),
                index=3
            )

        elif columna == "Income":
            datos[columna] = st.selectbox(
                etiqueta,
                list(range(1, 9)),
                index=3
            )

        elif columna == "GenHlth":
            datos[columna] = st.selectbox(
                etiqueta,
                list(range(1, 6)),
                index=1,
                format_func=lambda x: {
                    1: "Excelente",
                    2: "Muy buena",
                    3: "Buena",
                    4: "Regular",
                    5: "Mala"
                }[x]
            )

        else:
            datos[columna] = st.selectbox(
                etiqueta,
                options=[0, 1],
                format_func=lambda x: "No (0)" if x == 0 else "Sí (1)"
            )

    enviar = st.form_submit_button(
        "Realizar predicción",
        use_container_width=True
    )

# Mostrar predicción
if enviar:

    entrada = pd.DataFrame(
        [datos],
        columns=columnas
    )

    probabilidad = modelo.predict_proba(entrada)[0][1]
    prediccion = int(probabilidad >= umbral)

    st.divider()
    st.subheader("Resultado de la predicción")

    if prediccion == 1:
        st.error("Clase 1: Prediabetes o diabetes")
    else:
        st.success("Clase 0: Sin diabetes")

    st.metric(
        "Probabilidad estimada de clase 1",
        f"{probabilidad * 100:.2f}%"
    )

    st.caption(
        f"Umbral de clasificación utilizado: {umbral:.4f}"
    )

# Evaluación del modelo
st.divider()
st.subheader("Evaluación del modelo Random Forest")

st.write(
    "Resultados obtenidos en el conjunto de prueba:"
)

tabla_metricas = pd.DataFrame({
    "Métrica": [
        "Exactitud",
        "Precisión",
        "Sensibilidad (Recall)",
        "Puntuación F1",
        "Área bajo la curva (AUC-ROC)"
    ],
    "Resultado": [
        "63,82%",
        "26,16%",
        "87,61%",
        "40,29%",
        "82,47%"
    ]
})

st.table(tabla_metricas)

# Matriz de confusión
st.subheader("Matriz de confusión")

matriz = pd.DataFrame(
    [
        [20950, 13983],
        [701, 4955]
    ],
    index=["Real: clase 0", "Real: clase 1"],
    columns=[
        "Predicción: clase 0",
        "Predicción: clase 1"
    ]
)

st.dataframe(
    matriz,
    use_container_width=True
)

st.caption(
    "La matriz muestra las predicciones correctas e incorrectas "
    "del modelo en el conjunto de prueba."
)

st.info(
    "Importante: este modelo es una herramienta académica "
    "de clasificación y no constituye una herramienta de "
    "diagnóstico médico."
)
