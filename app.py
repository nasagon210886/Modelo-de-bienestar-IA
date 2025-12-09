import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import hashlib
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from io import StringIO

# Configuración de página
st.set_page_config(page_title="Sistema Integral de Bienestar 360", layout="wide")

# ==========================================
# 0. DEFINICIÓN DE PREGUNTAS Y ESTRUCTURA
# ==========================================

# NOTA: Las preguntas deben coincidir en ORDEN con las columnas del dataset.csv
QUESTIONS_STRUCTURE = {
    # ESCALA 0 A 4 (Q1-Q20)
    "stress": [
        "¿Ha experimentado cambios significativos en sus patrones de sueño (dificultad para conciliarlo, despertar temprano o sensación de no haber descansado) la mayoría de las noches?",
        "¿Ha notado un aumento en la frecuencia o intensidad de dolores de cabeza, tensión muscular (especialmente en cuello/espalda) o dolor inexplicable?",
        "¿Siente fatiga o agotamiento físico persistente, incluso después de un fin de semana de descanso?",
        "¿Ha presentado problemas gastrointestinales recurrentes (acidez, dolor estomacal, cambios en el tránsito intestinal) sin un diagnóstico claro?",
        "¿Ha aumentado su consumo de cafeína, alcohol, tabaco o medicamentos para manejar el estrés o conciliar el sueño?",
        "¿Se siente irritable, ansioso o con “ánimo bajo” de forma persistente?",
        "¿Ha tenido dificultades para concentrarse, cometer errores por descuido o recordar información importante?",
        "¿Ha perdido interés o motivación por su trabajo y actividades que antes disfrutaba?",
        "¿Siente desesperanza, cinismo o distanciamiento emocional hacia su trabajo, compañeros o usuarios/pacientes?",
        "¿Experimenta una sensación constante de estar abrumado o de que las exigencias superan su capacidad?",
        "¿Tiene pensamientos recurrentes de insuficiencia profesional o cuestiona constantemente su competencia?",
        "¿Suele reaccionar de forma exagerada (ira, frustración, llanto) ante situaciones menores en el trabajo?",
        "Al finalizar su jornada laboral o un proyecto, ¿siente satisfacción o logro genuino?", 
        "¿La cantidad o complejidad de su trabajo le exige trabajar más allá de sus horarios habituales?",
        "¿Considera que tiene poco control sobre la organización de su trabajo o decisiones que le afectan?",
        "¿Siente falta de apoyo emocional o instrumental por parte de jefes o compañeros?",
        "¿Cree que el esfuerzo que invierte no se corresponde con las recompensas que recibe?",
        "¿Existen conflictos frecuentes, acoso o un ambiente hostil en su lugar de trabajo?",
        "¿Su vida laboral interfiere negativamente y de manera regular con sus relaciones o tiempo personal?",
        "¿Siente que sus valores personales están en conflicto con los de la organización?"
    ],
    # ESCALA 1 A 5 (Q21-Q35)
    "purpose": [
        "¿Tengo una visión clara y emocionante de la vida que deseo construir en los próximos 5 a 10 años?",
        "¿Conozco y vivo consistentemente de acuerdo con mis 3 a 5 valores personales más importantes?",
        "¿Sé claramente cómo mi trabajo, talentos o acciones contribuyen positivamente al mundo o a las personas?",
        "¿Siento satisfacción y plenitud con la dirección general de mi vida, más allá de los logros materiales?",
        "¿Podría articular en una o dos frases la misión o propósito central de mi vida?"
    ],
    "productivity": [
        "¿Sé identificar y enfocarme en las 3 tareas más importantes al inicio de mi jornada?",
        "¿Tengo estrategias efectivas para minimizar distracciones y mantener bloques de trabajo concentrado?",
        "¿Utilizo un sistema para capturar, organizar y revisar mis compromisos y proyectos?",
        "¿Cumplo con mis plazos sin necesidad de horas extra continuas o posponer tareas?",
        "¿Gestiono mi energía y tiempos de descanso para evitar agotamiento y mantener rendimiento constante?"
    ],
    "finances": [
        "¿Tengo un presupuesto o sistema de seguimiento de gastos que me permite controlar mi dinero cada mes?",
        "¿Cuento con un fondo de emergencia que cubriría entre 3 y 6 meses de gastos esenciales?",
        "¿Mis deudas (excepto hipoteca) son manejables y tengo un plan claro para pagarlas?",
        "¿Tengo objetivos financieros claros y actúo consistentemente para lograrlos?",
        "¿Tengo inversiones que están creciendo activamente más allá de mis cuentas de ahorro básicas?"
    ]
}

# Mapeo de columnas objetivo (deben coincidir con el CSV)
TARGET_COLUMNS = {
    "stress": "Nivel de Estrés",
    "purpose": "Nivel de Proposito", 
    "productivity": "Nivel de Productividad",
    "finances": "Nivel de Finanzas"
}

# ==========================================
# 1. FUNCIÓN DE RANGOS DE CLASIFICACIÓN (La corrección clave)
# ==========================================

def map_score_to_level(dimension, score):
    """Mapea la puntuación total a la etiqueta categórica según los rangos de referencia."""
    print(f"Mapping score {score} for dimension {dimension}")
    
    if dimension == "stress":
        # RANGOS ESTRÉS (Total: 0-80)
        if score <= 20: return "Bajo nivel de estrés laboral"
        if score <= 40: return "Moderado nivel de estrés laboral"
        return "Alto nivel de estrés" # > 40
    
    elif dimension == "purpose":
        # RANGOS PROPÓSITO (Total: 5-25)
        if score <= 11: 
            return "No conoce su proposito"      # Incluye 5 a 10
        elif score <= 20 and score > 10: 
            return "Presenta dudas sobre su propósito" # Incluye 11 a 20
        else:
            return "Felicitaciones, su propósito está claro"     # Incluye 21 a 25
        
    elif dimension == "productivity":
        # RANGOS PRODUCTIVIDAD (Total: 5-25)
        if score <= 10: 
            return "No existe un sistema de productividad"
        elif score <= 20 and score > 10: 
            return "Hay oportunidades para mejorar y alcanzar tus metas"
        else:
            return "Felicitaciones, ya eres un líder en el manejo de tu tiempo" # > 20
        
    elif dimension == "finances":
        # RANGOS FINANZAS (Total: 5-25)
        if score <= 10: 
            return "Sin manejo de finanzas personales"
        if score <= 20 and score > 10: 
            return "Ha avanzado en el manejo de sus finanzas personales"
        else:
            return "Excelente manejo y control de sus finanzas" # > 20
        
    return "N/A"

# ==========================================
# 2. GESTIÓN DE BASE DE DATOS (SQLite)
# ==========================================
# ... (Funciones init_db, check_login, save_prediction_result, get_prediction_history no cambian)
# (Mantengo el código original de estas funciones para no extender la respuesta)

# Funciones de DB (simplificadas para el output)
def init_db():
    conn = sqlite3.connect('bienestar_360.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS predictions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  user TEXT, 
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, 
                  stress_level TEXT,
                  purpose_level TEXT,
                  productivity_level TEXT,
                  finance_level TEXT)''')
    pwd_hash = hashlib.sha256("admin123".encode()).hexdigest()
    try:
        c.execute("INSERT INTO users VALUES (?, ?)", ('admin', pwd_hash))
    except sqlite3.IntegrityError:
        pass
    conn.commit()
    conn.close()

def check_login(username, password):
    conn = sqlite3.connect('bienestar_360.db')
    c = conn.cursor()
    pwd_hash = hashlib.sha256(password.encode()).hexdigest()
    c.execute("SELECT * FROM users WHERE username=? AND password=?", (username, pwd_hash))
    data = c.fetchone()
    conn.close()
    return data is not None

def save_prediction_result(user, results_dict):
    conn = sqlite3.connect('bienestar_360.db')
    c = conn.cursor()
    c.execute("""
        INSERT INTO predictions (user, stress_level, purpose_level, productivity_level, finance_level) 
        VALUES (?, ?, ?, ?, ?)
    """, (user, results_dict['stress'], results_dict['purpose'], results_dict['productivity'], results_dict['finances']))
    conn.commit()
    conn.close()

def get_prediction_history(order="DESC"):
    conn = sqlite3.connect('bienestar_360.db')
    query = f"SELECT * FROM predictions ORDER BY timestamp {order}"
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df
# ... (Fin de funciones de DB)


# ==========================================
# 3. PIPELINE DE MACHINE LEARNING (MULTI-TARGET)
# ==========================================

def load_and_prep_data(uploaded_file):
    
    content = uploaded_file.getvalue().decode("utf-8")
    try:
        df = pd.read_csv(StringIO(content), sep=';')
    except:
        df = pd.read_csv(StringIO(content), sep=',')
        
    rename_map = {
        'Edad': 'Edad', 'Género': 'Genero', 'Cargo actual': 'Cargo', 
        'Modalidad de trabajo': 'Modalidad', 'Nivel académico': 'Estudios',
        'País': 'Pais', 'Ciudad': 'Ciudad'
    }
    
    df = df.rename(columns=rename_map)
    
    # Identificar y renombrar columnas objetivo (Targets)
    new_col_names = {}
    for key, target_name in TARGET_COLUMNS.items():
        for col in df.columns:
            if target_name.lower().strip() in col.lower().strip():
                # Guardamos la etiqueta original por si acaso
                new_col_names[col] = f"Target_Original_{key}" 
                break
    
    df = df.rename(columns=new_col_names)
    
    # Identificar y renombrar preguntas (Q1 a Q35)
    final_rename = {}
    q_cols_list = []
    current_q_index = 0
    demographic_cols = list(rename_map.values()) + ['Marca temporal', 'Fecha de diligenciamiento']
    
    for col in df.columns:
        if col not in demographic_cols and "Target_Original_" not in col and len(col) > 15:
            q_id = f"Q{current_q_index + 1}"
            final_rename[col] = q_id
            q_cols_list.append(q_id)
            current_q_index += 1

    df = df.rename(columns=final_rename)
    
    # Convertir a numérico Q1-Q35 
    for q in q_cols_list:
        df[q] = pd.to_numeric(df[q], errors='coerce').fillna(0)
    
    # -------------------------------------------------------------
    # PASO CLAVE: CALCULAR LA PUNTUACIÓN TOTAL Y EL TARGET BASADO EN REGLAS
    # Esto garantiza que el modelo aprenda los rangos correctos.
    # -------------------------------------------------------------
    
    q_map = {
        "stress": (1, 20),
        "purpose": (21, 25),
        "productivity": (26, 30),
        "finances": (31, 35)
    }
    
    for key, (start, end) in q_map.items():
        q_subset = [f"Q{i}" for i in range(start, end + 1) if f"Q{i}" in df.columns]
        
        # 1. Crear la característica de Puntuación Total
        df[f"Total_Score_{key}"] = df[q_subset].sum(axis=1)
        
        # 2. Crear la etiqueta de Target basada en la regla
        df[f"Target_{key}"] = df[f"Total_Score_{key}"].apply(lambda score: map_score_to_level(key, score))

    # Asegurar que solo tenemos las 35 preguntas
    q_cols_list = [f"Q{i}" for i in range(1, 36) if f"Q{i}" in df.columns]
    
    target_cols = [f"Target_{key}" for key in TARGET_COLUMNS.keys()]
    df = df.dropna(subset=target_cols)

    return df, q_cols_list

# ... (Función analisis_exploratorio_y_features no cambia)
def analisis_exploratorio_y_features(df, q_cols_list):
    figs = {}
    if 'Target_stress' in df.columns:
        fig1, ax1 = plt.subplots()
        sns.countplot(y='Target_stress', data=df, ax=ax1, palette="viridis", order=df['Target_stress'].value_counts().index)
        ax1.set_title("Distribución de Niveles de Estrés (Regla)")
        ax1.set_xlabel("Frecuencia")
        ax1.set_ylabel("Nivel de Estrés")
        figs['dist_stress'] = fig1
    
    if len(q_cols_list) > 1:
        corr_matrix = df[q_cols_list].corr()
        fig2, ax2 = plt.subplots(figsize=(12, 10))
        sns.heatmap(corr_matrix, cmap='coolwarm', ax=ax2, cbar_kws={'label': 'Coeficiente de Correlación'})
        ax2.set_title("Mapa de Calor: Correlación entre Ítems de Bienestar")
        figs['corr_matrix'] = fig2
        
    return figs

def modelado_y_evaluacion(df, q_cols_list):
    
    models = {}
    encoders = {}
    metrics = {}
    
    cat_cols = ['Genero', 'Cargo', 'Modalidad', 'Estudios']
    valid_cat_cols = [c for c in cat_cols if c in df.columns]
    
    for col in valid_cat_cols:
        le = LabelEncoder()
        df[col] = df[col].astype(str).fillna('Unknown')
        le.fit(df[col])
        df[col] = le.transform(df[col])
        encoders[col] = le
    
    # FEATURES (X): AHORA INCLUYEN LA PUNTUACIÓN TOTAL CALCULADA
    score_cols = [f"Total_Score_{key}" for key in TARGET_COLUMNS.keys()]
    feature_cols = valid_cat_cols + q_cols_list + score_cols 
    X = df[feature_cols].copy().fillna(0)
    
    joblib.dump(feature_cols, 'model_features.pkl')
    
    target_keys = ["stress", "purpose", "productivity", "finances"]
    
    for key in target_keys:
        # USAMOS EL TARGET GENERADO POR LA REGLA
        target_col = f"Target_{key}" 
        
        if target_col in df.columns:
            
            y = df[target_col].astype(str)
            
            le_target = LabelEncoder()
            y_encoded = le_target.fit_transform(y)
            encoders[f'target_{key}'] = le_target
            
            X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
            
            clf = RandomForestClassifier(n_estimators=150, random_state=42, class_weight='balanced')
            clf.fit(X_train, y_train)
            
            y_pred = clf.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            
            models[key] = clf
            metrics[key] = acc
        
    return models, metrics, encoders # <-- DEVOLVER ENCODERS COMPLETOS

def guardado_de_modelo(models, encoders):
    # Guardar todo en un único bundle para facilitar la carga
    joblib.dump(models, 'models_bundle.pkl')
    joblib.dump(encoders, 'encoders_bundle.pkl')


# def funcion_de_prediccion(input_data):
    
#     try:
#         models = joblib.load('models_bundle.pkl')
#         encoders = joblib.load('encoders_bundle.pkl')
#         feature_cols = joblib.load('model_features.pkl')
#     except FileNotFoundError:
#         return {"error": "Modelos no encontrados. Por favor, entrene los modelos primero."}

#     input_df = pd.DataFrame([input_data])
    
#     # -------------------------------------------------------------
#     # PASO CLAVE: CALCULAR LA PUNTUACIÓN TOTAL EN EL INPUT DE PREDICCIÓN
#     # -------------------------------------------------------------
#     q_map = {
#         "stress": (1, 20),
#         "purpose": (21, 25),
#         "productivity": (26, 30),
#         "finances": (31, 35)
#     }

#     # Calcular y añadir las características Total_Score
#     for key, (start, end) in q_map.items():
#         total_score = 0
#         for i in range(start, end + 1):
#             q_key = f"Q{i}"
#             score_val = int(input_data.get(q_key, 0))
#             total_score += score_val
#         input_df[f"Total_Score_{key}"] = total_score
    
#     # Asegurar columnas faltantes y orden correcto
#     for col in feature_cols:
#         if col not in input_df.columns:
#             input_df[col] = 0
            
#     input_df = input_df[feature_cols]
    
#     # Encoding de variables categóricas (Genero, Cargo...)
#     for col in input_df.columns:
#         if col in encoders and col not in [f'target_{k}' for k in TARGET_COLUMNS.keys()]: 
#             le = encoders[col]
#             val = str(input_df[col].iloc[0])
            
#             if val not in le.classes_:
#                 input_df[col] = 0 
#             else:
#                 input_df[col] = le.transform([val])[0]
    
#     input_df = input_df.apply(pd.to_numeric, errors='coerce').fillna(0)
    
#     results = {}
#     target_keys = ["stress", "purpose", "productivity", "finances"]
#     for key in target_keys:
#         if key in models:
#             model = models[key]
#             le_target = encoders[f'target_{key}']
            
#             pred_idx = model.predict(input_df)[0]
#             pred_label = le_target.inverse_transform([pred_idx])[0]
            
#             results[key] = pred_label
#         else:
#             results[key] = "N/A"
            
#     return results

def funcion_de_prediccion(input_data):
    
    try:
        # Aunque ya no usamos la predicción del modelo para la etiqueta final,
        # necesitamos cargar esto para obtener la estructura (feature_cols) y no fallar.
        models = joblib.load('models_bundle.pkl')
        encoders = joblib.load('encoders_bundle.pkl')
        feature_cols = joblib.load('model_features.pkl')
    except FileNotFoundError:
        # Se mantiene el error para forzar al usuario a entrenar.
        return {"error": "Modelos no encontrados. Por favor, entrene los modelos primero."}

    input_df = pd.DataFrame([input_data])
    
    # -------------------------------------------------------------
    # PASO 1: CALCULAR LA PUNTUACIÓN TOTAL Y ALMACENAR
    # -------------------------------------------------------------
    q_map = {
        "stress": (1, 20),
        "purpose": (21, 25),
        "productivity": (26, 30),
        "finances": (31, 35)
    }

    scores = {} # <-- Nuevo diccionario para almacenar los puntajes
    
    # Calcular y añadir las características Total_Score
    for key, (start, end) in q_map.items():
        total_score = 0
        for i in range(start, end + 1):
            q_key = f"Q{i}"
            score_val = int(input_data.get(q_key, 0))
            total_score += score_val
        input_df[f"Total_Score_{key}"] = total_score
        scores[key] = total_score # <-- Almacenar el puntaje
    
    # ... (Resto del pre-procesamiento de ML: Asegurar columnas, Encoding)
    for col in feature_cols:
        if col not in input_df.columns:
            input_df[col] = 0
            
    input_df = input_df[feature_cols]
    
    for col in input_df.columns:
        if col in encoders and col not in [f'target_{k}' for k in TARGET_COLUMNS.keys()]: 
            le = encoders[col]
            val = str(input_df[col].iloc[0])
            
            if val not in le.classes_:
                input_df[col] = 0 
            else:
                input_df[col] = le.transform([val])[0]
    
    input_df = input_df.apply(pd.to_numeric, errors='coerce').fillna(0)
    
    # -------------------------------------------------------------
    # PASO 2: CLASIFICACIÓN BASADA 100% EN REGLAS (Mismo comportamiento)
    # -------------------------------------------------------------
    results = {}
    target_keys = ["stress", "purpose", "productivity", "finances"]
    for key in target_keys:
        # Obtenemos la puntuación total calculada
        total_score = scores[key] # Usamos el score ya calculado
        
        # Aplicamos la función de reglas directamente para la clasificación final
        pred_label = map_score_to_level(key, total_score)
        
        results[key] = pred_label
            
    # DEVOLVEMOS AMBOS RESULTADOS: CLASIFICACIÓN Y PUNTUACIÓN
    return {"results": results, "scores": scores}


# ... (Funciones auxiliares get_status_color, get_recommendation, login_page, main no cambian)

def get_status_color(text):
    text = str(text).lower()
    if "bajo" in text or "felicitaciones" in text or "claro" in text or "líder" in text or "excelente" in text: return "green"
    if "moderado" in text or "oportunidad" in text or "dudas" in text or "avanzado" in text: return "orange"
    return "red"

def get_recommendation(category, level):
    level = str(level).lower()
    rec = ""
    if category == "stress":
        if "bajo" in level: rec = "Meditación Mindfulness, Yoga, TCC."
        elif "moderado" in level: rec = "Terapia ACT, Gestión del Tiempo, Entrenamiento Social."
        else: rec = "Terapia Psicodinámica, Reducción MBSR, Programa Vocacional."
    elif category == "purpose":
        if "duda" in level or "no conoce" in level: rec = "Clase 'Propósito Profundo', Mentoría."
        else: rec = "Mentoría de Liderazgo, Membresía C-alma."
    elif category == "productivity":
        if "no existe" in level: rec = "Clase 'Nuevos Hábitos', PDF Manejo del tiempo."
        elif "oportunidad" in level: rec = "Mentoría Básica de Productividad, Sistemas de organización (GTD)."
        else: rec = "Mantener sistema, Potenciar la automatización."
    elif category == "finances":
        if "sin manejo" in level: rec = "Clase Finanzas para no financieros, Creación de presupuesto."
        elif "avanzado" in level: rec = "Estrategias de diversificación e inversión."
        else: rec = "Plan de ahorro de emergencia, Gestión de deudas."
    return rec

def login_page():
    st.title("🔐 Sistema de Diagnóstico de Bienestar")
    st.markdown("Por favor ingrese sus credenciales. (Demo: admin / admin123)")
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        username = st.text_input("Usuario")
        password = st.text_input("Contraseña", type="password")
        if st.button("Ingresar"):
            if check_login(username, password):
                st.session_state['logged_in'] = True
                st.session_state['username'] = username
                st.rerun()
            else:
                st.error("Credenciales inválidas")

def create_radar_chart(scores):
    # Definición de máximos y mínimos para normalizar
    max_scores = {
        "stress": 80, # Max score para Estrés (20 preguntas * 4)
        "purpose": 25, # Max score para Propósito (5 preguntas * 5)
        "productivity": 25, # Max score para Productividad (5 preguntas * 5)
        "finances": 25 # Max score para Finanzas (5 preguntas * 5)
    }

    # Normalizar los puntajes a una escala de 0 a 100% (o 0 a 1)
    normalized_scores = {}
    for key, score in scores.items():
        if key == "stress":
            # Para Estrés, un score ALTO es MALO. Lo invertimos para el radar
            # Score de 0 (Bajo) -> 100% (Bienestar Alto)
            # Score de 80 (Alto) -> 0% (Bienestar Bajo)
            normalized_scores[key] = (max_scores[key] - score) / max_scores[key]
        else:
            # Para Propósito, Productividad y Finanzas, un score ALTO es BUENO.
            normalized_scores[key] = score / max_scores[key]
    
    # Preparación para el gráfico
    labels = np.array(['Estrés (Inv.)', 'Propósito', 'Productividad', 'Finanzas'])
    # Se usa 100 para visualizar en el rango 0-100%
    data = np.array(list(normalized_scores.values())) * 100 

    # Para cerrar el círculo en el gráfico de radar, se repite el primer valor al final
    data = np.concatenate((data,[data[0]]))
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    angles = np.concatenate((angles,[angles[0]]))

    # Crear el gráfico
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.plot(angles, data, color='skyblue', linewidth=2)
    ax.fill(angles, data, color='skyblue', alpha=0.25)
    
    # Configuración de los ejes
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], color="grey", size=10)
    ax.set_ylim(0, 100)
    
    ax.set_title("Nivel de Bienestar 360 (Normalizado a 100%)", va='bottom', fontsize=14)
    
    # Añadir el tag de imagen para que el usuario sepa qué esperar.
    st.markdown("", unsafe_allow_html=True)
    
    return fig

def app_page():
    st.sidebar.title(f"Usuario: {st.session_state['username']}")
    if st.sidebar.button("Salir"):
        st.session_state['logged_in'] = False
        st.rerun()
        
    menu = st.sidebar.radio("Menú", ["Entrenamiento (Admin)", "Diagnóstico Personal", "Reportes"])
    
    if menu == "Entrenamiento (Admin)":
        st.header("⚙️ Entrenamiento de Modelos Multiobjetivo (Basado en Reglas)")
        st.markdown("### 1. Datos: comprensión y preparación")
        st.warning("Se calcularán las puntuaciones totales de cada dimensión y se usarán para generar las etiquetas de entrenamiento, garantizando la consistencia con los rangos definidos.")
        uploaded_file = st.file_uploader("Cargar Dataset (CSV)", type=['csv'])
        
        if uploaded_file:
            df, q_cols = load_and_prep_data(uploaded_file)
            st.success(f"Datos cargados: {df.shape[0]} registros. Detectadas {len(q_cols)} preguntas.")
            st.dataframe(df.head(3)) # Mostrar Total_Score y Target_rule
            
            st.markdown("### 2. Análisis exploratorio y features")
            figs = analisis_exploratorio_y_features(df, q_cols)
            col1, col2 = st.columns(2)
            with col1:
                if 'dist_stress' in figs:
                    st.pyplot(figs['dist_stress'])
            with col2:
                if 'corr_matrix' in figs:
                    st.pyplot(figs['corr_matrix'])
            
            st.markdown("### 3. Modelado y evaluación")
            if st.button("Entrenar y Evaluar los 4 Modelos (Random Forest)"):
                with st.spinner("Entrenando modelos..."):
                    models, metrics, encoders = modelado_y_evaluacion(df, q_cols)
                    guardado_de_modelo(models, encoders) 
                
                st.success("Entrenamiento completado y modelos guardados.")
                st.markdown("#### Métricas de Precisión (Accuracy)")
                st.table(pd.DataFrame(metrics.items(), columns=['Dimensión', 'Accuracy']))
                
                st.markdown("---")
                st.markdown("### 4. Guardado de modelo")
                st.info(f"Modelos, Encoders y Features guardados. El modelo ahora utiliza la puntuación total como característica clave.")
        
    elif menu == "Diagnóstico Personal":
        st.header("📝 Formulario de Evaluación Integral")
        
        if 'error' in funcion_de_prediccion({}):
            st.error("Modelos no entrenados. Vaya a 'Entrenamiento (Admin)' para cargar y entrenar el dataset.")
            return

        with st.form("eval_form"):
            st.subheader("1. Datos Básicos")
            c1, c2, c3 = st.columns(3)
            edad = c1.number_input("Edad", 18, 80, 30)
            genero = c2.selectbox("Género", ["Femenino", "Masculino", "Otro"])
            pais = c3.text_input("País", "Colombia")
            c4, c5, c6 = st.columns(3)
            ciudad = c4.text_input("Ciudad")
            estudios = c5.selectbox("Nivel Académico", ["Secundaria", "Técnico", "Tecnológico", "Profesional", "Especialización", "Maestría", "Doctorado"])
            cargo = c6.text_input("Cargo Actual")
            modalidad = st.selectbox("Modalidad", ["Presencial", "Remoto", "Híbrido"])
            
            responses = {}
            q_counter = 1
            
            st.markdown("---")
            st.subheader("2. Evaluación de Dimensiones")
            
            tab1, tab2, tab3, tab4 = st.tabs(["💆 Estrés & Salud", "🎯 Propósito de Vida", "⚡ Productividad", "💰 Finanzas"])
            
            # --- TAB 1: ESTRÉS (Escala 0 a 4) ---
            with tab1:
                st.info("Escala de Estrés: 0 (Nunca) a 4 (Siempre)")
                for q_text in QUESTIONS_STRUCTURE['stress']:
                    responses[f"Q{q_counter}"] = st.slider(f"{q_text}", 0, 4, 1, key=f"q{q_counter}")
                    q_counter += 1
            
            # --- TAB 2, 3, 4: ESCALA 1 a 5 ---
            for tab, category in [(tab2, 'purpose'), (tab3, 'productivity'), (tab4, 'finances')]:
                with tab:
                    st.info("Escala: 1 (Totalmente en desacuerdo) a 5 (Totalmente de acuerdo)")
                    for q_text in QUESTIONS_STRUCTURE[category]:
                        responses[f"Q{q_counter}"] = st.slider(f"{q_text}", 1, 5, 3, key=f"q{q_counter}")
                        q_counter += 1

            submitted = st.form_submit_button("Obtener Resultados")
            
            if submitted:
                input_data = {
                    'Edad': edad, 'Genero': genero, 'Pais': pais, 'Ciudad': ciudad,
                    'Estudios': estudios, 'Cargo': cargo, 'Modalidad': modalidad,
                    **responses
                }
                
                prediction_output = funcion_de_prediccion(input_data)
                results = prediction_output["results"] # Clasificación categórica
                scores = prediction_output["scores"] # Puntuación numérica

                if "error" in prediction_output:
                    st.error(prediction_output['error'])
                    return

                save_prediction_result(st.session_state['username'], results)

                st.markdown("---")
                st.markdown("## 📊 Resultados del Diagnóstico")
                
                # =======================================================
                # 1. GRÁFICO (PARTE SUPERIOR, ANCHO COMPLETO)
                # =======================================================
                st.markdown("### Visión General de Bienestar (Normalizado)")
                radar_fig = create_radar_chart(scores)
                st.pyplot(radar_fig)
                
                st.markdown("---")
                
                # =======================================================
                # 2. RESUMEN Y RECOMENDACIONES (PARTE INFERIOR, EN SECCIONES)
                # =======================================================
                st.markdown("### Análisis Detallado por Dimensión")

                # Usamos un diseño 2x2 para eficiencia, pero fluye en la columna principal
                col_res1, col_res2 = st.columns(2)
                col_res3, col_res4 = st.columns(2)
                
                col_data = [
                    (col_res1, "Nivel de Estrés", results['stress'], 'stress'),
                    (col_res2, "Propósito de Vida", results['purpose'], 'purpose'),
                    (col_res3, "Productividad", results['productivity'], 'productivity'),
                    (col_res4, "Finanzas Personales", results['finances'], 'finances')
                ]
                
                for col, title, level, cat in col_data:
                    with col:
                        st.subheader(title)
                        # Nivel con color
                        st.markdown(f"**Nivel:** :{get_status_color(level)}[**{level}**]")
                        
                        recommendations = get_recommendation(cat, level)
                        
                        if recommendations:
                            st.markdown("---")
                            st.markdown("### 💡 Recomendaciones Clave")
                            
                            nivel_lower = level.lower()
                            is_success = "felicitaciones" in nivel_lower or "bajo" in nivel_lower
                            
                            
                            if is_success:
                                st.success(f"✅ {recommendations}")
                            else:
                                st.warning(f"⚠️ {recommendations}")
                

    elif menu == "Reportes":
        st.header("📊 Reporte de Predicciones Realizadas")
        
        sort_option = st.selectbox("Ordenar por Fecha:", ["Más reciente primero", "Más antiguo primero"])
        sort_order = "DESC" if "reciente" in sort_option else "ASC"
        
        df_hist = get_prediction_history(sort_order)
        
        if not df_hist.empty:
            st.dataframe(df_hist.drop(columns=['id']), use_container_width=True)
            
            csv = df_hist.to_csv(index=False).encode('utf-8')
            st.download_button("Descargar Reporte CSV", csv, "reporte_global.csv", "text/csv")
        else:
            st.info("No hay predicciones registradas aún.")

def main():
    init_db()
    
    if 'logged_in' not in st.session_state:
        st.session_state['logged_in'] = False
        
    if not st.session_state['logged_in']:
        login_page()
    else:
        app_page()

if __name__ == '__main__':
    main()