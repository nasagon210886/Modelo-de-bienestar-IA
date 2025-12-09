# Sistema Integral de Bienestar 360

Una aplicación de evaluación integral de bienestar que analiza múltiples dimensiones de la vida profesional y personal usando machine learning.

## Autores

- **Yuli Ortega**
- **Natalia Salazar**

## Descripción del Proyecto

Este sistema proporciona una evaluación completa del bienestar mediante cuestionarios estructurados que analizan:

- **Nivel de Estrés Laboral**: Evaluación de factores de estrés, síntomas físicos y psicológicos
- **Propósito de Vida**: Identificación de visión personal, valores y dirección de vida
- **Productividad**: Habilidades de enfoque, gestión de tiempo y energía
- **Salud Financiera**: Presupuesto, ahorros, deudas e inversiones

La aplicación utiliza modelos de machine learning (Random Forest) para clasificar el nivel de bienestar en cada dimensión y proporcionar retroalimentación personalizada.

## Características Principales

- ✅ Cuestionarios interactivos y estructurados
- ✅ Análisis de múltiples dimensiones de bienestar
- ✅ Modelos de clasificación basados en machine learning
- ✅ Visualización de datos y resultados
- ✅ Base de datos integrada (SQLite)
- ✅ Interfaz amigable con Streamlit

## Tecnologías Utilizadas

### Librerías Necesarias

```bash
streamlit              # Framework para crear aplicaciones web interactivas
pandas                 # Manipulación y análisis de datos
numpy                  # Computación numérica
scikit-learn          # Algoritmos de machine learning
matplotlib            # Visualización de datos
seaborn               # Visualización estadística
joblib                # Serialización de modelos
scipy                 # Funciones científicas avanzadas
toml                  # Parseo de archivos TOML
rpds-py               # Estructuras de datos inmutables
sqlite3               # Base de datos relacional (incluido en Python)
```

## Requisitos del Sistema

- Python 3.8 o superior
- pip (gestor de paquetes de Python)

## Guía de Instalación

### 1. Clonar o descargar el repositorio

```bash
cd c:\Users\Usuario\OneDrive\Desktop\IA
```

### 2. Crear un entorno virtual (recomendado)

```bash
# En Windows
python -m venv venv
venv\Scripts\activate

# En macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar las dependencias

```bash
pip install -r requirements.txt
```

## Guía de Implementación

### 1. Estructura del Proyecto

```
IA/
├── app.py                 # Aplicación principal
├── __init__.py           # Inicialización del paquete
├── requirements.txt      # Dependencias del proyecto
├── .gitignore           # Archivos a ignorar en Git
├── README.md            # Este archivo
└── dataset.csv          # Dataset con datos de entrenamiento (si aplica)
```

### 2. Ejecución de la Aplicación

Para ejecutar la aplicación:

```bash
streamlit run app.py
```

La aplicación se abrirá en tu navegador por defecto en `http://localhost:8501`

### 3. Uso de la Aplicación

1. **Responde los cuestionarios**: Completa las preguntas en cada dimensión (Estrés, Propósito, Productividad, Finanzas)
2. **Obtén tu evaluación**: El sistema calcula automáticamente tu nivel de bienestar
3. **Visualiza los resultados**: Revisa gráficos y recomendaciones personalizadas
4. **Descarga tu reporte**: Exporta tus resultados en formato PDF o CSV (si está disponible)

## Escalas de Evaluación

### Estrés Laboral (0-80)
- **Bajo**: 0-20
- **Moderado**: 21-40
- **Alto**: 41-80

### Propósito de Vida (5-25)
- **No conoce su propósito**: 5-10
- **Presenta dudas**: 11-20
- **Propósito claro**: 21-25

### Productividad (5-25)
- Escala de 1-5 en 5 dimensiones clave

### Finanzas (5-25)
- Escala de 1-5 en 5 aspectos financieros

## Desarrollo y Contribución

Para contribuir al proyecto:

1. Crea una rama para tu feature: `git checkout -b feature/nueva-caracteristica`
2. Realiza tus cambios y commits descriptivos
3. Push a tu rama: `git push origin feature/nueva-caracteristica`
4. Abre un Pull Request describiendo tus cambios

## Solución de Problemas

### Error: "ModuleNotFoundError"
- Asegúrate de haber instalado todas las dependencias: `pip install -r requirements.txt`
- Verifica que estés usando el entorno virtual correcto

### La aplicación no se abre en el navegador
- Verifica que el puerto 8501 no esté en uso
- Intenta especificar un puerto diferente: `streamlit run app.py --server.port 8502`

### Errores con la base de datos SQLite
- Elimina el archivo `.db` y vuelve a ejecutar la aplicación para reiniciar la base de datos

## Licencia

Este proyecto está disponible bajo licencia MIT.

## Contacto

Para preguntas o sugerencias sobre el proyecto, por favor contacta a los autores.

---

**Última actualización**: Diciembre 2025
