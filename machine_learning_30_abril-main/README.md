# Taller de Machine Learning con Python

Este repositorio contiene una colección de ejercicios prácticos de Machine Learning implementados en Python. Los ejercicios cubren diversos algoritmos de aprendizaje supervisado y no supervisado, desde regresión lineal y logística hasta K-Means, K-Nearest Neighbors y Random Forest.

## 🚀 Requisitos Previos

Asegúrate de tener instalado **Python 3.8+** en tu sistema.

## ⚙️ Configuración y Ejecución

Sigue estos pasos para configurar el entorno y ejecutar el proyecto:

1. **Clonar o descargar el repositorio**
   Navega a la carpeta del proyecto en tu terminal.

2. **Crear un entorno virtual (Recomendado)**
   Para evitar conflictos de dependencias, crea y activa un entorno virtual:
   ```bash
   # En macOS/Linux:
   python3 -m venv .venv
   source .venv/bin/activate
   
   # En Windows:
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Instalar dependencias**
   Instala las librerías necesarias ejecutando:
   ```bash
   pip install -r requirements.txt
   ```

4. **Ejecutar el programa principal**
   Inicia la aplicación interactiva para probar los diferentes modelos:
   ```bash
   python main.py
   ```

   Al ejecutarlo, verás un menú interactivo en la consola desde el cual podrás seleccionar el ejercicio específico que deseas correr:
   ```text
  [ 1] Predicción de Aprobación de Estudiantes
  [ 2] Predicción de Salario
  [ 3] Clasificación de Correos (Spam vs Ham)
  ...
   ```
   Simplemente ingresa el número del ejercicio que quieras probar. El programa mostrará los resultados del modelo y, en la mayoría de los casos, generará y abrirá una gráfica ilustrativa automáticamente.

## 📁 Estructura del Proyecto

- `main.py`: Archivo principal con el menú interactivo para ejecutar los ejercicios.
- `ejercicio*_*.py`: Archivos individuales con la lógica y entrenamiento de cada modelo.
- `requirements.txt`: Dependencias requeridas para el proyecto (por ejemplo, `pandas`, `scikit-learn`, `matplotlib`, etc.).
- `grafica_*.png`: Imágenes generadas por los distintos modelos (ignoradas por defecto en git).
