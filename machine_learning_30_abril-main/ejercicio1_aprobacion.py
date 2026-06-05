"""
=============================================================================
EJERCICIO 1: Predicción de Aprobación de Estudiantes
=============================================================================

PLANTEAMIENTO:
    Dado que un estudiante estudia cierta cantidad de horas, predecir si
    aprobará o reprobará un examen. Este es un problema de CLASIFICACIÓN
    BINARIA (aprueba = 1, reprueba = 0).

SOLUCIÓN:
    Se utiliza Regresión Logística (LogisticRegression de scikit-learn),
    un algoritmo de clasificación que estima la probabilidad de pertenecer
    a una clase (0 o 1). Es el modelo más sencillo y adecuado para
    problemas de decisión binaria.

    Pasos:
    1. Crear el dataset (horas de estudio → aprueba o no)
    2. Separar variables independientes (X) y dependiente (y)
    3. Dividir en entrenamiento y prueba
    4. Entrenar el modelo
    5. Evaluar y predecir
=============================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# =============================================================================
# PASO 1: Crear dataset con datos de estudiantes
# Tenemos 16 estudiantes con sus horas de estudio y si aprobaron (1) o no (0)
# =============================================================================
data = {
    "horas": [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 9],
    "aprueba": [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]
}
df = pd.DataFrame(data)

print("=" * 60)
print("EJERCICIO 1: Predicción de Aprobación de Estudiantes")
print("=" * 60)
print("\n📊 Dataset de entrenamiento:")
print(df.to_string(index=False))
print(f"\nTotal de estudiantes: {len(df)}")
print(f"  - Reprobaron (0): {(df['aprueba'] == 0).sum()}")
print(f"  - Aprobaron  (1): {(df['aprueba'] == 1).sum()}")

# =============================================================================
# PASO 2: Separar variables
# X = variable independiente (horas de estudio)
# y = variable dependiente / etiqueta (aprueba o no)
# =============================================================================
X = df[["horas"]]   # Debe ser 2D para scikit-learn
y = df["aprueba"]

# =============================================================================
# PASO 3: Dividir datos en entrenamiento (80%) y prueba (20%)
# Esto permite evaluar qué tan bien generaliza el modelo
# =============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =============================================================================
# PASO 4: Crear y entrenar el modelo de Regresión Logística
# max_iter=200 asegura que el algoritmo converja correctamente
# =============================================================================
modelo = LogisticRegression(max_iter=200)
modelo.fit(X_train, y_train)

print("\n✅ Modelo entrenado correctamente.")
print(f"   Coeficiente (pendiente): {modelo.coef_[0][0]:.4f}")
print(f"   Intercepto:              {modelo.intercept_[0]:.4f}")

# =============================================================================
# PASO 5: Evaluar el modelo con los datos de prueba
# =============================================================================
y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)

print(f"\n📈 Exactitud del modelo: {precision * 100:.1f}%")
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=["Reprueba", "Aprueba"]))

# =============================================================================
# PASO 6: Predicciones con nuevos datos (entrada del usuario o valores fijos)
# =============================================================================
casos_nuevos = [2, 4, 5, 7, 9]
print("\n🔮 Predicciones para nuevos estudiantes:")
print(f"{'Horas':>8} | {'Resultado':>12} | {'Probabilidad Aprueba':>20}")
print("-" * 45)
for horas in casos_nuevos:
    pred = modelo.predict([[horas]])[0]
    prob = modelo.predict_proba([[horas]])[0][1]
    resultado = "✅ Aprueba" if pred == 1 else "❌ Reprueba"
    print(f"{horas:>8} | {resultado:>12} | {prob * 100:>19.1f}%")

# =============================================================================
# PASO 7: Visualización gráfica
# Curva sigmoide característica de la regresión logística
# =============================================================================
import numpy as np

horas_rango = np.linspace(0, 10, 300).reshape(-1, 1)
probabilidades = modelo.predict_proba(horas_rango)[:, 1]

plt.figure(figsize=(10, 6))
plt.plot(horas_rango, probabilidades, color="#4A90D9", linewidth=2.5,
         label="Probabilidad de aprobar")
plt.axhline(y=0.5, color="gray", linestyle="--", alpha=0.7, label="Umbral (50%)")

# Graficar puntos del dataset
colores = ["#E74C3C" if v == 0 else "#2ECC71" for v in df["aprueba"]]
plt.scatter(df["horas"], df["aprueba"], color=colores, s=80, zorder=5,
            label="Datos reales")

plt.xlabel("Horas de Estudio", fontsize=12)
plt.ylabel("Probabilidad de Aprobar", fontsize=12)
plt.title("Ejercicio 1: Regresión Logística - Predicción de Aprobación", fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.ylim(-0.1, 1.1)
plt.tight_layout()
plt.savefig("grafica_ejercicio1.png", dpi=150)
plt.show()
print("\n💾 Gráfica guardada como 'grafica_ejercicio1.png'")


def predecir_aprobacion(horas_estudio: float) -> None:
    """Predice si un estudiante aprueba dado un número de horas de estudio."""
    pred = modelo.predict([[horas_estudio]])[0]
    prob = modelo.predict_proba([[horas_estudio]])[0][1]
    resultado = "✅ APRUEBA" if pred == 1 else "❌ REPRUEBA"
    print(f"\nCon {horas_estudio} horas de estudio: {resultado}")
    print(f"Probabilidad de aprobar: {prob * 100:.1f}%")


if __name__ == "__main__":
    # Modo interactivo cuando se ejecuta directamente
    print("\n" + "=" * 60)
    print("MODO INTERACTIVO")
    print("=" * 60)
    try:
        horas = float(input("Ingresa las horas de estudio del estudiante: "))
        predecir_aprobacion(horas)
    except ValueError:
        print("⚠️  Por favor ingresa un número válido.")
