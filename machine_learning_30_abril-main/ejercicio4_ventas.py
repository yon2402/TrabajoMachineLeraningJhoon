"""
=============================================================================
EJERCICIO 4: Predicción de Ventas según Inversión en Publicidad
=============================================================================

PLANTEAMIENTO:
    Una empresa quiere saber cuántas ventas puede esperar según cuánto
    invierte en publicidad (TV, radio y redes sociales). Es un problema
    de REGRESIÓN LINEAL MÚLTIPLE: predecir una variable continua (ventas)
    a partir de múltiples variables independientes.

SOLUCIÓN:
    Se utiliza LinearRegression con múltiples features (variables). A
    diferencia del ejercicio 2 (una variable), aquí usamos 3 canales de
    publicidad. Esto nos permite ver cuál canal impacta más las ventas.

    Métricas de evaluación:
    - R²: qué porcentaje de variación explica el modelo (0 a 1)
    - MAE: error absoluto medio (en unidades de ventas)
    - MSE y RMSE: penaliza errores grandes

    Pasos:
    1. Generar dataset de campañas publicitarias
    2. Análisis exploratorio básico (correlaciones)
    3. Entrenar regresión lineal múltiple
    4. Evaluar resultados
    5. Predecir ventas para una nueva campaña
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# =============================================================================
# PASO 1: Generar dataset de campañas publicitarias
# Columnas: inversión en TV, Radio y Redes Sociales (millones COP)
# Ventas = combinación de los tres + algo de ruido
# Semilla fija para reproducibilidad
# =============================================================================
np.random.seed(7)
n = 50  # 50 campañas publicitarias

tv = np.random.uniform(10, 300, n)
radio = np.random.uniform(5, 100, n)
redes = np.random.uniform(0, 80, n)

# Ventas: TV tiene mayor impacto, Radio moderado, Redes bajo
ventas = 3.5 + (0.05 * tv) + (0.12 * radio) + (0.06 * redes) + np.random.normal(0, 1.2, n)
ventas = np.maximum(ventas, 0)  # No pueden ser negativas

df = pd.DataFrame({
    "tv_millones": tv.round(1),
    "radio_millones": radio.round(1),
    "redes_millones": redes.round(1),
    "ventas_millones": ventas.round(2)
})

print("=" * 65)
print("EJERCICIO 4: Predicción de Ventas según Inversión Publicitaria")
print("=" * 65)
print(f"\n📊 Primeras 8 filas del dataset ({n} campañas en total):")
print(df.head(8).to_string(index=False))

# =============================================================================
# PASO 2: Análisis exploratorio - correlaciones
# Nos indica qué tan relacionada está cada variable con las ventas
# Correlación cercana a 1: relación positiva fuerte
# =============================================================================
print("\n📈 Correlación de cada canal con las ventas:")
for col in ["tv_millones", "radio_millones", "redes_millones"]:
    corr = df[col].corr(df["ventas_millones"])
    print(f"   {col:>20}: {corr:.3f}")

# =============================================================================
# PASO 3: Preparar datos y entrenar el modelo
# =============================================================================
X = df[["tv_millones", "radio_millones", "redes_millones"]]
y = df["ventas_millones"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

modelo = LinearRegression()
modelo.fit(X_train, y_train)

print(f"\n✅ Modelo de Regresión Lineal Múltiple entrenado")
print("\nCoeficientes (impacto de cada canal):")
for feature, coef in zip(X.columns, modelo.coef_):
    print(f"   {feature:>20}: {coef:.4f}")
print(f"   {'Intercepto':>20}: {modelo.intercept_:.4f}")

# =============================================================================
# PASO 4: Evaluar el modelo
# =============================================================================
y_pred = modelo.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"\n📊 Métricas de evaluación en datos de prueba:")
print(f"   R² Score (explicación del modelo): {r2:.4f} ({r2*100:.1f}%)")
print(f"   MAE (error absoluto medio):        {mae:.4f} millones COP")
print(f"   RMSE (raíz del error cuadrático):  {rmse:.4f} millones COP")

# =============================================================================
# PASO 5: Predicciones para nuevas campañas
# =============================================================================
nuevas_campanas = pd.DataFrame({
    "tv_millones": [50, 150, 250, 80],
    "radio_millones": [20, 60, 90, 10],
    "redes_millones": [10, 30, 70, 5]
})

predicciones = modelo.predict(nuevas_campanas)

print("\n🔮 Predicciones para nuevas campañas:")
print(f"{'TV':>8} | {'Radio':>8} | {'Redes':>8} | {'Ventas Est.':>12}")
print("-" * 45)
for i, (_, row) in enumerate(nuevas_campanas.iterrows()):
    print(f"${row.tv_millones:>6.0f}M | ${row.radio_millones:>5.0f}M | "
          f"${row.redes_millones:>5.0f}M | ${predicciones[i]:>9.2f}M")

# =============================================================================
# PASO 6: Visualización - Real vs Predicho + importancia de variables
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Gráfica 1: Valores reales vs predichos
axes[0].scatter(y_test, y_pred, color="#3498DB", s=70, alpha=0.8, label="Campañas")
min_v, max_v = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
axes[0].plot([min_v, max_v], [min_v, max_v], "r--", lw=2, label="Predicción perfecta")
axes[0].set_xlabel("Ventas Reales (millones COP)")
axes[0].set_ylabel("Ventas Predichas (millones COP)")
axes[0].set_title(f"Real vs Predicho (R²={r2:.3f})")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Gráfica 2: Importancia de cada canal (coeficientes absolutos)
canales = ["TV", "Radio", "Redes Sociales"]
coefs_abs = np.abs(modelo.coef_)
colores = ["#E74C3C", "#F39C12", "#9B59B6"]
bars = axes[1].bar(canales, coefs_abs, color=colores)
axes[1].set_title("Impacto de cada Canal Publicitario")
axes[1].set_ylabel("Coeficiente del modelo (|β|)")
for bar, coef in zip(bars, modelo.coef_):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                 f"{coef:.3f}", ha="center", va="bottom", fontsize=12)
axes[1].grid(True, alpha=0.3, axis="y")

plt.suptitle("Ejercicio 4: Regresión Lineal Múltiple - Ventas vs Publicidad", fontsize=13)
plt.tight_layout()
plt.savefig("grafica_ejercicio4.png", dpi=150)
plt.show()
print("\n💾 Gráfica guardada como 'grafica_ejercicio4.png'")


def predecir_ventas(tv_m: float, radio_m: float, redes_m: float) -> None:
    """Predice las ventas dado el presupuesto publicitario en cada canal."""
    datos = pd.DataFrame({"tv_millones": [tv_m], "radio_millones": [radio_m],
                           "redes_millones": [redes_m]})
    ventas_pred = modelo.predict(datos)[0]
    print(f"\nCon inversión → TV: ${tv_m}M, Radio: ${radio_m}M, Redes: ${redes_m}M")
    print(f"  Ventas estimadas: ${ventas_pred:.2f} millones COP")


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("MODO INTERACTIVO")
    print("=" * 65)
    try:
        tv_m = float(input("Inversión en TV (millones COP): "))
        radio_m = float(input("Inversión en Radio (millones COP): "))
        redes_m = float(input("Inversión en Redes Sociales (millones COP): "))
        predecir_ventas(tv_m, radio_m, redes_m)
    except ValueError:
        print("⚠️  Por favor ingresa números válidos.")
