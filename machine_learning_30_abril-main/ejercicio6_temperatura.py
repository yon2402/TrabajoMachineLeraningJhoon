"""
=============================================================================
EJERCICIO 6: Predicción de Temperatura según Día del Año
=============================================================================

PLANTEAMIENTO:
    Una estación meteorológica quiere predecir la temperatura de un día
    dado que conoce el número de día del año (1-365). La temperatura en
    Colombia varía según la temporada (lluvias vs secas), generando un
    patrón que NO es perfectamente lineal, sino más bien SINUSOIDAL.

SOLUCIÓN:
    Para capturar el patrón cíclico (sube y baja a lo largo del año),
    usamos REGRESIÓN POLINOMIAL: transformamos el día del año en
    características polinomiales (día², día³, etc.) que le permiten al
    modelo curvearse.

    También se muestra la comparación entre:
    - Regresión lineal simple (falla con datos cíclicos)
    - Regresión polinomial grado 4 (captura el patrón)

    Pasos:
    1. Simular datos de temperatura con patrón estacional realista
    2. Crear características polinomiales
    3. Entrenar y comparar modelos
    4. Evaluar y predecir
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# =============================================================================
# PASO 1: Simular temperaturas a lo largo del año (365 días)
# Patrón: Colombia tiene dos épocas de lluvia (días 90-150 y 240-300)
# que bajan la temperatura, y dos épocas secas más cálidas
# Temperatura base: 22°C, con variación ±5°C
# =============================================================================
np.random.seed(21)
dias = np.arange(1, 366)

# Función sinusoidal que simula la variación estacional
# Dos ciclos en el año (frecuencia doble = 2 * 2π / 365)
temperatura = (22
               + 4 * np.sin(2 * np.pi * dias / 182.5)    # Ciclo principal
               - 2 * np.sin(4 * np.pi * dias / 365)       # Ciclo secundario
               + np.random.normal(0, 1.5, 365))            # Ruido aleatorio

df = pd.DataFrame({
    "dia_anio": dias,
    "temperatura_c": temperatura.round(1)
})

print("=" * 65)
print("EJERCICIO 6: Predicción de Temperatura según Día del Año")
print("=" * 65)
print(f"\n📊 Estadísticas del dataset (365 días):")
print(f"   Temperatura mínima: {df['temperatura_c'].min():.1f}°C")
print(f"   Temperatura máxima: {df['temperatura_c'].max():.1f}°C")
print(f"   Temperatura media:  {df['temperatura_c'].mean():.1f}°C")
print(f"\nPrimeras 5 filas:")
print(df.head().to_string(index=False))

# =============================================================================
# PASO 2: Separar datos para entrenamiento y prueba
# =============================================================================
X = df[["dia_anio"]]
y = df["temperatura_c"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nDatos de entrenamiento: {len(X_train)} días")
print(f"Datos de prueba:        {len(X_test)} días")

# =============================================================================
# PASO 3: Modelo 1 - Regresión Lineal Simple (baseline)
# Solo para ver por qué falla con datos cíclicos
# =============================================================================
modelo_lineal = LinearRegression()
modelo_lineal.fit(X_train, y_train)
y_pred_lineal = modelo_lineal.predict(X_test)
r2_lineal = r2_score(y_test, y_pred_lineal)
mae_lineal = mean_absolute_error(y_test, y_pred_lineal)

print(f"\n📉 Regresión Lineal Simple:")
print(f"   R² = {r2_lineal:.4f}  |  MAE = {mae_lineal:.2f}°C")

# =============================================================================
# PASO 4: Modelo 2 - Regresión Polinomial grado 4
# Pipeline: encadena preprocesamiento + modelo en un solo objeto
# PolynomialFeatures(degree=4): crea columnas dia², dia³, dia⁴
# =============================================================================
modelo_polinomial = Pipeline([
    ("poly", PolynomialFeatures(degree=8, include_bias=False)),
    ("linreg", LinearRegression())
])

modelo_polinomial.fit(X_train, y_train)
y_pred_poli = modelo_polinomial.predict(X_test)
r2_poli = r2_score(y_test, y_pred_poli)
mae_poli = mean_absolute_error(y_test, y_pred_poli)

print(f"\n📈 Regresión Polinomial (grado=8):")
print(f"   R² = {r2_poli:.4f}  |  MAE = {mae_poli:.2f}°C")
print(f"\n✅ Mejora de R²: +{(r2_poli - r2_lineal)*100:.1f} puntos porcentuales")
print(f"✅ Reducción de MAE: {mae_lineal - mae_poli:.2f}°C menos error promedio")

# =============================================================================
# PASO 5: Predicciones para días específicos del año
# =============================================================================
dias_especiales = {
    "Año Nuevo (día 1)": 1,
    "Semana Santa (~día 100)": 100,
    "Mitad de año (día 182)": 182,
    "Fiestas nacionales (día 243)": 243,
    "Navidad (día 359)": 359,
}

print("\n🔮 Predicciones de temperatura para días especiales:")
print(f"{'Fecha':>30} | {'Temperatura Est.':>18}")
print("-" * 52)
for nombre, dia in dias_especiales.items():
    temp = modelo_polinomial.predict([[dia]])[0]
    print(f"{nombre:>30} | {temp:>15.1f}°C")

# =============================================================================
# PASO 6: Visualización
# =============================================================================
dias_rango = np.linspace(1, 365, 365).reshape(-1, 1)

fig, axes = plt.subplots(2, 1, figsize=(13, 10))

# Gráfica 1: Comparación de modelos
axes[0].scatter(df["dia_anio"], df["temperatura_c"],
                color="#BDC3C7", s=12, alpha=0.6, label="Datos reales")
axes[0].plot(dias_rango, modelo_lineal.predict(dias_rango),
             color="#E74C3C", linewidth=2, label=f"Lineal (R²={r2_lineal:.3f})")
axes[0].plot(dias_rango, modelo_polinomial.predict(dias_rango),
             color="#2ECC71", linewidth=2.5, label=f"Polinomial grado 8 (R²={r2_poli:.3f})")
axes[0].set_xlabel("Día del Año")
axes[0].set_ylabel("Temperatura (°C)")
axes[0].set_title("Comparación: Regresión Lineal vs Polinomial")
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)
axes[0].set_xlim(1, 365)

# Añadir etiquetas de meses
meses = ["Ene", "Feb", "Mar", "Abr", "May", "Jun",
         "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
dias_inicio_mes = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
for dia, mes in zip(dias_inicio_mes, meses):
    axes[0].axvline(x=dia, color="gray", alpha=0.2, linewidth=0.7)
    axes[0].text(dia + 7, axes[0].get_ylim()[0] + 0.3, mes, fontsize=7, color="gray")

# Gráfica 2: Residuos del modelo polinomial
y_pred_todos = modelo_polinomial.predict(X_test)
residuos = y_test.values - y_pred_todos
axes[1].scatter(y_pred_todos, residuos, color="#3498DB", s=40, alpha=0.7)
axes[1].axhline(y=0, color="red", linewidth=1.5, linestyle="--")
axes[1].set_xlabel("Temperatura Predicha (°C)")
axes[1].set_ylabel("Residuo (°C)")
axes[1].set_title("Residuos del modelo polinomial (deben distribuirse aleatoriamente)")
axes[1].grid(True, alpha=0.3)

plt.suptitle("Ejercicio 6: Regresión Polinomial - Temperatura Anual", fontsize=14)
plt.tight_layout()
plt.savefig("grafica_ejercicio6.png", dpi=150)
plt.show()
print("\n💾 Gráfica guardada como 'grafica_ejercicio6.png'")


def predecir_temperatura(dia_del_anio: int) -> None:
    """Predice la temperatura para un día específico del año."""
    if not 1 <= dia_del_anio <= 365:
        print("⚠️  El día debe estar entre 1 y 365.")
        return
    temp = modelo_polinomial.predict([[dia_del_anio]])[0]
    print(f"\nDía {dia_del_anio} del año:")
    print(f"  Temperatura estimada: {temp:.1f}°C")


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("MODO INTERACTIVO")
    print("=" * 65)
    try:
        dia = int(input("Ingresa el día del año (1-365): "))
        predecir_temperatura(dia)
    except ValueError:
        print("⚠️  Por favor ingresa un número entero válido.")
