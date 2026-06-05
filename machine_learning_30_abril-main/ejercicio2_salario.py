"""
=============================================================================
EJERCICIO 2: Predicción de Salario según Años de Experiencia
=============================================================================

PLANTEAMIENTO:
    Una empresa quiere predecir cuánto debería ganar un empleado según sus
    años de experiencia. Este es un problema de REGRESIÓN LINEAL: se busca
    una línea recta que relacione la experiencia con el salario.

SOLUCIÓN:
    Se utiliza LinearRegression de scikit-learn. La regresión lineal modela
    la relación entre una variable independiente (años de experiencia) y
    una variable dependiente continua (salario).

    Fórmula: salario = pendiente × años + intercepto

    Pasos:
    1. Crear dataset con datos de empleados
    2. Separar X (experiencia) e y (salario)
    3. Entrenar modelo de regresión lineal
    4. Evaluar con R² y MSE
    5. Predecir salario para nuevos candidatos
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# =============================================================================
# PASO 1: Crear dataset de empleados
# 20 empleados con sus años de experiencia y salario mensual (en miles COP)
# Los datos tienen variación realista (no es perfectamente lineal)
# =============================================================================
np.random.seed(42)  # Para reproducibilidad
anios = np.arange(1, 21)  # 1 a 20 años de experiencia

# El salario base crece aprox. $400k por año + ruido aleatorio
salarios = 1500 + (anios * 420) + np.random.randint(-200, 300, size=20)

data = {
    "anios_experiencia": anios,
    "salario_miles_cop": salarios
}
df = pd.DataFrame(data)

print("=" * 65)
print("EJERCICIO 2: Predicción de Salario por Años de Experiencia")
print("=" * 65)
print("\n📊 Dataset de empleados:")
print(df.to_string(index=False))
print(f"\nSalario mínimo: ${df['salario_miles_cop'].min():,} miles COP")
print(f"Salario máximo: ${df['salario_miles_cop'].max():,} miles COP")

# =============================================================================
# PASO 2: Separar variables independiente y dependiente
# X debe ser 2D (scikit-learn lo requiere así)
# =============================================================================
X = df[["anios_experiencia"]]
y = df["salario_miles_cop"]

# =============================================================================
# PASO 3: Dividir datos en entrenamiento (80%) y prueba (20%)
# =============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nDatos de entrenamiento: {len(X_train)} empleados")
print(f"Datos de prueba:        {len(X_test)} empleados")

# =============================================================================
# PASO 4: Crear y entrenar el modelo de Regresión Lineal
# El modelo aprende la pendiente e intercepto de la línea óptima
# =============================================================================
modelo = LinearRegression()
modelo.fit(X_train, y_train)

pendiente = modelo.coef_[0]
intercepto = modelo.intercept_

print(f"\n✅ Modelo entrenado:")
print(f"   Ecuación: salario = {pendiente:.2f} × años + {intercepto:.2f}")
print(f"   Interpretación: Por cada año adicional, el salario aumenta ~${pendiente:.0f}K")

# =============================================================================
# PASO 5: Evaluar el modelo
# R² = 1.0 es perfecto, R² = 0.0 significa que el modelo no explica nada
# RMSE = error promedio de predicción en las mismas unidades del salario
# =============================================================================
y_pred = modelo.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"\n📈 Evaluación del modelo:")
print(f"   R² (coeficiente de determinación): {r2:.4f}")
print(f"   RMSE (error cuadrático medio):     ${rmse:.1f}K")
print(f"   → El modelo explica el {r2 * 100:.1f}% de la variabilidad del salario")

# =============================================================================
# PASO 6: Predicciones para candidatos nuevos
# =============================================================================
candidatos = [3, 5, 8, 12, 15]
print(f"\n🔮 Predicciones de salario para nuevos candidatos:")
print(f"{'Experiencia':>12} | {'Salario Estimado':>18}")
print("-" * 35)
for anios_exp in candidatos:
    salario_pred = modelo.predict([[anios_exp]])[0]
    print(f"{anios_exp:>10} años | ${salario_pred:>15,.0f}K COP")

# =============================================================================
# PASO 7: Visualización - línea de regresión sobre los datos reales
# =============================================================================
plt.figure(figsize=(10, 6))

# Datos reales
plt.scatter(df["anios_experiencia"], df["salario_miles_cop"],
            color="#3498DB", s=70, label="Datos reales", zorder=5)

# Línea de regresión
x_linea = np.linspace(0, 22, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color="#E74C3C", linewidth=2.5,
         label=f"Regresión lineal (R²={r2:.3f})")

# Destacar predicciones de los candidatos
for anios_exp in candidatos:
    sal = modelo.predict([[anios_exp]])[0]
    plt.plot([anios_exp, anios_exp], [0, sal], "g--", alpha=0.4)
    plt.scatter(anios_exp, sal, color="#2ECC71", s=120, zorder=6, marker="*")

plt.xlabel("Años de Experiencia", fontsize=12)
plt.ylabel("Salario (miles COP)", fontsize=12)
plt.title("Ejercicio 2: Regresión Lineal - Predicción de Salario", fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("grafica_ejercicio2.png", dpi=150)
plt.show()
print("\n💾 Gráfica guardada como 'grafica_ejercicio2.png'")


def predecir_salario(anios_exp: float) -> None:
    """Predice el salario para una cantidad de años de experiencia."""
    salario = modelo.predict([[anios_exp]])[0]
    print(f"\nCon {anios_exp} años de experiencia:")
    print(f"  Salario estimado: ${salario:,.0f}K COP mensuales")


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("MODO INTERACTIVO")
    print("=" * 65)
    try:
        anios_exp = float(input("Ingresa los años de experiencia del candidato: "))
        predecir_salario(anios_exp)
    except ValueError:
        print("⚠️  Por favor ingresa un número válido.")
