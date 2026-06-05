"""
=============================================================================
EJERCICIO 5: Clasificación de Clientes (¿Compran o No?)
=============================================================================

PLANTEAMIENTO:
    Una tienda online quiere identificar qué clientes tienen más probabilidad
    de comprar un producto. Se dispone de dos variables: edad e ingreso
    mensual. Queremos clasificar cada cliente como "comprará" (1) o
    "no comprará" (0).

SOLUCIÓN:
    Se usa el clasificador K-Nearest Neighbors (KNN): clasifica un nuevo
    punto según la mayoría de sus k vecinos más cercanos en el espacio
    de características.

    También se compara con un árbol de decisión para ver cuál es mejor.

    ¿Por qué KNN?
    Es intuitivo: "dime con quién te juntas y te diré quién eres". Si los
    5 clientes más parecidos a ti compraron, probablemente tú también lo
    harás.

    Pasos:
    1. Generar dataset con edad e ingreso de clientes
    2. Escalar variables (KNN es sensible a la escala)
    3. Entrenar modelo KNN
    4. Visualizar regiones de decisión
    5. Predecir para nuevos clientes
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# =============================================================================
# PASO 1: Generar dataset de 80 clientes
# Patrón: clientes con altos ingresos y edad media tienden a comprar
# Se añade algo de ruido para hacerlo más realista
# =============================================================================
np.random.seed(99)
n = 80

edades = np.random.randint(18, 65, n)
ingresos = np.random.randint(800, 8000, n)  # En miles COP

# Regla de decisión aproximada: ingreso > 4000 o (ingreso > 2500 y edad entre 25-50)
compra = np.where(
    (ingresos > 4000) |
    ((ingresos > 2500) & (edades > 25) & (edades < 52)),
    1, 0
)
# Añadir 15% de ruido para que no sea perfecto
ruido = np.random.random(n) < 0.15
compra[ruido] = 1 - compra[ruido]

df = pd.DataFrame({
    "edad": edades,
    "ingreso_miles": ingresos,
    "compra": compra
})

print("=" * 65)
print("EJERCICIO 5: Clasificación de Clientes - ¿Compran o No?")
print("=" * 65)
print(f"\n📊 Primeras 10 filas del dataset ({n} clientes):")
print(df.head(10).to_string(index=False))
print(f"\nTotal clientes: {n}")
print(f"  - No compran (0): {(df['compra'] == 0).sum()}")
print(f"  - Compran    (1): {(df['compra'] == 1).sum()}")

# =============================================================================
# PASO 2: Separar y escalar variables
# StandardScaler: transforma para que media=0 y desv. estándar=1
# Esto es NECESARIO para KNN porque usa distancias euclidianas
# Sin escalar, el ingreso (rango 800-8000) dominaría sobre la edad (18-65)
# =============================================================================
X = df[["edad", "ingreso_miles"]]
y = df["compra"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)  # Ajusta Y transforma en train
X_test_sc = scaler.transform(X_test)         # Solo transforma en test (¡sin fit!)

print(f"\nDatos de entrenamiento: {len(X_train)} clientes")
print(f"Datos de prueba:        {len(X_test)} clientes")

# =============================================================================
# PASO 3: Entrenar modelo KNN (k=5)
# k=5 significa que vota con los 5 vecinos más cercanos
# =============================================================================
modelo_knn = KNeighborsClassifier(n_neighbors=5)
modelo_knn.fit(X_train_sc, y_train)

y_pred = modelo_knn.predict(X_test_sc)
acc_knn = accuracy_score(y_test, y_pred)
print(f"\n✅ KNN (k=5) - Exactitud: {acc_knn * 100:.1f}%")

# Comparar con Árbol de Decisión
modelo_arbol = DecisionTreeClassifier(max_depth=4, random_state=42)
modelo_arbol.fit(X_train_sc, y_train)
y_pred_arbol = modelo_arbol.predict(X_test_sc)
acc_arbol = accuracy_score(y_test, y_pred_arbol)
print(f"✅ Árbol de Decisión (profundidad=4) - Exactitud: {acc_arbol * 100:.1f}%")
print(f"\n📊 Ganador: {'KNN' if acc_knn >= acc_arbol else 'Árbol de Decisión'}")

print("\nReporte KNN:")
print(classification_report(y_test, y_pred, target_names=["No compra", "Compra"]))

# =============================================================================
# PASO 4: Predicciones para nuevos clientes
# =============================================================================
nuevos_clientes = pd.DataFrame({
    "edad": [22, 45, 30, 58, 35],
    "ingreso_miles": [900, 5000, 2800, 1500, 6500]
})

nuevos_sc = scaler.transform(nuevos_clientes)
predicciones = modelo_knn.predict(nuevos_sc)
probabilidades = modelo_knn.predict_proba(nuevos_sc)

print("\n🔮 Predicciones para nuevos clientes:")
print(f"{'Edad':>6} | {'Ingreso':>10} | {'¿Compra?':>12} | {'Probabilidad':>14}")
print("-" * 52)
for i, (_, row) in enumerate(nuevos_clientes.iterrows()):
    pred = "✅ SÍ" if predicciones[i] == 1 else "❌ NO"
    prob = probabilidades[i][predicciones[i]] * 100
    print(f"{row.edad:>6} | ${row.ingreso_miles:>8,}K | {pred:>12} | {prob:>12.0f}%")

# =============================================================================
# PASO 5: Visualización del mapa de decisión
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Crear malla para visualizar regiones de decisión
x_min, x_max = X_train_sc[:, 0].min() - 0.5, X_train_sc[:, 0].max() + 0.5
y_min, y_max = X_train_sc[:, 1].min() - 0.5, X_train_sc[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))

for ax, modelo, titulo in zip(
    axes,
    [modelo_knn, modelo_arbol],
    ["KNN (k=5)", "Árbol de Decisión"]
):
    Z = modelo.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlGn)
    scatter = ax.scatter(X_train_sc[:, 0], X_train_sc[:, 1],
                         c=y_train, cmap=plt.cm.RdYlGn,
                         edgecolors="black", s=60, linewidth=0.5)
    ax.set_title(f"{titulo} - Acc: {accuracy_score(y_test, modelo.predict(X_test_sc))*100:.1f}%")
    ax.set_xlabel("Edad (normalizada)")
    ax.set_ylabel("Ingreso (normalizado)")
    ax.grid(True, alpha=0.2)

plt.suptitle("Ejercicio 5: Clasificación de Clientes - Regiones de Decisión", fontsize=13)
plt.tight_layout()
plt.savefig("grafica_ejercicio5.png", dpi=150)
plt.show()
print("\n💾 Gráfica guardada como 'grafica_ejercicio5.png'")


def predecir_cliente(edad: int, ingreso_miles: float) -> None:
    """Predice si un cliente comprará dado su edad e ingreso."""
    datos = scaler.transform([[edad, ingreso_miles]])
    pred = modelo_knn.predict(datos)[0]
    prob = modelo_knn.predict_proba(datos)[0]
    resultado = "✅ COMPRARÁ" if pred == 1 else "❌ NO comprará"
    print(f"\nCliente: {edad} años, ${ingreso_miles:,}K ingreso mensual")
    print(f"  Predicción: {resultado}")
    print(f"  Probabilidad de compra: {prob[1]*100:.1f}%")


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("MODO INTERACTIVO")
    print("=" * 65)
    try:
        edad = int(input("Edad del cliente: "))
        ingreso = float(input("Ingreso mensual del cliente (miles COP): "))
        predecir_cliente(edad, ingreso)
    except ValueError:
        print("⚠️  Por favor ingresa valores válidos.")
