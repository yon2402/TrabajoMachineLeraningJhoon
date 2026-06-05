"""
=============================================================================
EJERCICIO 10: Predicción de Nota Final según Actividades Académicas
=============================================================================

PLANTEAMIENTO:
    Un docente quiere predecir la nota final de sus estudiantes a partir
    de su desempeño en actividades durante el semestre: tareas entregadas,
    nota de parciales y asistencia. El objetivo es identificar estudiantes
    en riesgo antes del examen final.

SOLUCIÓN:
    Se usa Regresión Lineal Múltiple (ya vista en ejercicio 4), pero esta
    vez se explora más a fondo:

    - Análisis de correlaciones entre variables
    - Comparación de varios modelos: Lineal, Ridge y Lasso
    - Validación cruzada (K-Fold Cross Validation)
    - Interpretación pedagógica de los resultados

    Ridge y Lasso son variantes de la regresión lineal que añaden
    REGULARIZACIÓN para evitar el sobreajuste (overfitting):
    - Ridge: penaliza coeficientes grandes (L2)
    - Lasso: puede anular coeficientes irrelevantes (L1)

    Pasos:
    1. Generar dataset de 100 estudiantes
    2. Explorar correlaciones
    3. Entrenar y comparar tres modelos
    4. Validación cruzada
    5. Identificar estudiantes en riesgo
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# =============================================================================
# PASO 1: Generar dataset de 100 estudiantes
# Variables independientes:
#   - tareas_pct: % de tareas entregadas (0-100%)
#   - nota_parcial1: nota del primer parcial (0-5.0)
#   - nota_parcial2: nota del segundo parcial (0-5.0)
#   - asistencia_pct: % de clases asistidas (0-100%)
#   - horas_estudio: horas de estudio por semana
# Variable dependiente:
#   - nota_final: nota del examen final (0-5.0)
# =============================================================================
np.random.seed(77)
N = 100

tareas_pct = np.random.uniform(30, 100, N)
nota_p1 = np.clip(np.random.normal(3.2, 0.8, N), 0, 5)
nota_p2 = np.clip(nota_p1 + np.random.normal(0.1, 0.5, N), 0, 5)  # Correlacionada con p1
asistencia_pct = np.clip(np.random.normal(75, 15, N), 0, 100)
horas_estudio = np.clip(np.random.normal(8, 3, N), 1, 20)

# Nota final: combinación ponderada + ruido
nota_final = (0.20 * (tareas_pct / 100 * 5)    # Tareas pesan 20%
             + 0.25 * nota_p1                   # Parcial 1 pesa 25%
             + 0.30 * nota_p2                   # Parcial 2 pesa 30%
             + 0.10 * (asistencia_pct / 100 * 5) # Asistencia pesa 10%
             + 0.05 * (horas_estudio / 20 * 5)  # Horas estudio pesa 5%
             + np.random.normal(0, 0.2, N))      # Ruido

nota_final = np.clip(nota_final, 0, 5).round(2)

df = pd.DataFrame({
    "tareas_pct": tareas_pct.round(1),
    "nota_parcial1": nota_p1.round(2),
    "nota_parcial2": nota_p2.round(2),
    "asistencia_pct": asistencia_pct.round(1),
    "horas_estudio": horas_estudio.round(1),
    "nota_final": nota_final
})

print("=" * 65)
print("EJERCICIO 10: Predicción de Nota Final de Estudiantes")
print("=" * 65)
print(f"\n📊 Dataset: {N} estudiantes")
print(f"\nPrimeras 8 filas:")
print(df.head(8).to_string(index=False))
print(f"\nEstadísticas de nota final:")
print(f"  Media: {df['nota_final'].mean():.2f} | "
      f"Mín: {df['nota_final'].min():.2f} | "
      f"Máx: {df['nota_final'].max():.2f}")

# =============================================================================
# PASO 2: Análisis de correlaciones con nota final
# =============================================================================
print("\n📈 Correlación de cada variable con la nota final:")
features = ["tareas_pct", "nota_parcial1", "nota_parcial2",
            "asistencia_pct", "horas_estudio"]
for feat in features:
    corr = df[feat].corr(df["nota_final"])
    barra = "█" * int(abs(corr) * 30)
    print(f"  {feat:>18}: {corr:+.3f} {barra}")

# =============================================================================
# PASO 3: Preparar datos
# =============================================================================
X = df[features]
y = df["nota_final"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Escalar para Ridge y Lasso (sensibles a la escala)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# =============================================================================
# PASO 4: Entrenar y comparar 3 modelos
# =============================================================================
modelos = {
    "Regresión Lineal": LinearRegression(),
    "Ridge (α=0.5)": Ridge(alpha=0.5),
    "Lasso (α=0.01)": Lasso(alpha=0.01, max_iter=5000),
}

print("\n✅ Comparación de modelos:")
print(f"{'Modelo':>22} | {'R²':>8} | {'MAE':>8} | {'CV R² (5-fold)':>15}")
print("-" * 62)

mejor_modelo = None
mejor_r2 = -np.inf
resultados = {}

for nombre, modelo in modelos.items():
    # Entrenar
    modelo.fit(X_train_sc, y_train)
    y_pred = modelo.predict(X_test_sc)

    # Métricas
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    # Validación cruzada (5 folds) para mayor robustez
    cv_scores = cross_val_score(modelo, X_train_sc, y_train, cv=5, scoring="r2")
    cv_r2 = cv_scores.mean()

    resultados[nombre] = {"r2": r2, "mae": mae, "cv_r2": cv_r2,
                           "modelo": modelo, "y_pred": y_pred}
    print(f"{nombre:>22} | {r2:>8.4f} | {mae:>8.4f} | {cv_r2:>12.4f} ± {cv_scores.std():.3f}")

    if r2 > mejor_r2:
        mejor_r2 = r2
        mejor_modelo = nombre

print(f"\n🏆 Mejor modelo: {mejor_modelo} (R²={mejor_r2:.4f})")

# Mostrar coeficientes del mejor modelo
modelo_ganador = resultados[mejor_modelo]["modelo"]
print(f"\nCoeficientes del {mejor_modelo}:")
for feat, coef in zip(features, modelo_ganador.coef_):
    print(f"  {feat:>18}: {coef:+.4f}")
print(f"  {'Intercepto':>18}: {modelo_ganador.intercept_:+.4f}")

# =============================================================================
# PASO 5: Identificar estudiantes en riesgo
# Un estudiante está "en riesgo" si su nota predicha < 3.0 (nota mínima)
# =============================================================================
df_completo = df.copy()
X_completo_sc = scaler.transform(X[features])
df_completo["nota_predicha"] = modelo_ganador.predict(X_completo_sc).round(2)
df_completo["en_riesgo"] = df_completo["nota_predicha"] < 3.0

en_riesgo = df_completo[df_completo["en_riesgo"]].sort_values("nota_predicha")
aprobados = df_completo[~df_completo["en_riesgo"]]

print(f"\n🚦 Identificación de estudiantes en riesgo (nota predicha < 3.0):")
print(f"  ✅ Aprobarán:              {len(aprobados)} estudiantes")
print(f"  🔴 En riesgo de reprobar: {len(en_riesgo)} estudiantes")

if len(en_riesgo) > 0:
    print(f"\n  Los 5 con mayor riesgo:")
    cols_mostrar = ["tareas_pct", "nota_parcial1", "nota_parcial2",
                    "asistencia_pct", "nota_predicha"]
    print(en_riesgo[cols_mostrar].head(5).to_string(index=True))

# Predicción directa para nuevos estudiantes
nuevos = pd.DataFrame({
    "tareas_pct": [90, 45, 70, 30],
    "nota_parcial1": [4.5, 2.1, 3.8, 1.5],
    "nota_parcial2": [4.2, 2.5, 3.5, 1.8],
    "asistencia_pct": [95, 50, 80, 35],
    "horas_estudio": [15, 3, 10, 2]
})
nuevos_sc = scaler.transform(nuevos)
preds_nuevos = modelo_ganador.predict(nuevos_sc)

print("\n🔮 Predicción para nuevos estudiantes:")
print(f"{'Tareas%':>8} | {'Parc1':>6} | {'Parc2':>6} | {'Asist%':>7} | {'Nota pred.':>10} | {'Estado':>12}")
print("-" * 62)
for i, (_, row) in enumerate(nuevos.iterrows()):
    pred = preds_nuevos[i]
    estado = "✅ Aprueba" if pred >= 3.0 else "❌ Reprueba"
    print(f"{row.tareas_pct:>8.0f} | {row.nota_parcial1:>6.1f} | "
          f"{row.nota_parcial2:>6.1f} | {row.asistencia_pct:>7.0f} | "
          f"{pred:>10.2f} | {estado}")

# =============================================================================
# PASO 6: Visualización
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# Gráfica 1: Real vs Predicho (mejor modelo)
y_pred_best = resultados[mejor_modelo]["y_pred"]
axes[0, 0].scatter(y_test, y_pred_best, color="#3498DB", s=60, alpha=0.8)
lim = [0, 5]
axes[0, 0].plot(lim, lim, "r--", label="Predicción perfecta")
axes[0, 0].axhline(3.0, color="orange", linestyle=":", label="Nota mínima aprobación")
axes[0, 0].set_xlabel("Nota Final Real")
axes[0, 0].set_ylabel("Nota Final Predicha")
axes[0, 0].set_title(f"{mejor_modelo}\nReal vs Predicho (R²={mejor_r2:.3f})")
axes[0, 0].legend(fontsize=9)
axes[0, 0].grid(True, alpha=0.3)

# Gráfica 2: Comparación de modelos por R²
nombres = list(resultados.keys())
r2s = [resultados[n]["r2"] for n in nombres]
cv_r2s = [resultados[n]["cv_r2"] for n in nombres]
x_pos = np.arange(len(nombres))
width = 0.35
bars1 = axes[0, 1].bar(x_pos - width/2, r2s, width, label="R² (test)", color="#3498DB")
bars2 = axes[0, 1].bar(x_pos + width/2, cv_r2s, width, label="R² (CV)", color="#E74C3C", alpha=0.8)
axes[0, 1].set_xticks(x_pos)
axes[0, 1].set_xticklabels(nombres, fontsize=9)
axes[0, 1].set_ylabel("R² Score")
axes[0, 1].set_title("Comparación de Modelos")
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3, axis="y")
axes[0, 1].set_ylim(0, 1)

# Gráfica 3: Importancia de variables (coeficientes absolutos escalados)
coefs_abs = np.abs(modelo_ganador.coef_)
colores_coef = ["#E74C3C" if c == max(coefs_abs) else "#3498DB" for c in coefs_abs]
labels_feat = ["Tareas%", "Parcial 1", "Parcial 2", "Asistencia%", "Hrs Estudio"]
axes[1, 0].barh(labels_feat, coefs_abs, color=colores_coef)
axes[1, 0].set_title("Importancia de Variables (|coeficientes|)")
axes[1, 0].set_xlabel("Importancia relativa")
axes[1, 0].grid(True, alpha=0.3, axis="x")

# Gráfica 4: Distribución de notas predichas
axes[1, 1].hist(df_completo["nota_predicha"], bins=20, color="#9B59B6",
                edgecolor="white", alpha=0.8)
axes[1, 1].axvline(3.0, color="red", linestyle="--", linewidth=2,
                   label=f"Mínima (3.0) | {len(en_riesgo)} en riesgo")
axes[1, 1].axvline(df_completo["nota_predicha"].mean(), color="orange",
                   linestyle="--", linewidth=2,
                   label=f"Media ({df_completo['nota_predicha'].mean():.2f})")
axes[1, 1].set_xlabel("Nota Final Predicha")
axes[1, 1].set_ylabel("Número de Estudiantes")
axes[1, 1].set_title("Distribución de Notas Predichas")
axes[1, 1].legend(fontsize=9)
axes[1, 1].grid(True, alpha=0.3)

plt.suptitle("Ejercicio 10: Predicción de Nota Final - Análisis Completo", fontsize=13)
plt.tight_layout()
plt.savefig("grafica_ejercicio10.png", dpi=150)
plt.show()
print("\n💾 Gráfica guardada como 'grafica_ejercicio10.png'")


def predecir_nota(tareas: float, p1: float, p2: float,
                  asistencia: float, horas: float) -> None:
    """Predice la nota final de un estudiante."""
    datos = scaler.transform([[tareas, p1, p2, asistencia, horas]])
    nota = modelo_ganador.predict(datos)[0]
    nota = max(0, min(5, nota))  # Limitar a rango [0, 5]
    estado = "✅ APRUEBA" if nota >= 3.0 else "❌ EN RIESGO DE REPROBAR"
    print(f"\nPredicción de nota final: {nota:.2f}/5.0")
    print(f"Estado: {estado}")
    if nota < 3.0:
        faltante = 3.0 - nota
        print(f"Le faltan {faltante:.2f} puntos para aprobar.")


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("MODO INTERACTIVO")
    print("=" * 65)
    try:
        tareas = float(input("% de tareas entregadas (0-100): "))
        p1 = float(input("Nota parcial 1 (0.0-5.0): "))
        p2 = float(input("Nota parcial 2 (0.0-5.0): "))
        asistencia = float(input("% de asistencia (0-100): "))
        horas = float(input("Horas de estudio por semana: "))
        predecir_nota(tareas, p1, p2, asistencia, horas)
    except ValueError:
        print("⚠️  Por favor ingresa valores válidos.")
