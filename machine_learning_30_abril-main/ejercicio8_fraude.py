"""
=============================================================================
EJERCICIO 8: Detección de Fraude en Transacciones Bancarias
=============================================================================

PLANTEAMIENTO:
    Un banco necesita detectar automáticamente transacciones fraudulentas
    en tiempo real. El reto principal es que el fraude es POCO FRECUENTE
    (desequilibrio de clases): por cada transacción fraudulenta hay ~20
    transacciones legítimas. Si clasificáramos todo como "legítimo",
    tendríamos 95% de exactitud ¡pero detectaríamos 0 fraudes!

SOLUCIÓN:
    Se usa RandomForestClassifier con class_weight='balanced' para manejar
    el desequilibrio de clases. Random Forest crea múltiples árboles de
    decisión y combina sus votos (ensemble learning).

    Métricas clave para fraude:
    - Precisión (Precision): De los que digo que son fraude, ¿cuántos lo son?
    - Recall (Sensibilidad): De todos los fraudes reales, ¿cuántos detecto?
    - F1-Score: Media armónica de precisión y recall (balance entre ambas)
    - AUC-ROC: Capacidad del modelo de distinguir fraude vs legítimo

    Pasos:
    1. Generar dataset con transacciones (monto, hora, frecuencia, etc.)
    2. Manejar el desequilibrio de clases
    3. Entrenar Random Forest
    4. Evaluar con métricas apropiadas para fraude
    5. Analizar importancia de variables
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.preprocessing import StandardScaler

# =============================================================================
# PASO 1: Generar dataset de transacciones bancarias
# Variables que usa el banco para detectar fraude:
#   - monto: valor de la transacción
#   - hora_dia: hora en que se realizó (0-23)
#   - transacciones_dia: cuántas trans. ha hecho el cliente ese día
#   - dias_sin_actividad: días desde la última transacción
#   - es_extranjera: si la transacción es desde otro país
# =============================================================================
np.random.seed(55)
N_TOTAL = 1000
N_FRAUDE = 50   # Solo 5% son fraude (desequilibrio típico)
N_LEGIT = N_TOTAL - N_FRAUDE

# Transacciones LEGÍTIMAS: montos moderados, horas diurnas, poca frecuencia
legit_monto = np.random.lognormal(mean=11, sigma=1.0, size=N_LEGIT)          # ~60K COP prom
legit_hora = np.random.choice(range(7, 22), size=N_LEGIT)                    # Horario normal
legit_frec = np.random.randint(1, 5, size=N_LEGIT)                           # 1-4 trans/día
legit_inactiv = np.random.randint(0, 10, size=N_LEGIT)                       # Activos
legit_extran = np.random.choice([0, 1], size=N_LEGIT, p=[0.95, 0.05])        # 5% extranjeras

# Transacciones FRAUDULENTAS: montos altos o muy bajos, madrugada, alta frecuencia
# Se mezclan dos tipos: montos muy altos (robo) y micro-transacciones (prueba de tarjeta)
_fraud_altos = np.random.uniform(900000, 5000000, N_FRAUDE // 2)
_fraud_bajos = np.random.uniform(100, 500, N_FRAUDE - N_FRAUDE // 2)
fraud_monto = np.concatenate([_fraud_altos, _fraud_bajos])
np.random.shuffle(fraud_monto)  # Mezclar para que no queden ordenados por tipo
fraud_hora = np.random.choice(list(range(0, 5)) + list(range(22, 24)), size=N_FRAUDE)
fraud_frec = np.random.randint(8, 25, size=N_FRAUDE)                         # Muy alta
fraud_inactiv = np.random.randint(30, 365, size=N_FRAUDE)                    # Meses inactivos
fraud_extran = np.random.choice([0, 1], size=N_FRAUDE, p=[0.4, 0.6])         # 60% extranjeras

# Combinar todo en un DataFrame
df = pd.DataFrame({
    "monto": np.concatenate([legit_monto, fraud_monto]).round(0),
    "hora_dia": np.concatenate([legit_hora, fraud_hora]),
    "transacciones_dia": np.concatenate([legit_frec, fraud_frec]),
    "dias_sin_actividad": np.concatenate([legit_inactiv, fraud_inactiv]),
    "es_extranjera": np.concatenate([legit_extran, fraud_extran]),
    "fraude": np.concatenate([np.zeros(N_LEGIT), np.ones(N_FRAUDE)])
}).sample(frac=1, random_state=42).reset_index(drop=True)  # Mezclar aleatoriamente

print("=" * 65)
print("EJERCICIO 8: Detección de Fraude en Transacciones Bancarias")
print("=" * 65)
print(f"\n📊 Dataset generado: {len(df)} transacciones")
print(f"   ✅ Legítimas: {N_LEGIT} ({N_LEGIT/N_TOTAL*100:.0f}%)")
print(f"   🚨 Fraudes:  {N_FRAUDE} ({N_FRAUDE/N_TOTAL*100:.0f}%)")
print(f"\nEjemplos (primeras 5 filas):")
print(df.head().to_string(index=False))

print("\n📊 Comparación de medias por categoría:")
resumen = df.groupby("fraude")[["monto", "hora_dia", "transacciones_dia",
                                 "dias_sin_actividad"]].mean().round(1)
resumen.index = ["Legítima", "Fraude"]
print(resumen.to_string())

# =============================================================================
# PASO 2: Preparar datos
# =============================================================================
X = df.drop("fraude", axis=1)
y = df["fraude"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y  # stratify preserva el %
)
print(f"\nFraudes en datos de prueba: {int(y_test.sum())} de {len(y_test)}")

# =============================================================================
# PASO 3: Entrenar Random Forest con manejo de desequilibrio
# class_weight='balanced': penaliza más los errores en la clase minoritaria
# n_estimators=100: 100 árboles de decisión en el ensemble
# =============================================================================
modelo = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",   # Manejo del desequilibrio
    max_depth=8,
    random_state=42
)
modelo.fit(X_train, y_train)
y_pred = modelo.predict(X_test)
y_prob = modelo.predict_proba(X_test)[:, 1]   # Probabilidad de fraude

# =============================================================================
# PASO 4: Evaluación completa
# =============================================================================
auc = roc_auc_score(y_test, y_prob)
print(f"\n✅ Modelo Random Forest entrenado")
print(f"\n📈 Métricas de evaluación:")
print(f"   AUC-ROC: {auc:.4f} (1.0 = perfecto, 0.5 = aleatorio)")
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=["Legítima", "Fraude"]))

# Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
print("Matriz de confusión:")
print(f"   TN (legítima predicha como legítima): {cm[0,0]}")
print(f"   FP (legítima predicha como fraude):   {cm[0,1]}")
print(f"   FN (fraude predicho como legítimo):   {cm[1,0]}  ← ¡Peligroso!")
print(f"   TP (fraude predicho como fraude):     {cm[1,1]}  ← ¡Queremos maximizar esto!")

# Importancia de variables
importancias = pd.Series(modelo.feature_importances_, index=X.columns)
print("\n🎯 Importancia de variables para detectar fraude:")
for feat, imp in importancias.sort_values(ascending=False).items():
    barra = "█" * int(imp * 50)
    print(f"   {feat:>22}: {imp:.4f} {barra}")

# =============================================================================
# PASO 5: Casos de prueba - alertas en tiempo real
# =============================================================================
transacciones_nuevas = pd.DataFrame({
    "monto": [45000, 2800000, 200, 120000, 950000],
    "hora_dia": [14, 3, 2, 11, 23],
    "transacciones_dia": [2, 18, 22, 1, 15],
    "dias_sin_actividad": [1, 180, 0, 3, 90],
    "es_extranjera": [0, 1, 1, 0, 1]
})

probs_fraude = modelo.predict_proba(transacciones_nuevas)[:, 1]
print("\n🔍 Análisis de transacciones nuevas:")
print(f"{'Monto':>10} | {'Hora':>5} | {'Trans/día':>10} | {'Riesgo':>8} | {'Alerta':>12}")
print("-" * 58)
for i, (_, row) in enumerate(transacciones_nuevas.iterrows()):
    prob = probs_fraude[i] * 100
    if prob >= 70:
        alerta = "🚨 BLOQUEAR"
    elif prob >= 40:
        alerta = "⚠️  REVISAR"
    else:
        alerta = "✅ APROBAR"
    print(f"${row.monto:>8,.0f} | {row.hora_dia:>5} | {row.transacciones_dia:>10} | "
          f"{prob:>6.1f}%  | {alerta}")

# =============================================================================
# PASO 6: Visualización
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# Curva ROC
fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[0, 0].plot(fpr, tpr, color="#E74C3C", lw=2, label=f"ROC (AUC={auc:.3f})")
axes[0, 0].plot([0, 1], [0, 1], "k--", label="Aleatorio (AUC=0.5)")
axes[0, 0].set_xlabel("Falsos Positivos (FPR)")
axes[0, 0].set_ylabel("Verdaderos Positivos (TPR)")
axes[0, 0].set_title("Curva ROC")
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Matriz de confusión
im = axes[0, 1].imshow(cm, cmap="Blues")
axes[0, 1].set_xticks([0, 1]); axes[0, 1].set_yticks([0, 1])
axes[0, 1].set_xticklabels(["Legítima", "Fraude"])
axes[0, 1].set_yticklabels(["Legítima", "Fraude"])
axes[0, 1].set_xlabel("Predicción"); axes[0, 1].set_ylabel("Real")
axes[0, 1].set_title("Matriz de Confusión")
for i in range(2):
    for j in range(2):
        axes[0, 1].text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=16, color="white" if cm[i, j] > cm.max()/2 else "black")

# Importancia de variables
imps_sorted = importancias.sort_values()
colores = ["#E74C3C" if i == len(imps_sorted)-1 else "#3498DB"
           for i in range(len(imps_sorted))]
axes[1, 0].barh(imps_sorted.index, imps_sorted.values, color=colores)
axes[1, 0].set_title("Importancia de Variables")
axes[1, 0].set_xlabel("Importancia relativa")
axes[1, 0].grid(True, alpha=0.3, axis="x")

# Distribución de montos: fraude vs legítimo
legit_montos = df[df["fraude"] == 0]["monto"]
fraud_montos = df[df["fraude"] == 1]["monto"]
axes[1, 1].hist(np.log1p(legit_montos), bins=30, alpha=0.6,
                color="#2ECC71", label="Legítimas", density=True)
axes[1, 1].hist(np.log1p(fraud_montos), bins=20, alpha=0.7,
                color="#E74C3C", label="Fraudes", density=True)
axes[1, 1].set_title("Distribución de Montos (escala log)")
axes[1, 1].set_xlabel("log(Monto)")
axes[1, 1].set_ylabel("Densidad")
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.suptitle("Ejercicio 8: Detección de Fraude con Random Forest", fontsize=14)
plt.tight_layout()
plt.savefig("grafica_ejercicio8.png", dpi=150)
plt.show()
print("\n💾 Gráfica guardada como 'grafica_ejercicio8.png'")


def analizar_transaccion(monto: float, hora: int, trans_dia: int,
                          dias_inact: int, extranjera: int) -> None:
    """Analiza si una transacción es sospechosa."""
    datos = pd.DataFrame({
        "monto": [monto], "hora_dia": [hora],
        "transacciones_dia": [trans_dia], "dias_sin_actividad": [dias_inact],
        "es_extranjera": [extranjera]
    })
    prob = modelo.predict_proba(datos)[0][1] * 100
    if prob >= 70:
        print(f"\n🚨 ALERTA: Transacción BLOQUEADA (riesgo {prob:.1f}%)")
    elif prob >= 40:
        print(f"\n⚠️  ATENCIÓN: Transacción en REVISIÓN (riesgo {prob:.1f}%)")
    else:
        print(f"\n✅ Transacción APROBADA (riesgo {prob:.1f}%)")


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("MODO INTERACTIVO")
    print("=" * 65)
    try:
        monto = float(input("Monto de la transacción (COP): "))
        hora = int(input("Hora del día (0-23): "))
        trans = int(input("Número de transacciones ese día: "))
        dias = int(input("Días sin actividad previa: "))
        extran = int(input("¿Es extranjera? (0=No, 1=Sí): "))
        analizar_transaccion(monto, hora, trans, dias, extran)
    except ValueError:
        print("⚠️  Por favor ingresa valores válidos.")
