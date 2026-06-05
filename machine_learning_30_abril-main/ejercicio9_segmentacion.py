"""
=============================================================================
EJERCICIO 9: Segmentación de Clientes por Comportamiento (K-Means)
=============================================================================

PLANTEAMIENTO:
    Una empresa de retail quiere agrupar a sus clientes según su
    comportamiento de compra para diseñar estrategias de marketing
    personalizadas. No tenemos etiquetas previas (¡no sabemos cuántos
    grupos hay ni cuáles son!).

SOLUCIÓN:
    Se usa K-Means Clustering, el algoritmo de aprendizaje NO supervisado
    más popular. A diferencia de los ejercicios anteriores, aquí no hay
    etiquetas de entrenamiento: el modelo descubre los grupos por sí mismo.

    ¿Cómo funciona K-Means?
    1. Elegir k centroides iniciales aleatoriamente
    2. Asignar cada punto al centroide más cercano
    3. Recalcular los centroides como el promedio de los puntos asignados
    4. Repetir 2-3 hasta converger

    Método del codo (Elbow Method):
    Prueba diferentes valores de k y elige el que tiene la "rodilla"
    más pronunciada en la curva de inercia.

    Variables de segmentación (modelo RFM simplificado):
    - Recencia: días desde última compra (R)
    - Frecuencia: número de compras por mes (F)
    - Monto: gasto promedio por compra (M)
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# =============================================================================
# PASO 1: Generar dataset RFM de 200 clientes
# RFM = Recencia, Frecuencia, Monto → framework estándar en marketing
# Se generan 4 grupos naturales con características distintas
# =============================================================================
np.random.seed(33)

# Grupo 1: CHAMPIONS - Compran frecuente, recientemente y gastan mucho (~15%)
g1_n = 30
g1_recencia = np.random.randint(1, 15, g1_n)
g1_frecuencia = np.random.uniform(8, 20, g1_n)
g1_monto = np.random.uniform(500, 1000, g1_n)

# Grupo 2: LEALES - Frecuencia alta pero gasto moderado (~25%)
g2_n = 50
g2_recencia = np.random.randint(5, 45, g2_n)
g2_frecuencia = np.random.uniform(5, 12, g2_n)
g2_monto = np.random.uniform(200, 500, g2_n)

# Grupo 3: EN RIESGO - Compraron antes pero hace tiempo (~30%)
g3_n = 60
g3_recencia = np.random.randint(60, 180, g3_n)
g3_frecuencia = np.random.uniform(2, 6, g3_n)
g3_monto = np.random.uniform(100, 400, g3_n)

# Grupo 4: PERDIDOS - No compran hace mucho y poco gasto (~30%)
g4_n = 60
g4_recencia = np.random.randint(120, 365, g4_n)
g4_frecuencia = np.random.uniform(0.5, 3, g4_n)
g4_monto = np.random.uniform(20, 150, g4_n)

# Unir todos los grupos
recencia = np.concatenate([g1_recencia, g2_recencia, g3_recencia, g4_recencia])
frecuencia = np.concatenate([g1_frecuencia, g2_frecuencia, g3_frecuencia, g4_frecuencia])
monto = np.concatenate([g1_monto, g2_monto, g3_monto, g4_monto])

df = pd.DataFrame({
    "recencia_dias": recencia.astype(int),
    "frecuencia_mes": frecuencia.round(1),
    "monto_promedio": monto.round(0)
})

print("=" * 65)
print("EJERCICIO 9: Segmentación de Clientes con K-Means Clustering")
print("=" * 65)
print(f"\n📊 Dataset: {len(df)} clientes")
print(f"\nPrimeras 8 filas:")
print(df.head(8).to_string(index=False))
print("\nEstadísticas generales:")
print(df.describe().round(2).to_string())

# =============================================================================
# PASO 2: Escalar variables
# OBLIGATORIO para K-Means porque usa distancias euclidianas
# Sin escalar, 'recencia_dias' (1-365) dominaría sobre 'frecuencia_mes' (0.5-20)
# =============================================================================
X = df[["recencia_dias", "frecuencia_mes", "monto_promedio"]]
scaler = StandardScaler()
X_sc = scaler.fit_transform(X)

# =============================================================================
# PASO 3: Método del codo para elegir k óptimo
# Inercia = suma de distancias cuadradas al centroide más cercano
# A mayor k, menor inercia (pero más complejo). El codo es el k ideal.
# =============================================================================
print("\n🔍 Aplicando Método del Codo para elegir k óptimo...")
inertias = []
silhouette_scores = []
k_range = range(2, 10)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_sc)
    inertias.append(km.inertia_)
    sil = silhouette_score(X_sc, km.labels_)
    silhouette_scores.append(sil)
    print(f"   k={k}: inercia={km.inertia_:,.1f}, silhouette={sil:.3f}")

K_OPTIMO = 4   # Basado en el método del codo y conocimiento del dominio

# =============================================================================
# PASO 4: Entrenar K-Means con k=4
# n_init=10: ejecuta el algoritmo 10 veces con distintas semillas y toma el mejor
# =============================================================================
kmeans = KMeans(n_clusters=K_OPTIMO, random_state=42, n_init=10)
kmeans.fit(X_sc)
df["segmento"] = kmeans.labels_

print(f"\n✅ K-Means entrenado con k={K_OPTIMO} clusters")
print(f"   Inercia final: {kmeans.inertia_:,.2f}")
print(f"   Silhouette Score: {silhouette_score(X_sc, kmeans.labels_):.3f}")
print("   (Silhouette: 1.0=perfecto, 0.0=solapado, <0=mal agrupado)")

# =============================================================================
# PASO 5: Interpretar y nombrar los segmentos
# Calculamos las medias de cada grupo en escala ORIGINAL (no normalizada)
# =============================================================================
resumen_grupos = df.groupby("segmento")[
    ["recencia_dias", "frecuencia_mes", "monto_promedio"]
].mean().round(1)
resumen_grupos["n_clientes"] = df["segmento"].value_counts().sort_index()

# Asignar nombres según las características (mayor frecuencia + menor recencia = mejor)
def asignar_nombre(row):
    """Clasifica un segmento según sus métricas RFM."""
    if row["frecuencia_mes"] >= 8 and row["monto_promedio"] >= 400:
        return "⭐ Champions"
    elif row["frecuencia_mes"] >= 5 and row["recencia_dias"] < 50:
        return "💚 Clientes Leales"
    elif row["recencia_dias"] >= 100 and row["frecuencia_mes"] < 5:
        return "😴 Clientes Perdidos"
    else:
        return "⚠️  En Riesgo"

resumen_grupos["nombre"] = resumen_grupos.apply(asignar_nombre, axis=1)
df["nombre_segmento"] = df["segmento"].map(resumen_grupos["nombre"])

print("\n📊 Perfil de cada segmento:")
print(resumen_grupos.to_string())

# =============================================================================
# PASO 6: Estrategias de marketing por segmento
# =============================================================================
estrategias = {
    "⭐ Champions":       "Programa VIP, descuentos exclusivos, embajadores de marca",
    "💚 Clientes Leales": "Tarjeta de puntos, newsletter, ofertas anticipadas",
    "⚠️  En Riesgo":      "Campaña de reactivación, encuesta de satisfacción",
    "😴 Clientes Perdidos":"Descuento agresivo 'te extrañamos', última oferta"
}
print("\n🎯 Estrategias de marketing sugeridas:")
for seg, estrategia in estrategias.items():
    print(f"\n   {seg}:")
    print(f"   → {estrategia}")

# =============================================================================
# PASO 7: Visualización 3D y comparativo
# =============================================================================
COLORES_SEG = {0: "#E74C3C", 1: "#3498DB", 2: "#2ECC71", 3: "#F39C12"}
colores_pts = [COLORES_SEG[s] for s in df["segmento"]]

fig = plt.figure(figsize=(16, 6))

# Gráfica 1: Método del codo
ax1 = fig.add_subplot(131)
ax1.plot(list(k_range), inertias, "b-o", linewidth=2, markersize=8)
ax1.axvline(x=K_OPTIMO, color="red", linestyle="--", label=f"k óptimo={K_OPTIMO}")
ax1.set_xlabel("Número de clusters (k)")
ax1.set_ylabel("Inercia")
ax1.set_title("Método del Codo")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Gráfica 2: Scatter Recencia vs Frecuencia
ax2 = fig.add_subplot(132)
scatter = ax2.scatter(df["recencia_dias"], df["frecuencia_mes"],
                       c=[COLORES_SEG[s] for s in df["segmento"]],
                       s=60, alpha=0.8, edgecolors="white", linewidth=0.5)
ax2.set_xlabel("Recencia (días)")
ax2.set_ylabel("Frecuencia (compras/mes)")
ax2.set_title("Recencia vs Frecuencia")

# Marcar centroides en escala original
centroides_orig = scaler.inverse_transform(kmeans.cluster_centers_)
ax2.scatter(centroides_orig[:, 0], centroides_orig[:, 1],
            c="black", marker="X", s=200, zorder=10, label="Centroides")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

# Gráfica 3: Distribución de clientes por segmento
ax3 = fig.add_subplot(133)
conteo = df["nombre_segmento"].value_counts()
colores_barras = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12"][:len(conteo)]
bars = ax3.bar(range(len(conteo)), conteo.values, color=colores_barras)
ax3.set_xticks(range(len(conteo)))
ax3.set_xticklabels(conteo.index, rotation=15, ha="right", fontsize=9)
ax3.set_title("Clientes por Segmento")
ax3.set_ylabel("N° de Clientes")
for bar, v in zip(bars, conteo.values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             str(v), ha="center", va="bottom", fontsize=12)
ax3.grid(True, alpha=0.3, axis="y")

plt.suptitle("Ejercicio 9: Segmentación de Clientes con K-Means (RFM)", fontsize=13)
plt.tight_layout()
plt.savefig("grafica_ejercicio9.png", dpi=150)
plt.show()
print("\n💾 Gráfica guardada como 'grafica_ejercicio9.png'")


def clasificar_cliente_nuevo(recencia: int, frecuencia: float, monto: float) -> None:
    """Asigna un nuevo cliente a su segmento correspondiente."""
    datos_sc = scaler.transform([[recencia, frecuencia, monto]])
    segmento = kmeans.predict(datos_sc)[0]
    nombre = resumen_grupos.loc[segmento, "nombre"]
    centroide = centroides_orig[segmento]
    print(f"\nNuevo cliente:")
    print(f"  Recencia: {recencia} días | Frecuencia: {frecuencia}/mes | Monto: ${monto:,.0f}")
    print(f"  ➜ Segmento: {nombre}")
    print(f"  ➜ Centroide del grupo: recencia={centroide[0]:.0f}d, "
          f"freq={centroide[1]:.1f}/mes, monto=${centroide[2]:,.0f}")


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("MODO INTERACTIVO")
    print("=" * 65)
    try:
        recencia = int(input("Días desde última compra (recencia): "))
        frecuencia = float(input("Compras por mes (frecuencia): "))
        monto = float(input("Monto promedio por compra (COP): "))
        clasificar_cliente_nuevo(recencia, frecuencia, monto)
    except ValueError:
        print("⚠️  Por favor ingresa valores válidos.")
