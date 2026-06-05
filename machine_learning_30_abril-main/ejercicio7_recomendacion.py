"""
=============================================================================
EJERCICIO 7: Sistema de Recomendación Simple basado en Historial
=============================================================================

PLANTEAMIENTO:
    Un servicio de streaming quiere recomendar productos/contenido a usuarios
    basándose en su historial de interacciones. Si el usuario A y el usuario B
    tienen gustos similares, lo que le gustó a A probablemente le gustará a B.

SOLUCIÓN:
    Se implementa FILTRADO COLABORATIVO BASADO EN USUARIOS usando similitud
    de coseno. Es el enfoque clásico de recomendación:

    1. Crear la MATRIZ USUARIO-PRODUCTO (ratings de 1 a 5, 0 = no visto)
    2. Calcular qué tan similares son los usuarios entre sí
    3. Para recomendar al usuario X: buscar los usuarios más similares
       y recomendar lo que ellos vieron pero X no ha visto

    Similitud de coseno:
    Mide el ángulo entre dos vectores de preferencias.
    Si dos usuarios votaron igual todas las películas → similitud = 1.0
    Si son completamente opuestos → similitud = -1.0

    Pasos:
    1. Construir matriz de ratings usuario-producto
    2. Calcular matriz de similitud entre usuarios
    3. Implementar función de recomendación
    4. Recomendar productos para un usuario dado
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.metrics.pairwise import cosine_similarity

# =============================================================================
# PASO 1: Crear matriz usuario-producto
# Filas = usuarios, Columnas = películas/series
# Valores: 1-5 (rating dado), 0 = no ha visto el producto
# =============================================================================
productos = [
    "Avengers", "La Casa de Papel", "El Padrino", "Narcos",
    "Titanic", "Breaking Bad", "Interstellar", "Squid Game",
    "The Office", "Harry Potter"
]

# Ratings de 8 usuarios (0 = no visto)
ratings_data = {
    "Carlos":   [5, 4, 3, 4, 0, 5, 5, 3, 0, 4],
    "María":    [4, 5, 2, 5, 5, 4, 3, 5, 3, 5],
    "Juan":     [5, 3, 5, 2, 1, 5, 5, 0, 4, 3],
    "Sofia":    [0, 5, 0, 5, 5, 3, 0, 5, 5, 4],
    "Pedro":    [5, 2, 5, 3, 2, 5, 5, 2, 3, 2],
    "Laura":    [3, 5, 1, 5, 4, 2, 2, 5, 5, 5],
    "Miguel":   [5, 3, 4, 3, 0, 5, 4, 2, 0, 3],
    "Valentina":[2, 5, 2, 4, 5, 3, 1, 5, 4, 5],
}

df_ratings = pd.DataFrame(ratings_data, index=productos).T
usuarios = list(df_ratings.index)

print("=" * 70)
print("EJERCICIO 7: Sistema de Recomendación basado en Historial")
print("=" * 70)
print("\n📊 Matriz de ratings (0 = no visto, 1-5 = calificación dada):")
print(df_ratings.to_string())

# =============================================================================
# PASO 2: Calcular similitud de coseno entre usuarios
# Se usa la matriz de ratings como vectores de preferencia
# Resultado: matriz (8x8) donde similitud[i][j] = similitud entre usuarios i y j
# =============================================================================
similitud_matrix = cosine_similarity(df_ratings.values)
df_similitud = pd.DataFrame(similitud_matrix, index=usuarios, columns=usuarios)

print("\n\n📐 Matriz de Similitud entre Usuarios (similitud de coseno):")
print(df_similitud.round(3).to_string())

# =============================================================================
# PASO 3: Función de recomendación
# Para un usuario objetivo:
#   1. Encontrar los k usuarios más similares (vecinos)
#   2. Recopilar productos que ellos calificaron alto (≥3) pero el usuario no vio
#   3. Ordenar por puntuación ponderada (similitud × rating)
# =============================================================================
def recomendar_para(usuario: str, k: int = 3, n_recomendaciones: int = 3) -> list:
    """
    Recomienda productos para un usuario usando filtrado colaborativo.
    
    Args:
        usuario: nombre del usuario objetivo
        k: número de vecinos más similares a considerar
        n_recomendaciones: cuántos productos recomendar
    
    Returns:
        Lista de tuplas (producto, puntaje)
    """
    # Similitud del usuario objetivo con todos los demás
    similitudes = df_similitud[usuario].drop(usuario).sort_values(ascending=False)
    
    # Top-k usuarios más similares
    vecinos = similitudes.head(k)
    print(f"\n👥 Vecinos más similares a {usuario}:")
    for vecino, sim in vecinos.items():
        print(f"   - {vecino}: similitud = {sim:.3f}")
    
    # Productos NO vistos por el usuario objetivo (rating == 0)
    vistos = set(df_ratings.loc[usuario][df_ratings.loc[usuario] > 0].index)
    no_vistos = [p for p in productos if p not in vistos]
    
    if not no_vistos:
        return []
    
    # Calcular puntaje ponderado para cada producto no visto
    puntajes = {}
    for producto in no_vistos:
        puntaje = 0
        peso_total = 0
        for vecino, sim in vecinos.items():
            rating_vecino = df_ratings.loc[vecino, producto]
            if rating_vecino > 0:  # Solo si el vecino vio el producto
                puntaje += sim * rating_vecino
                peso_total += sim
        if peso_total > 0:
            puntajes[producto] = puntaje / peso_total

    # Ordenar y retornar top recomendaciones
    recomendaciones = sorted(puntajes.items(), key=lambda x: x[1], reverse=True)
    return recomendaciones[:n_recomendaciones]


# =============================================================================
# PASO 4: Generar recomendaciones para cada usuario
# =============================================================================
print("\n\n" + "=" * 70)
print("🎬 RECOMENDACIONES PERSONALIZADAS")
print("=" * 70)
for usuario in usuarios:
    print(f"\n{'─' * 50}")
    print(f"🎯 Recomendaciones para: {usuario}")
    vistos_por_usuario = df_ratings.loc[usuario][df_ratings.loc[usuario] > 0].index.tolist()
    print(f"   Ya vio: {', '.join(vistos_por_usuario)}")
    
    recomendaciones = recomendar_para(usuario, k=3, n_recomendaciones=3)
    
    if recomendaciones:
        print(f"\n   ⭐ Top {len(recomendaciones)} recomendaciones:")
        for prod, puntaje in recomendaciones:
            print(f"   → {prod:>20} (puntaje estimado: {puntaje:.2f}/5.0)")
    else:
        print("   ✅ Ya vio todo el catálogo disponible.")

# =============================================================================
# PASO 5: Visualización de la matriz de similitud como heatmap
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Heatmap de similitud
im = axes[0].imshow(similitud_matrix, cmap="YlOrRd", vmin=0, vmax=1)
axes[0].set_xticks(range(len(usuarios)))
axes[0].set_yticks(range(len(usuarios)))
axes[0].set_xticklabels(usuarios, rotation=45, ha="right")
axes[0].set_yticklabels(usuarios)
axes[0].set_title("Similitud entre Usuarios (Coseno)")
plt.colorbar(im, ax=axes[0])
for i in range(len(usuarios)):
    for j in range(len(usuarios)):
        axes[0].text(j, i, f"{similitud_matrix[i,j]:.2f}",
                     ha="center", va="center", fontsize=7,
                     color="black" if similitud_matrix[i, j] < 0.7 else "white")

# Heatmap de ratings
ratings_array = df_ratings.values.astype(float)
ratings_masked = np.ma.masked_where(ratings_array == 0, ratings_array)
cmap_ratings = plt.cm.RdYlGn.copy()
cmap_ratings.set_bad(color="lightgray")

im2 = axes[1].imshow(ratings_masked, cmap=cmap_ratings, vmin=1, vmax=5)
axes[1].set_xticks(range(len(productos)))
axes[1].set_yticks(range(len(usuarios)))
axes[1].set_xticklabels(productos, rotation=45, ha="right", fontsize=8)
axes[1].set_yticklabels(usuarios)
axes[1].set_title("Ratings por Usuario (gris = no visto)")
plt.colorbar(im2, ax=axes[1])
for i in range(len(usuarios)):
    for j in range(len(productos)):
        val = df_ratings.iloc[i, j]
        txt = str(val) if val > 0 else "-"
        axes[1].text(j, i, txt, ha="center", va="center", fontsize=8,
                     color="white" if val >= 4 else "black")

plt.suptitle("Ejercicio 7: Sistema de Recomendación Colaborativa", fontsize=13)
plt.tight_layout()
plt.savefig("grafica_ejercicio7.png", dpi=150)
plt.show()
print("\n💾 Gráfica guardada como 'grafica_ejercicio7.png'")


def recomendar_interactivo(usuario: str) -> None:
    """Modo interactivo: muestra recomendaciones para un usuario."""
    if usuario not in usuarios:
        print(f"⚠️  Usuario '{usuario}' no encontrado.")
        print(f"   Usuarios disponibles: {', '.join(usuarios)}")
        return
    recomendaciones = recomendar_para(usuario)
    if recomendaciones:
        print(f"\n✅ Recomendaciones para {usuario}:")
        for prod, puntaje in recomendaciones:
            print(f"   → {prod} (estimado: {puntaje:.2f}/5)")
    else:
        print("Ya vio todo el catálogo.")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("MODO INTERACTIVO")
    print("=" * 70)
    print(f"Usuarios disponibles: {', '.join(usuarios)}")
    nombre = input("Ingresa el nombre del usuario: ").strip().title()
    recomendar_interactivo(nombre)
