"""
=============================================================================
EJERCICIO 3: Clasificación de Correos (Spam vs No Spam)
=============================================================================

PLANTEAMIENTO:
    Un sistema de correo electrónico necesita detectar automáticamente si
    un mensaje es SPAM o legítimo. Este es un problema de CLASIFICACIÓN DE
    TEXTO, donde las palabras del correo son la señal para predecir.

SOLUCIÓN:
    Se utiliza CountVectorizer para convertir texto en números (Bag of Words)
    y luego MultinomialNaiveBayes, el algoritmo más clásico y efectivo para
    clasificación de texto, especialmente correos spam.

    ¿Cómo funciona Naive Bayes?
    Calcula la probabilidad de que un correo sea spam dado que contiene
    ciertas palabras. Usa el Teorema de Bayes con el supuesto de que las
    palabras son independientes entre sí (naive = ingenuo).

    Pasos:
    1. Crear corpus de correos etiquetados
    2. Vectorizar texto (texto → números)
    3. Entrenar clasificador Naive Bayes
    4. Evaluar precisión
    5. Clasificar correos nuevos
=============================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# =============================================================================
# PASO 1: Crear corpus de correos etiquetados
# 0 = correo legítimo (ham), 1 = spam
# Incluye patrones típicos de spam: premios, dinero, urgencia, ofertas
# =============================================================================
correos = [
    # ---- CORREOS LEGÍTIMOS (ham) ----
    ("Hola, ¿puedes enviarme el reporte del proyecto?", 0),
    ("La reunión de mañana es a las 10am en la sala B", 0),
    ("Adjunto el documento que me solicitaste", 0),
    ("¿Cómo te fue en las vacaciones? Espero que muy bien", 0),
    ("El presupuesto del trimestre ya está listo para revisar", 0),
    ("Recuerda que mañana tenemos entrega del informe final", 0),
    ("Te envío los datos del cliente que necesitabas", 0),
    ("Gracias por tu ayuda en el proyecto, fue muy útil", 0),
    ("Por favor confirma tu asistencia a la capacitación", 0),
    ("El sistema estará en mantenimiento el sábado", 0),

    # ---- CORREOS SPAM ----
    ("GANASTE un premio de UN MILLÓN de pesos, reclama YA", 1),
    ("Oferta exclusiva gratis gana dinero desde casa sin esfuerzo", 1),
    ("Urgente: tu cuenta será cancelada, haz clic aquí ahora", 1),
    ("Descuento increíble 90% solo hoy compra gratis envío", 1),
    ("Premio especial: gana dinero fácil rápido desde tu casa", 1),
    ("¡Felicitaciones! Eres el ganador, reclama tu premio gratis", 1),
    ("Inversión garantizada gana miles de pesos en minutos oferta", 1),
    ("Urgent: verify account click here immediately free gift", 1),
    ("Compra ahora descuento increíble oferta limitada gratis", 1),
    ("Dinero fácil trabajando desde casa sin experiencia gana ya", 1),
]

# Separar en textos y etiquetas
textos = [c[0] for c in correos]
etiquetas = [c[1] for c in correos]

df = pd.DataFrame({"correo": textos, "es_spam": etiquetas})

print("=" * 65)
print("EJERCICIO 3: Clasificación de Correos (Spam vs Ham)")
print("=" * 65)
print(f"\nTotal de correos: {len(df)}")
print(f"  - Legítimos (0): {(df['es_spam'] == 0).sum()}")
print(f"  - Spam     (1): {(df['es_spam'] == 1).sum()}")
print("\n📧 Ejemplos del dataset:")
print(df[["correo", "es_spam"]].head(6).to_string(index=False))

# =============================================================================
# PASO 2: Vectorización - convertir texto a números (Bag of Words)
# CountVectorizer cuenta cuántas veces aparece cada palabra en cada correo
# min_df=1 significa que una palabra debe aparecer al menos 1 vez
# =============================================================================
vectorizer = CountVectorizer(min_df=1)
X = vectorizer.fit_transform(textos)   # Matriz dispersa de palabras
y = etiquetas

vocabulario = vectorizer.get_feature_names_out()
print(f"\n📚 Vocabulario construido: {len(vocabulario)} palabras únicas")
print(f"   Ejemplos: {list(vocabulario[:10])}")

# =============================================================================
# PASO 3: Dividir datos y entrenar Naive Bayes Multinomial
# =============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

modelo = MultinomialNB(alpha=1.0)  # alpha=1 es suavizado de Laplace
modelo.fit(X_train, y_train)

# =============================================================================
# PASO 4: Evaluar el modelo
# =============================================================================
y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)

print(f"\n✅ Modelo entrenado con Naive Bayes Multinomial")
print(f"\n📈 Resultados en datos de prueba:")
print(f"   Exactitud: {precision * 100:.1f}%")
print("\nReporte detallado:")
print(classification_report(y_test, y_pred, target_names=["Legítimo", "Spam"]))

# =============================================================================
# PASO 5: Clasificar correos nuevos (casos de prueba)
# =============================================================================
correos_nuevos = [
    "Hola, necesito que me envíes el archivo del proyecto",
    "GRATIS gana dinero fácil premio especial reclama ya",
    "La junta directiva se reúne el próximo lunes",
    "Urgente oferta increíble descuento compra ahora",
    "¿Cuándo es la entrega del trabajo final del semestre?",
]

print("\n🔍 Clasificación de correos nuevos:")
print(f"{'Correo':>50} | {'Resultado':>12}")
print("-" * 68)
for correo in correos_nuevos:
    vec = vectorizer.transform([correo])
    pred = modelo.predict(vec)[0]
    prob = modelo.predict_proba(vec)[0]
    resultado = "🔴 SPAM" if pred == 1 else "🟢 Legítimo"
    confianza = max(prob) * 100
    print(f"{correo[:48]:>50} | {resultado} ({confianza:.0f}%)")

# =============================================================================
# PASO 6: Visualización - Matriz de confusión
# =============================================================================
cm = confusion_matrix(y_test, y_pred)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Mapa de calor de la matriz de confusión
im = axes[0].imshow(cm, cmap="Blues")
axes[0].set_xticks([0, 1])
axes[0].set_yticks([0, 1])
axes[0].set_xticklabels(["Legítimo", "Spam"])
axes[0].set_yticklabels(["Legítimo", "Spam"])
axes[0].set_xlabel("Predicción")
axes[0].set_ylabel("Real")
axes[0].set_title("Matriz de Confusión")
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, str(cm[i, j]), ha="center", va="center",
                     fontsize=18, color="white" if cm[i, j] > cm.max()/2 else "black")

# Distribución de clases
counts = [sum(1 for e in etiquetas if e == 0), sum(1 for e in etiquetas if e == 1)]
axes[1].bar(["Legítimo", "Spam"], counts, color=["#2ECC71", "#E74C3C"])
axes[1].set_title("Distribución de correos en el dataset")
axes[1].set_ylabel("Cantidad")
for i, v in enumerate(counts):
    axes[1].text(i, v + 0.1, str(v), ha="center", fontsize=14)

plt.suptitle("Ejercicio 3: Detección de Spam", fontsize=14)
plt.tight_layout()
plt.savefig("grafica_ejercicio3.png", dpi=150)
plt.show()
print("\n💾 Gráfica guardada como 'grafica_ejercicio3.png'")


def clasificar_correo(texto: str) -> None:
    """Clasifica un correo como spam o legítimo."""
    vec = vectorizer.transform([texto])
    pred = modelo.predict(vec)[0]
    probs = modelo.predict_proba(vec)[0]
    if pred == 1:
        print(f"\n🔴 SPAM detectado (confianza: {probs[1]*100:.1f}%)")
    else:
        print(f"\n🟢 Correo LEGÍTIMO (confianza: {probs[0]*100:.1f}%)")


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("MODO INTERACTIVO")
    print("=" * 65)
    texto = input("Ingresa el texto del correo a clasificar:\n> ")
    clasificar_correo(texto)
