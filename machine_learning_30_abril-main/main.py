"""
=============================================================================
MAIN - Taller Completo de Machine Learning con Python
Docente: Javier Ochoa | 30 de abril de 2026
=============================================================================

Menú interactivo para ejecutar cualquiera de los 10 ejercicios del taller.
Cada ejercicio puede ejecutarse de forma independiente y también acepta
entradas del usuario cuando el ejercicio lo permite.

Uso:
    python main.py
    → Selecciona el ejercicio del menú
    → El ejercicio se ejecuta completo (con gráficas y resultados)
    → Al final, puedes ingresar datos propios (si aplica) o volver al menú
=============================================================================
"""

import sys
import os
import importlib
import traceback

# ─────────────────────────────────────────────────────────────────────────────
# Catálogo de ejercicios del taller
# Cada entrada: (número, título, módulo, descripción, tiene_modo_interactivo)
# ─────────────────────────────────────────────────────────────────────────────
EJERCICIOS = [
    {
        "num": 1,
        "titulo": "Predicción de Aprobación de Estudiantes",
        "modulo": "ejercicio1_aprobacion",
        "algoritmo": "Regresión Logística",
        "descripcion": "¿Aprueba un estudiante según sus horas de estudio?",
        "funcion": "predecir_aprobacion",
        "inputs": [("Horas de estudio del estudiante", float)],
    },
    {
        "num": 2,
        "titulo": "Predicción de Salario",
        "modulo": "ejercicio2_salario",
        "algoritmo": "Regresión Lineal",
        "descripcion": "Predice el salario según años de experiencia laboral.",
        "funcion": "predecir_salario",
        "inputs": [("Años de experiencia", float)],
    },
    {
        "num": 3,
        "titulo": "Clasificación de Correos (Spam vs Ham)",
        "modulo": "ejercicio3_spam",
        "algoritmo": "Naive Bayes + CountVectorizer",
        "descripcion": "Detecta si un correo electrónico es spam o legítimo.",
        "funcion": "clasificar_correo",
        "inputs": [("Texto del correo a clasificar", str)],
    },
    {
        "num": 4,
        "titulo": "Predicción de Ventas por Publicidad",
        "modulo": "ejercicio4_ventas",
        "algoritmo": "Regresión Lineal Múltiple",
        "descripcion": "Predice ventas según inversión en TV, radio y redes.",
        "funcion": "predecir_ventas",
        "inputs": [
            ("Inversión en TV (millones COP)", float),
            ("Inversión en Radio (millones COP)", float),
            ("Inversión en Redes Sociales (millones COP)", float),
        ],
    },
    {
        "num": 5,
        "titulo": "Clasificación de Clientes (¿Compran?)",
        "modulo": "ejercicio5_clientes",
        "algoritmo": "K-Nearest Neighbors (KNN)",
        "descripcion": "Predice si un cliente comprará según edad e ingreso.",
        "funcion": "predecir_cliente",
        "inputs": [
            ("Edad del cliente (años)", int),
            ("Ingreso mensual del cliente (miles COP)", float),
        ],
    },
    {
        "num": 6,
        "titulo": "Predicción de Temperatura por Día del Año",
        "modulo": "ejercicio6_temperatura",
        "algoritmo": "Regresión Polinomial",
        "descripcion": "Predice la temperatura para cualquier día del año.",
        "funcion": "predecir_temperatura",
        "inputs": [("Día del año (1-365)", int)],
    },
    {
        "num": 7,
        "titulo": "Sistema de Recomendación",
        "modulo": "ejercicio7_recomendacion",
        "algoritmo": "Filtrado Colaborativo (Similitud Coseno)",
        "descripcion": "Recomienda películas/series a un usuario según historial.",
        "funcion": "recomendar_interactivo",
        "inputs": [("Nombre del usuario (Carlos, María, Juan, Sofia, Pedro, Laura, Miguel, Valentina)", str)],
    },
    {
        "num": 8,
        "titulo": "Detección de Fraude Bancario",
        "modulo": "ejercicio8_fraude",
        "algoritmo": "Random Forest (Ensemble)",
        "descripcion": "Evalúa el riesgo de fraude de una transacción bancaria.",
        "funcion": "analizar_transaccion",
        "inputs": [
            ("Monto de la transacción (COP)", float),
            ("Hora del día (0-23)", int),
            ("Número de transacciones ese día", int),
            ("Días sin actividad previa", int),
            ("¿Es transacción extranjera? (0=No, 1=Sí)", int),
        ],
    },
    {
        "num": 9,
        "titulo": "Segmentación de Clientes (Clustering)",
        "modulo": "ejercicio9_segmentacion",
        "algoritmo": "K-Means Clustering",
        "descripcion": "Agrupa clientes por comportamiento de compra (RFM).",
        "funcion": "clasificar_cliente_nuevo",
        "inputs": [
            ("Días desde última compra (recencia)", int),
            ("Compras por mes (frecuencia)", float),
            ("Monto promedio por compra (COP)", float),
        ],
    },
    {
        "num": 10,
        "titulo": "Predicción de Nota Final",
        "modulo": "ejercicio10_notas",
        "algoritmo": "Regresión Lineal + Ridge + Lasso",
        "descripcion": "Predice la nota final según desempeño académico.",
        "funcion": "predecir_nota",
        "inputs": [
            ("% de tareas entregadas (0-100)", float),
            ("Nota parcial 1 (0.0-5.0)", float),
            ("Nota parcial 2 (0.0-5.0)", float),
            ("% de asistencia (0-100)", float),
            ("Horas de estudio por semana", float),
        ],
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Funciones de utilidad para la interfaz de consola
# ─────────────────────────────────────────────────────────────────────────────

def limpiar_pantalla() -> None:
    """Limpia la terminal según el sistema operativo."""
    os.system("cls" if os.name == "nt" else "clear")


def separador(char: str = "─", ancho: int = 65) -> str:
    """Retorna una línea de separación."""
    return char * ancho


def mostrar_banner() -> None:
    """Muestra el encabezado principal del menú."""
    print(separador("═"))
    print("  🤖  TALLER COMPLETO DE MACHINE LEARNING CON PYTHON")
    print("  📚  Docente: Javier Ochoa  |  30 de Abril de 2026")
    print(separador("═"))
    print()


def mostrar_menu() -> None:
    """Muestra el menú principal con todos los ejercicios."""
    mostrar_banner()
    print("  Selecciona el ejercicio a ejecutar:\n")
    for ej in EJERCICIOS:
        print(f"  [{ej['num']:>2}] {ej['titulo']}")
        print(f"       {ej['algoritmo']} → {ej['descripcion']}")
        print()
    print(f"  [ 0] Salir")
    print()
    print(separador())


def obtener_opcion() -> int:
    """Solicita y valida la opción del menú ingresada por el usuario."""
    while True:
        try:
            opcion = int(input("  ➜ Ingresa el número del ejercicio: ").strip())
            if 0 <= opcion <= len(EJERCICIOS):
                return opcion
            print(f"  ⚠️  Ingresa un número entre 0 y {len(EJERCICIOS)}.")
        except ValueError:
            print("  ⚠️  Opción inválida. Ingresa un número entero.")


def obtener_input_usuario(prompt: str, tipo) -> object:
    """
    Solicita y convierte un valor del usuario al tipo esperado.
    
    Args:
        prompt: mensaje a mostrar al usuario
        tipo: tipo Python esperado (int, float, str)
    
    Returns:
        El valor convertido al tipo correcto
    """
    while True:
        try:
            valor = input(f"    → {prompt}: ").strip()
            if tipo == str:
                return valor
            return tipo(valor)
        except ValueError:
            print(f"    ⚠️  Valor inválido. Se espera un {tipo.__name__}. Intenta de nuevo.")


def ejecutar_ejercicio(ejercicio: dict) -> None:
    """
    Carga y ejecuta el módulo de un ejercicio.
    Primero ejecuta el ejercicio completo, luego ofrece modo interactivo.
    
    Args:
        ejercicio: diccionario con la información del ejercicio
    """
    limpiar_pantalla()
    print(separador("═"))
    print(f"  🔬 EJERCICIO {ejercicio['num']}: {ejercicio['titulo'].upper()}")
    print(f"  Algoritmo: {ejercicio['algoritmo']}")
    print(separador("═"))
    print()

    # ── Cargar el módulo del ejercicio ────────────────────────────────────
    try:
        # Si ya fue importado antes, forzar recarga para datos frescos
        if ejercicio["modulo"] in sys.modules:
            modulo = importlib.reload(sys.modules[ejercicio["modulo"]])
        else:
            modulo = importlib.import_module(ejercicio["modulo"])
    except ImportError as e:
        print(f"\n  ❌ Error al importar el módulo: {e}")
        print("  Verifica que todas las dependencias estén instaladas:")
        print("  → pip install pandas scikit-learn matplotlib numpy")
        input("\n  Presiona Enter para volver al menú...")
        return
    except Exception as e:
        print(f"\n  ❌ Error al ejecutar el ejercicio:")
        traceback.print_exc()
        input("\n  Presiona Enter para volver al menú...")
        return

    # ── Ofrecer modo interactivo ──────────────────────────────────────────
    print()
    print(separador())
    print("  ✅ Ejercicio ejecutado correctamente.")
    print()

    while True:
        print("  ¿Qué deseas hacer ahora?")
        print("  [1] Ingresar mis propios datos y obtener predicción")
        print("  [2] Volver al menú principal")
        print("  [3] Ejecutar este ejercicio de nuevo")
        print()

        sub_opcion = input("  ➜ Tu elección: ").strip()

        if sub_opcion == "1":
            # Solicitar inputs al usuario y llamar la función del ejercicio
            print(f"\n  📝 Ingresa los datos para {ejercicio['titulo']}:")
            args = []
            for prompt, tipo in ejercicio["inputs"]:
                valor = obtener_input_usuario(prompt, tipo)
                args.append(valor)

            print()
            try:
                funcion = getattr(modulo, ejercicio["funcion"])
                funcion(*args)
            except Exception as e:
                print(f"\n  ❌ Error al procesar los datos: {e}")
                traceback.print_exc()
            print()

        elif sub_opcion == "2":
            break

        elif sub_opcion == "3":
            ejecutar_ejercicio(ejercicio)  # Recursivo: vuelve a correr
            return

        else:
            print("  ⚠️  Opción inválida, intenta de nuevo.\n")


# ─────────────────────────────────────────────────────────────────────────────
# Punto de entrada principal
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Función principal: controla el flujo del menú interactivo."""

    # Verificar que los archivos de ejercicios existen
    archivos_necesarios = [ej["modulo"] + ".py" for ej in EJERCICIOS]
    archivos_faltantes = [
        archivo for archivo in archivos_necesarios
        if not os.path.exists(archivo)
    ]
    if archivos_faltantes:
        print("⚠️  Los siguientes archivos de ejercicios no se encontraron:")
        for archivo in archivos_faltantes:
            print(f"   - {archivo}")
        print("\nAsegúrate de ejecutar main.py desde la carpeta del taller.")
        sys.exit(1)

    while True:
        limpiar_pantalla()
        mostrar_menu()
        opcion = obtener_opcion()

        if opcion == 0:
            limpiar_pantalla()
            print("\n  👋 ¡Hasta luego! Esperamos que el taller haya sido útil.")
            print("  📚 Docente: Javier Ochoa | Taller ML - 2026\n")
            sys.exit(0)

        # Buscar el ejercicio seleccionado
        ejercicio_sel = next((ej for ej in EJERCICIOS if ej["num"] == opcion), None)
        if ejercicio_sel:
            ejecutar_ejercicio(ejercicio_sel)
        else:
            print("\n  ⚠️  Ejercicio no encontrado.")
            input("  Presiona Enter para continuar...")


if __name__ == "__main__":
    main()
