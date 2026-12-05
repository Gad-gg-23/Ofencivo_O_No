"""
Convierte los léxicos de jerga (config.RUTAS_LEXICON: lexicon/jerga_mexicana.csv
y lexicon/jerga_regional.csv) en EJEMPLOS DE ENTRENAMIENTO sintéticos.

Ninguna fuente real trae modismos mexicanos ("naco") ni la mayoría de los
regionales ("gonorrea", "flaite", "pelotudo"), así que la red simplemente no
los conocería. Esto NO es un detector de palabras aparte -- una regla "si
contiene X es ofensivo" dispararía con "wey" o "boludo" entre amigos --: solo
arma pares (texto, etiqueta) que se mezclan con los datos reales, para que
los modelos aprendan estas palabras con sus propios pesos.

- depende_del_contexto == "no" (nunca ambigua, ej. "pinche indio", "mogólico"):
  solo ejemplos ofensivos.
- depende_del_contexto == "si" (ambigua, ej. "naco", "weón", "boludo"): un
  ejemplo insultante y uno amistoso, para que se aprenda a decidir por el
  resto de la frase y no por la sola palabra.
- Variantes que ya son una frase completa ("no seas naco", "saco de weas"):
  se usan tal cual, siempre como ofensivas (una frase así no es un saludo).
- Categoría "ninguna_no_ofensivo" ("chido", "che", "parce"): solo ejemplos NO
  ofensivos, y solo para la red/baseline principales -- nunca para los
  detectores de categoría.

Estas oraciones van SOLO a entrenamiento, nunca a validación ni prueba.
"""

import random

import pandas as pd

import config

PLANTILLAS_OFENSIVAS = [
    "{variante}",
    "pinche {variante}",
]

# Varias plantillas amistosas (no una sola) para que la red no aprenda el
# molde "oye X, ¿cómo estás?" como señal en sí misma.
PLANTILLAS_NEUTRAS = [
    "oye {variante}, ¿cómo estás?",
    "qué onda {variante}, nos vemos al rato",
    "gracias {variante}, te debo una",
    "{variante}, ya llegamos",
]


def cargar_lexicon(incluir_no_ofensivas=False):
    tablas = [pd.read_csv(ruta, keep_default_na=False) for ruta in config.RUTAS_LEXICON]
    df = pd.concat(tablas, ignore_index=True)
    es_no_ofensiva = (
        (df["categoria_principal"] == config.NINGUNA_NO_OFENSIVA_LEXICON)
        | (df["categoria_secundaria"] == config.NINGUNA_NO_OFENSIVA_LEXICON)
    )
    return df if incluir_no_ofensivas else df[~es_no_ofensiva]


def _ejemplos_de_fila(i, variante, depende_del_contexto):
    if " " in variante.strip():
        return [(variante, 1)]
    if depende_del_contexto == "no":
        return [(plantilla.format(variante=variante), 1) for plantilla in PLANTILLAS_OFENSIVAS]
    plantilla_neutra = PLANTILLAS_NEUTRAS[i % len(PLANTILLAS_NEUTRAS)]
    return [
        (PLANTILLAS_OFENSIVAS[1].format(variante=variante), 1),
        (plantilla_neutra.format(variante=variante), 0),
    ]


def generar_ejemplos(categoria_nombre, df_lexicon=None):
    """(texto, etiqueta) para el detector de la categoría `categoria_nombre`
    de config.CATEGORIAS, o lista vacía si el léxico no la cubre (ej.
    odio_apariencia, odio_delincuencia)."""
    categoria_csv = next(
        (csv_nombre for csv_nombre, interno in config.MAPA_CATEGORIAS_LEXICON.items()
         if interno == categoria_nombre),
        None,
    )
    if categoria_csv is None:
        return []

    df = df_lexicon if df_lexicon is not None else cargar_lexicon()
    filas = df[(df["categoria_principal"] == categoria_csv) | (df["categoria_secundaria"] == categoria_csv)]

    ejemplos = []
    for i, (_, fila) in enumerate(filas.iterrows()):
        ejemplos.extend(_ejemplos_de_fila(i, fila["variante"], fila["depende_del_contexto"]))

    if len(ejemplos) > config.MAX_EJEMPLOS_LEXICON_POR_CATEGORIA:
        random.Random(config.SEMILLA).shuffle(ejemplos)
        ejemplos = ejemplos[:config.MAX_EJEMPLOS_LEXICON_POR_CATEGORIA]
    return ejemplos


def generar_oraciones_entrenamiento():
    """DataFrame (texto, ofensivo, fuente) con las oraciones de TODOS los
    léxicos para el entrenamiento de la red y del baseline: términos
    ofensivos como en generar_ejemplos(), y jerga no ofensiva como ejemplos
    negativos."""
    df = cargar_lexicon(incluir_no_ofensivas=True)
    filas = []
    for i, (_, fila) in enumerate(df.iterrows()):
        variante = fila["variante"]
        es_no_ofensiva = config.NINGUNA_NO_OFENSIVA_LEXICON in (fila["categoria_principal"], fila["categoria_secundaria"])
        if es_no_ofensiva:
            plantilla = PLANTILLAS_NEUTRAS[i % len(PLANTILLAS_NEUTRAS)]
            ejemplos = [(variante, 0), (plantilla.format(variante=variante), 0)]
        else:
            ejemplos = _ejemplos_de_fila(i, variante, fila["depende_del_contexto"])
        filas.extend({"texto": texto, "ofensivo": etiqueta, "fuente": "lexico_jerga"} for texto, etiqueta in ejemplos)
    return pd.DataFrame(filas).drop_duplicates(subset="texto").reset_index(drop=True)
