"""
La red principal: CNN-1D en Keras, más lo que necesita para leer texto
(tokenizador y vocabulario) y para guardarse/cargarse. La usan entrenar.py,
evaluar.py, predecir.py y votar.py.

Es el bloque básico de una CNN (Convolución + ReLU + Pooling + Dense), con
una sola diferencia respecto a las imágenes: en vez de una matriz de
píxeles, la entrada es una fila de palabras, y cada palabra es un vector de
300 números (fastText). El filtro se desliza sobre palabras en vez de píxeles.

    frase -> tokens -> índices (60, con relleno)
          -> Embedding(300, fastText congelado)       cada palabra = vector
          -> Conv1D(128 filtros, kernel 3) + ReLU      patrones de 3 palabras
          -> GlobalMaxPooling1D                         la respuesta más fuerte de cada filtro
          -> Dropout -> Dense(64) + ReLU -> Dropout
          -> Dense(1) + sigmoide                        P(ofensivo)

Inicialización de pesos como en clase: He para las capas con ReLU, Glorot
para la salida sigmoide.
"""

import json
import os
import re
import unicodedata
from collections import Counter

os.environ.setdefault("KERAS_BACKEND", "torch")  # Keras 3 sobre el PyTorch ya instalado, sin TensorFlow

import keras  # noqa: E402
import numpy as np  # noqa: E402
from keras import layers  # noqa: E402

import config  # noqa: E402

PAD, UNK = "<pad>", "<unk>"

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENCION = re.compile(r"@\w+")
_REPETIDAS = re.compile(r"(\w)\1{2,}")
_TOKEN = re.compile(r"\w+|[^\w\s]")


def tokenizar(texto):
    """Minúsculas, URLs y menciones a un token fijo, y letras repetidas de más
    recortadas ("pendejooo" -> "pendejoo") para que las variantes alargadas
    caigan en la misma palabra."""
    texto = unicodedata.normalize("NFC", str(texto)).lower()
    texto = _URL.sub(" <url> ", texto)
    texto = _MENCION.sub(" <usuario> ", texto)
    texto = _REPETIDAS.sub(r"\1\1", texto)
    tokens = []
    for parte in texto.split():
        tokens.extend([parte] if parte in ("<url>", "<usuario>") else _TOKEN.findall(parte))
    return tokens[:config.MAX_TOKENS]


def construir_vocabulario(textos):
    conteo = Counter(token for texto in textos for token in tokenizar(texto))
    palabras = [p for p, n in conteo.most_common(config.TAMANO_VOCABULARIO) if n >= config.FRECUENCIA_MINIMA]
    return {palabra: i for i, palabra in enumerate([PAD, UNK] + palabras)}


def codificar(textos, vocabulario):
    """Lista de textos -> matriz (n, MAX_TOKENS) de índices, rellenada con 0."""
    unk = vocabulario[UNK]
    matriz = np.zeros((len(textos), config.MAX_TOKENS), dtype="int32")
    for i, texto in enumerate(textos):
        indices = [vocabulario.get(t, unk) for t in tokenizar(texto)] or [unk]
        matriz[i, :len(indices)] = indices
    return matriz


def matriz_embeddings(vocabulario):
    """Matriz (palabras, 300) con el vector de fastText de cada palabra del
    vocabulario. Las que fastText no conoce quedan con un vector al azar
    pequeño; el relleno, en ceros. Devuelve también cuántas encontró."""
    rng = np.random.default_rng(config.SEMILLA)
    matriz = rng.normal(0, 0.1, (len(vocabulario), config.DIM_EMBEDDING)).astype("float32")
    matriz[vocabulario[PAD]] = 0
    encontradas = 0
    if not config.RUTA_FASTTEXT_FILTRADO.exists():
        raise SystemExit(f"Falta {config.RUTA_FASTTEXT_FILTRADO}. Corre primero: python preparar_embeddings.py")
    with open(config.RUTA_FASTTEXT_FILTRADO, encoding="utf-8") as f:
        for linea in f:
            partes = linea.rstrip().split(" ")
            if partes[0] in vocabulario and len(partes) == config.DIM_EMBEDDING + 1:
                matriz[vocabulario[partes[0]]] = np.asarray(partes[1:], dtype="float32")
                encontradas += 1
    return matriz, encontradas


def construir_modelo(embeddings):
    modelo = keras.Sequential([
        keras.Input(shape=(config.MAX_TOKENS,), dtype="int32"),
        layers.Embedding(embeddings.shape[0], config.DIM_EMBEDDING,
                         embeddings_initializer=keras.initializers.Constant(embeddings),
                         trainable=config.EMBEDDINGS_ENTRENABLES),
        layers.Conv1D(config.FILTROS, config.TAMANO_KERNEL, padding="same",
                      activation="relu", kernel_initializer="he_normal"),
        layers.GlobalMaxPooling1D(),
        layers.Dropout(config.DROPOUT),
        layers.Dense(config.NEURONAS_DENSA, activation="relu", kernel_initializer="he_normal"),
        layers.Dropout(config.DROPOUT),
        layers.Dense(1, activation="sigmoid", kernel_initializer="glorot_uniform"),
    ])
    modelo.compile(optimizer=keras.optimizers.Adam(config.TASA_APRENDIZAJE),
                   loss="binary_crossentropy",
                   metrics=["accuracy", keras.metrics.Precision(name="precision"),
                            keras.metrics.Recall(name="recall")])
    return modelo


def guardar(modelo, vocabulario, umbral):
    config.RUTA_MODELO_DIR.mkdir(parents=True, exist_ok=True)
    modelo.save(config.RUTA_MODELO_DIR / "modelo.keras")
    (config.RUTA_MODELO_DIR / "vocabulario.json").write_text(json.dumps(vocabulario, ensure_ascii=False), encoding="utf-8")
    (config.RUTA_MODELO_DIR / "umbral.json").write_text(json.dumps({"umbral": umbral}), encoding="utf-8")


def existe_modelo():
    return (config.RUTA_MODELO_DIR / "modelo.keras").exists()


def cargar():
    """(modelo, vocabulario, umbral de decisión)."""
    if not existe_modelo():
        raise SystemExit(f"No hay red entrenada en {config.RUTA_MODELO_DIR}. Corre primero: python entrenar.py")
    vocabulario = json.loads((config.RUTA_MODELO_DIR / "vocabulario.json").read_text(encoding="utf-8"))
    umbral = json.loads((config.RUTA_MODELO_DIR / "umbral.json").read_text(encoding="utf-8"))["umbral"]
    return keras.models.load_model(config.RUTA_MODELO_DIR / "modelo.keras"), vocabulario, umbral


def probabilidades(modelo, vocabulario, textos):
    return modelo.predict(codificar(textos, vocabulario), batch_size=256, verbose=0).ravel().tolist()
