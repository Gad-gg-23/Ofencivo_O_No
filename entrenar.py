"""
Entrena la red CNN-1D (red.py) sobre entrenamiento.tsv.

    python entrenar.py

Requiere: python preparar_datos.py y python preparar_embeddings.py. Corre en CPU.

Igual que en clase:
- model.fit con validation_data, épocas y lotes (config.EPOCAS, TAMANO_LOTE).
- EarlyStopping(monitor="val_loss", patience, restore_best_weights=True):
  se detiene cuando la pérdida de validación deja de bajar y se queda con
  los pesos de la mejor época, no con los últimos.
- class_weight: hay más no ofensivo que ofensivo, así que los errores en la
  clase ofensiva pesan más.
Además:
- Umbral: en vez de cortar siempre en 0.5, se elige el que da mejor F1 en
  validación y se guarda junto al modelo.
- Curvas de aprendizaje (pérdida y accuracy, entrenamiento vs. validación)
  en salidas/curvas_aprendizaje.png.
"""

import csv
import os

os.environ.setdefault("KERAS_BACKEND", "torch")  # antes de importar keras: sin TensorFlow

import keras  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

import config  # noqa: E402
import red  # noqa: E402


def _leer_tsv(ruta):
    return pd.read_csv(ruta, sep="\t", quoting=csv.QUOTE_NONE, escapechar="\\", keep_default_na=False)


def mejor_umbral(etiquetas, probs):
    candidatos = np.arange(0.20, 0.81, 0.05)
    f1s = [f1_score(etiquetas, np.asarray(probs) >= u, zero_division=0) for u in candidatos]
    i = int(np.argmax(f1s))
    return float(round(candidatos[i], 2)), f1s[i]


def graficar(historial):
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
    for eje, metrica, titulo in ((ejes[0], "loss", "Pérdida (binary crossentropy)"), (ejes[1], "accuracy", "Accuracy")):
        epocas = range(1, len(historial) + 1)
        eje.plot(epocas, historial[metrica], label="Entrenamiento")
        eje.plot(epocas, historial[f"val_{metrica}"], "--", label="Validación")
        eje.set_title(titulo)
        eje.set_xlabel("Época")
        eje.legend()
    fig.tight_layout()
    fig.savefig(config.RUTA_CURVAS_PNG, dpi=120)
    plt.close(fig)


def entrenar():
    keras.utils.set_random_seed(config.SEMILLA)
    train = _leer_tsv(config.RUTA_PROCESADOS / "entrenamiento.tsv")
    val = _leer_tsv(config.RUTA_PROCESADOS / "validacion.tsv")

    print("Construyendo vocabulario y cargando fastText...")
    vocabulario = red.construir_vocabulario(train["texto"])
    embeddings, encontradas = red.matriz_embeddings(vocabulario)
    print(f"  {len(vocabulario):,} palabras; {encontradas:,} ({encontradas / len(vocabulario):.0%}) con vector de fastText")

    x_train, y_train = red.codificar(list(train["texto"]), vocabulario), train["ofensivo"].to_numpy()
    x_val, y_val = red.codificar(list(val["texto"]), vocabulario), val["ofensivo"].to_numpy()

    modelo = red.construir_modelo(embeddings)
    modelo.summary()

    positivos = y_train.mean()
    pesos_clase = {0: 0.5 / (1 - positivos), 1: 0.5 / positivos}
    parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.PACIENCIA,
                                           restore_best_weights=True, verbose=1)
    historia = modelo.fit(x_train, y_train, validation_data=(x_val, y_val),
                          epochs=config.EPOCAS, batch_size=config.TAMANO_LOTE,
                          class_weight=pesos_clase, callbacks=[parada], verbose=2)

    probs_val = modelo.predict(x_val, batch_size=256, verbose=0).ravel()
    umbral, f1_val = mejor_umbral(y_val, probs_val)
    print(f"  Umbral elegido en validación: {umbral} (F1 val = {f1_val:.4f})")

    red.guardar(modelo, vocabulario, umbral)
    config.RUTA_SALIDAS.mkdir(parents=True, exist_ok=True)
    historial = pd.DataFrame(historia.history)
    historial.index = range(1, len(historial) + 1)
    historial.index.name = "epoca"
    historial.to_csv(config.RUTA_HISTORICO_CSV)
    graficar(historial)
    print(f"OK: red guardada en {config.RUTA_MODELO_DIR}; curvas en {config.RUTA_CURVAS_PNG}")


if __name__ == "__main__":
    entrenar()
