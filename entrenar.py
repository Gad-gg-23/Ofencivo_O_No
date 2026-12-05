"""
Entrena la red Embedding + BiLSTM (red.py) sobre entrenamiento.tsv.

    python entrenar.py

Requiere: python preparar_datos.py. Corre en CPU en unos minutos.

- Clases desbalanceadas (hay más no ofensivo que ofensivo): la pérdida pesa
  más los errores en la clase ofensiva (pos_weight = negativos / positivos).
- Parada temprana: si el F1 de validación no mejora en config.PACIENCIA
  épocas, se detiene y se queda con la mejor época, no con la última.
- Umbral: en vez de cortar siempre en 0.5, se elige el umbral que da mejor F1
  en validación y se guarda junto al modelo.
"""

import csv
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

import config
import red


def _leer_tsv(ruta):
    return pd.read_csv(ruta, sep="\t", quoting=csv.QUOTE_NONE, escapechar="\\", keep_default_na=False)


def _lotes(textos, etiquetas, generador):
    orden = torch.randperm(len(textos), generator=generador).tolist()
    for i in range(0, len(orden), config.TAMANO_LOTE):
        idx = orden[i:i + config.TAMANO_LOTE]
        yield [textos[j] for j in idx], torch.tensor([etiquetas[j] for j in idx], dtype=torch.float)


def mejor_umbral(etiquetas, probs):
    candidatos = np.arange(0.20, 0.81, 0.05)
    f1s = [f1_score(etiquetas, np.asarray(probs) >= u, zero_division=0) for u in candidatos]
    i = int(np.argmax(f1s))
    return float(round(candidatos[i], 2)), f1s[i]


def entrenar():
    torch.manual_seed(config.SEMILLA)
    generador = torch.Generator().manual_seed(config.SEMILLA)

    train = _leer_tsv(config.RUTA_PROCESADOS / "entrenamiento.tsv")
    val = _leer_tsv(config.RUTA_PROCESADOS / "validacion.tsv")
    textos, etiquetas = list(train["texto"]), list(train["ofensivo"])

    print("Construyendo vocabulario...")
    vocabulario = red.construir_vocabulario(textos)
    print(f"  {len(vocabulario):,} palabras (las que aparecen al menos {config.FRECUENCIA_MINIMA} veces)")

    modelo = red.RedBiLSTM(len(vocabulario))
    n_parametros = sum(p.numel() for p in modelo.parameters())
    print(f"  Red: Embedding({config.DIM_EMBEDDING}) + BiLSTM({config.DIM_OCULTA}) + Dense(64) "
          f"-> {n_parametros:,} parámetros")

    positivos = sum(etiquetas)
    perdida_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(etiquetas) - positivos) / positivos))
    optimizador = torch.optim.Adam(modelo.parameters(), lr=config.TASA_APRENDIZAJE)

    historial, mejor_f1, mejor_estado, sin_mejora = [], -1.0, None, 0
    for epoca in range(1, config.EPOCAS + 1):
        inicio = time.time()
        modelo.train()
        perdidas = []
        for lote_textos, lote_etiquetas in _lotes(textos, etiquetas, generador):
            indices, longitudes = red.codificar(lote_textos, vocabulario)
            optimizador.zero_grad()
            perdida = perdida_fn(modelo(indices, longitudes), lote_etiquetas)
            perdida.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            optimizador.step()
            perdidas.append(perdida.item())

        modelo.eval()
        probs_val = red.probabilidades(modelo, vocabulario, list(val["texto"]))
        f1_val = f1_score(val["ofensivo"], np.asarray(probs_val) >= 0.5)
        historial.append({"epoca": epoca, "perdida_train": np.mean(perdidas), "f1_val": f1_val})
        print(f"  Época {epoca}/{config.EPOCAS}: pérdida={np.mean(perdidas):.4f}  "
              f"F1 val={f1_val:.4f}  ({time.time() - inicio:.0f}s)")

        if f1_val > mejor_f1:
            mejor_f1, sin_mejora = f1_val, 0
            mejor_estado = {k: v.clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= config.PACIENCIA:
                print(f"  Sin mejora en {config.PACIENCIA} épocas, se detiene (parada temprana).")
                break

    modelo.load_state_dict(mejor_estado)
    modelo.eval()
    umbral, f1_umbral = mejor_umbral(val["ofensivo"], red.probabilidades(modelo, vocabulario, list(val["texto"])))
    print(f"  Umbral elegido en validación: {umbral} (F1 val = {f1_umbral:.4f})")

    red.guardar(modelo, vocabulario, umbral)
    config.RUTA_SALIDAS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(historial).to_csv(config.RUTA_HISTORICO_CSV, index=False)
    print(f"OK: red guardada en {config.RUTA_MODELO_DIR}")


if __name__ == "__main__":
    entrenar()
