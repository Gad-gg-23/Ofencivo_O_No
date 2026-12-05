"""
Evalúa el baseline, la red CNN y el ensamble por votación sobre:

1. prueba.tsv: tuits reales de Argentina, Ecuador, Perú y LatAm, nunca vistos.
   Con intervalo de confianza bootstrap (config.N_BOOTSTRAP remuestreos)
   sobre Accuracy y F1, en vez de un solo número suelto.
2. prueba_sentido.tsv: ofensas SIN groserías (y sus contrastes no
   ofensivos) de plantillas/patrones que el entrenamiento nunca vio -- mide
   si el modelo entiende el sentido de la frase o solo reconoce palabras.

3. prueba_propia.tsv (si existe): la parte de prueba de frases/mis_frases.csv,
   con el resultado frase por frase.

Además desglosa por fuente. Todo se guarda en salidas/.

    python evaluar.py
"""

import csv

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

import config
import red


def _leer_tsv(ruta):
    return pd.read_csv(ruta, sep="\t", quoting=csv.QUOTE_NONE, escapechar="\\", keep_default_na=False)


def _metricas(etiquetas, predichas):
    precision, recall, f1, _ = precision_recall_fscore_support(etiquetas, predichas, average="binary",
                                                               pos_label=1, zero_division=0)
    return {"accuracy": accuracy_score(etiquetas, predichas), "precision_ofensivo": precision,
            "recall_ofensivo": recall, "f1_ofensivo": f1}


def intervalo_confianza_bootstrap(etiquetas, predichas):
    """Remuestrea las predicciones con reemplazo y recalcula Accuracy y F1
    -- no reentrena nada."""
    etiquetas, predichas = np.asarray(etiquetas), np.asarray(predichas)
    rng = np.random.default_rng(config.SEMILLA)
    n = len(etiquetas)
    accs, f1s = np.empty(config.N_BOOTSTRAP), np.empty(config.N_BOOTSTRAP)
    for i in range(config.N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        accs[i] = accuracy_score(etiquetas[idx], predichas[idx])
        f1s[i] = f1_score(etiquetas[idx], predichas[idx], zero_division=0)
    cola = (1 - config.CONFIANZA_BOOTSTRAP) / 2
    return {"accuracy_ci_baja": np.quantile(accs, cola), "accuracy_ci_alta": np.quantile(accs, 1 - cola),
            "f1_ofensivo_ci_baja": np.quantile(f1s, cola), "f1_ofensivo_ci_alta": np.quantile(f1s, 1 - cola)}


def evaluar_modelo(nombre, predichas, df, conjunto, con_bootstrap=False):
    fila = {"modelo": nombre, "conjunto": conjunto, "subconjunto": "general", **_metricas(df["ofensivo"], predichas)}
    if con_bootstrap:
        fila.update(intervalo_confianza_bootstrap(df["ofensivo"], predichas))
    filas = [fila]
    for fuente, grupo in df.assign(_pred=predichas).groupby("fuente"):
        filas.append({"modelo": nombre, "conjunto": conjunto, "subconjunto": f"fuente={fuente}",
                      **_metricas(grupo["ofensivo"], grupo["_pred"])})
    return filas


def predictores():
    """{nombre: función textos -> predicciones 0/1} para los modelos que existan."""
    salida = {}
    baseline = joblib.load(config.RUTA_BASELINE) if config.RUTA_BASELINE.exists() else None
    detectores = joblib.load(config.RUTA_DETECTORES_CATEGORIA) if config.RUTA_DETECTORES_CATEGORIA.exists() else None
    modelo = red.cargar() if red.existe_modelo() else None

    if baseline is not None:
        salida["baseline"] = lambda textos: baseline.predict(textos)
    if modelo is not None:
        m, vocab, umbral = modelo
        salida["red_cnn"] = lambda textos: (np.asarray(red.probabilidades(m, vocab, textos)) >= umbral).astype(int)
    if baseline is not None and modelo is not None and detectores:
        # Mismo criterio que votar.votar_texto(), pero vectorizado.
        def ensamble(textos):
            voto_base = baseline.predict_proba(textos)[:, 1] >= 0.5
            voto_red = np.asarray(red.probabilidades(m, vocab, textos)) >= umbral
            voto_cat = np.zeros(len(textos), dtype=bool)
            for detector in detectores.values():
                voto_cat |= detector.predict_proba(textos)[:, 1] >= config.UMBRAL_CATEGORIA
            votos = voto_base.astype(int) + voto_red.astype(int) + voto_cat.astype(int)
            return (votos >= config.VOTOS_MINIMOS_OFENSIVO).astype(int)
        salida["voto_ensamble"] = ensamble
    return salida


def main():
    prueba = _leer_tsv(config.RUTA_PROCESADOS / "prueba.tsv")
    sentido = _leer_tsv(config.RUTA_PROCESADOS / "prueba_sentido.tsv")
    ruta_propia = config.RUTA_PROCESADOS / "prueba_propia.tsv"
    propia = _leer_tsv(ruta_propia) if ruta_propia.exists() else pd.DataFrame()
    pred_propia = {}

    modelos = predictores()
    if not modelos:
        raise SystemExit("No hay ningún modelo entrenado. Corre entrenar_baseline.py y/o entrenar.py primero.")

    filas = []
    for nombre, predecir_fn in modelos.items():
        print(f"Evaluando {nombre}...")
        pred_prueba = predecir_fn(list(prueba["texto"]))
        filas += evaluar_modelo(nombre, pred_prueba, prueba, "prueba", con_bootstrap=True)
        filas += evaluar_modelo(nombre, predecir_fn(list(sentido["texto"])), sentido, "prueba_sentido")
        if not propia.empty:
            pred_propia[nombre] = np.asarray(predecir_fn(list(propia["texto"])))
            filas += evaluar_modelo(nombre, pred_propia[nombre], propia, "prueba_propia")
        if nombre in ("red_cnn", "voto_ensamble"):
            ruta = config.RUTA_MATRIZ_CONFUSION_CSV if nombre == "red_cnn" else config.RUTA_MATRIZ_CONFUSION_ENSAMBLE_CSV
            pd.DataFrame(confusion_matrix(prueba["ofensivo"], pred_prueba),
                         index=["real_no_ofensivo", "real_ofensivo"],
                         columns=["pred_no_ofensivo", "pred_ofensivo"]).to_csv(ruta)

    tabla = pd.DataFrame(filas).round(4)
    config.RUTA_SALIDAS.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(config.RUTA_RESULTADOS_CSV, index=False)

    general = tabla[tabla["subconjunto"] == "general"]
    print("\n== prueba.tsv (tuits reales), con intervalo de confianza del 95% ==")
    columnas = ["modelo", "accuracy", "accuracy_ci_baja", "accuracy_ci_alta",
                "f1_ofensivo", "f1_ofensivo_ci_baja", "f1_ofensivo_ci_alta"]
    print(general[general["conjunto"] == "prueba"][columnas].to_string(index=False))
    print("\n== prueba_sentido.tsv (ofensas sin groserías, plantillas nunca vistas) ==")
    print(general[general["conjunto"] == "prueba_sentido"][
        ["modelo", "accuracy", "precision_ofensivo", "recall_ofensivo", "f1_ofensivo"]].to_string(index=False))
    if not propia.empty:
        print(f"\n== prueba_propia.tsv ({len(propia)} frases tuyas que la red nunca vio) ==")
        resultado = propia[["texto", "ofensivo"]].copy()
        resultado["real"] = resultado.pop("ofensivo").map({0: "no_ofens", 1: "OFENSIVA"})
        for nombre, pred in pred_propia.items():
            resultado[nombre] = np.where(pred == propia["ofensivo"].to_numpy(), "acierta", "FALLA")
        pd.set_option("display.max_colwidth", 70, "display.width", 200)
        print(resultado.to_string(index=False))
    print(f"\nOK: tabla completa (también por fuente) en {config.RUTA_RESULTADOS_CSV}")


if __name__ == "__main__":
    main()
