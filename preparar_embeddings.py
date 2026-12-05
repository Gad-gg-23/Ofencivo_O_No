"""
Baja los vectores de fastText en español (una sola vez, ~1.3 GB) y guarda
solo los de las palabras que aparecen en nuestros datos.

Requiere: python preparar_datos.py (de ahí salen las palabras a buscar).

    python preparar_embeddings.py

Resultado:
    data/embeddings/cc.es.300.vec.gz      el original (se puede borrar después)
    data/embeddings/fasttext_filtrado.vec solo nuestro vocabulario, lo que usa entrenar.py

Si la descarga se corta, vuelve a correr el script: continúa donde se quedó.
"""

import csv
import gzip

import pandas as pd
import requests

import config
import red


def descargar():
    destino = config.RUTA_FASTTEXT_GZ
    parcial = destino.with_suffix(".gz.part")
    if destino.exists():
        print(f"Ya estaba descargado: {destino}")
        return
    config.RUTA_EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    ya = parcial.stat().st_size if parcial.exists() else 0
    cabeceras = {"Range": f"bytes={ya}-"} if ya else {}
    print(f"Descargando {config.URL_FASTTEXT} (~1.3 GB, solo la primera vez)...")
    with requests.get(config.URL_FASTTEXT, headers=cabeceras, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = ya + int(r.headers.get("content-length", 0))
        with open(parcial, "ab" if ya else "wb") as f:
            for i, trozo in enumerate(r.iter_content(chunk_size=1 << 20)):
                f.write(trozo)
                if i % 100 == 0:
                    print(f"  {f.tell() / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
    parcial.rename(destino)


def palabras_de_los_datos():
    palabras = set()
    for nombre in ("entrenamiento", "validacion", "prueba", "prueba_sentido"):
        ruta = config.RUTA_PROCESADOS / f"{nombre}.tsv"
        if not ruta.exists():
            raise SystemExit(f"Falta {ruta}. Corre primero: python preparar_datos.py")
        df = pd.read_csv(ruta, sep="\t", quoting=csv.QUOTE_NONE, escapechar="\\", keep_default_na=False)
        for texto in df["texto"]:
            palabras.update(red.tokenizar(texto))
    return palabras


def filtrar(palabras):
    print(f"Buscando {len(palabras):,} palabras de nuestros datos en fastText (tarda unos minutos)...")
    encontradas = 0
    with gzip.open(config.RUTA_FASTTEXT_GZ, "rt", encoding="utf-8", errors="ignore") as entrada, \
            open(config.RUTA_FASTTEXT_FILTRADO, "w", encoding="utf-8") as salida:
        next(entrada)  # primera línea: "<número de palabras> <dimensión>"
        for linea in entrada:
            palabra = linea[:linea.find(" ")]
            if palabra in palabras:
                salida.write(linea)
                encontradas += 1
    print(f"OK: {encontradas:,} de {len(palabras):,} palabras tienen vector en fastText "
          f"-> {config.RUTA_FASTTEXT_FILTRADO}")


def main():
    descargar()
    filtrar(palabras_de_los_datos())


if __name__ == "__main__":
    main()
