"""
Descarga las fuentes de config.FUENTES y las deja, cada una por separado, en
data/crudos/<fuente>.csv con el mismo esquema: texto, ofensivo (0/1), fuente,
pais, split_original, más una columna extra_<columna> por cada entrada de
"columnas_extra" de esa fuente.

Todas son públicas: no hace falta cuenta ni token.

Uso:
    python descargar_datos.py                    # todas las fuentes
    python descargar_datos.py --fuente ecuhate   # solo una
"""

import argparse
import io
import sys

import pandas as pd
import requests

import config


def _resolver_etiqueta(valor, feature=None):
    """Convierte la etiqueta cruda a su nombre (string), para que el mapeo de
    config.FUENTES no dependa de qué entero le tocó a cada clase."""
    if feature is not None and hasattr(feature, "int2str"):
        return feature.int2str(valor)
    return str(valor)


def _filas_desde_hf(info):
    from datasets import load_dataset

    ds_dict = load_dataset(info["repo"], info["config"]) if info["config"] else load_dataset(info["repo"])
    columnas = [info["columna_texto"], info["columna_label"]] + info.get("columnas_extra", [])
    for split in info["splits"]:
        if split not in ds_dict:
            continue
        ds = ds_dict[split]
        features = {col: ds.features[col] for col in columnas}
        for ejemplo in ds:
            yield split, {col: _resolver_etiqueta(ejemplo[col], features[col]) if col != info["columna_texto"]
                          else ejemplo[col] for col in columnas}


def _filas_desde_url(info):
    respuesta = requests.get(info["url"], timeout=120)
    respuesta.raise_for_status()
    df = pd.read_csv(io.StringIO(respuesta.text), sep=info.get("separador", ","), keep_default_na=False)
    for columna, valor in info.get("filtro", {}).items():
        df = df[df[columna] == valor]
    for _, fila in df.iterrows():
        yield "unico", {col: (fila[col] if col == info["columna_texto"] else _resolver_etiqueta(fila[col]))
                        for col in [info["columna_texto"], info["columna_label"]] + info.get("columnas_extra", [])}


def descargar_fuente(nombre):
    info = config.FUENTES[nombre]
    origen = info.get("repo") or info["url"]
    print(f"{nombre}: descargando {origen}...")

    try:
        filas_crudas = list(_filas_desde_url(info) if "url" in info else _filas_desde_hf(info))
    except Exception as error:
        sys.exit(f"Error descargando {nombre} ({origen}): {error}. Si fue un corte de red, vuelve a intentarlo.")

    filas = []
    for split, valores in filas_crudas:
        etiqueta = valores[info["columna_label"]]
        if etiqueta not in info["mapa_label"]:
            continue
        fila = {
            "texto": valores[info["columna_texto"]],
            "ofensivo": info["mapa_label"][etiqueta],
            "fuente": nombre,
            "pais": info["pais"],
            "split_original": split,
        }
        for col in info.get("columnas_extra", []):
            fila[f"extra_{col}"] = valores[col]
        filas.append(fila)

    df = pd.DataFrame(filas)
    config.RUTA_CRUDOS.mkdir(parents=True, exist_ok=True)
    ruta_salida = config.RUTA_CRUDOS / f"{nombre}.csv"
    df.to_csv(ruta_salida, index=False)
    print(f"  OK: {len(df):,} filas -> {ruta_salida} ({df['ofensivo'].mean():.1%} ofensivo)")


def main():
    parser = argparse.ArgumentParser(description="Descarga las fuentes de datos.")
    parser.add_argument("--fuente", choices=list(config.FUENTES), help="Descargar solo esta fuente.")
    args = parser.parse_args()

    for nombre in [args.fuente] if args.fuente else list(config.FUENTES):
        descargar_fuente(nombre)

    print(f"\nOK: fuentes crudas en {config.RUTA_CRUDOS}")


if __name__ == "__main__":
    main()
