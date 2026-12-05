"""
Junta las fuentes de data/crudos/ y los datos propios (léxicos, frases), limpia,
y arma los conjuntos en data/procesados/.

Requiere haber corrido antes: python descargar_datos.py

    python preparar_datos.py

Resultado (data/procesados/), columnas texto, ofensivo, fuente:
    entrenamiento.tsv    tuits (80%) + frases de sentido (70% de los grupos) + oraciones de los léxicos
    validacion.tsv       tuits (10%)
    prueba.tsv           tuits (10%)
    prueba_sentido.tsv   frases de sentido (30% de los grupos, NUNCA vistos en entrenamiento):
                         mide si la red entiende ofensas sin groserías, no solo palabras
    prueba_propia.tsv    parte de frases/mis_frases.csv (40%), SOLO para evaluar; el resto
                         de esas frases va a entrenamiento
"""

import csv
import hashlib
import html
import unicodedata

import pandas as pd
from sklearn.model_selection import train_test_split

import config
import lexico

COLUMNAS = ["texto", "ofensivo", "fuente"]


def normalizar(texto):
    # Algunos tuits traen entidades HTML sin decodificar ("&amp;", "&#128514;").
    texto = html.unescape(str(texto))
    texto = unicodedata.normalize("NFC", texto)
    return " ".join(texto.split())


def cargar_crudos():
    tablas = []
    for nombre in config.FUENTES:
        ruta = config.RUTA_CRUDOS / f"{nombre}.csv"
        if not ruta.exists():
            raise SystemExit(f"Falta {ruta}. Corre primero: python descargar_datos.py --fuente {nombre}")
        tablas.append(pd.read_csv(ruta, keep_default_na=False))
    return pd.concat(tablas, ignore_index=True)


def limpiar(df):
    df = df.copy()
    df["texto"] = df["texto"].map(normalizar)
    n_palabras = df["texto"].str.split().str.len()
    df = df[(n_palabras >= config.MIN_PALABRAS) & (n_palabras <= config.MAX_PALABRAS)]

    # El mismo texto con etiquetas distintas se descarta por ambiguo.
    conteos = df.groupby("texto")["ofensivo"].nunique()
    df = df[~df["texto"].isin(set(conteos[conteos > 1].index))]
    return df.drop_duplicates(subset="texto").reset_index(drop=True)


def particionar_tuits(df):
    """80/10/10 estratificado por fuente + etiqueta, para que ninguna fuente
    ni ninguna clase quede en desventaja en validación/prueba."""
    estrato = df["fuente"] + "_" + df["ofensivo"].astype(str)
    train, resto = train_test_split(df, test_size=config.PROPORCION_VAL + config.PROPORCION_TEST,
                                    stratify=estrato, random_state=config.SEMILLA)
    estrato_resto = resto["fuente"] + "_" + resto["ofensivo"].astype(str)
    val, test = train_test_split(resto, test_size=config.PROPORCION_TEST / (config.PROPORCION_VAL + config.PROPORCION_TEST),
                                 stratify=estrato_resto, random_state=config.SEMILLA)
    return train, val, test


def frases_de_sentido(crudos):
    """HateCheck + ofensas_implicitas.csv, con una columna 'grupo' (plantilla
    o patrón): todas las frases de un mismo grupo caen juntas en
    entrenamiento o en prueba."""
    hc = crudos[crudos["fuente"] == "hatecheck"].copy()
    hc = hc[~hc["extra_functionality"].isin(config.FUNCIONALIDADES_EXCLUIDAS_HATECHECK)]
    # Las frases originales no tienen ref_templ_id (llega como "None"/"nan").
    sin_referencia = hc["extra_ref_templ_id"].isin(["", "None", "nan"])
    plantilla = hc["extra_ref_templ_id"].where(~sin_referencia, hc["extra_templ_id"])
    hc["grupo"] = "hc_" + plantilla.astype(str).str.replace(r"\.0$", "", regex=True)

    propias = pd.read_csv(config.RUTA_OFENSAS_IMPLICITAS, keep_default_na=False)
    propias = propias.assign(fuente="ofensas_implicitas", grupo="oi_" + propias["patron"])
    return pd.concat([hc[COLUMNAS + ["grupo"]], propias[COLUMNAS + ["grupo"]]], ignore_index=True)


def particionar_por_grupos(df):
    """Aparta grupos completos, en orden aleatorio, hasta juntar
    PROPORCION_PRUEBA_SENTIDO de las FILAS. (GroupShuffleSplit aparta ese
    porcentaje de los grupos sin mirar su tamaño, y en HateCheck hay
    plantillas con muchas más frases que otras.)"""
    tamanos = df.groupby("grupo").size().sample(frac=1, random_state=config.SEMILLA)
    meta, acumulado, grupos_prueba = config.PROPORCION_PRUEBA_SENTIDO * len(df), 0, set()
    for grupo, n in tamanos.items():
        if acumulado >= meta:
            break
        grupos_prueba.add(grupo)
        acumulado += n
    es_prueba = df["grupo"].isin(grupos_prueba)
    return df[~es_prueba], df[es_prueba]


def mis_frases():
    """frases/mis_frases.csv partido en (entrenamiento, prueba_propia). El
    reparto depende solo del texto de cada frase (hash), así que no cambia
    cuando se agregan frases nuevas: una frase que ya era de prueba no se
    cuela al entrenamiento después."""
    if not config.RUTA_MIS_FRASES.exists():
        vacio = pd.DataFrame(columns=COLUMNAS)
        return vacio, vacio
    df = pd.read_csv(config.RUTA_MIS_FRASES, keep_default_na=False)
    df["texto"] = df["texto"].map(normalizar)
    df = df[df["texto"].str.len() > 0].drop_duplicates(subset="texto")
    df["fuente"] = "mis_frases"
    es_prueba = df["texto"].map(lambda t: int(hashlib.md5(t.encode("utf-8")).hexdigest(), 16) % 100
                                < config.PROPORCION_MIS_FRASES_PRUEBA * 100)
    return df[~es_prueba][COLUMNAS], df[es_prueba][COLUMNAS]


def _guardar_tsv(df, ruta):
    df[COLUMNAS].to_csv(ruta, sep="\t", index=False, quoting=csv.QUOTE_NONE, escapechar="\\")


def main():
    print("Cargando fuentes crudas...")
    crudos = cargar_crudos()
    print(f"  {len(crudos):,} filas de {crudos['fuente'].nunique()} fuentes")

    tuits = limpiar(crudos[crudos["fuente"].map(lambda f: config.FUENTES[f]["rol"]) == "tuits"])
    print(f"Tuits después de limpiar: {len(tuits):,}")
    print(tuits.groupby(["fuente", "ofensivo"]).size().to_string())
    train, val, test = particionar_tuits(tuits)

    sentido = frases_de_sentido(crudos)
    sentido["texto"] = sentido["texto"].map(normalizar)
    sentido = sentido.drop_duplicates(subset="texto")
    sentido_train, sentido_test = particionar_por_grupos(sentido)
    print(f"Frases de sentido: {len(sentido):,} ({sentido['grupo'].nunique()} grupos) -> "
          f"{len(sentido_train):,} a entrenamiento, {len(sentido_test):,} a prueba_sentido "
          f"({sentido_test['grupo'].nunique()} grupos que el entrenamiento nunca ve)")

    propias_train, propias_test = mis_frases()
    print(f"mis_frases.csv: {len(propias_train) + len(propias_test)} frases -> "
          f"{len(propias_train)} a entrenamiento, {len(propias_test)} a prueba_propia (solo evaluación)")

    oraciones_lexico = lexico.generar_oraciones_entrenamiento()
    oraciones_lexico["texto"] = oraciones_lexico["texto"].map(normalizar)
    textos_evaluacion = (set(val["texto"]) | set(test["texto"]) | set(sentido_test["texto"])
                         | set(propias_test["texto"]))
    oraciones_lexico = oraciones_lexico[~oraciones_lexico["texto"].isin(textos_evaluacion)]
    print(f"Oraciones de los léxicos de jerga: {len(oraciones_lexico):,} "
          f"({oraciones_lexico['ofensivo'].mean():.0%} ofensivas), solo a entrenamiento")

    # Las frases de sentido y las propias son pocas y son las que enseñan los
    # contrastes, por eso se repiten (ver config.REPETICIONES_SENTIDO_ENTRENAMIENTO).
    sentido_repetido = pd.concat([sentido_train[COLUMNAS], propias_train[COLUMNAS]]
                                 * config.REPETICIONES_SENTIDO_ENTRENAMIENTO)
    entrenamiento = pd.concat([train[COLUMNAS], sentido_repetido, oraciones_lexico[COLUMNAS]],
                              ignore_index=True).sample(frac=1, random_state=config.SEMILLA)

    config.RUTA_PROCESADOS.mkdir(parents=True, exist_ok=True)
    _guardar_tsv(entrenamiento, config.RUTA_PROCESADOS / "entrenamiento.tsv")
    _guardar_tsv(val, config.RUTA_PROCESADOS / "validacion.tsv")
    _guardar_tsv(test, config.RUTA_PROCESADOS / "prueba.tsv")
    _guardar_tsv(sentido_test, config.RUTA_PROCESADOS / "prueba_sentido.tsv")
    _guardar_tsv(propias_test, config.RUTA_PROCESADOS / "prueba_propia.tsv")

    print(f"\nOK: conjuntos en {config.RUTA_PROCESADOS}")
    print(f"  entrenamiento.tsv    {len(entrenamiento):,} filas ({entrenamiento['ofensivo'].mean():.0%} ofensivas)")
    print(f"  validacion.tsv       {len(val):,} filas")
    print(f"  prueba.tsv           {len(test):,} filas")
    print(f"  prueba_sentido.tsv   {len(sentido_test):,} filas")
    print(f"  prueba_propia.tsv    {len(propias_test):,} filas")


if __name__ == "__main__":
    main()
