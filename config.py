"""
Configuración central del clasificador Ofensivo / No Ofensivo.

Un solo lugar con rutas, fuentes de datos, la red y sus hiperparámetros, para
que descargar_datos.py, preparar_datos.py, los entrenamientos y evaluar.py no
se desincronicen.

La idea de la práctica: entra una frase en español de Latinoamérica (de
México hacia el sur: México, Centroamérica, Caribe, Sudamérica) y la red dice
si es ofensiva -- no solo por groserías, también por el SENTIDO de la frase
("eres tan negro como la noche" no tiene ninguna grosería y sí ofende). El
modelo principal es una red sencilla (CNN-1D en Keras con embeddings de
fastText), sin Transformers.
"""

from pathlib import Path

# =========================================================
# RUTAS
# =========================================================

RAIZ = Path(__file__).resolve().parent

RUTA_DATOS = RAIZ / "data"
RUTA_CRUDOS = RUTA_DATOS / "crudos"          # una tabla unificada por fuente, tal cual se bajó
RUTA_PROCESADOS = RUTA_DATOS / "procesados"  # train/val/test ya limpios y unidos

RUTA_SALIDAS = RAIZ / "salidas"

# Datos armados a mano (van en Git):
RUTAS_LEXICON = [
    RAIZ / "lexicon" / "jerga_mexicana.csv",   # modismos de México
    RAIZ / "lexicon" / "jerga_regional.csv",   # Argentina, Chile, Colombia, Perú, Caribe, Centroamérica...
]
RUTA_OFENSAS_IMPLICITAS = RAIZ / "frases" / "ofensas_implicitas.csv"  # ofensas sin groserías + contrastes

# Frases encontradas o escritas a mano, una por fila (texto, ofensivo 0/1). Cada
# frase se reparte de forma fija (por un hash de su texto) entre entrenamiento
# y prueba_propia.tsv, que SOLO se usa para evaluar: así se mide con frases que
# la red nunca vio, y a la vez las demás le enseñan.
RUTA_MIS_FRASES = RAIZ / "frases" / "mis_frases.csv"
PROPORCION_MIS_FRASES_PRUEBA = 0.4

# =========================================================
# FUENTES DE DATOS (todas públicas, sin login)
# =========================================================
# Solo español de Latinoamérica. Cada fuente trae su propio esquema; aquí se
# dice cómo leerlas para que descargar_datos.py las deje todas igual:
# texto, ofensivo (0/1), fuente, split_original (+ columnas extra_*).
#
# - "repo": dataset de Hugging Face. "url": archivo directo (HaSCoSVa).
# - Si la etiqueta es ClassLabel se convierte a su nombre antes de mapear; si
#   no, se usa su valor como texto (por eso las llaves son siempre strings).
# - "filtro": {columna: valor} para quedarse solo con esas filas.
# - "rol": "tuits" -> partición normal 80/10/10; "sentido" -> frases de
#   prueba agrupadas por plantilla, se reparten por grupo completo (ver
#   preparar_datos.py) para que la prueba mida si la red generaliza a
#   construcciones que nunca vio, no si memorizó la plantilla.
FUENTES = {
    "piuba_odio": {
        # Respuestas en Twitter a noticias de medios argentinos (pandemia).
        # Trae además RACISM, CLASS, etc. -- alimentan los detectores de
        # categoría del ensamble.
        "repo": "piuba-bigdata/contextualized_hate_speech",
        "config": None,
        "pais": "Argentina",
        "columna_texto": "text",
        "columna_label": "HATEFUL",
        "mapa_label": {"Not Hateful": 0, "Hateful": 1},
        "splits": ["train", "dev", "test"],
        "rol": "tuits",
        "columnas_extra": ["RACISM", "CLASS", "WOMEN", "LGBTI", "POLITICS", "DISABLED", "APPEARANCE", "CRIMINAL"],
        "cita": "Pérez et al., 2023, IEEE Access (arXiv:2210.00465)",
    },
    "ecuhate": {
        # Tuits de usuarios geolocalizados en Ecuador (Costa y Sierra).
        "repo": "style-es-anon/EcuHate-es",
        "config": None,
        "pais": "Ecuador",
        "columna_texto": "text",
        "columna_label": "label",
        "mapa_label": {"NO": 0, "YES": 1},
        "splits": ["train"],
        "rol": "tuits",
        "cita": "EcuHate-es, Universidad de Guayaquil (proyecto FCI-036-2023), CC-BY-4.0",
    },
    "hascosva": {
        # Tuits sobre inmigrantes con la variante del español anotada; se
        # usa SOLO la parte latinoamericana (la europea queda fuera).
        "url": "https://gitlab.inria.fr/counter/HaSCoSVa/-/raw/main/dataset/hascosva_2022_anonymized.tsv",
        "separador": "\t",
        "pais": "Latinoamérica (varios)",
        "columna_texto": "text",
        "columna_label": "label",
        "mapa_label": {"0": 0, "1": 1},
        "filtro": {"variation": "latam"},
        "rol": "tuits",
        "cita": "Castillo-López et al., 2023, VarDial@EACL, CC-BY-SA-4.0",
    },
    "acoso_twitter": {
        # Tuits con acoso / sin acoso (hackathon SomosNLP 2022, mayoría de Perú).
        "repo": "somosnlp-hackathon-2022/Dataset-Acoso-Twitter-Es",
        "config": None,
        "pais": "Perú",
        "columna_texto": "text",
        "columna_label": "task1",
        "mapa_label": {"noAcoso": 0, "acoso": 1},
        "splits": ["train"],
        "rol": "tuits",
        "cita": "SomosNLP Hackathon 2022",
    },
    "hatecheck": {
        # Frases de prueba diseñadas por lingüistas: desprecio implícito,
        # deshumanización, negaciones, amenazas, y sus contrastes NO
        # ofensivos (citar un insulto para criticarlo, mencionar un grupo de
        # forma positiva, groserías que no ofenden a nadie...). Es la mejor
        # fuente pública para "ofensa por el sentido de la frase".
        "repo": "Paul/hatecheck-spanish",
        "config": None,
        "pais": "General (español neutro)",
        "columna_texto": "test_case",
        "columna_label": "label_gold",
        "mapa_label": {"non-hateful": 0, "hateful": 1},
        "splits": ["test"],
        "rol": "sentido",
        # ref_templ_id: las variantes con faltas de ortografía (spell_*)
        # apuntan a la plantilla original; se agrupa por ella para que una
        # variante de una frase de prueba no se cuele al entrenamiento.
        "columnas_extra": ["functionality", "templ_id", "ref_templ_id"],
        "cita": "Röttger et al., 2022, Multilingual HateCheck (arXiv:2206.09917), CC-BY-4.0",
    },
}

# En HateCheck, los casos target_*_nh insultan a una persona o a un grupo NO
# protegido ("eres un idiota", "los banqueros son lo peor") y por eso están
# etiquetados como "no odio". Para ESTA práctica eso sí es ofensivo, así que
# se excluyen en vez de enseñarle a la red lo contrario.
FUNCIONALIDADES_EXCLUIDAS_HATECHECK = {"target_obj_nh", "target_indiv_nh", "target_group_nh"}

# =========================================================
# LIMPIEZA Y PARTICIÓN (preparar_datos.py)
# =========================================================

SEMILLA = 42

MIN_PALABRAS = 2
MAX_PALABRAS = 100

PROPORCION_VAL = 0.10
PROPORCION_TEST = 0.10  # el resto (0.80) es entrenamiento
# De las fuentes de "sentido" (HateCheck + ofensas_implicitas.csv) se aparta
# este porcentaje de GRUPOS completos (plantillas/patrones) para
# prueba_sentido.tsv; el resto va a entrenamiento.
PROPORCION_PRUEBA_SENTIDO = 0.30
# Las frases de sentido de entrenamiento se repiten este número de veces. En
# piuba_odio (casi 55k tuits) palabras como "gays", "negros" o "indígenas"
# aparecen casi siempre en frases de odio, y sin esto la red aprende que
# MENCIONAR un grupo ya es ofensivo ("Respetemos a los trans" -> ofensivo).
# Las ~2k frases de contraste de HateCheck y ofensas_implicitas.csv son las
# que le enseñan lo contrario, y sin repetirlas se pierden entre tantos tuits.
REPETICIONES_SENTIDO_ENTRENAMIENTO = 5

# =========================================================
# LÉXICOS DE JERGA (lexico.py)
# =========================================================
# Ninguna fuente real trae modismos mexicanos ("naco") ni la mayoría de los
# regionales ("gonorrea", "flaite", "pelotudo"...), así que la red no los
# conocería. lexico.py convierte los CSV de lexicon/ en ORACIONES de
# entrenamiento (nunca de prueba), no en una regla de "si contiene la palabra
# es ofensivo":
#   - depende_del_contexto=no -> solo ejemplos ofensivos;
#   - depende_del_contexto=si -> un ejemplo ofensivo y uno amistoso, para
#     que la red aprenda a decidir por el resto de la frase;
#   - categoría ninguna_no_ofensivo ("chido", "che", "parce") -> solo
#     ejemplos NO ofensivos, para bajar falsos positivos con jerga normal.
#
# La columna categoria_principal/categoria_secundaria de los CSV no usa los
# mismos nombres que CATEGORIAS; este mapeo traduce entre ambos.
MAPA_CATEGORIAS_LEXICON = {
    "clasismo": "clasismo",
    "racismo": "racismo",
    "misoginia": "odio_mujeres",
    "homofobia": "odio_lgbti",
    "politico_ideologico": "odio_politico",
    "capacitismo": "odio_discapacidad",
    "insulto_personal": "insulto_personal",
}
NINGUNA_NO_OFENSIVA_LEXICON = "ninguna_no_ofensivo"
MAX_EJEMPLOS_LEXICON_POR_CATEGORIA = 400  # solo para los detectores de categoría

# =========================================================
# EMBEDDINGS PREENTRENADOS: fastText en español (preparar_embeddings.py)
# =========================================================
# Vectores de palabras que Facebook entrenó leyendo millones de páginas web en
# español: palabras parecidas quedan cerca ("pueblo" ~ "rancho" ~ "provincia").
# La red arranca sabiendo eso en vez de aprender cada palabra desde cero.
# El .gz pesa ~1.3 GB y se baja UNA vez; de ahí se guarda solo el vocabulario
# de nuestros datos (fasttext_filtrado.vec, unos MB).
URL_FASTTEXT = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.es.300.vec.gz"
RUTA_EMBEDDINGS_DIR = RUTA_DATOS / "embeddings"
RUTA_FASTTEXT_GZ = RUTA_EMBEDDINGS_DIR / "cc.es.300.vec.gz"
RUTA_FASTTEXT_FILTRADO = RUTA_EMBEDDINGS_DIR / "fasttext_filtrado.vec"
EMBEDDINGS_ENTRENABLES = False  # congelados: conservan lo que fastText ya sabe

# =========================================================
# RED PRINCIPAL: CNN-1D en Keras (red.py, entrenar.py)
# =========================================================
# El mismo bloque de una CNN de imágenes, pero sobre palabras:
#   Embedding(300, fastText) -> Conv1D + ReLU -> GlobalMaxPooling
#   -> Dense + ReLU -> Dense(1, sigmoide)
# Cada filtro (kernel) se desliza sobre ventanas de TAMANO_KERNEL palabras,
# como el filtro de bordes sobre los píxeles, y aprende a reconocer un patrón
# local ("tan gordo que", "pinche indio") en cualquier parte de la frase.
# GlobalMaxPooling se queda con la respuesta más fuerte de cada filtro.
# Entrena en CPU; no hace falta GPU ni Colab.
RUTA_MODELO_DIR = RUTA_SALIDAS / "modelo_cnn"
RUTA_HISTORICO_CSV = RUTA_SALIDAS / "historico_entrenamiento.csv"
RUTA_CURVAS_PNG = RUTA_SALIDAS / "curvas_aprendizaje.png"

TAMANO_VOCABULARIO = 30_000  # palabras más frecuentes; el resto se vuelve <unk>
FRECUENCIA_MINIMA = 2
MAX_TOKENS = 60              # las frases se rellenan/cortan a este largo

DIM_EMBEDDING = 300          # el tamaño de los vectores de fastText
FILTROS = 128
TAMANO_KERNEL = 3            # cada filtro ve 3 palabras seguidas
NEURONAS_DENSA = 64
DROPOUT = 0.3

EPOCAS = 20
PACIENCIA = 3  # EarlyStopping: épocas sin mejorar val_loss antes de parar
TAMANO_LOTE = 64
TASA_APRENDIZAJE = 1e-3

ETIQUETAS = {0: "no_ofensivo", 1: "ofensivo"}

# =========================================================
# BASELINE: TF-IDF + Regresión Logística (entrenar_baseline.py)
# =========================================================
RUTA_BASELINE = RUTA_SALIDAS / "baseline_tfidf_logreg.joblib"
BASELINE_MAX_FEATURES = 50_000
BASELINE_NGRAMA = (1, 2)

# =========================================================
# DETECTORES DE CATEGORÍA (entrenar_categorias.py)
# =========================================================
# TF-IDF + Regresión Logística, uno por categoría. Cada uno usa solo la
# fuente que trae esa etiqueta (fuente=None -> solo el léxico): nunca se le
# asigna 0 a una fuente que no anotó esa categoría.
CATEGORIAS = {
    "racismo": {"fuente": "piuba_odio", "columna_extra": "RACISM", "valores_positivos": {"YES"}},
    "clasismo": {"fuente": "piuba_odio", "columna_extra": "CLASS", "valores_positivos": {"YES"}},
    "odio_mujeres": {"fuente": "piuba_odio", "columna_extra": "WOMEN", "valores_positivos": {"YES"}},
    "odio_lgbti": {"fuente": "piuba_odio", "columna_extra": "LGBTI", "valores_positivos": {"YES"}},
    "odio_politico": {"fuente": "piuba_odio", "columna_extra": "POLITICS", "valores_positivos": {"YES"}},
    "odio_discapacidad": {"fuente": "piuba_odio", "columna_extra": "DISABLED", "valores_positivos": {"YES"}},
    "odio_apariencia": {"fuente": "piuba_odio", "columna_extra": "APPEARANCE", "valores_positivos": {"YES"}},
    "odio_delincuencia": {"fuente": "piuba_odio", "columna_extra": "CRIMINAL", "valores_positivos": {"YES"}},
    "insulto_personal": {"fuente": None},
}

RUTA_DETECTORES_CATEGORIA = RUTA_SALIDAS / "detectores_categoria.joblib"
# 0.65 y no 0.5: las categorías con pocos positivos reales tienden a encender
# varias a la vez ante frases fuera de su dominio (piuba_odio es argentino).
UMBRAL_CATEGORIA = 0.65

# =========================================================
# ENSAMBLE POR VOTACIÓN (votar.py)
# =========================================================
# 3 votantes: baseline + red CNN + "comité de categorías" (vota ofensivo si
# CUALQUIER detector de categoría se activa; cuenta como UN voto).
VOTOS_MINIMOS_OFENSIVO = 2

# =========================================================
# VALIDACIÓN (entrenar_baseline.py, evaluar.py)
# =========================================================
K_FOLDS_BASELINE = 5
VALORES_C_BASELINE = [0.1, 1.0, 10.0]
RUTA_BASELINE_CV_CSV = RUTA_SALIDAS / "baseline_cv_resultados.csv"

N_BOOTSTRAP = 1000
CONFIANZA_BOOTSTRAP = 0.95

# =========================================================
# EVALUACIÓN (evaluar.py)
# =========================================================
RUTA_RESULTADOS_CSV = RUTA_SALIDAS / "resultados_comparacion.csv"
RUTA_MATRIZ_CONFUSION_CSV = RUTA_SALIDAS / "matriz_confusion.csv"
RUTA_MATRIZ_CONFUSION_ENSAMBLE_CSV = RUTA_SALIDAS / "matriz_confusion_ensamble.csv"
