# Ofensivo / No Ofensivo (español de Latinoamérica)

Práctica de Machine Learning (ESCOM, IPN). Entra una frase en español de México hacia el sur
(México, Centroamérica, Caribe, Sudamérica) y una **red neuronal sencilla — una CNN-1D en Keras
con embeddings de fastText —** dice si es **ofensiva** o **no ofensiva**, no solo por groserías
sino también por el **sentido** de la frase: "con esa cara de rancho nadie te va a contratar" no
tiene ninguna grosería y sí ofende.

## Inicio rápido

```bash
pip install -r requirements.txt
python Ofensivo_o_NoOfensivo.py descargar            # 5 fuentes públicas (sin cuenta ni token)
python Ofensivo_o_NoOfensivo.py preparar             # limpia, une, arma train/val/test + prueba de sentido
python Ofensivo_o_NoOfensivo.py embeddings           # fastText en español: ~1.3 GB la primera vez
python Ofensivo_o_NoOfensivo.py entrenar             # la CNN-1D (CPU, ~5-10 min)
python Ofensivo_o_NoOfensivo.py entrenar-base        # baseline TF-IDF + Regresión Logística (5-Fold)
python Ofensivo_o_NoOfensivo.py entrenar-categorias  # detectores de racismo, clasismo, etc.
python Ofensivo_o_NoOfensivo.py evaluar
python predecir.py --texto "con esa cara de rancho nadie te va a contratar" --explicar
```

Todo corre en CPU: no hace falta GPU ni Colab (el notebook de `colab/` es opcional). Keras corre
sobre PyTorch (`KERAS_BACKEND=torch`, ya configurado en el código), así que no necesita TensorFlow.

## Datos

Solo español de Latinoamérica. Fuentes públicas:

| Fuente | País | Qué es | Filas | Licencia |
|---|---|---|---|---|
| [`piuba-bigdata/contextualized_hate_speech`](https://huggingface.co/datasets/piuba-bigdata/contextualized_hate_speech) | Argentina | Respuestas en Twitter a noticias; trae además etiquetas de racismo, clasismo, etc. | 56,869 | — |
| [`style-es-anon/EcuHate-es`](https://huggingface.co/datasets/style-es-anon/EcuHate-es) | Ecuador | Tuits de usuarios de Costa y Sierra | 7,348 | CC-BY-4.0 |
| [HaSCoSVa](https://gitlab.inria.fr/counter/HaSCoSVa) | LatAm (varios) | Tuits sobre inmigrantes; solo la parte latinoamericana | 1,500 | CC-BY-SA-4.0 |
| [`somosnlp-hackathon-2022/Dataset-Acoso-Twitter-Es`](https://huggingface.co/datasets/somosnlp-hackathon-2022/Dataset-Acoso-Twitter-Es) | Perú | Tuits con / sin acoso | 474 | — |
| [`Paul/hatecheck-spanish`](https://huggingface.co/datasets/Paul/hatecheck-spanish) | Español neutro | Frases de prueba de lingüistas: desprecio implícito, deshumanización, amenazas, y sus contrastes no ofensivos | 3,745 | CC-BY-4.0 |

Datos armados a mano (en el repo):

| Archivo | Qué es |
|---|---|
| `lexicon/jerga_mexicana.csv` | 1,350 variantes de insultos y jerga de México (y jerga no ofensiva: "chido", "no mames") |
| `lexicon/jerga_regional.csv` | 584 variantes de 99 términos de 16 países: Argentina, Chile, Colombia, Perú, Venezuela, Cuba, Centroamérica, Ecuador, Bolivia, Uruguay... |
| `frases/ofensas_implicitas.csv` | 292 frases en 29 patrones: ofensas **sin groserías** (comparaciones racistas, exageraciones del cuerpo, cumplidos envenenados, amenazas veladas...) y frases **no ofensivas con la misma estructura** ("estás tan feliz que contagias a todos") |

Embeddings: [fastText `cc.es.300`](https://fasttext.cc/docs/en/crawl-vectors.html) (Facebook,
2 millones de palabras, 300 dimensiones, CC-BY-SA-3.0). Se guardan solo las 47,291 palabras de
nuestros datos que tienen vector (81%). Conoce toda la jerga regional: el vecino más cercano de
"pelotudo" es "boludo", y los de "naco" son "joto", "culero" y "wey".

No se usaron: OffendES (español de España), los datasets en inglés, ni
`SinOdio-LATAM-Regional-HateSpeech` (su propia ficha advierte que sus etiquetas no son
confiables). No hay dataset mexicano abierto: MEX-A3T y HOMO-MEX piden formulario de registro;
México queda cubierto por el léxico.

### Agregar tus propias frases (`frases/mis_frases.csv`)

Una frase por fila, con su etiqueta: `texto,ofensivo` (1 = ofensiva, 0 = no ofensiva). Conviene
agregar **pares**: una frase ofensiva sin groserías y otra no ofensiva que se le parezca ("Mi
vecina es gorda y es amabilísima"). Después:

```bash
python preparar_datos.py && python preparar_embeddings.py && python entrenar.py && python evaluar.py
```

`preparar_datos.py` reparte cada frase de forma fija (por un hash de su texto): ~60% va a
entrenamiento (repetida ×5, como las demás frases de sentido) y ~40% a `prueba_propia.tsv`,
que **solo se usa para evaluar**. `evaluar.py` muestra, frase por frase, cuáles acierta cada
modelo. Cuantas más frases agregues, más confiable ese número; con pocas, un solo acierto o
fallo cambia mucho el porcentaje.

### Cómo se arman los conjuntos (`preparar_datos.py`)

| Archivo | Contenido |
|---|---|
| `entrenamiento.tsv` | 80% de los tuits + frases de sentido (70% de los grupos, repetidas ×5) + oraciones de los léxicos |
| `validacion.tsv` / `prueba.tsv` | 10% / 10% de los tuits, estratificado por fuente y etiqueta |
| `prueba_sentido.tsv` | 30% de las frases de sentido, apartadas por **plantilla/patrón completo**: la red nunca vio esas construcciones |
| `prueba_propia.tsv` | ~40% de `frases/mis_frases.csv`, solo para evaluar |

- **Los léxicos se vuelven oraciones de entrenamiento, no reglas.** Una palabra ambigua
  ("boludo", "weón", "naco") genera un ejemplo insultante y uno amistoso, para que la red decida
  por el resto de la frase; la jerga no ofensiva ("parce", "che") genera solo ejemplos no
  ofensivos.
- **Las frases de sentido se repiten ×5** porque en `piuba_odio` (la gran mayoría de los tuits)
  palabras como "gays", "negros" o "indígenas" aparecen casi siempre en frases de odio, y la red
  aprendía que *mencionar* un grupo ya es ofensivo.

## Modelo principal: CNN-1D en Keras (`red.py`, `entrenar.py`)

Es el bloque básico de una CNN (Convolución + ReLU + Pooling + Dense), aplicado a texto: en vez de
una matriz de píxeles, la entrada es una fila de 60 palabras, cada una convertida en un vector de
300 números por fastText. El filtro se desliza sobre **palabras** en lugar de píxeles.

```
Embedding(300, fastText congelado)    cada palabra -> vector que ya "sabe" español
Conv1D(128 filtros, kernel 3) + ReLU  cada filtro detecta un patrón de 3 palabras ("tan gordo que")
GlobalMaxPooling1D                    la respuesta más fuerte de cada filtro, esté donde esté
Dropout(0.3) -> Dense(64) + ReLU -> Dropout(0.3)
Dense(1) + sigmoide                   P(ofensivo)
```

- 123,649 parámetros entrenables (los 300 × 47k de fastText van congelados).
- Inicialización He en las capas ReLU y Glorot en la salida sigmoide.
- `compile(optimizer=Adam, loss="binary_crossentropy")`, `class_weight` por el desbalance de clases.
- `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`.
- Umbral de decisión elegido en validación (0.45), no siempre 0.5.
- Curvas de aprendizaje en `salidas/curvas_aprendizaje.png`.

Por qué una CNN y no una LSTM: la primera versión usaba una BiLSTM. La CNN es lo que se vio en
clase, entrena ~5 veces más rápido en CPU (~30 s por época), y con fastText le ganó claramente en
la prueba de sentido (ver Resultados).

## Comparación y ensamble

- **Baseline** TF-IDF + Regresión Logística, con 5-Fold para elegir `C`.
- **Ensamble por votación** (`votar.py`, `predecir.py --ensamble`): baseline + CNN + **comité de
  categorías** (un detector TF-IDF por categoría: racismo, clasismo, odio a mujeres / LGBTI /
  política / discapacidad / apariencia / delincuencia, insulto personal; vota ofensivo si
  cualquiera se activa). Ofensivo si 2 de 3 votan ofensivo. Su mayor aporte es explicar *qué tipo*
  de ofensa es.

## Resultados

`prueba.tsv` (6,378 tuits reales nunca vistos), intervalo de confianza del 95% por bootstrap:

| Modelo | Accuracy | F1 ofensivo |
|---|---|---|
| Baseline | 0.854 [0.845–0.863] | 0.606 [0.584–0.631] |
| **CNN + fastText** | 0.848 [0.840–0.857] | 0.606 [0.583–0.628] |
| Ensamble | 0.845 [0.835–0.854] | 0.632 [0.610–0.651] |

`prueba_sentido.tsv` (1,212 frases sin groserías, de plantillas que el entrenamiento nunca vio):

| Modelo | Acierto en ofensivas | Acierto en NO ofensivas | F1 ofensivo |
|---|---|---|---|
| Baseline | 95.7% | 36.6% | 0.872 |
| BiLSTM sin fastText (versión anterior) | 88.5% | 46.5% | 0.849 |
| **CNN + fastText** | 87.4% | **66.2%** | 0.874 |
| Ensamble | 98.2% | 35.3% | 0.883 |

Cómo leerlo:

- En tuits reales los tres empatan: los intervalos de confianza se traslapan.
- La diferencia está en las **frases no ofensivas que mencionan un grupo** ("mi compañera es
  indígena y es la mejor de la clase"). Ahí la CNN con fastText acierta el 66%, contra 37% del
  baseline. El F1 de esa prueba engaña un poco: el conjunto es ~70% ofensivo, así que decir
  siempre "ofensivo" ya daría ~0.82.
- El ensamble baja a 35% en esas frases: el baseline y el comité marcan "ofensivo" casi siempre y
  le ganan la votación a la CNN 2 contra 1. Por eso **la CNN sola es el modelo principal** de
  `predecir.py`, y el ensamble queda para comparar y explicar.

Limitaciones (decirlas tal cual):

- Con frases de sentido totalmente nuevas acierta en unas y falla en otras. Atrapa "con esa
  cara de rancho nadie te va a contratar" y "te ves tan flaco como un palillo, pareces enfermo",
  pero no "ojalá te quedes sin trabajo, inútil" (0.32), y marca como ofensiva "el perro negro de
  mi vecino es muy juguetón" (0.65).
- **Sesgo por mención de grupos**: mejoró mucho, pero no desapareció.
- Groserías que no ofenden a nadie ("prefiero comer mierda a hacer eso") siguen siendo un caso límite.
- `--explicar` (quitar una palabra a la vez) dice poco cuando la red está muy segura (99%):
  quitar una sola palabra casi no mueve la probabilidad.

## Estructura

```
Ofensivo_o_NoOfensivo.py   punto de entrada (descargar / preparar / embeddings / entrenar-* / evaluar / votar / predecir)
config.py                  fuentes, rutas, red e hiperparámetros, todo centralizado
descargar_datos.py         baja las fuentes (Hugging Face o URL directa) y unifica su esquema
preparar_datos.py          limpieza, partición, prueba de sentido por grupos, oraciones del léxico
preparar_embeddings.py     baja fastText (una vez, retoma si se corta) y lo filtra a nuestro vocabulario
lexico.py                  convierte lexicon/*.csv en oraciones de entrenamiento
red.py                     tokenizador, vocabulario y la CNN-1D en Keras
entrenar.py                entrena la CNN (EarlyStopping, umbral, curvas de aprendizaje)
entrenar_baseline.py       TF-IDF + Regresión Logística con 5-Fold
entrenar_categorias.py     detectores por categoría del comité
votar.py                   ensamble por votación
evaluar.py                 compara los 3 en prueba.tsv y prueba_sentido.tsv
predecir.py                clasifica una frase (CNN; --ensamble para votar); --explicar
lexicon/                   jerga mexicana y regional (armado a mano)
frases/                    ofensas sin groserías y contrastes + mis_frases.csv (armado a mano)
colab/Ofensivo_Colab.ipynb opcional, por si no quieres usar tu CPU
```
