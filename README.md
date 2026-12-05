# Ofensivo / No Ofensivo (español de Latinoamérica)

Práctica de Machine Learning (ESCOM, IPN). Entra una frase en español de México hacia el sur
(México, Centroamérica, Caribe, Sudamérica) y una **red neuronal sencilla (Embedding + BiLSTM)**
dice si es **ofensiva** o **no ofensiva** — no solo por groserías, también por el **sentido** de la
frase: "eres tan negro como la noche" o "estás tan gordo que generas gravedad" no tienen ninguna
grosería y sí ofenden.

## Inicio rápido

```bash
pip install -r requirements.txt
python Ofensivo_o_NoOfensivo.py descargar            # 5 fuentes públicas (sin cuenta ni token)
python Ofensivo_o_NoOfensivo.py preparar             # limpia, une, arma train/val/test + prueba de sentido
python Ofensivo_o_NoOfensivo.py entrenar-base        # baseline TF-IDF + Regresión Logística (5-Fold)
python Ofensivo_o_NoOfensivo.py entrenar-categorias  # detectores de racismo, clasismo, etc.
python Ofensivo_o_NoOfensivo.py entrenar             # la red Embedding + BiLSTM (CPU, ~20-30 min)
python Ofensivo_o_NoOfensivo.py evaluar
python predecir.py --texto "eres tan negro como la noche" --explicar
```

Todo corre en CPU; no hace falta GPU ni Colab (el notebook de `colab/` es opcional).

## Datos

Solo español de Latinoamérica. Fuentes públicas:

| Fuente | País | Qué es | Filas | Licencia |
|---|---|---|---|---|
| [`piuba-bigdata/contextualized_hate_speech`](https://huggingface.co/datasets/piuba-bigdata/contextualized_hate_speech) | Argentina | Respuestas en Twitter a noticias; trae además etiquetas de racismo, clasismo, etc. | 56,869 | — |
| [`style-es-anon/EcuHate-es`](https://huggingface.co/datasets/style-es-anon/EcuHate-es) | Ecuador | Tuits de usuarios de Costa y Sierra | 7,348 | CC-BY-4.0 |
| [HaSCoSVa](https://gitlab.inria.fr/counter/HaSCoSVa) | LatAm (varios) | Tuits sobre inmigrantes; solo la parte latinoamericana | 1,500 | CC-BY-SA-4.0 |
| [`somosnlp-hackathon-2022/Dataset-Acoso-Twitter-Es`](https://huggingface.co/datasets/somosnlp-hackathon-2022/Dataset-Acoso-Twitter-Es) | Perú | Tuits con / sin acoso | 474 | — |
| [`Paul/hatecheck-spanish`](https://huggingface.co/datasets/Paul/hatecheck-spanish) | Español neutro | Frases de prueba de lingüistas: desprecio implícito, deshumanización, amenazas, y sus contrastes no ofensivos | 3,745 | CC-BY-4.0 |

Datos armados por el equipo (en el repo):

| Archivo | Qué es |
|---|---|
| `lexicon/jerga_mexicana.csv` | 1,350 variantes de insultos y jerga de México (y jerga no ofensiva: "chido", "no mames") |
| `lexicon/jerga_regional.csv` | 584 variantes de 99 términos de 16 países: Argentina, Chile, Colombia, Perú, Venezuela, Cuba, Centroamérica, Ecuador, Bolivia, Uruguay... |
| `frases/ofensas_implicitas.csv` | 292 frases en 29 patrones: ofensas **sin groserías** (comparaciones racistas, exageraciones del cuerpo, cumplidos envenenados, amenazas veladas...) y frases **no ofensivas con la misma estructura** ("estás tan feliz que contagias a todos") |

No se usaron: OffendES (español de España), los datasets en inglés, ni
`SinOdio-LATAM-Regional-HateSpeech` (su propia ficha advierte que sus etiquetas no son
confiables). No hay dataset mexicano abierto: MEX-A3T y HOMO-MEX piden formulario de registro;
México queda cubierto por el léxico.

### Cómo se arman los conjuntos (`preparar_datos.py`)

| Archivo | Contenido |
|---|---|
| `entrenamiento.tsv` | 80% de los tuits + frases de sentido (70% de los grupos, repetidas ×5) + oraciones de los léxicos |
| `validacion.tsv` / `prueba.tsv` | 10% / 10% de los tuits, estratificado por fuente y etiqueta |
| `prueba_sentido.tsv` | 30% de las frases de sentido, apartadas por **plantilla/patrón completo**: la red nunca vio esas construcciones |

- **Los léxicos se vuelven oraciones de entrenamiento, no reglas.** Una palabra ambigua
  ("boludo", "weón", "naco") genera un ejemplo insultante y uno amistoso, para que la red decida
  por el resto de la frase; la jerga no ofensiva ("parce", "che") genera solo ejemplos no
  ofensivos.
- **Las frases de sentido se repiten ×5** porque en `piuba_odio` (la gran mayoría de los tuits)
  palabras como "gays", "negros" o "indígenas" aparecen casi siempre en frases de odio, y la red
  aprendía que *mencionar* un grupo ya es ofensivo.

## Modelos

### Red principal: Embedding + BiLSTM (`red.py`, `entrenar.py`)

```
frase -> tokens -> Embedding(128) -> BiLSTM(128, ambos sentidos)
      -> max-pooling + promedio -> Dense(64) + ReLU -> Dense(1) -> P(ofensivo)
```

3.6 millones de parámetros, entrenada desde cero en CPU. La BiLSTM lee la frase en orden, por
eso puede separar "eres tan inteligente que..." de "eres tan feo que...", que una bolsa de
palabras no distingue. Pérdida ponderada por el desbalance de clases, parada temprana con F1 de
validación, y umbral de decisión elegido en validación (no siempre 0.5).

### Ensamble por votación (`votar.py`)

3 votantes; ofensivo si al menos 2 de 3 votan ofensivo:

1. **Baseline** TF-IDF + Regresión Logística (con 5-Fold para elegir `C`).
2. **Red BiLSTM**.
3. **Comité de categorías**: un detector TF-IDF por categoría (racismo, clasismo, odio a
   mujeres/LGBTI/política/discapacidad/apariencia/delincuencia, insulto personal); vota
   ofensivo si cualquiera se activa. Entrenados con las etiquetas de `piuba_odio` + los léxicos.

## Resultados

`prueba.tsv` (6,378 tuits reales nunca vistos), intervalo de confianza del 95% por bootstrap:

| Modelo | Accuracy | F1 ofensivo |
|---|---|---|
| Baseline | 0.854 [0.845–0.863] | 0.606 [0.584–0.631] |
| Red BiLSTM | 0.849 [0.841–0.858] | 0.625 [0.604–0.646] |
| Ensamble | 0.842 [0.833–0.851] | **0.627** [0.607–0.647] |

`prueba_sentido.tsv` (1,212 frases sin groserías de plantillas nunca vistas):

| Modelo | Acierto en ofensivas | Acierto en NO ofensivas | F1 ofensivo |
|---|---|---|---|
| Baseline | 95.7% | 36.6% | 0.872 |
| Red BiLSTM | 88.5% | **46.5%** | 0.849 |
| Ensamble | 95.6% | 31.4% | 0.864 |

Cómo leerlo: el F1 de `prueba_sentido` engaña un poco, porque el conjunto es ~70% ofensivo
(decir siempre "ofensivo" ya daría ~0.82). La columna que importa es el **acierto en las frases no
ofensivas que mencionan un grupo** ("Respetemos a los trans", "el café negro es mi favorito"):
ahí la red le gana al baseline y al ensamble (en el ensamble, baseline y comité de categorías
votan "ofensivo" casi siempre y le ganan a la red 2 contra 1), aunque todavía falla más de la
mitad. Es la limitación principal
del proyecto: con ~2 mil frases de contraste y embeddings aprendidos desde cero, la red no
alcanza a aprender del todo que mencionar un grupo no es lo mismo que atacarlo.

## Estructura

```
Ofensivo_o_NoOfensivo.py   punto de entrada (descargar / preparar / entrenar-* / evaluar / votar / predecir)
config.py                  fuentes, rutas, red e hiperparámetros, todo centralizado
descargar_datos.py         baja las fuentes (Hugging Face o URL directa) y unifica su esquema
preparar_datos.py          limpieza, partición, prueba de sentido por grupos, oraciones del léxico
lexico.py                  convierte lexicon/*.csv en oraciones de entrenamiento
red.py                     tokenizador, vocabulario y la red Embedding + BiLSTM
entrenar.py                entrena la red (CPU)
entrenar_baseline.py       TF-IDF + Regresión Logística con 5-Fold
entrenar_categorias.py     detectores por categoría del comité
votar.py                   ensamble por votación
evaluar.py                 compara los 3 en prueba.tsv y prueba_sentido.tsv
predecir.py                clasifica una frase; --explicar muestra qué palabras pesaron más
lexicon/                   jerga mexicana y regional (armado por el equipo)
frases/                    ofensas sin groserías y contrastes (armado por el equipo)
colab/Ofensivo_Colab.ipynb opcional, por si no quieres usar tu CPU
```
