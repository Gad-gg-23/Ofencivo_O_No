# Guía del proyecto — Ofensivo / No Ofensivo

Repositorio: **[github.com/Gad-gg-23/Ofencivo_O_No](https://github.com/Gad-gg-23/Ofencivo_O_No)**

## Qué hace, en una frase

Entra una frase en español de Latinoamérica y una red neuronal sencilla (una CNN-1D en Keras,
como las de clase, pero sobre palabras) dice si es ofensiva, ya sea por groserías o por el
sentido ("con esa cara de rancho nadie te va a contratar").

---

## Parte 1 — Correrlo en tu computadora

No hace falta GPU, ni cuenta de Hugging Face, ni Colab, ni TensorFlow (Keras corre sobre PyTorch).
Desde la carpeta del proyecto:

```bash
git pull
pip install -r requirements.txt
python descargar_datos.py        # 5 fuentes públicas, un par de minutos
python preparar_datos.py         # ~1 minuto
python preparar_embeddings.py    # fastText en español: baja ~1.3 GB UNA vez y lo filtra (varios minutos)
python entrenar.py               # la CNN: ~30 s por época, se detiene sola (Early Stopping)
python entrenar_baseline.py      # unos minutos (prueba 3 valores de C con 5-Fold)
python entrenar_categorias.py    # segundos
python evaluar.py                # compara baseline, red y ensamble
```

- `preparar_embeddings.py`: si se corta la descarga, vuélvelo a correr y sigue donde se quedó. Al
  terminar puedes borrar `data/embeddings/cc.es.300.vec.gz` (1.3 GB); lo único que se usa después
  es `fasttext_filtrado.vec`.
- `entrenar.py` usa el CPU al 100% unos minutos: es normal que suene el ventilador. Mejor con la
  laptop conectada a la corriente. Al final guarda la gráfica `salidas/curvas_aprendizaje.png`.

Para probar frases:

```bash
python predecir.py --texto "con esa cara de rancho nadie te va a contratar"
python predecir.py --texto "qué onda parce, nos vemos" --explicar
python predecir.py --texto "ese pelotudo no sabe nada" --ensamble
```

- Sin opciones: decide la CNN (el modelo principal).
- `--ensamble`: votación baseline + CNN + comité de categorías; además dice **qué tipo** de
  ofensa detectó (racismo, clasismo, insulto personal...).
- `--explicar`: quita una palabra a la vez y muestra cuáles pesaron más en la decisión.

**¿Prefieres no usar tu computadora?** Abre `colab/Ofensivo_Colab.ipynb` en Colab y dale
`Ejecutar todas`. No necesita GPU ni login.

---

## Parte 2 — De dónde salen los datos (para la exposición)

- **Solo español de México hacia el sur**, como pidió el profesor. Se quitó todo el inglés y
  OffendES (que es de España).
- **Tuits reales**: Argentina (`piuba_odio`, el grueso), Ecuador (`EcuHate-es`), Perú
  (`Acoso-Twitter-Es`) y varios países de LatAm (`HaSCoSVa`, solo su parte latinoamericana).
- **Ofensas por sentido**: `HateCheck` (frases de lingüistas: desprecio implícito,
  deshumanización, amenazas, y sus contrastes no ofensivos) + `frases/ofensas_implicitas.csv`
  (292 frases propias en 29 patrones, incluyendo frases no ofensivas con la misma estructura).
- **Jerga**: `lexicon/jerga_mexicana.csv` (México) y `lexicon/jerga_regional.csv` (99 términos de
  16 países). Se convierten en oraciones de entrenamiento, no en reglas: una palabra ambigua
  como "boludo" o "weón" genera un ejemplo insultante y uno amistoso, para que la red aprenda a
  decidir por el contexto.
- **No hay dataset mexicano abierto** (MEX-A3T y HOMO-MEX piden registro); México entra por el
  léxico.

---

## Parte 3 — La red, conectada con lo visto en clase

| En clase (imágenes) | En nuestro proyecto (texto) |
|---|---|
| Imagen = matriz de píxeles | Frase = fila de 60 palabras, cada una un vector de 300 números (fastText) |
| Kernel 3×3 que se desliza sobre la imagen | Kernel de 3 palabras que se desliza sobre la frase (`Conv1D`) |
| Mapa de características: dónde aparece un borde | Dónde aparece un patrón como "tan gordo que" |
| ReLU | ReLU |
| Pooling (máximo) | `GlobalMaxPooling1D`: la respuesta más fuerte de cada filtro |
| Dense + sigmoide para clasificar | `Dense(64)` + ReLU → `Dense(1)` + sigmoide = P(ofensivo) |
| Inicialización He / Glorot | He en las capas ReLU, Glorot en la salida |
| `compile(adam, binary_crossentropy)` | Igual |
| `EarlyStopping(restore_best_weights=True)` | Igual, con `patience=3` |
| Curvas de entrenamiento vs. validación | `salidas/curvas_aprendizaje.png` |

**fastText** (embeddings preentrenados): Facebook aprendió vectores para 2 millones de palabras en
español leyendo páginas web, de modo que palabras parecidas quedan cerca. Ejemplos reales:
"pelotudo" está junto a "boludo", y "naco" junto a "joto", "culero" y "wey". Esos vectores se
dejan congelados. Así la red sabe desde el principio cosas que nuestros datos no le enseñan, y
solo entrena 123 mil parámetros: los filtros y las capas densas.

---

## Agregar tus propias frases

Pega frases en `frases/mis_frases.csv` (una por fila: `texto,ofensivo`, con 1 = ofensiva y 0 = no
ofensiva) y vuelve a correr `preparar_datos.py`, `preparar_embeddings.py`, `entrenar.py` y
`evaluar.py`. Lo ideal son **pares**: una ofensa sin groserías y una frase no ofensiva parecida.
Cerca del 40% de tus frases queda apartado en `prueba_propia.tsv` y solo se usa para evaluar, así
que `evaluar.py` te dice frase por frase cuáles acierta la red con frases que nunca vio. Más
detalle en el README.

---

## Parte 4 — Validación

- **5-Fold** en el baseline, para elegir el `C` de la Regresión Logística.
- **Bootstrap** (1,000 remuestreos) en `evaluar.py`, para dar intervalo de confianza a Accuracy y F1.
- **Early Stopping** y **umbral elegido en validación** para la red.
- **Prueba de sentido por grupos**: las frases de `prueba_sentido.tsv` son de plantillas y
  patrones que la red nunca vio en entrenamiento. Así se mide si entiende el sentido, no si
  memorizó la frase.

---

## Parte 5 — Resultados y limitaciones (decirlo tal cual en la exposición)

| | Baseline | BiLSTM (versión anterior) | **CNN + fastText** | Ensamble |
|---|---|---|---|---|
| F1 en tuits reales | 0.606 | 0.625 | 0.606 | 0.632 |
| Acierto en ofensas sin groserías | 95.7% | 88.5% | 87.4% | 98.2% |
| Acierto en frases NO ofensivas que mencionan un grupo | 36.6% | 46.5% | **66.2%** | 35.3% |

- **En tuits los tres empatan** (los intervalos de confianza se traslapan). La diferencia está en
  no marcar como ofensiva una frase que solo menciona a un grupo ("mi compañera es indígena y es
  la mejor de la clase"). Ahí la CNN con fastText casi duplica al baseline.
- **Por qué la CNN es el modelo principal y no el ensamble**: en esas frases el baseline y el
  comité marcan "ofensivo" casi siempre y le ganan la votación a la CNN 2 a 1. El ensamble sirve
  para explicar qué tipo de ofensa es.
- **Frases totalmente nuevas**: acierta en unas ("con esa cara de rancho nadie te va a
  contratar") y falla en otras ("ojalá te quedes sin trabajo, inútil" le sale no ofensiva; "el
  perro negro de mi vecino es muy juguetón" le sale ofensiva).
- **Groserías que no ofenden a nadie** ("prefiero comer mierda a hacer eso"): caso límite conocido.
- **El F1 de tuits (~0.61) es menor que el del Transformer de la primera versión** (0.84), pero
  ese número estaba inflado por los datasets en inglés, que son mucho más fáciles. En español,
  el Transformer sacaba ~0.67, y el profesor pidió una red sencilla.

---

## Problemas comunes

| Error | Solución |
|---|---|
| `Error descargando ...` / `Connection reset` | Corte de red; vuelve a correr `descargar_datos.py` (o `--fuente <nombre>`) |
| La descarga de fastText se cortó | Vuelve a correr `preparar_embeddings.py`, continúa donde se quedó |
| `Falta .../fasttext_filtrado.vec` | Corre `preparar_embeddings.py` (después de `preparar_datos.py`) |
| `No module named 'tensorflow'` | Keras se importó sin pasar por `red.py`; importa `red` primero o define `KERAS_BACKEND=torch` |
| `No hay red entrenada en .../modelo_cnn` | Corre `python entrenar.py` |
| `--ensamble` dice que faltan componentes | Corre `entrenar_baseline.py` y `entrenar_categorias.py` |
