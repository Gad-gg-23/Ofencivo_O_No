# Guía para el equipo — Ofensivo / No Ofensivo

Repositorio: **[github.com/Gad-gg-23/Ofencivo_O_No](https://github.com/Gad-gg-23/Ofencivo_O_No)**

## Qué hace, en una frase

Entra una frase en español de Latinoamérica y una red neuronal sencilla (Embedding + BiLSTM)
dice si es ofensiva, ya sea por groserías o por el sentido ("eres tan negro como la noche").

---

## Parte 1 — Correrlo en tu computadora

No hace falta GPU, ni cuenta de Hugging Face, ni Colab. Desde la carpeta del proyecto:

```bash
git pull
pip install -r requirements.txt
python descargar_datos.py        # 5 fuentes públicas, un par de minutos
python preparar_datos.py         # ~1 minuto
python entrenar_baseline.py      # unos minutos (prueba 3 valores de C con 5-Fold)
python entrenar_categorias.py    # segundos
python entrenar.py               # la red: 20-30 min en CPU
python evaluar.py                # compara baseline, red y ensamble
```

Mientras corre `entrenar.py` es normal que el ventilador suene y la laptop se caliente: usa el
CPU al 100% unos minutos, igual que un juego. Mejor conectada a la corriente y con programas
pesados cerrados. Va imprimiendo cada época; si en 2 épocas seguidas no mejora, se detiene sola
(parada temprana) y se queda con la mejor.

Para probar frases:

```bash
python predecir.py --texto "eres tan negro como la noche"
python predecir.py --texto "qué onda parce, nos vemos" --explicar
python votar.py --texto "ese pelotudo no sabe nada"
```

`--explicar` quita una palabra a la vez y muestra cuáles pesaron más en la decisión de la red.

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
  (292 frases del equipo en 29 patrones, incluyendo frases no ofensivas con la misma estructura).
- **Jerga**: `lexicon/jerga_mexicana.csv` (México) y `lexicon/jerga_regional.csv` (99 términos de
  16 países). Se convierten en oraciones de entrenamiento, no en reglas: una palabra ambigua
  como "boludo" o "weón" genera un ejemplo insultante y uno amistoso, para que la red aprenda a
  decidir por el contexto.
- **No hay dataset mexicano abierto** (MEX-A3T y HOMO-MEX piden registro); México entra por el
  léxico.

---

## Parte 3 — Por qué una BiLSTM y no algo más simple

Una bolsa de palabras (el baseline TF-IDF) solo ve qué palabras hay, no en qué orden. "Eres tan
inteligente que..." y "eres tan feo que..." comparten casi todo. La BiLSTM lee la frase palabra por
palabra en ambos sentidos, así que puede usar el contexto. Sigue siendo una red sencilla:
3.6 millones de parámetros, entrenada desde cero en CPU.

---

## Parte 4 — Validación

- **5-Fold** en el baseline, para elegir el `C` de la Regresión Logística.
- **Bootstrap** (1,000 remuestreos) en `evaluar.py`, para dar intervalo de confianza a Accuracy y F1.
- **Parada temprana** y **umbral elegido en validación** para la red.
- **Prueba de sentido por grupos**: las frases de `prueba_sentido.tsv` son de plantillas y
  patrones que la red nunca vio en entrenamiento. Así se mide si entiende el sentido, no si
  memorizó la frase.

---

## Parte 5 — Resultados y limitaciones (decirlo tal cual en la exposición)

| | Baseline | Red BiLSTM | Ensamble |
|---|---|---|---|
| F1 en tuits reales | 0.606 | 0.625 | 0.627 |
| Acierto en ofensas sin groserías | 95.7% | 88.5% | 95.6% |
| Acierto en frases NO ofensivas que mencionan un grupo | 36.6% | **46.5%** | 31.4% |

- **Sesgo por mención de grupos**: la limitación principal. En los tuits de entrenamiento,
  palabras como "gays", "negros" o "indígenas" aparecen casi siempre en frases de odio, así que
  los modelos tienden a marcar como ofensiva cualquier frase que las mencione ("Respetemos a los
  trans"). Repetir ×5 las frases de contraste en el entrenamiento subió el acierto de la red en
  esas frases de 35% a 46.5%, pero no lo resuelve del todo.
- **Groserías que no ofenden a nadie** ("prefiero comer mierda a hacer eso"): caso límite
  conocido.
- **Categorías específicas del comité** (mujeres, LGBTI, política, discapacidad): tienen pocos
  ejemplos reales y a veces se encienden varias a la vez. No cambia el veredicto final (el comité
  cuenta como un solo voto), pero tomen ese detalle como aproximado.
- **El F1 de tuits (~0.62) es menor que el del Transformer de la versión anterior** (0.84), pero
  ese número estaba inflado por los datasets en inglés, que son mucho más fáciles. En español,
  el Transformer sacaba ~0.67.

---

## Problemas comunes

| Error | Solución |
|---|---|
| `Error descargando ...` / `Connection reset` | Corte de red con Hugging Face; vuelve a correr `descargar_datos.py` (o `--fuente <nombre>` para la que falló) |
| `No hay red entrenada en .../modelo_bilstm` | Corre `python entrenar.py` |
| `predecir.py` avisa que falta el baseline o los detectores | Corre `entrenar_baseline.py` y `entrenar_categorias.py` |
| `Falta data/crudos/<fuente>.csv` | Corre `descargar_datos.py` antes de `preparar_datos.py` |
