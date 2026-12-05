"""
Ensamble por votación: 3 "votantes" independientes deciden si una frase es
ofensiva, en vez de confiar en un solo modelo:

1. Baseline (TF-IDF + Regresión Logística, entrenar_baseline.py): ve palabras sueltas.
2. Red CNN-1D (entrenar.py): reconoce patrones de varias palabras seguidas
   y, con fastText, palabras parecidas a las que vio.
3. Comité de categorías (entrenar_categorias.py): vota ofensivo si CUALQUIER
   detector (racismo, clasismo, insulto personal...) se activa; cuenta como
   UN solo voto, para no sesgar la votación por tener varios detectores.

Ofensivo si al menos config.VOTOS_MINIMOS_OFENSIVO de los 3 votan ofensivo.

    python votar.py --texto "eres un idiota"
"""

import argparse

import joblib

import config
import predecir
import red

_baseline = None
_detectores = None


def _cargar_baseline():
    global _baseline
    if _baseline is None and config.RUTA_BASELINE.exists():
        _baseline = joblib.load(config.RUTA_BASELINE)
    return _baseline


def _cargar_detectores():
    global _detectores
    if _detectores is None and config.RUTA_DETECTORES_CATEGORIA.exists():
        _detectores = joblib.load(config.RUTA_DETECTORES_CATEGORIA)
    return _detectores


def componentes_disponibles():
    return {
        "baseline": _cargar_baseline() is not None,
        "red": red.existe_modelo(),
        "categorias": bool(_cargar_detectores()),
    }


def votar_texto(texto):
    """(etiqueta_final, detalle) -- detalle trae la probabilidad de cada
    votante y qué categorías se activaron, para explicar la decisión."""
    prob_baseline = _cargar_baseline().predict_proba([texto])[0][1]
    prob_red = predecir.probabilidad_ofensivo(texto)
    probs_categoria = {nombre: m.predict_proba([texto])[0][1] for nombre, m in _cargar_detectores().items()}
    categorias_activas = [n for n, p in probs_categoria.items() if p >= config.UMBRAL_CATEGORIA]

    votos = {
        "baseline": prob_baseline >= 0.5,
        "red": prob_red >= predecir.umbral_red(),
        "comite_categorias": bool(categorias_activas),
    }
    total = sum(votos.values())
    etiqueta = config.ETIQUETAS[int(total >= config.VOTOS_MINIMOS_OFENSIVO)]
    return etiqueta, {"prob_baseline": prob_baseline, "prob_red": prob_red,
                      "categorias_activas": categorias_activas, "votos": votos, "total_votos": total}


def imprimir_votacion(texto):
    etiqueta, d = votar_texto(texto)
    nombre = lambda voto: "ofensivo" if voto else "no_ofensivo"  # noqa: E731
    print(f"{etiqueta}  ({d['total_votos']}/3 votos del ensamble)")
    print(f"  baseline:          {nombre(d['votos']['baseline'])} (prob={d['prob_baseline']:.1%})")
    print(f"  red CNN:           {nombre(d['votos']['red'])} (prob={d['prob_red']:.1%})")
    print(f"  comité categorías: {nombre(d['votos']['comite_categorias'])} "
          f"(categorías activas: {', '.join(d['categorias_activas']) or 'ninguna'})")


def main():
    parser = argparse.ArgumentParser(description="Clasifica una frase con el ensamble por votación.")
    parser.add_argument("--texto", required=True)
    args = parser.parse_args()

    faltantes = [n for n, ok in componentes_disponibles().items() if not ok]
    if faltantes:
        raise SystemExit(f"Faltan estos componentes para votar: {faltantes}. "
                         f"Corre entrenar_baseline.py / entrenar.py / entrenar_categorias.py según falte.")
    imprimir_votacion(args.texto)


if __name__ == "__main__":
    main()
