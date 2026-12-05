"""
Clasifica una frase como ofensiva o no ofensiva con la red CNN, el modelo
principal. Con --ensamble usa además la votación de votar.py (baseline + red
+ comité de categorías), que dice qué categorías se activaron.

Por qué la red sola es la principal: en prueba_sentido.tsv acierta el 66%
de las frases NO ofensivas que mencionan un grupo ("mi compañera es
indígena..."), y el ensamble solo el 35% -- el baseline y el comité marcan
"ofensivo" casi siempre y le ganan la votación 2 a 1.

    python predecir.py --texto "esta frase es una prueba"
    python predecir.py --texto "esta frase es una prueba" --ensamble

Con --explicar, quita una palabra a la vez y mide cuánto cae la probabilidad
de "ofensivo" según la red al quitarla (leave-one-out): las palabras con
mayor caída son las que más pesaron en la decisión.
"""

import argparse

import config
import red

_cargado = None


def _red():
    global _cargado
    if _cargado is None:
        _cargado = red.cargar()
    return _cargado


def probabilidad_ofensivo(texto):
    modelo, vocabulario, _ = _red()
    return red.probabilidades(modelo, vocabulario, [texto])[0]


def umbral_red():
    return _red()[2]


def clasificar(texto):
    prob = probabilidad_ofensivo(texto)
    return config.ETIQUETAS[int(prob >= umbral_red())], prob


def explicar(texto):
    palabras = texto.split()
    prob_completa = probabilidad_ofensivo(texto)
    aportes = []
    for i in range(len(palabras)):
        sin_palabra = " ".join(palabras[:i] + palabras[i + 1:])
        if sin_palabra:
            aportes.append((palabras[i], prob_completa - probabilidad_ofensivo(sin_palabra)))
    return sorted(aportes, key=lambda par: par[1], reverse=True)


def main():
    parser = argparse.ArgumentParser(description="Clasifica una frase como ofensiva o no ofensiva.")
    parser.add_argument("--texto", required=True)
    parser.add_argument("--ensamble", action="store_true",
                        help="Usa la votación baseline + red + comité de categorías (votar.py).")
    parser.add_argument("--explicar", action="store_true",
                        help="Muestra qué palabras pesaron más en la decisión de la red (leave-one-out).")
    args = parser.parse_args()

    if args.ensamble:
        import votar
        faltantes = [n for n, ok in votar.componentes_disponibles().items() if not ok]
        if faltantes:
            raise SystemExit(f"Faltan componentes del ensamble: {faltantes}. "
                             f"Corre entrenar_baseline.py / entrenar_categorias.py según falte.")
        votar.imprimir_votacion(args.texto)
    else:
        etiqueta, prob = clasificar(args.texto)
        print(f"{etiqueta}  (probabilidad de ofensivo según la red: {prob:.1%}, umbral {umbral_red():.2f})")

    if args.explicar:
        print("\nPalabras que más empujan hacia 'ofensivo' según la red:")
        for palabra, aporte in explicar(args.texto)[:5]:
            print(f"  {palabra!r}: {aporte:+.1%}")


if __name__ == "__main__":
    main()
