"""
Clasifica una frase como ofensiva o no ofensiva.

Si están entrenados el baseline, la red BiLSTM y los detectores de categoría,
usa el ensamble por votación de votar.py. Si falta el baseline o los
detectores, usa solo la red (y avisa).

    python predecir.py --texto "esta frase es una prueba"
    python predecir.py --texto "esta frase es una prueba" --sin-ensamble   # solo la red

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
    parser.add_argument("--sin-ensamble", action="store_true", help="Usa solo la red BiLSTM.")
    parser.add_argument("--explicar", action="store_true",
                        help="Muestra qué palabras pesaron más en la decisión de la red (leave-one-out).")
    args = parser.parse_args()

    usar_ensamble = False
    if not args.sin_ensamble:
        import votar
        usar_ensamble = all(votar.componentes_disponibles().values())
        if not usar_ensamble:
            print("Aviso: falta el baseline o los detectores de categoría -- usando solo la red. "
                  "Corre entrenar_baseline.py y entrenar_categorias.py para activar el ensamble.")

    if usar_ensamble:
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
