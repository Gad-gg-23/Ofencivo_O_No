"""
La red principal: Embedding + BiLSTM, más todo lo que necesita para leer
texto (tokenizador y vocabulario) y para guardarse/cargarse. Lo usan
entrenar.py, evaluar.py, predecir.py y votar.py.

Arquitectura (sencilla a propósito):

    frase -> tokens -> índices -> Embedding (cada palabra = vector de 128)
          -> BiLSTM (lee la frase en orden, de izquierda a derecha y al revés)
          -> max-pooling + promedio sobre las palabras
          -> Dense(64) + ReLU -> Dense(1) -> sigmoide = P(ofensivo)

La BiLSTM es lo que le permite ir más allá de las palabras sueltas: "eres tan
inteligente que..." y "eres tan feo que..." comparten casi todo, y lo que
cambia el sentido es el orden y el contexto, que una bolsa de palabras no ve.
"""

import json
import re
import unicodedata
from collections import Counter

import torch
import torch.nn as nn

import config

PAD, UNK = "<pad>", "<unk>"

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENCION = re.compile(r"@\w+")
_REPETIDAS = re.compile(r"(\w)\1{2,}")
_TOKEN = re.compile(r"\w+|[^\w\s]")


def tokenizar(texto):
    """Minúsculas, URLs y menciones a un token fijo, y letras repetidas de más
    recortadas ("pendejooo" -> "pendejoo") para que las variantes alargadas
    caigan en la misma palabra."""
    texto = unicodedata.normalize("NFC", str(texto)).lower()
    texto = _URL.sub(" <url> ", texto)
    texto = _MENCION.sub(" <usuario> ", texto)
    texto = _REPETIDAS.sub(r"\1\1", texto)
    tokens = []
    for parte in texto.split():
        tokens.extend([parte] if parte in ("<url>", "<usuario>") else _TOKEN.findall(parte))
    return tokens[:config.MAX_TOKENS]


def construir_vocabulario(textos):
    conteo = Counter(token for texto in textos for token in tokenizar(texto))
    palabras = [p for p, n in conteo.most_common(config.TAMANO_VOCABULARIO) if n >= config.FRECUENCIA_MINIMA]
    return {palabra: i for i, palabra in enumerate([PAD, UNK] + palabras)}


def codificar(textos, vocabulario):
    """Lista de textos -> (tensor de índices con relleno, tensor de longitudes)."""
    unk = vocabulario[UNK]
    secuencias = [[vocabulario.get(t, unk) for t in tokenizar(texto)] or [unk] for texto in textos]
    largo = max(len(s) for s in secuencias)
    indices = torch.zeros(len(secuencias), largo, dtype=torch.long)
    for i, s in enumerate(secuencias):
        indices[i, :len(s)] = torch.tensor(s)
    return indices, torch.tensor([len(s) for s in secuencias])


class RedBiLSTM(nn.Module):
    def __init__(self, tamano_vocabulario):
        super().__init__()
        self.embedding = nn.Embedding(tamano_vocabulario, config.DIM_EMBEDDING, padding_idx=0)
        self.lstm = nn.LSTM(config.DIM_EMBEDDING, config.DIM_OCULTA, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(config.DROPOUT)
        self.densa = nn.Linear(4 * config.DIM_OCULTA, 64)
        self.salida = nn.Linear(64, 1)

    def forward(self, indices, longitudes):
        x = self.dropout(self.embedding(indices))
        empaquetado = nn.utils.rnn.pack_padded_sequence(x, longitudes.cpu(), batch_first=True, enforce_sorted=False)
        salida, _ = self.lstm(empaquetado)
        salida, _ = nn.utils.rnn.pad_packed_sequence(salida, batch_first=True)

        # Max y promedio solo sobre las palabras reales, no sobre el relleno.
        mascara = (torch.arange(salida.size(1))[None, :] < longitudes[:, None]).unsqueeze(-1)
        maximo = salida.masked_fill(~mascara, -1e4).max(dim=1).values
        promedio = (salida * mascara).sum(dim=1) / longitudes[:, None]

        oculta = torch.relu(self.densa(self.dropout(torch.cat([maximo, promedio], dim=1))))
        return self.salida(self.dropout(oculta)).squeeze(-1)


def guardar(modelo, vocabulario, umbral):
    config.RUTA_MODELO_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(modelo.state_dict(), config.RUTA_MODELO_DIR / "modelo.pt")
    (config.RUTA_MODELO_DIR / "vocabulario.json").write_text(json.dumps(vocabulario, ensure_ascii=False), encoding="utf-8")
    (config.RUTA_MODELO_DIR / "umbral.json").write_text(json.dumps({"umbral": umbral}), encoding="utf-8")


def existe_modelo():
    return (config.RUTA_MODELO_DIR / "modelo.pt").exists()


def cargar():
    """(modelo en modo evaluación, vocabulario, umbral de decisión)."""
    if not existe_modelo():
        raise SystemExit(f"No hay red entrenada en {config.RUTA_MODELO_DIR}. Corre primero: python entrenar.py")
    vocabulario = json.loads((config.RUTA_MODELO_DIR / "vocabulario.json").read_text(encoding="utf-8"))
    umbral = json.loads((config.RUTA_MODELO_DIR / "umbral.json").read_text(encoding="utf-8"))["umbral"]
    modelo = RedBiLSTM(len(vocabulario))
    modelo.load_state_dict(torch.load(config.RUTA_MODELO_DIR / "modelo.pt", map_location="cpu"))
    modelo.eval()
    return modelo, vocabulario, umbral


@torch.inference_mode()
def probabilidades(modelo, vocabulario, textos, tamano_lote=256):
    probs = []
    for i in range(0, len(textos), tamano_lote):
        indices, longitudes = codificar(textos[i:i + tamano_lote], vocabulario)
        probs.extend(torch.sigmoid(modelo(indices, longitudes)).tolist())
    return probs
