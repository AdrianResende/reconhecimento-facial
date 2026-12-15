# -*- coding: utf-8 -*-
"""Núcleo do reconhecimento, usado pelo servidor web e pelo totem.

- GuiaCadastro: cadastro guiado do rosto (como o Face ID): olhar de frente
  girar a cabeça em círculo (uma foto por direção) e virar o rosto ~30°
  para cada lado.
- treinar_modelo: monta o LBPH com o modelo de cada pessoa (histogramas LBP,
  sem as fotos, que são apagadas depois da aprovação).
- Reconhecedor: carrega o modelo e diz quem é o rosto de um frame.
- Decisor: só decide depois de vários frames seguidos com o mesmo resultado.
"""

import io
import os
import json
import math
import time
import shutil
import statistics

import cv2
import numpy as np

import cripto
from rosto import estimar_pose, recortar_alinhado

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# tudo cifrado no disco (veja cripto.py). dataset/<id>/lbph.npz.enc é o
# modelo da pessoa; as fotos (000.png.enc...) só existem até a aprovação.
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELO_PATH = os.path.join(BASE_DIR, "modelo_lbph.yml.enc")
LABELS_PATH = os.path.join(BASE_DIR, "labels.json")   # {"versao", "pessoas"}

# LBPH: distância até o rosto cadastrado mais parecido. Quanto MENOR, mais
# parecido. Se estiver rejeitando a própria pessoa, suba aos poucos (55,
# 60...); se aceitar outras pessoas, desça (45, 40...).
LIMIAR_CONFIANCA = 55.0
# Quantos frames seguidos com o mesmo resultado para decidir. Evita que um
# único frame "sortudo" registre a pessoa errada.
FRAMES_PARA_CONFIRMAR = 10

# Cadastro guiado em 7 etapas: primeiro a pessoa olha de frente (essa pose
# vira a referência); depois vira o rosto para um lado e para o outro,
# levanta e abaixa o queixo e inclina a cabeça para cada ombro. Cada etapa
# guarda fotos só quando o rosto passa do limite daquele movimento, medido
# em relação à pose de frente da própria pessoa. Sem fotos viradas o LBPH
# deixa de reconhecer a pessoa quando ela gira o rosto.
ETAPAS = [
    {"id": "frente", "instrucao": "Olhe de frente para a câmera",
     "amostras": 10},
    {"id": "lado1", "instrucao": "Vire o rosto devagar para um lado",
     "amostras": 7},
    {"id": "lado2", "instrucao": "Agora vire para o outro lado",
     "amostras": 7},
    {"id": "cima", "instrucao": "Levante o queixo devagar",
     "amostras": 6},
    {"id": "baixo", "instrucao": "Agora abaixe o queixo",
     "amostras": 6},
    {"id": "ombro1", "instrucao": "Incline a cabeça para um ombro",
     "amostras": 7},
    {"id": "ombro2", "instrucao": "Agora incline para o outro ombro",
     "amostras": 7},
]
NUM_AMOSTRAS = sum(e["amostras"] for e in ETAPAS)  # total de fotos do rosto

# Limites da pose (veja rosto.estimar_pose), em relação à pose de frente.
# De frente: tolerante, porque a câmera pode estar um pouco de lado.
FRENTE_MAX_LADO = 0.35
FRENTE_MAX_INCLINACAO = 10    # graus
# Abaixo destes valores o rosto ainda conta como "de frente" (só para a dica).
LADO_MIN = 0.18
VERTICAL_MIN = 0.08
# Quanto o rosto precisa se mover em cada etapa para a foto valer.
# ATENÇÃO: VERTICAL_GIRO e INCLINACAO_OMBRO são valores iniciais, ainda
# não calibrados com pessoas.
LADO_GIRO = 0.34              # nariz ~30° fora do centro
VERTICAL_GIRO = 0.12          # nariz sobe/desce entre olhos e boca
INCLINACAO_OMBRO = 15         # graus de inclinação para o ombro
INTERVALO_AMOSTRAS = 0.12     # segundos entre fotos, para variar a pose

# Para cada etapa de movimento: o que medir, o limite e se a pessoa escolhe
# o sentido (lado e ombro) ou se ele é fixo (cima = +1, baixo = +1 na medida
# já orientada). "par" liga a 2ª etapa à 1ª, para exigir o sentido oposto.
MOVIMENTOS = {
    "lado1":  {"medida": "lado", "limite": LADO_GIRO, "minimo": LADO_MIN},
    "lado2":  {"medida": "lado", "limite": LADO_GIRO, "minimo": LADO_MIN,
               "par": "lado1"},
    "cima":   {"medida": "cima", "limite": VERTICAL_GIRO,
               "minimo": VERTICAL_MIN},
    "baixo":  {"medida": "baixo", "limite": VERTICAL_GIRO,
               "minimo": VERTICAL_MIN},
    "ombro1": {"medida": "ombro", "limite": INCLINACAO_OMBRO,
               "minimo": FRENTE_MAX_INCLINACAO},
    "ombro2": {"medida": "ombro", "limite": INCLINACAO_OMBRO,
               "minimo": FRENTE_MAX_INCLINACAO, "par": "ombro1"},
}
TIPO_ETAPA = {"frente": "frente", "lado1": "lado", "lado2": "lado",
              "cima": "vertical", "baixo": "vertical",
              "ombro1": "ombro", "ombro2": "ombro"}


class GuiaCadastro:
    """Controla as etapas do cadastro e decide quando salvar uma foto."""

    def __init__(self):
        self.etapa = 0
        self.capturadas = 0        # fotos salvas no total
        self.na_frente = 0         # fotos de frente já salvas
        self.na_mov = 0            # fotos salvas na etapa de movimento atual
        self.lados_frente = []     # poses de frente, para a referência
        self.verticais_frente = []
        self.inclinacoes_frente = []
        self.ref_lado = 0.0
        self.ref_vertical = 0.5
        self.ref_inclinacao = 0.0
        self.ultima = 0.0
        self.sinais = {}           # sentido (+1/-1) escolhido em lado1/ombro1
        self.dica = None           # orientação extra para a tela

    @property
    def concluido(self):
        return self.etapa >= len(ETAPAS)

    @property
    def atual(self):
        return None if self.concluido else ETAPAS[self.etapa]

    @property
    def na_etapa(self):
        if self.concluido:
            return 0
        if self.atual["id"] == "frente":
            return self.na_frente
        return self.na_mov

    def _medida(self, pose, tipo):
        if tipo == "lado":
            return pose["lado"] - self.ref_lado
        if tipo == "cima":     # vertical diminui ao levantar o queixo
            return self.ref_vertical - pose["vertical"]
        if tipo == "baixo":
            return pose["vertical"] - self.ref_vertical
        return pose["inclinacao"] - self.ref_inclinacao   # ombro

    def processar(self, rosto):
        """Recebe o rosto do frame; retorna True se é para salvar a foto."""
        self.dica = None
        if self.concluido or rosto is None:
            return False
        pose = estimar_pose(rosto)

        if self.atual["id"] != "frente":
            return self._processar_movimento(pose)

        if (abs(pose["lado"]) > FRENTE_MAX_LADO
                or abs(pose["inclinacao"]) > FRENTE_MAX_INCLINACAO):
            return False
        if time.time() - self.ultima < INTERVALO_AMOSTRAS:
            return False
        self.lados_frente.append(pose["lado"])
        self.verticais_frente.append(pose["vertical"])
        self.inclinacoes_frente.append(pose["inclinacao"])
        self.na_frente += 1
        self._salvou()
        if self.na_frente >= ETAPAS[0]["amostras"]:
            self._proxima_etapa()
        return True

    def _processar_movimento(self, pose):
        """Etapas 2 a 7: salva fotos enquanto o rosto passa do limite do
        movimento pedido. Em lado e ombro a pessoa escolhe o primeiro
        sentido; a etapa seguinte exige o sentido oposto."""
        etapa = self.atual["id"]
        mov = MOVIMENTOS[etapa]
        valor = self._medida(pose, mov["medida"])
        dois_sentidos = mov["medida"] in ("lado", "ombro")
        if dois_sentidos:
            sinal = 1 if valor > 0 else -1
            par = mov.get("par")
            if par and sinal == self.sinais.get(par):
                self.dica = ("Agora para o outro lado" if mov["medida"] == "lado"
                             else "Agora para o outro ombro")
                return False
            if not par and self.sinais.get(etapa) not in (None, sinal):
                self.dica = "Continue para o mesmo lado"
                return False
            valor = abs(valor)
        if valor < mov["limite"]:
            self.dica = "Um pouco mais" if valor > mov["minimo"] else None
            return False
        if time.time() - self.ultima < INTERVALO_AMOSTRAS:
            return False
        if dois_sentidos and "par" not in mov:
            self.sinais[etapa] = sinal
        self.na_mov += 1
        self._salvou()
        if self.na_mov >= self.atual["amostras"]:
            self._proxima_etapa()
        return True

    def _salvou(self):
        self.ultima = time.time()
        self.capturadas += 1

    def pular(self):
        """Pula a etapa atual (se a pessoa não conseguir fazer o movimento)."""
        if not self.concluido and self.atual["id"] != "frente":
            self._proxima_etapa()

    def _proxima_etapa(self):
        if self.atual["id"] == "frente" and self.lados_frente:
            self.ref_lado = statistics.median(self.lados_frente)
            self.ref_vertical = statistics.median(self.verticais_frente)
            self.ref_inclinacao = statistics.median(self.inclinacoes_frente)
        self.etapa += 1
        self.na_mov = 0

    def status(self):
        """Resumo para mostrar na tela."""
        tipo = None if self.concluido else TIPO_ETAPA[self.atual["id"]]
        return {
            "etapa": self.etapa,
            "tipo": tipo,
            "dica": self.dica,
            "instrucao": ("Pronto!" if self.concluido
                          else self.atual["instrucao"]),
            "na_etapa": self.na_etapa,
            "total_etapa": 0 if self.concluido else self.atual["amostras"],
            "capturadas": self.capturadas,
            "pode_pular": tipo not in (None, "frente"),
            "circulo": False,
            "setores": None,
            "setor": None,
        }


# ---------------------------------------------------------------- treino

def ler_fotos(pasta):
    fotos = []
    if os.path.isdir(pasta):
        for arquivo in sorted(os.listdir(pasta)):
            if not arquivo.endswith(".png" + cripto.EXTENSAO):
                continue
            img = cv2.imdecode(
                np.frombuffer(ler_foto(os.path.join(pasta, arquivo)), np.uint8),
                cv2.IMREAD_GRAYSCALE)
            if img is not None:
                fotos.append(img)
    return fotos


def ler_foto(caminho):
    """Bytes do PNG, decifrados em memória."""
    return cripto.ler(caminho)


def caminho_foto(pasta, n):
    return os.path.join(pasta, f"{n:03d}.png{cripto.EXTENSAO}")


def lbph_para_bytes(lbph):
    """Modelo em YAML, sem passar por arquivo (write() só grava em disco)."""
    fs = cv2.FileStorage(".yml", cv2.FILE_STORAGE_WRITE
                         | cv2.FILE_STORAGE_MEMORY)
    cv2.Algorithm.write(lbph, fs)
    return fs.releaseAndGetString().encode("utf-8")


def lbph_de_bytes(dados):
    fs = cv2.FileStorage(dados.decode("utf-8"), cv2.FILE_STORAGE_READ
                         | cv2.FILE_STORAGE_MEMORY)
    lbph = cv2.face.LBPHFaceRecognizer_create()
    # write() em arquivo põe tudo dentro de opencv_lbphfaces; em memória, não
    no = fs.getNode("opencv_lbphfaces")
    cv2.Algorithm.read(lbph, fs.root() if no.empty() else no)
    if not lbph.getHistograms():
        raise RuntimeError("Modelo LBPH vazio ou inválido.")
    fs.release()
    return lbph


# ---------------------------------------------------------------- modelo por pessoa
#
# Depois do cadastro aprovado, as fotos são apagadas e fica só o "modelo da
# pessoa": os histogramas LBP de cada foto (o que o LBPH guarda e compara),
# sem a imagem. Como o LBPH calcula o histograma de cada foto sozinha, juntar
# os modelos das pessoas dá exatamente o mesmo modelo que treinar com todas
# as fotos. Para apagar alguém basta tirar o modelo dela e juntar de novo.

MODELO_PESSOA = "lbph.npz" + cripto.EXTENSAO
PARAMETROS_LBPH = {"radius": 1, "neighbors": 8, "grid_x": 8, "grid_y": 8}


def novo_lbph():
    return cv2.face.LBPHFaceRecognizer_create(**PARAMETROS_LBPH)


def histogramas_das_fotos(fotos):
    """Matriz (fotos x 16384) com o histograma LBP de cada foto."""
    lbph = novo_lbph()
    lbph.train(fotos, np.zeros(len(fotos), np.int32))
    return np.vstack([h.reshape(1, -1) for h in lbph.getHistograms()]
                     ).astype(np.float32)


def caminho_modelo_pessoa(pasta):
    return os.path.join(pasta, MODELO_PESSOA)


def gravar_modelo_pessoa(pasta, histogramas):
    buf = io.BytesIO()
    np.savez_compressed(buf, histogramas=histogramas,
                        parametros=json.dumps(PARAMETROS_LBPH))
    cripto.gravar(caminho_modelo_pessoa(pasta), buf.getvalue())


def ler_modelo_pessoa(pasta):
    """Histogramas da pessoa, ou None se ela ainda não tem modelo."""
    caminho = caminho_modelo_pessoa(pasta)
    if not os.path.exists(caminho):
        return None
    with np.load(io.BytesIO(cripto.ler(caminho))) as z:
        if json.loads(str(z["parametros"])) != PARAMETROS_LBPH:
            return None    # feito com outros parâmetros: refazer
        return z["histogramas"]


def criar_modelo_pessoa(pasta):
    """Cria o modelo da pessoa a partir das fotos da pasta (se houver)."""
    fotos = ler_fotos(pasta)
    if not fotos:
        return None
    hist = histogramas_das_fotos(fotos)
    gravar_modelo_pessoa(pasta, hist)
    return hist


def apagar_fotos(pasta):
    """Apaga as fotos e deixa só o modelo da pessoa. Recusa se o modelo não
    existir, para não perder a biometria por engano."""
    if ler_modelo_pessoa(pasta) is None:
        raise RuntimeError(f"Sem modelo da pessoa em {pasta}; fotos mantidas.")
    n = 0
    for arquivo in os.listdir(pasta):
        if arquivo.endswith(".png" + cripto.EXTENSAO):
            os.remove(os.path.join(pasta, arquivo))
            n += 1
    return n


def tem_fotos(pasta):
    return os.path.isdir(pasta) and any(
        a.endswith(".png" + cripto.EXTENSAO) for a in os.listdir(pasta))


def lbph_yaml(histogramas, rotulos):
    """Modelo LBPH (em YAML, como o write() do OpenCV) a partir dos
    histogramas e dos rótulos, sem precisar das fotos."""
    fs = cv2.FileStorage(".yml", cv2.FILE_STORAGE_WRITE
                         | cv2.FILE_STORAGE_MEMORY)
    fs.write("threshold", float(np.finfo(np.float64).max))
    for nome, valor in PARAMETROS_LBPH.items():
        fs.write(nome, valor)
    fs.startWriteStruct("histograms", cv2.FileNode_SEQ)
    for h in histogramas:
        fs.write("", np.asarray(h, np.float32).reshape(1, -1))
    fs.endWriteStruct()
    fs.write("labels", np.asarray(rotulos, np.int32).reshape(-1, 1))
    fs.startWriteStruct("labelsInfo", cv2.FileNode_SEQ)
    fs.endWriteStruct()
    return fs.releaseAndGetString().encode("utf-8")


def histogramas_da_base(pessoas, dataset_dir=DATASET_DIR):
    """(histogramas, rótulos, nomes) de quem tem modelo ou fotos. Quem ainda
    só tem fotos ganha o modelo agora."""
    hists, rotulos, nomes = [], [], {}
    for id_pessoa, nome in pessoas.items():
        pasta = os.path.join(dataset_dir, str(id_pessoa))
        h = ler_modelo_pessoa(pasta)
        if h is None:
            h = criar_modelo_pessoa(pasta)
        if h is not None and len(h):
            nomes[str(id_pessoa)] = nome
            hists.append(h)
            rotulos += [int(id_pessoa)] * len(h)
    return hists, rotulos, nomes


def treinar_modelo(pessoas, dataset_dir=DATASET_DIR, modelo_path=MODELO_PATH,
                   labels_path=LABELS_PATH):
    """Monta o modelo LBPH com os modelos das pessoas (dataset_dir/<id>/).

    pessoas: dict {id (int): nome}. O id da pessoa é o rótulo do LBPH.
    Sem ninguém, apaga o modelo. Retorna quantos histogramas foram usados.
    """
    hists, rotulos, nomes = histogramas_da_base(pessoas, dataset_dir)
    if not hists:
        for arq in (modelo_path, labels_path):
            if os.path.exists(arq):
                os.remove(arq)
        return 0

    cripto.gravar(modelo_path, lbph_yaml(np.vstack(hists), rotulos))
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump({"versao": time.time(), "pessoas": nomes}, f,
                  ensure_ascii=False, indent=2)
    return len(rotulos)


def salvar_fotos(pasta_final, fotos):
    """Troca as fotos de uma pessoa de uma vez (pasta temporária + rename)."""
    tmp = pasta_final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for i, foto in enumerate(fotos):
        ok, png = cv2.imencode(".png", foto)
        if not ok:
            raise RuntimeError("Não foi possível codificar a foto do rosto.")
        cripto.gravar(caminho_foto(tmp, i), png.tobytes())
    shutil.rmtree(pasta_final, ignore_errors=True)
    os.replace(tmp, pasta_final)


# ---------------------------------------------------------------- reconhecimento

class Reconhecedor:
    """Modelo LBPH carregado + nomes. Recarrega se o modelo for retreinado."""

    def __init__(self, modelo_path=MODELO_PATH, labels_path=LABELS_PATH):
        self.modelo_path = modelo_path
        self.labels_path = labels_path
        self.versao = None
        self.lbph = None
        self.nomes = {}
        self.recarregar_se_mudou()

    @property
    def pronto(self):
        return self.lbph is not None

    def recarregar_se_mudou(self):
        """Lê o modelo de novo se ele foi retreinado. Retorna True se leu."""
        if not (os.path.exists(self.modelo_path)
                and os.path.exists(self.labels_path)):
            self.lbph, self.nomes, self.versao = None, {}, None
            return False
        with open(self.labels_path, encoding="utf-8") as f:
            labels = json.load(f)
        if labels["versao"] == self.versao:
            return False
        self.lbph = lbph_de_bytes(cripto.ler(self.modelo_path))
        self.nomes = {int(k): v for k, v in labels["pessoas"].items()}
        self.versao = labels["versao"]
        return True

    def identificar(self, frame_bgr, rosto):
        """Retorna (id ou None se desconhecido, distância)."""
        cinza = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        id_pessoa, distancia = self.lbph.predict(recortar_alinhado(cinza, rosto))
        if distancia <= LIMIAR_CONFIANCA and id_pessoa in self.nomes:
            return id_pessoa, distancia
        return None, distancia


class Decisor:
    """Junta frames seguidos e decide quando há FRAMES_PARA_CONFIRMAR iguais.

    adicionar() retorna None enquanto verifica, ou ao decidir:
    ("reconhecido", id, distância média) / ("desconhecido", None, média).
    """

    def __init__(self, frames=FRAMES_PARA_CONFIRMAR):
        self.frames = frames
        self.zerar()

    def zerar(self):
        self.chave = None
        self.distancias = []

    @property
    def progresso(self):
        return len(self.distancias)

    def adicionar(self, id_pessoa, distancia):
        chave = -1 if id_pessoa is None else id_pessoa
        if chave != self.chave:
            self.chave, self.distancias = chave, []
        self.distancias.append(distancia)
        if len(self.distancias) < self.frames:
            return None
        media = round(sum(self.distancias) / len(self.distancias), 1)
        self.zerar()
        if chave == -1:
            return ("desconhecido", None, media)
        return ("reconhecido", chave, media)
