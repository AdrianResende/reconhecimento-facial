# -*- coding: utf-8 -*-
"""Núcleo do reconhecimento, usado pelo servidor web e pelo totem.

- GuiaCadastro: cadastro guiado do rosto (como o Face ID): olhar de frente
  e depois girar a cabeça em círculo, salvando uma foto por direção.
- treinar_modelo: treina o LBPH com as fotos de uma lista de pessoas.
- Reconhecedor: carrega o modelo e diz quem é o rosto de um frame.
- Decisor: só decide depois de vários frames seguidos com o mesmo resultado.
"""

import os
import json
import math
import time
import shutil
import statistics

import cv2
import numpy as np

from rosto import estimar_pose, recortar_alinhado

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")       # dataset/<id>/000.png
MODELO_PATH = os.path.join(BASE_DIR, "modelo_lbph.yml")
LABELS_PATH = os.path.join(BASE_DIR, "labels.json")   # {"versao", "pessoas"}

# LBPH: distância até o rosto cadastrado mais parecido. Quanto MENOR, mais
# parecido. Se estiver rejeitando a própria pessoa, suba aos poucos (55,
# 60...); se aceitar outras pessoas, desça (45, 40...).
LIMIAR_CONFIANCA = 50.0
# Quantos frames seguidos com o mesmo resultado para decidir. Evita que um
# único frame "sortudo" registre a pessoa errada.
FRAMES_PARA_CONFIRMAR = 10

# Cadastro guiado no estilo do Face ID: primeiro a pessoa olha de frente
# (essa pose vira a referência) e depois mexe a cabeça em círculo, duas
# vezes. O círculo é dividido em SETORES; cada setor guarda uma foto por
# volta quando o rosto aponta para aquela direção. Assim as fotos cobrem
# lados, cima, baixo e as diagonais. A inclinação para o ombro não precisa
# de etapa própria: recortar_alinhado já endireita o rosto pelos olhos.
SETORES = 20
ETAPAS = [
    {"id": "frente", "instrucao": "Olhe de frente para a câmera",
     "amostras": 10},
    {"id": "volta1", "instrucao": "Mova a cabeça devagar, desenhando um círculo",
     "amostras": SETORES},
    {"id": "volta2", "instrucao": "Mais uma volta, um pouco mais aberta",
     "amostras": SETORES},
]
NUM_AMOSTRAS = sum(e["amostras"] for e in ETAPAS)  # total de fotos do rosto

# Limites da pose (veja rosto.estimar_pose). Os giros são medidos em
# relação à pose de frente da própria pessoa (etapa 1).
# De frente: tolerante, porque a câmera pode estar um pouco de lado.
FRENTE_MAX_LADO = 0.35
FRENTE_MAX_INCLINACAO = 10    # graus
# Quanto o rosto precisa girar para contar no círculo: o nariz sai do
# centro LADO_MIN na horizontal ou VERTICAL_MIN na vertical (elipse).
LADO_MIN = 0.18
VERTICAL_MIN = 0.08
# Na segunda volta o giro precisa ser um pouco maior, para variar as fotos.
AMPLIACAO_VOLTA2 = 1.25
INTERVALO_AMOSTRAS = 0.12     # segundos entre fotos, para variar a pose


class GuiaCadastro:
    """Controla as etapas do cadastro e decide quando salvar uma foto."""

    def __init__(self):
        self.etapa = 0
        self.capturadas = 0        # fotos salvas no total
        self.na_frente = 0         # fotos de frente já salvas
        self.setores = [False] * SETORES   # setores preenchidos nesta volta
        self.setor = None          # setor para onde o rosto aponta agora
        self.lados_frente = []     # poses de frente, para a referência
        self.verticais_frente = []
        self.ref_lado = 0.0
        self.ref_vertical = 0.5
        self.ultima = 0.0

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
        return sum(self.setores)

    def direcao(self, pose):
        """Setor do círculo para onde o rosto aponta, ou None se de frente.

        O ângulo está nas coordenadas da imagem (x para a direita, y para
        baixo), então a tela pode desenhar o setor direto sobre o vídeo.
        """
        dx = (pose["lado"] - self.ref_lado) / LADO_MIN
        dy = (pose["vertical"] - self.ref_vertical) / VERTICAL_MIN
        minimo = AMPLIACAO_VOLTA2 if self.atual["id"] == "volta2" else 1.0
        if math.hypot(dx, dy) < minimo:
            return None
        angulo = math.atan2(dy, dx) % (2 * math.pi)
        return int(angulo / (2 * math.pi) * SETORES) % SETORES

    def processar(self, rosto):
        """Recebe o rosto do frame; retorna True se é para salvar a foto."""
        self.setor = None
        if self.concluido or rosto is None:
            return False
        pose = estimar_pose(rosto)

        if self.atual["id"] == "frente":
            if (abs(pose["lado"]) > FRENTE_MAX_LADO
                    or abs(pose["inclinacao"]) > FRENTE_MAX_INCLINACAO):
                return False
            if time.time() - self.ultima < INTERVALO_AMOSTRAS:
                return False
            self.lados_frente.append(pose["lado"])
            self.verticais_frente.append(pose["vertical"])
            self.na_frente += 1
            self._salvou()
            if self.na_frente >= ETAPAS[0]["amostras"]:
                self._proxima_etapa()
            return True

        self.setor = self.direcao(pose)
        if self.setor is None or self.setores[self.setor]:
            return False
        if time.time() - self.ultima < INTERVALO_AMOSTRAS:
            return False
        self.setores[self.setor] = True
        self._salvou()
        if all(self.setores):
            self._proxima_etapa()
        return True

    def _salvou(self):
        self.ultima = time.time()
        self.capturadas += 1

    def pular(self):
        """Pula a volta atual (se a pessoa não conseguir fazer o movimento)."""
        if not self.concluido and self.atual["id"] != "frente":
            self._proxima_etapa()

    def _proxima_etapa(self):
        if self.atual["id"] == "frente" and self.lados_frente:
            self.ref_lado = statistics.median(self.lados_frente)
            self.ref_vertical = statistics.median(self.verticais_frente)
        self.etapa += 1
        self.setores = [False] * SETORES
        self.setor = None

    def status(self):
        """Resumo para mostrar na tela."""
        circulo = not self.concluido and self.atual["id"] != "frente"
        return {
            "etapa": self.etapa,
            "instrucao": ("Pronto!" if self.concluido
                          else self.atual["instrucao"]),
            "na_etapa": self.na_etapa,
            "total_etapa": 0 if self.concluido else self.atual["amostras"],
            "capturadas": self.capturadas,
            "pode_pular": circulo,
            "circulo": circulo,
            "setores": self.setores if circulo else None,
            "setor": self.setor,
        }


# ---------------------------------------------------------------- treino

def ler_fotos(pasta):
    fotos = []
    if os.path.isdir(pasta):
        for arquivo in sorted(os.listdir(pasta)):
            img = cv2.imread(os.path.join(pasta, arquivo), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                fotos.append(img)
    return fotos


def treinar_modelo(pessoas, dataset_dir=DATASET_DIR, modelo_path=MODELO_PATH,
                   labels_path=LABELS_PATH):
    """Treina o LBPH com as fotos de dataset_dir/<id>/ de cada pessoa.

    pessoas: dict {id (int): nome}. O id da pessoa é o rótulo do LBPH.
    Sem nenhuma foto, apaga o modelo. Retorna quantas fotos foram usadas.
    """
    imagens, ids, nomes = [], [], {}
    for id_pessoa, nome in pessoas.items():
        fotos = ler_fotos(os.path.join(dataset_dir, str(id_pessoa)))
        if fotos:
            nomes[str(id_pessoa)] = nome
            imagens += fotos
            ids += [int(id_pessoa)] * len(fotos)

    if not imagens:
        for arq in (modelo_path, labels_path):
            if os.path.exists(arq):
                os.remove(arq)
        return 0

    reconhecedor = cv2.face.LBPHFaceRecognizer_create()
    reconhecedor.train(imagens, np.array(ids))
    # grava em arquivo temporário e troca: quem estiver lendo não pega
    # um modelo pela metade
    reconhecedor.write(modelo_path + ".tmp")
    os.replace(modelo_path + ".tmp", modelo_path)
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump({"versao": time.time(), "pessoas": nomes}, f,
                  ensure_ascii=False, indent=2)
    return len(imagens)


def salvar_fotos(pasta_final, fotos):
    """Troca as fotos de uma pessoa de uma vez (pasta temporária + rename)."""
    tmp = pasta_final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for i, foto in enumerate(fotos):
        cv2.imwrite(os.path.join(tmp, f"{i:03d}.png"), foto)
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
        lbph = cv2.face.LBPHFaceRecognizer_create()
        lbph.read(self.modelo_path)
        self.lbph = lbph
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
