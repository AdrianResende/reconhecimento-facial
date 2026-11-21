# -*- coding: utf-8 -*-
"""Detecção do rosto com pose e alinhamento (YuNet, do OpenCV).

O classificador de Haar usado antes só encontra rostos de frente: com a
cabeça um pouco virada ou inclinada o rosto sumia e a pessoa não era
reconhecida. O YuNet é uma rede neural pequena que vem no OpenCV (>= 4.8),
detecta rostos virados/inclinados e devolve 5 pontos do rosto (olhos, ponta
do nariz e cantos da boca). Com esses pontos:

- o rosto é ALINHADO antes do reconhecimento (girado até os olhos ficarem
  na horizontal), então inclinar a cabeça deixa de atrapalhar o LBPH;
- dá para estimar a POSE (virado para o lado, para cima/baixo, inclinado),
  usada no cadastro guiado para pedir que a pessoa gire o rosto.
"""

import math
import os
import urllib.request

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELO_NOME = "face_detection_yunet_2023mar.onnx"
MODELO_LOCAL = os.path.join(BASE_DIR, MODELO_NOME)
MODELO_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/" + MODELO_NOME
)

TAMANHO_ROSTO = (200, 200)  # tamanho padronizado das imagens de rosto
TAMANHO_MINIMO = 80         # rostos menores (em pixels) são ignorados
SCORE_MINIMO = 0.8          # confiança mínima da detecção


def carregar_detector():
    """Retorna o detector YuNet, baixando o modelo na primeira execução."""
    if not os.path.exists(MODELO_LOCAL):
        print("Baixando detector de rosto (YuNet)...")
        urllib.request.urlretrieve(MODELO_URL, MODELO_LOCAL)
    try:
        return cv2.FaceDetectorYN.create(MODELO_LOCAL, "", (320, 320),
                                         SCORE_MINIMO, 0.3, 5000)
    except cv2.error as e:
        raise RuntimeError(
            f"Não foi possível carregar o detector de rosto ({MODELO_LOCAL}). "
            "Apague o arquivo e rode de novo para baixá-lo novamente."
        ) from e


def detectar_rosto(detector, frame_bgr):
    """Retorna o maior rosto do frame ou None.

    O rosto é um dict com "caixa" (x, y, w, h) e "pontos" (5 x 2: olho
    direito, olho esquerdo, nariz, canto direito e canto esquerdo da boca).
    """
    altura, largura = frame_bgr.shape[:2]
    detector.setInputSize((largura, altura))
    _, rostos = detector.detect(frame_bgr)
    if rostos is None:
        return None
    rostos = [r for r in rostos if min(r[2], r[3]) >= TAMANHO_MINIMO]
    if not rostos:
        return None
    # pega o maior rosto (mais próximo da câmera)
    r = max(rostos, key=lambda r: r[2] * r[3])
    x, y, w, h = (int(round(v)) for v in r[:4])
    return {"caixa": (x, y, w, h),
            "pontos": np.array(r[4:14], np.float32).reshape(5, 2)}


def angulo_inclinacao(pontos):
    """Ângulo (graus) da linha entre os olhos; 0 = cabeça reta."""
    (x1, y1), (x2, y2) = pontos[0], pontos[1]
    return math.degrees(math.atan2(y2 - y1, x2 - x1))


def estimar_pose(rosto):
    """Estima a pose a partir dos 5 pontos.

    Retorna dict com:
    - inclinacao: graus (cabeça tombada para um ombro);
    - lado: posição do nariz entre os olhos, relativa à distância entre
      eles (~0 de frente; positivo/negativo virado para um lado/outro);
    - vertical: altura do nariz entre a linha dos olhos (0) e a da boca (1);
      diminui ao levantar o queixo e aumenta ao abaixar.
    """
    pontos = rosto["pontos"]
    inclinacao = angulo_inclinacao(pontos)
    # desfaz a inclinação para medir lado/vertical com a cabeça "reta"
    centro = pontos[:2].mean(axis=0)
    a = math.radians(-inclinacao)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    p = (pontos - centro) @ rot.T
    olhos = p[:2].mean(axis=0)
    boca = p[3:5].mean(axis=0)
    dist_olhos = max(abs(p[1, 0] - p[0, 0]), 1.0)
    altura = max(boca[1] - olhos[1], 1.0)
    return {
        "inclinacao": inclinacao,
        "lado": float((p[2, 0] - olhos[0]) / dist_olhos),
        "vertical": float((p[2, 1] - olhos[1]) / altura),
    }


def recortar_alinhado(frame_cinza, rosto):
    """Recorta o rosto já alinhado (olhos na horizontal), 200 x 200 e
    com o histograma equalizado.

    Deve ser usado igualmente no cadastro e no reconhecimento.
    """
    x, y, w, h = rosto["caixa"]
    lado = max(w, h)
    cx, cy = x + w / 2, y + h / 2
    escala = TAMANHO_ROSTO[0] / lado
    # gira em torno do centro do rosto e já leva o centro para o meio da saída
    m = cv2.getRotationMatrix2D((cx, cy), angulo_inclinacao(rosto["pontos"]),
                                escala)
    m[0, 2] += TAMANHO_ROSTO[0] / 2 - cx
    m[1, 2] += TAMANHO_ROSTO[1] / 2 - cy
    recorte = cv2.warpAffine(frame_cinza, m, TAMANHO_ROSTO,
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    return cv2.equalizeHist(recorte)
