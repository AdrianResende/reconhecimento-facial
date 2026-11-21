# -*- coding: utf-8 -*-
"""Fonte de vídeo: webcam, URL do celular (DroidCam) ou câmera do Raspberry.

    fonte "0", "1"...         webcam/câmera USB pelo índice
    fonte "http://..."        stream do celular (fase 1, com o notebook)
    fonte "picamera"          Pi Camera ligada ao Raspberry (biblioteca picamera2)
"""

import time

import cv2


def adicionar_argumentos_video(parser):
    parser.add_argument("fonte", nargs="?", default="0",
                        help="índice da webcam, URL do stream ou 'picamera' "
                             "(padrão: 0)")
    parser.add_argument("rotacao", nargs="?", type=int, default=0,
                        choices=[0, 90, 180, 270],
                        help="gira o vídeo (celular em pé transmite deitado)")


def girar_frame(frame, rotacao):
    """Gira o frame em 90/180/270 graus no sentido horário."""
    if rotacao == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotacao == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotacao == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


class _PiCamera:
    """Adapta a picamera2 para a mesma interface do cv2.VideoCapture."""

    def __init__(self):
        from picamera2 import Picamera2  # só existe no Raspberry
        self.cam = Picamera2()
        self.cam.configure(self.cam.create_preview_configuration(
            main={"format": "RGB888", "size": (640, 480)}))
        self.cam.start()

    def isOpened(self):
        return True

    def read(self):
        # "RGB888" da picamera2 já vem na ordem BGR que o OpenCV usa
        return True, self.cam.capture_array()

    def release(self):
        self.cam.stop()


class Camera:
    """Lê frames já girados e reconecta sozinha se o stream cair."""

    def __init__(self, fonte, rotacao=0):
        self.fonte = int(fonte) if str(fonte).isdigit() else fonte
        self.rotacao = rotacao
        self.falhas = 0
        self.cap = self._abrir()
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Não foi possível abrir a fonte de vídeo: {fonte!r}. Se for "
                "o celular, confira se o app está transmitindo e se está na "
                "mesma rede Wi-Fi.")

    def _abrir(self):
        if self.fonte == "picamera":
            return _PiCamera()
        return cv2.VideoCapture(self.fonte)

    def ler(self):
        """Retorna o frame ou None (sem imagem no momento)."""
        ok, frame = self.cap.read()
        if ok and frame is not None:
            self.falhas = 0
            return girar_frame(frame, self.rotacao)
        self.falhas += 1
        time.sleep(0.05)
        if self.falhas % 40 == 0:  # ~2 s sem imagem: tenta reconectar
            self.cap.release()
            self.cap = self._abrir()
        return None

    def fechar(self):
        self.cap.release()
