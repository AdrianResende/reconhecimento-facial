# -*- coding: utf-8 -*-
"""Criptografia em repouso dos dados biométricos (Fernet, da cryptography).

As fotos de dataset/ e o modelo LBPH só existem cifrados no disco: são
cifrados e decifrados em memória. A chave fica FORA da pasta do projeto, em
~/.faceattend/biometria.key (ou no caminho da variável FACEATTEND_CHAVE).

Quem copiar a pasta do projeto não consegue abrir as fotos sem a chave. Isso
não protege de quem já entrou na conta do usuário no computador, que lê as
duas coisas. Perdendo a chave, o jeito é cadastrar os rostos de novo.
"""

import os
import threading

from cryptography.fernet import Fernet, InvalidToken

EXTENSAO = ".enc"
CHAVE_PATH = (os.environ.get("FACEATTEND_CHAVE")
              or os.path.join(os.path.expanduser("~"), ".faceattend",
                              "biometria.key"))

_fernet = None
_trava = threading.Lock()


class ErroChave(RuntimeError):
    """Chave ausente ou diferente da que cifrou os dados."""


def _criar_chave():
    pasta = os.path.dirname(os.path.abspath(CHAVE_PATH))
    os.makedirs(pasta, mode=0o700, exist_ok=True)
    # O_EXCL: nunca sobrescreve uma chave que já exista
    fd = os.open(CHAVE_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(Fernet.generate_key())


def _obter(criar):
    global _fernet
    with _trava:
        if _fernet is None:
            if not os.path.exists(CHAVE_PATH):
                if not criar:
                    raise ErroChave(
                        f"Chave da biometria não encontrada em {CHAVE_PATH}. "
                        "Restaure a cópia da chave; sem ela os rostos "
                        "precisam ser cadastrados de novo.")
                _criar_chave()
            with open(CHAVE_PATH, "rb") as f:
                _fernet = Fernet(f.read().strip())
        return _fernet


def cifrar(dados):
    return _obter(criar=True).encrypt(dados)


def decifrar(dados):
    try:
        return _obter(criar=False).decrypt(dados)
    except InvalidToken as e:
        raise ErroChave("Não foi possível decifrar: a chave não é a mesma "
                        "que cifrou os dados, ou o arquivo foi alterado."
                        ) from e


def gravar(caminho, dados):
    """Grava cifrado, por arquivo temporário + troca (nunca pela metade)."""
    with open(caminho + ".tmp", "wb") as f:
        f.write(cifrar(dados))
    os.replace(caminho + ".tmp", caminho)


def ler(caminho):
    with open(caminho, "rb") as f:
        return decifrar(f.read())
