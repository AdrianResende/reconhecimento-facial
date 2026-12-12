# -*- coding: utf-8 -*-
"""Cifra as fotos e os modelos que ainda estão em claro (rodar uma vez).

Só apaga o arquivo em claro depois de conferir que o cifrado volta idêntico.
Pode rodar de novo sem problema. Feche o servidor e o totem antes.

    python migrar_criptografia.py
"""

import glob
import os

import cripto
from modelo import BASE_DIR

PADROES = ["dataset/*/*.png", "modelo_lbph.yml",
           "totem_dados/rostos/*/*.png", "totem_dados/modelo_lbph.yml"]


def migrar(base=BASE_DIR):
    n = 0
    for padrao in PADROES:
        for claro in glob.glob(os.path.join(base, padrao)):
            with open(claro, "rb") as f:
                dados = f.read()
            cifrado = claro + cripto.EXTENSAO
            cripto.gravar(cifrado, dados)
            if cripto.ler(cifrado) != dados:
                raise RuntimeError(f"Conferência falhou: {claro}")
            os.remove(claro)
            n += 1
    return n


if __name__ == "__main__":
    print(f"{migrar()} arquivo(s) cifrado(s). Chave: {cripto.CHAVE_PATH}")
    print("Guarde uma cópia da chave fora deste computador.")
