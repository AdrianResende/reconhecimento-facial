# -*- coding: utf-8 -*-
"""Passa a guardar só o modelo de cada pessoa, sem as fotos (rodar uma vez).

Para cada cadastro aprovado: cria o modelo da pessoa (histogramas LBP,
cifrados), confere que o modelo montado com esses histogramas devolve as
mesmas identidades e distâncias que o treinado com as fotos e só então
apaga as fotos. Cadastros pendentes ficam com as fotos, que o professor
ainda precisa ver para aprovar; são apagadas na aprovação. Faz o mesmo nas
fotos que o totem deste computador tiver baixado.

Feche o servidor e o totem antes. Pode rodar de novo sem problema.

    python migrar_so_modelo.py
"""

import os
import random

import numpy as np

import banco
from modelo import (BASE_DIR, DATASET_DIR, apagar_fotos, criar_modelo_pessoa,
                    histogramas_das_fotos, lbph_de_bytes, lbph_yaml, ler_fotos,
                    ler_modelo_pessoa, novo_lbph, tem_fotos, treinar_modelo)

TOTEM_ROSTOS = os.path.join(BASE_DIR, "totem_dados", "rostos")


def conferir(pastas, sondas_max=500):
    """Compara o LBPH treinado com as fotos e o montado com os histogramas.
    Retorna (sondas, identidades diferentes, maior diferença de distância)."""
    imgs, rotulos, hists, rot_h = [], [], [], []
    for rotulo, pasta in enumerate(pastas):
        fotos = ler_fotos(pasta)
        imgs += fotos
        rotulos += [rotulo] * len(fotos)
        h = ler_modelo_pessoa(pasta)
        hists.append(h)
        rot_h += [rotulo] * len(h)
    velho = novo_lbph()
    velho.train(imgs, np.array(rotulos))
    novo = lbph_de_bytes(lbph_yaml(np.vstack(hists), rot_h))
    sondas = random.Random(2026).sample(imgs, min(sondas_max, len(imgs)))
    dif, maior = 0, 0.0
    for s in sondas:
        a, b = velho.predict(s), novo.predict(s)
        dif += a[0] != b[0]
        maior = max(maior, abs(a[1] - b[1]))
    return len(sondas), dif, maior


def migrar_pastas(pastas, nome):
    pastas = [p for p in pastas if tem_fotos(p)]
    if not pastas:
        print(f"{nome}: nenhuma foto para migrar.")
        return 0
    for p in pastas:
        criar_modelo_pessoa(p)
    n, dif, maior = conferir(pastas)
    print(f"{nome}: {len(pastas)} pessoa(s); {n} buscas de conferência, "
          f"{dif} identidade(s) diferente(s), maior diferença de distância "
          f"{maior:.6f}")
    if dif or maior > 1e-4:
        raise SystemExit("Conferência falhou: nenhuma foto foi apagada.")
    fotos = sum(apagar_fotos(p) for p in pastas)
    print(f"{nome}: {fotos} foto(s) apagada(s).")
    return fotos


def main():
    banco.inicializar()
    with banco.conexao() as db:
        situacao = {r["id"]: r["rosto"] for r in
                    db.execute("SELECT id, rosto FROM usuarios")}
        aprovados = banco.rostos_aprovados(db)

    pastas, pendentes, sobras = [], [], []
    for nome in sorted(os.listdir(DATASET_DIR)) if os.path.isdir(DATASET_DIR) else []:
        pasta = os.path.join(DATASET_DIR, nome)
        if not (nome.isdigit() and os.path.isdir(pasta)):
            continue
        s = situacao.get(int(nome))
        if s == "aprovado":
            pastas.append(pasta)
        elif s == "pendente":
            pendentes.append(nome)
            criar_modelo_pessoa(pasta)
        elif tem_fotos(pasta):
            sobras.append(nome)

    migrar_pastas(pastas, "Servidor")
    if os.path.isdir(TOTEM_ROSTOS):
        migrar_pastas([os.path.join(TOTEM_ROSTOS, d)
                       for d in sorted(os.listdir(TOTEM_ROSTOS))], "Totem")
    n = treinar_modelo(aprovados)
    print(f"Modelo do servidor remontado: {len(aprovados)} pessoa(s), {n} amostras.")
    if pendentes:
        print(f"Pendentes (fotos mantidas até a aprovação): {', '.join(pendentes)}")
    if sobras:
        print("Atenção: pastas com fotos de quem não tem rosto aprovado nem "
              f"pendente (não mexi nelas): {', '.join(sobras)}")


if __name__ == "__main__":
    main()
