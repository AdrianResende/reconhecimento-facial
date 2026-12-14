# -*- coding: utf-8 -*-
"""Exporta as tentativas dos testes (JSON da tela Testes) para os CSVs desta pasta.

Rodada principal (25 e 30/11/2026): testes_backup_antes_ct08.json (25/11, com a
primeira execução do CT08 e o CT10 descartado) + o CT08 de 30/11 de
testes_backup_antes_ct01.json. Segunda rodada (12/12/2026): testes.json.
O CT10 foi descartado nas duas rodadas (coluna "descartado").

    python dados/exportar_csv.py
"""
import csv
import json
import os

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AQUI = os.path.dirname(os.path.abspath(__file__))
COLUNAS = ["data", "caso", "grupo", "participante", "tentativa", "esperado",
           "decisao", "nome_reconhecido", "classificacao", "tempo",
           "frames_com_rosto", "confianca_media", "confianca_min", "descartado"]


def ler(nome):
    with open(os.path.join(RAIZ, nome), encoding="utf-8") as f:
        return json.load(f)


def gravar(nome, linhas):
    caminho = os.path.join(AQUI, nome)
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLUNAS, delimiter=";", extrasaction="ignore")
        w.writeheader()
        for r in sorted(linhas, key=lambda r: (r["data"], r["id"])):
            w.writerow({**r, "descartado": int(r["caso"] == "CT10")})
    print(caminho, len(linhas), "tentativas")


principal = ler("testes_backup_antes_ct08.json")
principal += [r for r in ler("testes_backup_antes_ct01.json")
              if r["data"].startswith("2026-11-30")]
gravar("tentativas_rodada_principal.csv", principal)
gravar("tentativas_segunda_rodada.csv", ler("testes.json"))
