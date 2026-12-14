# -*- coding: utf-8 -*-
"""Recalcula, a partir dos CSVs desta pasta, os indicadores do artigo
(Tabelas de indicadores e de resultados por caso).

    python dados/calcular_indicadores.py

Só usa a biblioteca padrão do Python. As tentativas com descartado=1 (CT10)
ficam fora. "confianca_media" é a distância LBPH média da tentativa.
"""
import csv
import math
import os
import statistics as st

AQUI = os.path.dirname(os.path.abspath(__file__))


def ler(nome):
    with open(os.path.join(AQUI, nome), encoding="utf-8") as f:
        linhas = list(csv.DictReader(f, delimiter=";"))
    for r in linhas:
        r["tempo"] = float(r["tempo"])
        r["frames_com_rosto"] = int(r["frames_com_rosto"])
        r["confianca_media"] = float(r["confianca_media"]) if r["confianca_media"] else None
    return [r for r in linhas if r["descartado"] == "0"]


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - m), min(1.0, c + m)


def fracao(nome, k, n):
    lo, hi = wilson(k, n)
    print(f"  {nome:<32} {k}/{n} = {100*k/n:.0f}%   IC95% Wilson {100*lo:.0f}% a {100*hi:.0f}%")


def relatorio(titulo, linhas):
    print(f"\n== {titulo} ==")
    gen = [r for r in linhas if r["esperado"] == "liberado"]
    ata = [r for r in linhas if r["esperado"] != "liberado"]
    vp = sum(r["classificacao"] == "VP" for r in gen)
    fracao("TIC", vp, len(gen))
    fracao("FNIR", len(gen) - vp, len(gen))
    for caso in sorted({r["caso"] for r in ata}):
        a = [r for r in ata if r["caso"] == caso]
        fracao(f"IAPIR {caso}", sum(r["classificacao"] == "FP" for r in a), len(a))
    fp = sum(r["classificacao"] == "FP" for r in ata)
    fracao("Ataques com registro", fp, len(ata))
    fracao("Ataques sem resposta (APNRR)", len(ata) - fp, len(ata))
    t = [r["tempo"] for r in gen if r["decisao"] != "sem_decisao"]
    d = [r["confianca_media"] for r in gen if r["confianca_media"] is not None]
    print(f"  Tempo (genuínas com decisão, n={len(t)}): média {st.mean(t):.2f} s, "
          f"mediana {st.median(t):.2f} s, DP {st.stdev(t):.2f} s, máx {max(t):.2f} s")
    print(f"  Distância LBPH média (genuínas): {st.mean(d):.1f}; máx {max(d):.1f}")
    print(f"  {'Caso':<5} {'N':>3} {'acerto':>7} {'tempo (s)':>13} {'dist.':>6}")
    for caso in sorted({r["caso"] for r in linhas}):
        c = [r for r in linhas if r["caso"] == caso]
        ok = sum(r["classificacao"] in ("VP", "FP") for r in c)
        tc = [r["tempo"] for r in c if r["decisao"] != "sem_decisao"]
        dc = [r["confianca_media"] for r in c if r["frames_com_rosto"] > 0 and r["confianca_media"] is not None]
        tempo = f"{st.mean(tc):.2f} ± {st.stdev(tc):.2f}" if len(tc) > 1 else (f"{tc[0]:.2f}" if tc else "--")
        dist = f"{st.mean(dc):.1f}" if dc else "--"
        rotulo = "aceitos" if c[0]["esperado"] != "liberado" else "reconh."
        print(f"  {caso:<5} {len(c):>3} {ok}/{len(c)} {rotulo:<8} {tempo:>13} {dist:>6}")


relatorio("Rodada principal (25 e 30/11/2026)", ler("tentativas_rodada_principal.csv"))
relatorio("Segunda rodada (12/12/2026)", ler("tentativas_segunda_rodada.csv"))
