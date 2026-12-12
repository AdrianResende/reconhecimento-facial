# -*- coding: utf-8 -*-
"""FPIR e curva DET offline: imagens da LFW contra o modelo LBPH atual.

Usa o mesmo caminho do sistema (YuNet, maior rosto >= 80 px, alinhamento,
200x200, equalização, LBPH). Cada imagem da LFW vale como uma busca de pessoa
não cadastrada. As distâncias genuínas vêm do CSV da tela Testes.

A LFW não acompanha o projeto: baixe lfw.tgz, extraia e passe a pasta.

    python avaliar_fpir_det.py --lfw C:\\caminho\\lfw --csv resultados_testes.csv

Limites: cada imagem é um quadro só (o sistema exige 10 seguidos) e a genuína
é a média dos quadros da tentativa. Só vale misturar as duas na mesma curva
se os testes do CSV e o modelo forem do mesmo cadastro.
"""

import argparse
import csv
import glob
import json
import math
import os

import cv2
import numpy as np

from modelo import LIMIAR_CONFIANCA, Reconhecedor
from rosto import carregar_detector, detectar_rosto


def distancias_lfw(pasta):
    detector, rec = carregar_detector(), Reconhecedor()
    if not rec.pronto:
        raise SystemExit("Nenhum modelo treinado.")
    linhas = []
    for caminho in sorted(glob.glob(os.path.join(pasta, "*", "*.jpg"))):
        pessoa = os.path.basename(os.path.dirname(caminho))
        img = cv2.imread(caminho)
        rosto = None if img is None else detectar_rosto(detector, img)
        dist = None if rosto is None else rec.identificar(img, rosto)[1]
        linhas.append((pessoa, os.path.basename(caminho), dist))
    return linhas, rec


def genuinas_csv(caminho):
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        return [float(r["confianca_media"]) for r in csv.DictReader(f, delimiter=";")
                if r["esperado"] == "liberado" and r["confianca_media"]]


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - m), min(1.0, c + m)


def grafico(imp, gen, limiares, fpir, fnir, f50, n50, saida):
    """(a) distribuição das distâncias; (b) curva DET."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (e, d) = plt.subplots(1, 2, figsize=(9, 3.4))
    faixas = np.arange(30, 145, 2.5)
    for x, cor, hachura, nome in ((gen, "#1b5e9b", "", f"genuínas (n = {len(gen)})"),
                                  (imp, "#c9c9c9", "//", f"LFW (n = {len(imp)})")):
        e.hist(x, faixas, weights=np.full(len(x), 100 / len(x)), color=cor,
               hatch=hachura, edgecolor="white", linewidth=.4, label=nome)
    e.axvline(LIMIAR_CONFIANCA, color="black", ls="--", lw=1.2,
              label=f"limiar ({LIMIAR_CONFIANCA:.0f})")
    e.set_xlabel("Distância LBPH")
    e.set_ylabel("% de cada grupo")
    e.set_title("(a)", fontsize=10)
    e.legend(frameon=False, fontsize=8)
    d.plot(100 * fpir, 100 * fnir, color="#1b5e9b", lw=2.4)
    d.plot([100 * f50], [100 * n50], "o", color="#b00020", ms=6, zorder=3)
    d.annotate(f"limiar {LIMIAR_CONFIANCA:.0f}", (100 * f50, 100 * n50),
               xytext=(10, 8), textcoords="offset points", fontsize=8)
    d.set_xscale("symlog", linthresh=0.01)
    d.set_xlim(-0.002, 130)
    d.set_xticks([0, .01, .1, 1, 10, 100], ["0", "0,01", "0,1", "1", "10", "100"])
    d.set_ylim(-4, 104)
    d.set_xlabel("FPIR (%)")
    d.set_ylabel("FNIR (%)")
    d.set_title("(b)", fontsize=10)
    d.grid(True, alpha=.3)
    fig.tight_layout()
    fig.savefig(saida, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--saida", default="resultados_fpir")
    a = ap.parse_args()
    os.makedirs(a.saida, exist_ok=True)

    linhas, rec = distancias_lfw(a.lfw)
    imp = np.array([d for *_, d in linhas if d is not None])
    gen = np.array(genuinas_csv(a.csv))
    if not len(imp) or not len(gen):
        raise SystemExit("Sem distâncias suficientes.")
    with open(os.path.join(a.saida, "distancias_lfw.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["pessoa", "arquivo", "distancia"])
        w.writerows((p, n, "" if d is None else f"{d:.2f}") for p, n, d in linhas)

    # um limiar t aceita distância <= t, como em Reconhecedor.identificar
    lim = np.unique(np.concatenate([[0], imp, gen, [LIMIAR_CONFIANCA]]))
    fpir = np.searchsorted(np.sort(imp), lim, side="right") / len(imp)
    fnir = 1 - np.searchsorted(np.sort(gen), lim, side="right") / len(gen)
    i = int(np.argmin(np.abs(fpir - fnir)))
    k = int((imp <= LIMIAR_CONFIANCA).sum())
    f50, n50 = k / len(imp), float((gen > LIMIAR_CONFIANCA).mean())
    ic = wilson(k, len(imp))
    res = {
        "imagens_lfw": len(linhas),
        "pessoas_lfw": len({p for p, *_ in linhas}),
        "imagens_com_rosto": len(imp),
        "pessoas_com_rosto": len({p for p, _, d in linhas if d is not None}),
        "imagens_sem_rosto": len(linhas) - len(imp),
        "fotos_no_modelo": int(len(rec.lbph.getLabels())),
        "versao_modelo": rec.versao,
        "limiar": LIMIAR_CONFIANCA,
        "aceitas_no_limiar": k,
        "pessoas_aceitas": len({p for p, _, d in linhas if d is not None
                                and d <= LIMIAR_CONFIANCA}),
        "fpir_pct": round(100 * f50, 3),
        "fpir_ic95_wilson_pct": [round(100 * x, 3) for x in ic],
        "impostoras": {"min": round(float(imp.min()), 2),
                       "p1": round(float(np.percentile(imp, 1)), 2),
                       "mediana": round(float(np.median(imp)), 2),
                       "max": round(float(imp.max()), 2)},
        "genuinas": {"n": len(gen), "min": float(gen.min()),
                     "mediana": float(np.median(gen)), "max": float(gen.max())},
        "fnir_no_limiar_pct": round(100 * n50, 2),
        "ponto_mais_proximo_de_fpir_igual_fnir": {
            "limiar": round(float(lim[i]), 2),
            "fpir_pct": round(100 * float(fpir[i]), 2),
            "fnir_pct": round(100 * float(fnir[i]), 2)},
    }
    with open(os.path.join(a.saida, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    grafico(imp, gen, lim, fpir, fnir, f50, n50, os.path.join(a.saida, "figura_det.pdf"))
    grafico(imp, gen, lim, fpir, fnir, f50, n50, os.path.join(a.saida, "figura_det.png"))
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
