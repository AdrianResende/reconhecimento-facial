# -*- coding: utf-8 -*-
"""CT10: base com várias pessoas, vindas de uma base pública (LFW).

Com um só rosto cadastrado não dá para medir trocas de identidade nem o
efeito do tamanho da base no tempo. Cadastrar colegas exigiria termos de
consentimento; a LFW (Labeled Faces in the Wild) é pública e feita para
pesquisa. Este script:

  cadastrar  põe N pessoas da LFW no sistema como alunos com rosto aprovado
             (mesmo detector, recorte, equalização e criptografia do
             cadastro real) e retreina o modelo. A tela Testes e o totem
             passam a decidir entre N + 1 pessoas.
  avaliar    sem câmera: (a) fotos reservadas das pessoas cadastradas
             -> acerto, troca de identidade ou rejeição; (b) fotos de
             pessoas da LFW NÃO cadastradas -> FPIR; (c) tempo do LBPH por
             quadro com 1, 10, 25, 50... pessoas na base.
  remover    apaga essas pessoas, as fotos delas e retreina.

    python ct10_base_publica.py cadastrar --lfw C:\\caminho\\lfw --pessoas 100
    python ct10_base_publica.py avaliar   --lfw C:\\caminho\\lfw
    python ct10_base_publica.py figura    --csv dados/tentativas_ct10_base_publica.csv
    python ct10_base_publica.py remover

As pessoas da LFW ficam com matrícula "LFW:<nome>" e sem senha (não
entram no sistema). O manifesto em dados/ct10_manifesto.json guarda quais
fotos foram para o cadastro e quais ficaram reservadas para o teste.
"""

import argparse
import glob
import json
import math
import os
import random
import shutil
import statistics
import time
from datetime import datetime

import cv2
import numpy as np

import banco
from modelo import (DATASET_DIR, LIMIAR_CONFIANCA, Reconhecedor, apagar_fotos,
                    criar_modelo_pessoa, lbph_de_bytes, lbph_yaml,
                    ler_modelo_pessoa, salvar_fotos, treinar_modelo)
from rosto import carregar_detector, detectar_rosto, recortar_alinhado

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MANIFESTO = os.path.join(BASE_DIR, "dados", "ct10_manifesto.json")
SAIDA = os.path.join(BASE_DIR, "resultados_ct10")
PREFIXO = "LFW:"
SEMENTE = 2026


def rosto_lfw(detector, caminho):
    """Recorte 200x200 da foto, como no cadastro; None sem rosto válido."""
    img = cv2.imread(caminho)
    if img is None:
        return None
    r = detectar_rosto(detector, img)
    if r is None:
        return None
    return recortar_alinhado(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), r)


def pessoas_lfw(pasta):
    """{nome: [caminhos .jpg ordenados]}"""
    pessoas = {}
    for caminho in sorted(glob.glob(os.path.join(pasta, "*", "*.jpg"))):
        pessoas.setdefault(os.path.basename(os.path.dirname(caminho)),
                           []).append(caminho)
    if not pessoas:
        raise SystemExit(f"Nenhuma foto .jpg em subpastas de {pasta}.")
    return pessoas


def retreinar():
    with banco.conexao() as db:
        pessoas = banco.rostos_aprovados(db)
    n = treinar_modelo(pessoas)
    print(f"Modelo retreinado: {len(pessoas)} pessoa(s), {n} fotos.")


def ids_lfw(db):
    return [r["id"] for r in db.execute(
        "SELECT id FROM usuarios WHERE matricula LIKE ?", (PREFIXO + "%",))]


# ---------------------------------------------------------------- cadastrar

def cadastrar(a):
    pessoas = pessoas_lfw(a.lfw)
    detector = carregar_detector()
    # quem tem fotos para o cadastro e ainda sobra pelo menos a reserva
    candidatas = sorted((p for p, fotos in pessoas.items()
                         if len(fotos) >= a.min_fotos + a.reserva),
                        key=lambda p: (-len(pessoas[p]), p))
    if len(candidatas) < a.pessoas:
        print(f"Aviso: só {len(candidatas)} pessoas têm ao menos "
              f"{a.min_fotos + a.reserva} fotos.")
    escolhidas = candidatas[:a.pessoas]

    with banco.conexao() as db:
        if ids_lfw(db):
            raise SystemExit("Já há pessoas da LFW cadastradas. Rode 'remover' antes.")
        disciplina = None
        if a.disciplina:
            disciplina = db.execute("SELECT id FROM disciplinas WHERE codigo = ?",
                                    (a.disciplina,)).fetchone()
            if not disciplina:
                raise SystemExit(f"Disciplina {a.disciplina} não encontrada.")

    rng = random.Random(SEMENTE)
    manifesto = {"criado_em": datetime.now().isoformat(timespec="seconds"),
                 "lfw": os.path.abspath(a.lfw), "fotos_por_pessoa": a.fotos,
                 "reserva": a.reserva, "semente": SEMENTE, "pessoas": {}}
    for nome in escolhidas:
        fotos = pessoas[nome][:]
        rng.shuffle(fotos)
        reservadas = fotos[:a.reserva]
        recortes, usadas = [], []
        for caminho in fotos[a.reserva:]:
            if len(recortes) >= a.fotos:
                break
            r = rosto_lfw(detector, caminho)
            if r is not None:
                recortes.append(r)
                usadas.append(caminho)
        if len(recortes) < a.min_fotos:
            print(f"  {nome}: só {len(recortes)} rostos detectados, pulada.")
            continue
        with banco.conexao() as db:
            uid = banco.criar_usuario(db, PREFIXO + nome,
                                      nome.replace("_", " ") + " (LFW)", "aluno")
            if disciplina:
                db.execute("INSERT OR IGNORE INTO matriculas "
                           "(disciplina_id, aluno_id) VALUES (?, ?)",
                           (disciplina["id"], uid))
        pasta = os.path.join(DATASET_DIR, str(uid))
        salvar_fotos(pasta, recortes)
        criar_modelo_pessoa(pasta)
        apagar_fotos(pasta)   # como no sistema: fica só o modelo da pessoa
        with banco.conexao() as db:
            banco.definir_rosto(db, uid, "aprovado")
        rel = lambda c: os.path.relpath(c, a.lfw).replace("\\", "/")
        manifesto["pessoas"][nome] = {"id": uid,
                                      "cadastro": [rel(c) for c in usadas],
                                      "reservadas": [rel(c) for c in reservadas]}
        print(f"  {nome}: {len(recortes)} fotos (id {uid})")

    os.makedirs(os.path.dirname(MANIFESTO), exist_ok=True)
    with open(MANIFESTO, "w", encoding="utf-8") as f:
        json.dump(manifesto, f, ensure_ascii=False, indent=2)
    print(f"{len(manifesto['pessoas'])} pessoas da LFW cadastradas.")
    retreinar()


# ---------------------------------------------------------------- remover

def remover(_a):
    with banco.conexao() as db:
        ids = ids_lfw(db)
        for uid in ids:
            shutil.rmtree(os.path.join(DATASET_DIR, str(uid)), ignore_errors=True)
            db.execute("DELETE FROM usuarios WHERE id = ?", (uid,))
    print(f"{len(ids)} pessoas da LFW removidas.")
    retreinar()


# ---------------------------------------------------------------- avaliar

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - m), min(1.0, c + m)


def pct(k, n):
    return round(100 * k / n, 2) if n else None


def medir_tempo(lbph, sondas, repeticoes=3):
    """Mediana, em ms, de lbph.predict por quadro (só o LBPH)."""
    tempos = []
    for _ in range(repeticoes):
        for s in sondas:
            t = time.perf_counter()
            lbph.predict(s)
            tempos.append(1000 * (time.perf_counter() - t))
    return round(statistics.median(tempos), 2), round(
        float(np.percentile(tempos, 95)), 2)


def avaliar(a):
    if not os.path.exists(MANIFESTO):
        raise SystemExit("Sem manifesto: rode 'cadastrar' antes.")
    with open(MANIFESTO, encoding="utf-8") as f:
        man = json.load(f)
    lfw = a.lfw or man["lfw"]
    pessoas = pessoas_lfw(lfw)
    detector, rec = carregar_detector(), Reconhecedor()
    if not rec.pronto:
        raise SystemExit("Nenhum modelo treinado.")
    id_de = {nome: p["id"] for nome, p in man["pessoas"].items()}
    os.makedirs(SAIDA, exist_ok=True)

    # (a) fotos reservadas de quem está na base: acerto x troca x rejeição
    linhas, sondas = [], []
    for nome, p in man["pessoas"].items():
        for relativo in p["reservadas"]:
            r = rosto_lfw(detector, os.path.join(lfw, relativo))
            if r is None:
                linhas.append(("cadastrada", nome, relativo, "", "", "sem_rosto"))
                continue
            sondas.append(r)
            pid, dist = rec.lbph.predict(r)
            if dist > LIMIAR_CONFIANCA:
                desfecho = "rejeitada"
            elif pid == p["id"]:
                desfecho = "acerto"
            else:
                desfecho = "troca"
            linhas.append(("cadastrada", nome, relativo, pid, f"{dist:.2f}", desfecho))

    # (b) pessoas da LFW fora da base: qualquer aceitação é falso positivo
    fora = [c for nome, fotos in pessoas.items() if nome not in id_de
            for c in fotos]
    if a.max_impostoras and len(fora) > a.max_impostoras:
        fora = random.Random(SEMENTE).sample(fora, a.max_impostoras)
    for caminho in sorted(fora):
        nome = os.path.basename(os.path.dirname(caminho))
        relativo = os.path.relpath(caminho, lfw).replace("\\", "/")
        r = rosto_lfw(detector, caminho)
        if r is None:
            linhas.append(("fora_da_base", nome, relativo, "", "", "sem_rosto"))
            continue
        pid, dist = rec.lbph.predict(r)
        desfecho = "aceita" if dist <= LIMIAR_CONFIANCA else "rejeitada"
        linhas.append(("fora_da_base", nome, relativo, pid, f"{dist:.2f}", desfecho))

    with open(os.path.join(SAIDA, "buscas.csv"), "w", encoding="utf-8",
              newline="") as f:
        f.write("grupo;pessoa;arquivo;id_retornado;distancia;desfecho\n")
        f.writelines(";".join(map(str, l)) + "\n" for l in linhas)

    def contar(grupo, desfecho):
        return sum(1 for l in linhas if l[0] == grupo and l[5] == desfecho)

    gen = [l for l in linhas if l[0] == "cadastrada" and l[5] != "sem_rosto"]
    imp = [l for l in linhas if l[0] == "fora_da_base" and l[5] != "sem_rosto"]
    acertos, trocas = contar("cadastrada", "acerto"), contar("cadastrada", "troca")
    aceitas = contar("fora_da_base", "aceita")

    # (c) tempo por quadro conforme o tamanho da base. Modelos temporários,
    # montados só com os modelos das pessoas da LFW (o rosto real não muda a
    # conta). Como o sistema não guarda fotos, usa os histogramas.
    hist_de = {uid: ler_modelo_pessoa(os.path.join(DATASET_DIR, str(uid)))
               for uid in id_de.values()}
    ordem = [uid for uid in id_de.values() if hist_de[uid] is not None]
    tamanhos = sorted({n for n in (1, 10, 25, 50, 100, 150, 200, len(ordem))
                       if n <= len(ordem)})
    amostra = sondas[:a.sondas_tempo]
    tempos = []
    for n in tamanhos:
        hists, rotulos = [], []
        for uid in ordem[:n]:
            hists.append(hist_de[uid])
            rotulos += [uid] * len(hist_de[uid])
        lbph = lbph_de_bytes(lbph_yaml(np.vstack(hists), rotulos))
        imgs = rotulos
        mediana, p95 = medir_tempo(lbph, amostra)
        tempos.append({"pessoas": n, "fotos": len(imgs), "ms_mediana": mediana,
                       "ms_p95": p95,
                       "ms_10_quadros": round(10 * mediana, 1)})
        print(f"  {n:4d} pessoas, {len(imgs):5d} fotos: {mediana} ms por quadro")

    resumo = {
        "avaliado_em": datetime.now().isoformat(timespec="seconds"),
        "limiar": LIMIAR_CONFIANCA,
        "pessoas_na_base": len(rec.nomes),
        "pessoas_lfw_na_base": len(id_de),
        "fotos_no_modelo": int(len(rec.lbph.getLabels())),
        "cadastradas": {
            "buscas": len(gen),
            "sem_rosto": contar("cadastrada", "sem_rosto"),
            "acertos": acertos, "trocas": trocas,
            "rejeitadas": contar("cadastrada", "rejeitada"),
            "acerto_pct": pct(acertos, len(gen)),
            "troca_pct": pct(trocas, len(gen)),
            "troca_ic95_pct": [round(100 * x, 2) for x in wilson(trocas, len(gen))],
            "fnir_pct": pct(len(gen) - acertos, len(gen)),
        },
        "fora_da_base": {
            "buscas": len(imp),
            "pessoas": len({l[1] for l in imp}),
            "sem_rosto": contar("fora_da_base", "sem_rosto"),
            "aceitas": aceitas,
            "fpir_pct": pct(aceitas, len(imp)),
            "fpir_ic95_pct": [round(100 * x, 3) for x in wilson(aceitas, len(imp))],
        },
        "tempo_lbph_por_tamanho_da_base": tempos,
        "observacoes": [
            "Cada busca é um quadro; o sistema decide com 10 quadros seguidos.",
            "Tempo só do lbph.predict, neste computador; não inclui câmera, "
            "rede nem detecção.",
        ],
    }
    with open(os.path.join(SAIDA, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2)
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------- figura

def figura(a):
    """Curva DET de identificação com dados independentes do autor: fotos
    reservadas das pessoas da LFW na base (genuínas) e pessoas da LFW fora
    dela (impostoras), a partir de resultados_ct10/buscas.csv."""
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(MANIFESTO, encoding="utf-8") as f:
        id_de = {n: p["id"] for n, p in json.load(f)["pessoas"].items()}
    with open(os.path.join(SAIDA, "buscas.csv"), encoding="utf-8") as f:
        linhas = [r for r in csv.DictReader(f, delimiter=";") if r["distancia"]]
    gen = [(float(r["distancia"]), int(r["id_retornado"]) == id_de[r["pessoa"]])
           for r in linhas if r["grupo"] == "cadastrada"]
    imp = np.sort([float(r["distancia"]) for r in linhas
                   if r["grupo"] == "fora_da_base"])
    autor = []
    if a.csv:
        with open(a.csv, encoding="utf-8-sig", newline="") as f:
            autor = [float(r["confianca_media"]) for r in
                     csv.DictReader(f, delimiter=";")
                     if r["esperado"] == "liberado" and r["confianca_media"]]

    lim = np.linspace(20, 140, 1201)
    certos = np.sort([d for d, ok in gen if ok])
    fpir = np.searchsorted(imp, lim, side="right") / len(imp)
    fnir = 1 - np.searchsorted(certos, lim, side="right") / len(gen)
    pontos = {}
    for t in (50.0, 55.0):
        pontos[t] = (float((imp <= t).mean()),
                     1 - float((certos <= t).sum()) / len(gen))

    fig, (e, d) = plt.subplots(1, 2, figsize=(9, 3.4))
    faixas = np.arange(30, 100, 2)
    grupos = [([g for g, _ in gen], "#1b5e9b", "", f"LFW na base (n = {len(gen)})"),
              (imp, "#c9c9c9", "//", f"LFW fora da base (n = {len(imp)})")]
    if autor:
        grupos.append((autor, "#e08a00", "", f"autor, 3ª rodada (n = {len(autor)})"))
    for x, cor, hachura, nome in grupos:
        e.hist(x, faixas, weights=np.full(len(x), 100 / len(x)), color=cor,
               hatch=hachura, edgecolor="white", linewidth=.4, alpha=.85,
               label=nome)
    for t, estilo in ((50.0, "--"), (55.0, ":")):
        e.axvline(t, color="black", ls=estilo, lw=1.1, label=f"limiar {t:.0f}")
    e.set_xlabel("Distância LBPH")
    e.set_ylabel("% de cada grupo")
    e.set_title("(a)", fontsize=10)
    e.legend(frameon=False, fontsize=7)
    d.plot(100 * fpir, 100 * fnir, color="#1b5e9b", lw=2.2)
    for t, (fp, fn) in pontos.items():
        d.plot([100 * fp], [100 * fn], "o", color="#b00020", ms=5, zorder=3)
        d.annotate(f"limiar {t:.0f}", (100 * fp, 100 * fn), xytext=(6, 6),
                   textcoords="offset points", fontsize=8)
    d.set_xscale("symlog", linthresh=0.1)
    d.set_xlim(0, 100)
    d.set_xticks([0, .1, 1, 10, 100], ["0", "0,1", "1", "10", "100"])
    d.set_ylim(0, 102)
    d.set_xlabel("FPIR (%)")
    d.set_ylabel("FNIR (%)")
    d.set_title("(b)", fontsize=10)
    d.grid(True, alpha=.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(SAIDA, f"figura_det_lfw.{ext}"), dpi=160)
    plt.close(fig)
    print({t: {"fpir_pct": round(100 * fp, 1), "fnir_pct": round(100 * fn, 1)}
           for t, (fp, fn) in pontos.items()},
          "FNIR mínima:", round(100 * float(fnir.min()), 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cadastrar")
    c.add_argument("--lfw", required=True, help="pasta da LFW extraída")
    c.add_argument("--pessoas", type=int, default=100)
    c.add_argument("--fotos", type=int, default=20,
                   help="máximo de fotos por pessoa no cadastro")
    c.add_argument("--min-fotos", type=int, default=8,
                   help="mínimo de rostos detectados para cadastrar")
    c.add_argument("--reserva", type=int, default=2,
                   help="fotos por pessoa guardadas para o teste")
    c.add_argument("--disciplina", help="código da disciplina para matricular "
                   "(para o totem baixar esses rostos)")
    v = sub.add_parser("avaliar")
    v.add_argument("--lfw", help="pasta da LFW (padrão: a do manifesto)")
    v.add_argument("--max-impostoras", type=int, default=0,
                   help="limita as fotos de fora da base (0 = todas)")
    v.add_argument("--sondas-tempo", type=int, default=100)
    sub.add_parser("remover")
    g = sub.add_parser("figura")
    g.add_argument("--csv", help="CSV da tela Testes da 3ª rodada (genuínas do autor)")
    a = ap.parse_args()
    banco.inicializar()
    {"cadastrar": cadastrar, "avaliar": avaliar, "remover": remover,
     "figura": figura}[a.cmd](a)


if __name__ == "__main__":
    main()
