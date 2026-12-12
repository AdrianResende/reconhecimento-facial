# -*- coding: utf-8 -*-
"""Câmera ligada ao próprio servidor (fase 1: notebook + câmera/celular).

- Totem na tela: o notebook faz o papel do totem de uma sala; a luz verde ou
  vermelha aparece no navegador e a presença é registrada no banco.
- Módulo de testes do TCC: registra tentativas por caso de teste e
  participante, calcula as métricas e gera o relatório. As tentativas não
  entram na chamada.

Na fase 2 quem faz o papel do totem é o totem.py, rodando no Raspberry.
"""

import io
import os
import csv
import json
import time
import threading
from collections import Counter
from datetime import datetime

import cv2
import numpy as np
from flask import (Blueprint, Response, abort, g, jsonify, render_template,
                   request, send_file)

import banco
from casos_teste import (
    CASOS, CASOS_POR_ID, TENTATIVAS_POR_CASO, NOMES_DECISAO,
    participantes_do_caso, classificar, carregar_resultados,
    salvar_resultados, calcular_metricas, metricas_por,
)
from modelo import (BASE_DIR, FRAMES_PARA_CONFIRMAR, LIMIAR_CONFIANCA,
                    NUM_AMOSTRAS, Decisor, Reconhecedor)
from rosto import carregar_detector, detectar_rosto
from video import Camera

RELATORIO_CONFIG_PATH = os.path.join(BASE_DIR, "relatorio_config.json")
TEMPO_LUZ = 4              # segundos com a luz acesa depois de uma decisão
TIMEOUT_TENTATIVA = 15     # segundos sem decisão = "sem decisão" no teste

bp = Blueprint("camera", __name__)

config = {"fonte": 0, "rotacao": 0}
trava_camera = threading.Lock()    # só um stream usa a câmera por vez
trava_estado = threading.Lock()    # protege a luz e a tentativa de teste

# Luz do totem (lida pelas páginas). estado: aguardando | verificando |
# verde | vermelho
luz = {"estado": "aguardando", "progresso": 0, "titulo": None,
       "detalhe": None, "confianca": None, "ate": 0.0, "reiniciar": False}

tentativa = None          # teste em andamento (dict) ou None
ultimo_resultado = None   # última tentativa registrada


def configurar(fonte, rotacao):
    config.update(fonte=fonte, rotacao=rotacao)


def exigir_equipe():
    """Só professor e administração usam a câmera do servidor."""
    u = g.get("usuario")  # carregado pelo app.py antes de cada requisição
    if u is None or u["papel"] not in ("professor", "admin"):
        abort(403)
    return u


# ---------------------------------------------------------------- dados

def carregar_pessoas():
    """{nome: papel} de quem tem rosto aprovado (usado nos testes/relatório)."""
    with banco.conexao() as db:
        return {r["nome"]: ("Professor" if r["papel"] == "professor"
                            else "Estudante")
                for r in db.execute("SELECT nome, papel FROM usuarios "
                                    "WHERE rosto = 'aprovado'")}


def carregar_relatorio_config():
    if os.path.exists(RELATORIO_CONFIG_PATH):
        with open(RELATORIO_CONFIG_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def parametros_do_prototipo():
    return {
        "limiar": LIMIAR_CONFIANCA, "frames": FRAMES_PARA_CONFIRMAR,
        "amostras": NUM_AMOSTRAS, "timeout": TIMEOUT_TENTATIVA,
        "tentativas": TENTATIVAS_POR_CASO, "rotacao": config["rotacao"],
    }


def estado_luz():
    return {k: luz[k] for k in
            ("estado", "progresso", "titulo", "detalhe", "confianca")}


def acender(estado, titulo, detalhe=None, confianca=None):
    luz.update(estado=estado, titulo=titulo, detalhe=detalhe,
               confianca=confianca, progresso=FRAMES_PARA_CONFIRMAR,
               ate=time.time() + TEMPO_LUZ)


# ---------------------------------------------------------------- vídeo

def frame_para_jpeg(frame):
    ok, jpeg = cv2.imencode(".jpg", frame)
    return (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
            + jpeg.tobytes() + b"\r\n") if ok else b""


def frame_sem_sinal(texto="Sem sinal da camera - reconectando..."):
    frame = np.full((480, 640, 3), 40, np.uint8)
    cv2.putText(frame, texto, (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (200, 200, 200), 2)
    return frame


def decidir(resultado, id_pessoa, media, nomes, sala_id):
    """Acende a luz e registra a presença (ou a tentativa de teste)."""
    with trava_estado:
        if sala_id is None:  # módulo de testes: não mexe na chamada
            if resultado == "reconhecido":
                acender("verde", nomes[id_pessoa], "Reconhecido", media)
            else:
                acender("vermelho", "Rosto não reconhecido", None, media)
            if tentativa is not None:
                finalizar_tentativa(
                    "liberado" if resultado == "reconhecido" else "negado",
                    nomes.get(id_pessoa))
            return

        with banco.conexao() as db:
            if resultado == "desconhecido":
                banco.registrar_leitura(db, sala_id, datetime.now(), None,
                                        "desconhecido", media)
                acender("vermelho", "Rosto não reconhecido",
                        "Presença não registrada", media)
                return
            r = banco.registrar_presenca_totem(db, sala_id, id_pessoa, media)
        if r["resultado"] == "registrado":
            atraso = " (atrasado)" if r["situacao"] == "atrasado" else ""
            acender("verde", r["nome"],
                    f"Presença registrada às {r['hora']}{atraso}", media)
        elif r["resultado"] == "ja_registrado":
            acender("verde", r["nome"],
                    f"Presença já registrada às {r['hora']}", media)
        elif r["resultado"] == "sem_aula":
            acender("vermelho", r["nome"], "Não há aula nesta sala agora",
                    media)
        else:
            acender("vermelho", r["nome"],
                    "Você não está matriculado nesta aula", media)


def gerar_video(sala_id):
    """Stream da câmera reconhecendo o maior rosto do frame.

    sala_id None = módulo de testes (não registra presença).
    """
    with trava_camera:
        reconhecedor = Reconhecedor()
        if not reconhecedor.pronto:
            yield frame_para_jpeg(frame_sem_sinal("Nenhum rosto aprovado ainda"))
            return
        try:
            detector = carregar_detector()
            camera = Camera(config["fonte"], config["rotacao"])
        except RuntimeError as e:
            yield frame_para_jpeg(frame_sem_sinal(str(e)[:60]))
            return

        decisor = Decisor()
        try:
            while True:
                frame = camera.ler()
                verificar_timeout()
                if frame is None:
                    yield frame_para_jpeg(frame_sem_sinal())
                    continue
                if reconhecedor.recarregar_se_mudou():
                    decisor.zerar()  # alguém foi aprovado ou removido
                rosto = detectar_rosto(detector, frame)

                with trava_estado:
                    if luz["reiniciar"]:
                        luz["reiniciar"] = False
                        decisor.zerar()
                    acesa = time.time() < luz["ate"]
                    if not acesa and luz["estado"] in ("verde", "vermelho"):
                        luz.update(estado="aguardando", progresso=0)

                if rosto is None:
                    decisor.zerar()
                    if not acesa:
                        luz.update(estado="aguardando", progresso=0)
                    yield frame_para_jpeg(frame)
                    continue

                id_pessoa, distancia = reconhecedor.identificar(frame, rosto)
                with trava_estado:
                    if tentativa is not None:
                        tentativa["confiancas"].append(distancia)
                        if id_pessoa is not None:
                            tentativa["previstos"].append(
                                reconhecedor.nomes[id_pessoa])

                if acesa:
                    cor = (0, 200, 0) if luz["estado"] == "verde" else (0, 0, 255)
                else:
                    decisao = decisor.adicionar(id_pessoa, distancia)
                    luz.update(estado="verificando",
                               progresso=decisor.progresso)
                    cor = (0, 220, 220)
                    if decisao:
                        decidir(*decisao, reconhecedor.nomes, sala_id)
                        cor = ((0, 200, 0) if luz["estado"] == "verde"
                               else (0, 0, 255))

                x, y, w, h = rosto["caixa"]
                cv2.rectangle(frame, (x, y), (x + w, y + h), cor, 2)
                cv2.putText(frame, f"dist: {distancia:.1f}", (x, y + h + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)
                yield frame_para_jpeg(frame)
        finally:
            camera.fechar()


@bp.route("/video/totem/<int:sala_id>")
def video_totem(sala_id):
    exigir_equipe()
    return Response(gerar_video(sala_id),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@bp.route("/video/testes")
def video_testes():
    exigir_equipe()
    return Response(gerar_video(None),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


# ------------------------------------------------- quadro avulso (cadastro)
#
# Quando o computador não tem webcam (ex.: celular com DroidCam), a página
# "Meu rosto" pede quadros da câmera do servidor, um por vez. Uma thread
# mantém a câmera aberta enquanto chegam pedidos e a solta depois de alguns
# segundos parada, para o totem e os testes poderem usá-la.

OCIOSO_LEITOR = 10  # segundos sem pedidos até soltar a câmera
leitor = {"ativo": False, "frame": None, "erro": None, "pedido": 0.0}
trava_leitor = threading.Lock()


def _ler_continuamente():
    try:
        camera = Camera(config["fonte"], config["rotacao"])
    except RuntimeError as e:
        with trava_leitor:
            leitor.update(ativo=False, erro=str(e))
        trava_camera.release()
        return
    try:
        while True:
            frame = camera.ler()
            with trava_leitor:
                if frame is not None:
                    leitor["frame"] = frame
                if time.time() - leitor["pedido"] > OCIOSO_LEITOR:
                    leitor.update(ativo=False, frame=None)
                    break
    finally:
        camera.fechar()
        trava_camera.release()


def pedido_local():
    """True se a página foi aberta no próprio servidor (não em outro aparelho)."""
    import socket
    proprios = {"127.0.0.1", "::1"}
    try:
        proprios.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    return request.remote_addr in proprios


@bp.route("/camera/quadro")
def quadro_camera():
    if g.get("usuario") is None:
        abort(401)
    if not pedido_local():
        return jsonify(erro="A câmera do servidor só pode ser usada no "
                            "próprio computador do servidor."), 403
    with trava_leitor:
        leitor["pedido"] = time.time()
        if not leitor["ativo"]:
            if not trava_camera.acquire(timeout=3):
                return jsonify(erro="A câmera está em uso pelo totem ou pelos "
                                    "testes. Feche essa página e tente de novo."), 409
            leitor.update(ativo=True, frame=None, erro=None)
            threading.Thread(target=_ler_continuamente, daemon=True).start()

    limite = time.time() + 10
    while time.time() < limite:
        with trava_leitor:
            frame, erro = leitor["frame"], leitor["erro"]
        if frame is not None:
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return Response(jpeg.tobytes(), mimetype="image/jpeg",
                            headers={"Cache-Control": "no-store"})
        if erro:
            return jsonify(erro=erro), 503
        time.sleep(0.05)
    return jsonify(erro="Sem imagem da câmera do servidor."), 504


# ---------------------------------------------------------------- totem na tela

@bp.route("/totem/<int:sala_id>")
def totem_tela(sala_id):
    exigir_equipe()
    with banco.conexao() as db:
        sala = db.execute("SELECT * FROM salas WHERE id = ?",
                          (sala_id,)).fetchone()
        if sala is None:
            abort(404)
        aula = banco.aula_vigente(db, sala_id, datetime.now())
    return render_template("totem.html", sala=sala, aula=aula,
                           frames=FRAMES_PARA_CONFIRMAR)


@bp.route("/totem/<int:sala_id>/estado")
def totem_estado(sala_id):
    exigir_equipe()
    with banco.conexao() as db:
        aula = banco.aula_vigente(db, sala_id, datetime.now())
        presentes = []
        if aula:
            presentes = [dict(r) for r in db.execute("""
                SELECT u.nome, p.hora, p.situacao FROM presencas p
                JOIN usuarios u ON u.id = p.usuario_id
                WHERE p.horario_id = ? AND p.data = ? ORDER BY p.hora DESC""",
                (aula["id"], datetime.now().strftime("%Y-%m-%d")))]
    return jsonify(luz=estado_luz(), presentes=presentes,
                   aula=aula and {"disciplina": aula["disciplina"],
                                  "inicio": aula["inicio"], "fim": aula["fim"]})


# ---------------------------------------------------------------- testes

def finalizar_tentativa(decisao, nome_reconhecido):
    """Grava a tentativa em andamento (chamar com trava_estado)."""
    global tentativa, ultimo_resultado
    t = tentativa
    tentativa = None
    caso = CASOS_POR_ID[t["caso"]]
    confiancas = t["confiancas"]

    # sem decisão: registra o nome que o modelo mais "chutou" (se houve rosto)
    if nome_reconhecido is None and t["previstos"]:
        nome_reconhecido = Counter(t["previstos"]).most_common(1)[0][0]

    resultado = {
        "id": int(time.time() * 1000),
        "data": time.strftime("%Y-%m-%d %H:%M:%S"),
        "caso": caso["id"],
        "grupo": caso["grupo"],
        "participante": t["participante"],
        "tentativa": t["numero"],
        "esperado": caso["esperado"],
        "decisao": decisao,
        "nome_reconhecido": nome_reconhecido,
        "classificacao": classificar(caso, t["participante"], decisao,
                                     nome_reconhecido),
        "tempo": round(time.time() - t["inicio"], 2),
        "frames_com_rosto": len(confiancas),
        "confianca_media": (round(sum(confiancas) / len(confiancas), 1)
                            if confiancas else None),
        "confianca_min": round(min(confiancas), 1) if confiancas else None,
    }
    resultados = carregar_resultados()
    resultados.append(resultado)
    salvar_resultados(resultados)
    ultimo_resultado = resultado


def verificar_timeout():
    with trava_estado:
        if (tentativa is not None
                and time.time() - tentativa["inicio"] > TIMEOUT_TENTATIVA):
            finalizar_tentativa("sem_decisao", None)


@bp.route("/testes")
def pagina_testes():
    exigir_equipe()
    return render_template(
        "testes.html",
        casos=CASOS, nomes_decisao=NOMES_DECISAO,
        frames=FRAMES_PARA_CONFIRMAR,
        tentativas_por_caso=TENTATIVAS_POR_CASO,
        timeout=TIMEOUT_TENTATIVA,
        config=carregar_relatorio_config(),
        tem_modelo=Reconhecedor().pronto,
    )


@bp.route("/testes/dados")
def testes_dados():
    """Tudo que a página de testes precisa para se redesenhar."""
    exigir_equipe()
    verificar_timeout()
    pessoas = carregar_pessoas()
    resultados = carregar_resultados()

    contagem = Counter((r["caso"], r["participante"]) for r in resultados)
    matriz = {
        c["id"]: {p: contagem[(c["id"], p)]
                  for p in participantes_do_caso(c, pessoas)}
        for c in CASOS
    }
    with trava_estado:
        t = None
        if tentativa is not None:
            t = {k: tentativa[k] for k in ("caso", "participante", "numero")}
            t["decorrido"] = round(time.time() - tentativa["inicio"], 1)
        return jsonify(
            luz=estado_luz(),
            tentativa=t,
            ultimo=ultimo_resultado,
            matriz=matriz,
            geral=calcular_metricas(resultados),
            por_caso=metricas_por(resultados, "caso"),
            resultados=resultados[::-1],
        )


@bp.route("/testes/iniciar", methods=["POST"])
def testes_iniciar():
    global tentativa
    exigir_equipe()
    dados = request.get_json(force=True)
    caso = CASOS_POR_ID.get(dados.get("caso"))
    participante = dados.get("participante")
    if caso is None or participante not in participantes_do_caso(
            caso, carregar_pessoas()):
        return jsonify(erro="Caso ou participante inválido."), 400

    feitas = sum(1 for r in carregar_resultados()
                 if r["caso"] == caso["id"] and r["participante"] == participante)
    with trava_estado:
        if tentativa is not None:
            return jsonify(erro="Já existe uma tentativa em andamento."), 409
        tentativa = {
            "caso": caso["id"], "participante": participante,
            "numero": feitas + 1, "inicio": time.time(),
            "confiancas": [], "previstos": [],
        }
        # começa do zero: apaga a luz e zera a contagem de frames
        luz.update(estado="aguardando", progresso=0, ate=0.0, reiniciar=True)
    return jsonify(ok=True)


@bp.route("/testes/cancelar", methods=["POST"])
def testes_cancelar():
    global tentativa
    exigir_equipe()
    with trava_estado:
        tentativa = None
    return jsonify(ok=True)


@bp.route("/testes/remover/<int:id_resultado>", methods=["POST"])
def testes_remover(id_resultado):
    global ultimo_resultado
    exigir_equipe()
    resultados = [r for r in carregar_resultados() if r["id"] != id_resultado]
    salvar_resultados(resultados)
    if ultimo_resultado and ultimo_resultado["id"] == id_resultado:
        ultimo_resultado = None
    return jsonify(ok=True)


@bp.route("/testes/limpar", methods=["POST"])
def testes_limpar():
    global ultimo_resultado
    exigir_equipe()
    salvar_resultados([])
    ultimo_resultado = None
    return jsonify(ok=True)


@bp.route("/testes/csv")
def testes_csv():
    exigir_equipe()
    colunas = ["data", "caso", "grupo", "participante", "tentativa",
               "esperado", "decisao", "nome_reconhecido", "classificacao",
               "tempo", "frames_com_rosto", "confianca_media", "confianca_min"]
    saida = io.StringIO()
    # ";" e BOM para o Excel em português abrir certinho
    escritor = csv.DictWriter(saida, fieldnames=colunas, delimiter=";",
                              extrasaction="ignore")
    escritor.writeheader()
    escritor.writerows(carregar_resultados())
    dados = ("﻿" + saida.getvalue()).encode("utf-8")
    return send_file(io.BytesIO(dados), mimetype="text/csv",
                     as_attachment=True, download_name="resultados_testes.csv")


@bp.route("/testes/relatorio", methods=["POST"])
def testes_relatorio():
    exigir_equipe()
    # python-docx e matplotlib só são exigidos aqui
    from relatorio import gerar_docx, gerar_latex

    cfg = {k: request.form.get(k, "").strip() for k in
           ("titulo", "autor", "curso", "instituicao", "cidade", "camera")}
    cfg["anonimizar"] = request.form.get("anonimizar") == "on"
    with open(RELATORIO_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    gerar = gerar_latex if request.form.get("formato") == "latex" else gerar_docx
    arquivo = gerar(cfg, parametros_do_prototipo(), carregar_resultados(),
                    carregar_pessoas())
    return send_file(arquivo, as_attachment=True,
                     download_name=os.path.basename(arquivo))
