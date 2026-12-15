# -*- coding: utf-8 -*-
"""
Sistema de chamada por reconhecimento facial: servidor web.

- Aluno: primeiro acesso com matrícula e senha, cadastro do próprio rosto
  pela câmera do celular/notebook (cadastro guiado) e consulta da frequência.
- Professor: disciplinas, horários e salas, alunos, chamada de cada aula
  (com correção manual), frequência, exportação e aprovação dos rostos.
- Administração: usuários, salas e tokens dos totens, testes do TCC.
- API dos totens (totem.py, no Raspberry de cada sala): baixa os rostos da
  sala e envia as presenças.

Uso:
    python app.py                                  # webcam do notebook
    python app.py http://192.168.0.102:4747/video 90   # celular (fase 1)
    python app.py --https                          # para o aluno usar a
                                                   # câmera do celular

Depois abra http://localhost:5000 no navegador.
"""

import io
import os
import csv
import time
import shutil
import argparse
import threading
from datetime import date, datetime
from functools import wraps

import cv2
import numpy as np
from flask import (Flask, abort, flash, g, jsonify, redirect, render_template,
                   request, send_file, session, url_for)

import banco
import camera_web
from modelo import (BASE_DIR, DATASET_DIR, ETAPAS, NUM_AMOSTRAS,
                    GuiaCadastro, apagar_fotos, caminho_foto,
                    caminho_modelo_pessoa, criar_modelo_pessoa, ler_foto,
                    salvar_fotos, treinar_modelo)
from rosto import carregar_detector, detectar_rosto, recortar_alinhado
from video import adicionar_argumentos_video

# O rosto cadastrado pelo aluno só entra no reconhecimento depois que um
# professor ou a administração confere as fotos. Evita que alguém cadastre
# o rosto de outra pessoa (ou uma foto) na matrícula de um colega.
EXIGIR_APROVACAO = True
SENHA_MINIMA = 6
SEGREDO_PATH = os.path.join(BASE_DIR, "segredo.key")


def carregar_segredo():
    """Chave das sessões; criada na primeira execução."""
    if not os.path.exists(SEGREDO_PATH):
        with open(SEGREDO_PATH, "wb") as f:
            f.write(os.urandom(32))
    with open(SEGREDO_PATH, "rb") as f:
        return f.read()


app = Flask(__name__)
app.secret_key = carregar_segredo()
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
                  MAX_CONTENT_LENGTH=4 * 1024 * 1024)
app.register_blueprint(camera_web.bp)
banco.inicializar()

trava_treino = threading.Lock()


@app.template_filter("data_br")
def data_br(valor):
    if not valor:
        return ""
    return datetime.strptime(str(valor)[:10], "%Y-%m-%d").strftime("%d/%m/%Y")


@app.context_processor
def contexto():
    return {"eu": g.get("usuario"), "DIAS": banco.DIAS, "PAPEIS": banco.PAPEIS}


def retreinar():
    """Treina o modelo do servidor com todos os rostos aprovados."""
    with trava_treino, banco.conexao() as db:
        treinar_modelo(banco.rostos_aprovados(db))


# ---------------------------------------------------------------- acesso

def usuario_logado():
    if "usuario" not in g:
        g.usuario = None
        if session.get("uid"):
            with banco.conexao() as db:
                g.usuario = banco.usuario(db, session["uid"])
    return g.usuario


def exige(*papeis):
    """Exige login; com papéis, só eles (a administração entra em tudo)."""
    def decorador(func):
        @wraps(func)
        def envolvida(*args, **kwargs):
            u = usuario_logado()
            if u is None:
                return redirect(url_for("entrar", proximo=request.path))
            if papeis and u["papel"] not in papeis and u["papel"] != "admin":
                abort(403)
            return func(*args, **kwargs)
        return envolvida
    return decorador


@app.before_request
def carregar_usuario():
    usuario_logado()


@app.errorhandler(403)
def proibido(_):
    return render_template("erro.html", titulo="Sem acesso",
                           texto="Sua conta não tem acesso a esta página."), 403


@app.errorhandler(404)
def nao_encontrado(_):
    return render_template("erro.html", titulo="Página não encontrada",
                           texto="O endereço não existe ou foi removido."), 404


@app.route("/")
def inicio():
    u = usuario_logado()
    if u is None:
        return redirect(url_for("entrar"))
    return redirect(url_for({"aluno": "aluno", "professor": "professor",
                             "admin": "admin"}[u["papel"]]))


@app.route("/entrar", methods=["GET", "POST"])
def entrar():
    erro = None
    if request.method == "POST":
        matricula = request.form.get("matricula", "")
        senha = request.form.get("senha", "")
        with banco.conexao() as db:
            u = banco.autenticar(db, matricula, senha)
        if u is None:
            erro = ("Matrícula ou senha incorretas. No primeiro acesso, "
                    "crie sua senha em \"Primeiro acesso\".")
        else:
            session.clear()
            session["uid"] = u["id"]
            if senha == "admin":
                flash("Troque a senha padrão antes de continuar.")
                return redirect(url_for("conta"))
            proximo = request.args.get("proximo", "")
            return redirect(proximo if proximo.startswith("/") else url_for("inicio"))
    return render_template("entrar.html", erro=erro)


@app.route("/primeiro-acesso", methods=["GET", "POST"])
def primeiro_acesso():
    """Aluno cria a senha. Se a matrícula já foi lançada por um professor,
    só define a senha; senão, cria a conta de aluno."""
    erro = None
    form = request.form
    if request.method == "POST":
        matricula = form.get("matricula", "").strip()
        nome = form.get("nome", "").strip()
        senha = form.get("senha", "")
        if not matricula or len(senha) < SENHA_MINIMA:
            erro = f"Informe a matrícula e uma senha com pelo menos {SENHA_MINIMA} caracteres."
        elif senha != form.get("confirmar", ""):
            erro = "As duas senhas não são iguais."
        else:
            with banco.conexao() as db:
                u = banco.usuario_por_matricula(db, matricula)
                if u and u["senha_hash"]:
                    erro = ("Essa matrícula já tem senha. Entre com ela ou "
                            "peça à secretaria para redefinir.")
                elif u:
                    banco.definir_senha(db, u["id"], senha)
                    uid = u["id"]
                elif not nome:
                    erro = "Informe seu nome completo."
                else:
                    uid = banco.criar_usuario(db, matricula, nome, "aluno", senha)
            if not erro:
                session.clear()
                session["uid"] = uid
                flash("Conta criada. Agora cadastre seu rosto para a chamada.")
                return redirect(url_for("rosto"))
    return render_template("primeiro_acesso.html", erro=erro, form=form)


@app.route("/sair", methods=["POST"])
def sair():
    session.clear()
    return redirect(url_for("entrar"))


@app.route("/conta", methods=["GET", "POST"])
@exige()
def conta():
    erro = None
    if request.method == "POST":
        nova = request.form.get("nova", "")
        with banco.conexao() as db:
            if not banco.autenticar(db, g.usuario["matricula"],
                                    request.form.get("atual", "")):
                erro = "A senha atual está incorreta."
            elif len(nova) < SENHA_MINIMA or nova == "admin":
                erro = f"A nova senha precisa ter pelo menos {SENHA_MINIMA} caracteres."
            elif nova != request.form.get("confirmar", ""):
                erro = "As duas senhas não são iguais."
            else:
                banco.definir_senha(db, g.usuario["id"], nova)
                flash("Senha alterada.")
                return redirect(url_for("inicio"))
    return render_template("conta.html", erro=erro)


# ---------------------------------------------------------------- aluno

@app.route("/aluno")
@exige("aluno")
def aluno():
    with banco.conexao() as db:
        resumo = banco.presencas_do_aluno(db, g.usuario["id"])
        proximas = banco.proximas_aulas(
            db, [r["disciplina"]["id"] for r in resumo])
        entradas = db.execute("""
            SELECT p.*, d.nome AS disciplina, s.nome AS sala FROM presencas p
            JOIN horarios h ON h.id = p.horario_id
            JOIN disciplinas d ON d.id = h.disciplina_id
            JOIN salas s ON s.id = h.sala_id
            WHERE p.usuario_id = ? ORDER BY p.data DESC, p.hora DESC LIMIT 8""",
            (g.usuario["id"],)).fetchall()
    return render_template("aluno.html", resumo=resumo, proximas=proximas[:4],
                           entradas=entradas)


# ---------------------------------------------------------------- rosto

# cadastro de rosto em andamento: {usuario_id: {"guia", "fotos"}}
cadastros = {}
trava_cadastros = threading.Lock()
_detector = None


def detector():
    global _detector
    if _detector is None:
        _detector = carregar_detector()
    return _detector


@app.route("/rosto")
@exige()
def rosto():
    return render_template("rosto.html", etapas=ETAPAS, total=NUM_AMOSTRAS,
                           exigir_aprovacao=EXIGIR_APROVACAO)


@app.route("/rosto/iniciar", methods=["POST"])
@exige()
def rosto_iniciar():
    if not request.get_json(force=True).get("consentimento"):
        return jsonify(erro="É preciso concordar com o uso da imagem."), 400
    with banco.conexao() as db:
        db.execute("UPDATE usuarios SET consentimento_em = "
                   "datetime('now', 'localtime') WHERE id = ?",
                   (g.usuario["id"],))
    with trava_cadastros:
        cadastros[g.usuario["id"]] = {"guia": GuiaCadastro(), "fotos": []}
    return jsonify(ok=True)


@app.route("/rosto/quadro", methods=["POST"])
@exige()
def rosto_quadro():
    """Recebe um quadro (JPEG) da câmera do navegador e avança o cadastro."""
    uid = g.usuario["id"]
    cad = cadastros.get(uid)
    if cad is None:
        return jsonify(erro="Cadastro não iniciado."), 409
    frame = cv2.imdecode(np.frombuffer(request.get_data(), np.uint8),
                         cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(erro="Imagem inválida."), 400

    r = detectar_rosto(detector(), frame)
    guia = cad["guia"]
    salvou = False
    with trava_cadastros:
        if r is not None and guia.processar(r):
            cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            cad["fotos"].append(recortar_alinhado(cinza, r))
            salvou = True
        concluido = guia.concluido
        fotos = cad["fotos"]
        if concluido:
            cadastros.pop(uid, None)

    resposta = {**guia.status(), "salvou": salvou, "rosto": None,
                "concluido": concluido}
    if r is not None:
        x, y, w, h = r["caixa"]
        alt, larg = frame.shape[:2]
        resposta["rosto"] = [x / larg, y / alt, w / larg, h / alt]
    if concluido:
        pasta = os.path.join(DATASET_DIR, str(uid))
        salvar_fotos(pasta, fotos)
        criar_modelo_pessoa(pasta)   # histogramas LBP, sem as imagens
        aprovado = not EXIGIR_APROVACAO or g.usuario["papel"] == "admin"
        with banco.conexao() as db:
            banco.definir_rosto(db, uid, "aprovado" if aprovado else "pendente")
        if aprovado or g.usuario["rosto"] == "aprovado":
            retreinar()  # tira o modelo antigo da base (ou põe o novo)
        if aprovado:
            apagar_fotos(pasta)   # sem conferência, as fotos não são mais usadas
        resposta["situacao"] = "aprovado" if aprovado else "pendente"
    return jsonify(resposta)


@app.route("/rosto/pular", methods=["POST"])
@exige()
def rosto_pular():
    cad = cadastros.get(g.usuario["id"])
    if cad:
        cad["guia"].pular()
    return jsonify(ok=True)


@app.route("/rosto/apagar", methods=["POST"])
@exige()
def rosto_apagar():
    """O titular apaga a própria biometria (LGPD)."""
    uid = g.usuario["id"]
    shutil.rmtree(os.path.join(DATASET_DIR, str(uid)), ignore_errors=True)
    with banco.conexao() as db:
        banco.definir_rosto(db, uid, "sem")
        db.execute("UPDATE usuarios SET consentimento_em = NULL WHERE id = ?",
                   (uid,))
    if g.usuario["rosto"] == "aprovado":
        retreinar()
    flash("Seu rosto foi apagado do sistema.")
    return redirect(url_for("inicio"))


@app.template_global()
def amostras_rosto(usuario_id, quantas):
    """Números de algumas fotos do cadastro, espalhadas entre a de frente e
    as das voltas (que cobrem lados, cima/baixo e diagonais)."""
    pasta = os.path.join(DATASET_DIR, str(usuario_id))
    total = len([a for a in os.listdir(pasta) if a.endswith(".png.enc")]
                ) if os.path.isdir(pasta) else 0
    if total <= quantas:
        return list(range(total))
    return sorted({round(i * (total - 1) / (quantas - 1))
                   for i in range(quantas)})


def pode_ver_rosto(db, usuario_id):
    u = g.usuario
    if u["papel"] == "admin" or u["id"] == usuario_id:
        return True
    return u["papel"] == "professor" and db.execute("""
        SELECT 1 FROM matriculas m JOIN disciplinas d ON d.id = m.disciplina_id
        WHERE m.aluno_id = ? AND d.professor_id = ?""",
        (usuario_id, u["id"])).fetchone() is not None


@app.route("/rosto/foto/<int:usuario_id>/<int:n>.png")
@exige()
def rosto_foto(usuario_id, n):
    with banco.conexao() as db:
        if not pode_ver_rosto(db, usuario_id):
            abort(403)
    caminho = caminho_foto(os.path.join(DATASET_DIR, str(usuario_id)), n)
    if not os.path.exists(caminho):
        abort(404)
    resposta = send_file(io.BytesIO(ler_foto(caminho)), mimetype="image/png")
    # a foto só existe em claro na memória: o navegador não deve guardá-la
    resposta.headers["Cache-Control"] = "no-store"
    return resposta


@app.route("/rostos")
@exige("professor")
def rostos():
    """Rostos aguardando conferência (do professor: só os seus alunos)."""
    with banco.conexao() as db:
        if g.usuario["papel"] == "admin":
            pendentes = db.execute(
                "SELECT * FROM usuarios WHERE rosto = 'pendente' "
                "ORDER BY rosto_em").fetchall()
        else:
            pendentes = db.execute("""
                SELECT DISTINCT u.* FROM usuarios u
                JOIN matriculas m ON m.aluno_id = u.id
                JOIN disciplinas d ON d.id = m.disciplina_id
                WHERE u.rosto = 'pendente' AND d.professor_id = ?
                ORDER BY u.rosto_em""", (g.usuario["id"],)).fetchall()
    return render_template("rostos.html", pendentes=pendentes)


@app.route("/rostos/<int:usuario_id>/<acao>", methods=["POST"])
@exige("professor")
def rostos_decidir(usuario_id, acao):
    if acao not in ("aprovar", "recusar"):
        abort(404)
    with banco.conexao() as db:
        if not pode_ver_rosto(db, usuario_id):
            abort(403)
        u = banco.usuario(db, usuario_id)
        banco.definir_rosto(db, usuario_id,
                            "aprovado" if acao == "aprovar" else "recusado")
    pasta = os.path.join(DATASET_DIR, str(usuario_id))
    if acao == "recusar":
        shutil.rmtree(pasta, ignore_errors=True)
    retreinar()
    if acao == "aprovar":
        apagar_fotos(pasta)   # conferido: fica só o modelo da pessoa
    flash(f"Rosto de {u['nome']} {'aprovado' if acao == 'aprovar' else 'recusado'}.")
    return redirect(url_for("rostos"))


# ---------------------------------------------------------------- professor

def disciplinas_visiveis(db):
    if g.usuario["papel"] == "admin":
        return db.execute("""SELECT d.*, u.nome AS professor FROM disciplinas d
                             JOIN usuarios u ON u.id = d.professor_id
                             ORDER BY d.nome""").fetchall()
    return db.execute("""SELECT d.*, u.nome AS professor FROM disciplinas d
                         JOIN usuarios u ON u.id = d.professor_id
                         WHERE d.professor_id = ? ORDER BY d.nome""",
                      (g.usuario["id"],)).fetchall()


def disciplina_ou_404(db, disciplina_id):
    d = db.execute("""SELECT d.*, u.nome AS professor FROM disciplinas d
                      JOIN usuarios u ON u.id = d.professor_id
                      WHERE d.id = ?""", (disciplina_id,)).fetchone()
    if d is None:
        abort(404)
    if g.usuario["papel"] != "admin" and d["professor_id"] != g.usuario["id"]:
        abort(403)
    return d


@app.route("/professor")
@exige("professor")
def professor():
    with banco.conexao() as db:
        disciplinas = disciplinas_visiveis(db)
        proximas = banco.proximas_aulas(db, [d["id"] for d in disciplinas])
        alunos = {d["id"]: len(banco.alunos_da_disciplina(db, d["id"]))
                  for d in disciplinas}
        professores = db.execute(
            "SELECT * FROM usuarios WHERE papel = 'professor' ORDER BY nome"
        ).fetchall()
    return render_template("professor.html", disciplinas=disciplinas,
                           proximas=proximas[:5], alunos=alunos,
                           professores=professores,
                           pendentes=contar_pendentes())


def contar_pendentes():
    with banco.conexao() as db:
        if g.usuario["papel"] == "admin":
            return db.execute("SELECT COUNT(*) FROM usuarios "
                              "WHERE rosto = 'pendente'").fetchone()[0]
        return db.execute("""
            SELECT COUNT(DISTINCT u.id) FROM usuarios u
            JOIN matriculas m ON m.aluno_id = u.id
            JOIN disciplinas d ON d.id = m.disciplina_id
            WHERE u.rosto = 'pendente' AND d.professor_id = ?""",
            (g.usuario["id"],)).fetchone()[0]


@app.route("/disciplinas", methods=["POST"])
@exige("professor")
def disciplina_criar():
    f = request.form
    professor_id = g.usuario["id"]
    if g.usuario["papel"] == "admin":
        professor_id = int(f.get("professor_id") or 0)
    if not f.get("codigo", "").strip() or not f.get("nome", "").strip() \
            or not professor_id:
        flash("Preencha o código, o nome e o professor da disciplina.")
        return redirect(url_for("professor"))
    try:
        with banco.conexao() as db:
            cur = db.execute("INSERT INTO disciplinas (codigo, nome, "
                             "professor_id) VALUES (?, ?, ?)",
                             (f["codigo"].strip(), f["nome"].strip(),
                              professor_id))
    except banco.sqlite3.IntegrityError:
        flash("Já existe uma disciplina com esse código.")
        return redirect(url_for("professor"))
    flash("Disciplina criada. Agora adicione os horários e os alunos.")
    return redirect(url_for("disciplina", disciplina_id=cur.lastrowid))


@app.route("/disciplinas/<int:disciplina_id>")
@exige("professor")
def disciplina(disciplina_id):
    hoje = date.today().isoformat()
    data = request.args.get("data") or hoje
    try:
        datetime.strptime(data, "%Y-%m-%d")
    except ValueError:
        data = hoje
    with banco.conexao() as db:
        d = disciplina_ou_404(db, disciplina_id)
        horarios = banco.horarios_da_disciplina(db, disciplina_id)
        aulas = banco.aulas_do_dia(db, disciplina_id, data)
        horario_id = request.args.get("horario", type=int)
        aula = next((a for a in aulas if a["id"] == horario_id),
                    aulas[0] if aulas else None)
        lista = banco.chamada(db, aula["id"], data, disciplina_id) if aula else []
        total_aulas, freq = banco.frequencia(db, disciplina_id)
        salas = db.execute("SELECT * FROM salas ORDER BY nome").fetchall()
        lista_alunos = {a["id"]: a for a in
                        banco.alunos_da_disciplina(db, disciplina_id)}
    return render_template(
        "disciplina.html", d=d, horarios=horarios, aulas=aulas, aula=aula,
        data=data, hoje=hoje, lista=lista, total_aulas=total_aulas,
        freq=freq, salas=salas, lista_alunos=lista_alunos,
        dia_semana=datetime.strptime(data, "%Y-%m-%d").weekday())


@app.route("/disciplinas/<int:disciplina_id>/chamada")
@exige("professor")
def disciplina_chamada(disciplina_id):
    """Lista da chamada em JSON (a página atualiza sozinha)."""
    with banco.conexao() as db:
        disciplina_ou_404(db, disciplina_id)
        return jsonify(banco.chamada(db, request.args.get("horario", type=int),
                                     request.args.get("data", ""),
                                     disciplina_id))


@app.route("/disciplinas/<int:disciplina_id>/marcar", methods=["POST"])
@exige("professor")
def disciplina_marcar(disciplina_id):
    dados = request.get_json(force=True)
    with banco.conexao() as db:
        disciplina_ou_404(db, disciplina_id)
        horario = db.execute("SELECT * FROM horarios WHERE id = ? AND "
                             "disciplina_id = ?",
                             (dados.get("horario"), disciplina_id)).fetchone()
        matriculado = db.execute("SELECT 1 FROM matriculas WHERE "
                                 "disciplina_id = ? AND aluno_id = ?",
                                 (disciplina_id, dados.get("aluno"))).fetchone()
        if not horario or not matriculado or dados.get("situacao") not in (
                "presente", "atrasado", "falta"):
            return jsonify(erro="Dados inválidos."), 400
        banco.marcar_manual(db, dados["aluno"], horario["id"], dados["data"],
                            dados["situacao"])
    return jsonify(ok=True)


@app.route("/disciplinas/<int:disciplina_id>/alunos", methods=["POST"])
@exige("professor")
def disciplina_alunos(disciplina_id):
    """Matricula alunos: uma linha por aluno, "matrícula" ou
    "matrícula; nome" (o nome cria a conta se ela ainda não existir)."""
    adicionados, faltando = 0, []
    with banco.conexao() as db:
        disciplina_ou_404(db, disciplina_id)
        for linha in request.form.get("lista", "").splitlines():
            partes = [p.strip() for p in linha.replace(",", ";").split(";", 1)]
            if not partes[0]:
                continue
            u = banco.usuario_por_matricula(db, partes[0])
            if u is None and len(partes) > 1 and partes[1]:
                uid = banco.criar_usuario(db, partes[0], partes[1], "aluno")
            elif u is not None and u["papel"] == "aluno":
                uid = u["id"]
            else:
                faltando.append(partes[0])
                continue
            adicionados += db.execute(
                "INSERT OR IGNORE INTO matriculas VALUES (?, ?)",
                (disciplina_id, uid)).rowcount
    msg = f"{adicionados} aluno(s) matriculado(s)."
    if faltando:
        msg += (" Não encontrei: " + ", ".join(faltando)
                + ". Para criar a conta, escreva \"matrícula; nome\".")
    flash(msg)
    return redirect(url_for("disciplina", disciplina_id=disciplina_id) + "#alunos")


@app.route("/disciplinas/<int:disciplina_id>/alunos/<int:aluno_id>/remover",
           methods=["POST"])
@exige("professor")
def disciplina_aluno_remover(disciplina_id, aluno_id):
    with banco.conexao() as db:
        disciplina_ou_404(db, disciplina_id)
        db.execute("DELETE FROM matriculas WHERE disciplina_id = ? AND "
                   "aluno_id = ?", (disciplina_id, aluno_id))
    return redirect(url_for("disciplina", disciplina_id=disciplina_id) + "#alunos")


@app.route("/disciplinas/<int:disciplina_id>/horarios", methods=["POST"])
@exige("professor")
def disciplina_horario(disciplina_id):
    f = request.form
    try:
        dia = int(f["dia"])
        inicio, fim = f["inicio"], f["fim"]
        datetime.strptime(inicio, "%H:%M")
        datetime.strptime(fim, "%H:%M")
        assert 0 <= dia <= 6 and inicio < fim
    except (KeyError, ValueError, AssertionError):
        flash("Horário inválido: confira o dia e se o início vem antes do fim.")
        return redirect(url_for("disciplina", disciplina_id=disciplina_id) + "#horarios")
    with banco.conexao() as db:
        disciplina_ou_404(db, disciplina_id)
        db.execute("INSERT INTO horarios (disciplina_id, sala_id, dia_semana, "
                   "inicio, fim) VALUES (?, ?, ?, ?, ?)",
                   (disciplina_id, int(f["sala"]), dia, inicio, fim))
    return redirect(url_for("disciplina", disciplina_id=disciplina_id) + "#horarios")


@app.route("/disciplinas/<int:disciplina_id>/horarios/<int:horario_id>/remover",
           methods=["POST"])
@exige("professor")
def disciplina_horario_remover(disciplina_id, horario_id):
    with banco.conexao() as db:
        disciplina_ou_404(db, disciplina_id)
        db.execute("DELETE FROM horarios WHERE id = ? AND disciplina_id = ?",
                   (horario_id, disciplina_id))
    flash("Horário removido, junto com as presenças registradas nele.")
    return redirect(url_for("disciplina", disciplina_id=disciplina_id) + "#horarios")


@app.route("/disciplinas/<int:disciplina_id>/excluir", methods=["POST"])
@exige("professor")
def disciplina_excluir(disciplina_id):
    with banco.conexao() as db:
        d = disciplina_ou_404(db, disciplina_id)
        db.execute("DELETE FROM disciplinas WHERE id = ?", (disciplina_id,))
    flash(f"Disciplina {d['nome']} excluída.")
    return redirect(url_for("professor"))


@app.route("/disciplinas/<int:disciplina_id>/frequencia.csv")
@exige("professor")
def disciplina_csv(disciplina_id):
    """Uma linha por aluno e uma coluna por aula (P, A ou F), para o Excel."""
    with banco.conexao() as db:
        d = disciplina_ou_404(db, disciplina_id)
        aulas = banco.aulas_dadas(db, disciplina_id)
        marcas = {(p["usuario_id"], p["horario_id"], p["data"]): p["situacao"]
                  for p in db.execute("""
                      SELECT p.* FROM presencas p JOIN horarios h
                      ON h.id = p.horario_id WHERE h.disciplina_id = ?""",
                      (disciplina_id,))}
        total, freq = banco.frequencia(db, disciplina_id)
    saida = io.StringIO()
    escritor = csv.writer(saida, delimiter=";")
    escritor.writerow(["matricula", "nome"]
                      + [f"{data_br(a['data'])} {a['inicio']}" for a in aulas]
                      + ["presencas", "faltas", "frequencia_%"])
    for f in freq:
        linha = [f["matricula"], f["nome"]]
        for a in aulas:
            s = marcas.get((f["id"], a["horario_id"], a["data"]))
            linha.append({"presente": "P", "atrasado": "A"}.get(s, "F"))
        escritor.writerow(linha + [f["presencas"], f["faltas"],
                                   "" if f["pct"] is None else f["pct"]])
    dados = ("﻿" + saida.getvalue()).encode("utf-8")
    return send_file(io.BytesIO(dados), mimetype="text/csv", as_attachment=True,
                     download_name=f"frequencia_{d['codigo']}.csv")


# ---------------------------------------------------------------- administração

@app.route("/admin")
@exige("admin")
def admin():
    with banco.conexao() as db:
        usuarios = db.execute("SELECT * FROM usuarios ORDER BY papel != 'admin', "
                              "papel != 'professor', nome").fetchall()
        salas = db.execute("SELECT * FROM salas ORDER BY nome").fetchall()
    return render_template("admin.html", usuarios=usuarios, salas=salas,
                           pendentes=contar_pendentes(),
                           servidor=request.host_url.rstrip("/"))


@app.route("/admin/usuarios", methods=["POST"])
@exige("admin")
def admin_usuario_criar():
    f = request.form
    if not all(f.get(k, "").strip() for k in ("matricula", "nome", "senha")) \
            or f.get("papel") not in banco.PAPEIS:
        flash("Preencha matrícula, nome, papel e senha.")
    else:
        try:
            with banco.conexao() as db:
                banco.criar_usuario(db, f["matricula"], f["nome"], f["papel"],
                                    f["senha"])
            flash(f"{banco.PAPEIS[f['papel']]} {f['nome']} criado.")
        except banco.sqlite3.IntegrityError:
            flash("Essa matrícula já existe.")
    return redirect(url_for("admin"))


@app.route("/admin/usuarios/<int:usuario_id>/senha", methods=["POST"])
@exige("admin")
def admin_usuario_senha(usuario_id):
    """Apaga a senha: a pessoa cria outra em "Primeiro acesso"."""
    with banco.conexao() as db:
        db.execute("UPDATE usuarios SET senha_hash = NULL WHERE id = ?",
                   (usuario_id,))
        u = banco.usuario(db, usuario_id)
    flash(f"Senha de {u['nome']} apagada. Peça para criar outra em "
          "\"Primeiro acesso\".")
    return redirect(url_for("admin"))


@app.route("/admin/usuarios/<int:usuario_id>/excluir", methods=["POST"])
@exige("admin")
def admin_usuario_excluir(usuario_id):
    if usuario_id == g.usuario["id"]:
        flash("Você não pode excluir a própria conta.")
        return redirect(url_for("admin"))
    try:
        with banco.conexao() as db:
            u = banco.usuario(db, usuario_id)
            db.execute("DELETE FROM usuarios WHERE id = ?", (usuario_id,))
    except banco.sqlite3.IntegrityError:
        flash("Esse professor tem disciplinas. Exclua ou passe as "
              "disciplinas para outro professor antes.")
        return redirect(url_for("admin"))
    shutil.rmtree(os.path.join(DATASET_DIR, str(usuario_id)), ignore_errors=True)
    if u["rosto"] == "aprovado":
        retreinar()
    flash(f"{u['nome']} excluído, com o rosto e as presenças.")
    return redirect(url_for("admin"))


@app.route("/admin/salas", methods=["POST"])
@exige("admin")
def admin_sala_criar():
    nome = request.form.get("nome", "").strip()
    try:
        with banco.conexao() as db:
            banco.criar_sala(db, nome)
        flash(f"{nome} criada. Use o token dela no totem.")
    except banco.sqlite3.IntegrityError:
        flash("Já existe uma sala com esse nome.")
    return redirect(url_for("admin") + "#salas")


@app.route("/admin/salas/<int:sala_id>/<acao>", methods=["POST"])
@exige("admin")
def admin_sala(sala_id, acao):
    with banco.conexao() as db:
        if acao == "excluir":
            db.execute("DELETE FROM salas WHERE id = ?", (sala_id,))
        elif acao == "novo-token":
            db.execute("UPDATE salas SET token = ? WHERE id = ?",
                       (banco.secrets.token_urlsafe(18), sala_id))
            flash("Token trocado. Atualize o totem dessa sala.")
        else:
            abort(404)
    return redirect(url_for("admin") + "#salas")


# ---------------------------------------------------------------- API dos totens

def sala_do_totem():
    with banco.conexao() as db:
        sala = banco.sala_por_token(db, request.headers.get("X-Totem-Token"))
        if sala is None:
            abort(401)
        db.execute("UPDATE salas SET ultimo_contato = datetime('now', "
                   "'localtime') WHERE id = ?", (sala["id"],))
    return sala


@app.route("/api/totem/pessoas")
def api_pessoas():
    """Quem o totem da sala precisa reconhecer (e a versão de cada rosto)."""
    sala = sala_do_totem()
    with banco.conexao() as db:
        pessoas = [{"id": p["id"], "nome": p["nome"], "versao": p["rosto_em"]}
                   for p in banco.pessoas_da_sala(db, sala["id"])]
    return jsonify(sala=sala["nome"], pessoas=pessoas,
                   hora_servidor=datetime.now().isoformat(timespec="seconds"))


@app.route("/api/totem/rosto/<int:usuario_id>.npz")
def api_rosto(usuario_id):
    """Modelo da pessoa (histogramas LBP, sem fotos) para o totem."""
    sala = sala_do_totem()
    with banco.conexao() as db:
        if usuario_id not in {p["id"] for p in banco.pessoas_da_sala(db, sala["id"])}:
            abort(404)
    caminho = caminho_modelo_pessoa(os.path.join(DATASET_DIR, str(usuario_id)))
    if not os.path.exists(caminho):
        abort(404)
    # decifra para enviar: cada totem cifra de novo com a própria chave
    return send_file(io.BytesIO(ler_foto(caminho)),
                     mimetype="application/octet-stream")


def momento_do_totem(dados):
    """Hora em que o totem leu o rosto (pode ser antes, se estava sem rede)."""
    try:
        return datetime.fromisoformat(dados["momento"])
    except (KeyError, TypeError, ValueError):
        return datetime.now()


@app.route("/api/totem/presenca", methods=["POST"])
def api_presenca():
    sala = sala_do_totem()
    dados = request.get_json(force=True)
    with banco.conexao() as db:
        r = banco.registrar_presenca_totem(
            db, sala["id"], int(dados["usuario_id"]), dados.get("confianca"),
            momento_do_totem(dados))
    return jsonify(r)


@app.route("/api/totem/leitura", methods=["POST"])
def api_leitura():
    """Rosto não reconhecido: só registra para auditoria."""
    sala = sala_do_totem()
    dados = request.get_json(force=True)
    with banco.conexao() as db:
        banco.registrar_leitura(db, sala["id"], momento_do_totem(dados), None,
                                "desconhecido", dados.get("confianca"))
    return jsonify(ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    adicionar_argumentos_video(parser)
    parser.add_argument("--https", action="store_true",
                        help="HTTPS com certificado temporário: necessário "
                             "para o navegador do celular liberar a câmera")
    parser.add_argument("--porta", type=int, default=5000)
    args = parser.parse_args()
    camera_web.configurar(args.fonte, args.rotacao)

    protocolo = "https" if args.https else "http"
    print(f"Fonte de vídeo: {args.fonte!r} | Rotação: {args.rotacao}°")
    print(f"Abra {protocolo}://localhost:{args.porta} no navegador")
    app.run(host="0.0.0.0", port=args.porta, threaded=True,
            ssl_context="adhoc" if args.https else None)
