# -*- coding: utf-8 -*-
"""Banco de dados (SQLite) e regras da chamada.

Tabelas:
    usuarios     alunos, professores e administradores (matrícula + senha)
    salas        cada sala tem um totem, identificado por um token
    disciplinas  com o professor responsável
    matriculas   alunos de cada disciplina
    horarios     dia da semana, início, fim e sala de cada aula
    presencas    uma por pessoa por aula (horário + data)
    leituras     tudo que os totens decidiram (auditoria)
"""

import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta

from werkzeug.security import check_password_hash, generate_password_hash

from modelo import BASE_DIR

DB_PATH = os.path.join(BASE_DIR, "sistema.db")

# O totem aceita presença a partir de ANTECEDENCIA minutos antes do início
# da aula. Até TOLERANCIA minutos depois do início conta como presente;
# depois disso, como atrasado (até o fim da aula).
ANTECEDENCIA_MIN = 15
TOLERANCIA_MIN = 15

DIAS = ["Segunda", "Terça", "Quarta", "Quinta", "Sexta", "Sábado", "Domingo"]
PAPEIS = {"aluno": "Aluno", "professor": "Professor", "admin": "Administração"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS usuarios (
    id INTEGER PRIMARY KEY,
    matricula TEXT NOT NULL UNIQUE,
    nome TEXT NOT NULL,
    papel TEXT NOT NULL CHECK (papel IN ('aluno', 'professor', 'admin')),
    senha_hash TEXT,
    rosto TEXT NOT NULL DEFAULT 'sem'
        CHECK (rosto IN ('sem', 'pendente', 'aprovado', 'recusado')),
    rosto_em TEXT,
    consentimento_em TEXT,
    criado_em TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE TABLE IF NOT EXISTS salas (
    id INTEGER PRIMARY KEY,
    nome TEXT NOT NULL UNIQUE,
    token TEXT NOT NULL UNIQUE,
    ultimo_contato TEXT
);
CREATE TABLE IF NOT EXISTS disciplinas (
    id INTEGER PRIMARY KEY,
    codigo TEXT NOT NULL UNIQUE,
    nome TEXT NOT NULL,
    professor_id INTEGER NOT NULL REFERENCES usuarios(id)
);
CREATE TABLE IF NOT EXISTS matriculas (
    disciplina_id INTEGER NOT NULL REFERENCES disciplinas(id) ON DELETE CASCADE,
    aluno_id INTEGER NOT NULL REFERENCES usuarios(id) ON DELETE CASCADE,
    PRIMARY KEY (disciplina_id, aluno_id)
);
CREATE TABLE IF NOT EXISTS horarios (
    id INTEGER PRIMARY KEY,
    disciplina_id INTEGER NOT NULL REFERENCES disciplinas(id) ON DELETE CASCADE,
    sala_id INTEGER NOT NULL REFERENCES salas(id) ON DELETE CASCADE,
    dia_semana INTEGER NOT NULL CHECK (dia_semana BETWEEN 0 AND 6),
    inicio TEXT NOT NULL,
    fim TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS presencas (
    id INTEGER PRIMARY KEY,
    usuario_id INTEGER NOT NULL REFERENCES usuarios(id) ON DELETE CASCADE,
    horario_id INTEGER NOT NULL REFERENCES horarios(id) ON DELETE CASCADE,
    data TEXT NOT NULL,
    hora TEXT NOT NULL,
    situacao TEXT NOT NULL CHECK (situacao IN ('presente', 'atrasado')),
    origem TEXT NOT NULL CHECK (origem IN ('totem', 'manual')),
    confianca REAL,
    UNIQUE (usuario_id, horario_id, data)
);
CREATE TABLE IF NOT EXISTS leituras (
    id INTEGER PRIMARY KEY,
    sala_id INTEGER REFERENCES salas(id) ON DELETE CASCADE,
    momento TEXT NOT NULL,
    usuario_id INTEGER REFERENCES usuarios(id) ON DELETE SET NULL,
    resultado TEXT NOT NULL,
    confianca REAL
);
"""


@contextmanager
def conexao():
    """Abre o banco; confirma (commit) ao sair sem erro."""
    db = sqlite3.connect(DB_PATH, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        yield db
        db.commit()
    finally:
        db.close()


def inicializar():
    """Cria as tabelas e, na primeira vez, o administrador e uma sala."""
    with conexao() as db:
        db.executescript(SCHEMA)
        if not db.execute("SELECT 1 FROM usuarios WHERE papel = 'admin'").fetchone():
            criar_usuario(db, "admin", "Administração", "admin", "admin")
            print("Usuário administrador criado: matrícula 'admin', senha "
                  "'admin'. Troque a senha no primeiro acesso.")
        if not db.execute("SELECT 1 FROM salas").fetchone():
            criar_sala(db, "Sala 101")


# ---------------------------------------------------------------- usuários

def criar_usuario(db, matricula, nome, papel, senha=None):
    cur = db.execute(
        "INSERT INTO usuarios (matricula, nome, papel, senha_hash) "
        "VALUES (?, ?, ?, ?)",
        (matricula.strip(), nome.strip(), papel,
         generate_password_hash(senha) if senha else None))
    return cur.lastrowid


def usuario(db, usuario_id):
    return db.execute("SELECT * FROM usuarios WHERE id = ?",
                      (usuario_id,)).fetchone()


def usuario_por_matricula(db, matricula):
    return db.execute("SELECT * FROM usuarios WHERE matricula = ?",
                      (matricula.strip(),)).fetchone()


def autenticar(db, matricula, senha):
    u = usuario_por_matricula(db, matricula)
    if u and u["senha_hash"] and check_password_hash(u["senha_hash"], senha):
        return u
    return None


def definir_senha(db, usuario_id, senha):
    db.execute("UPDATE usuarios SET senha_hash = ? WHERE id = ?",
               (generate_password_hash(senha), usuario_id))


def definir_rosto(db, usuario_id, situacao):
    db.execute("UPDATE usuarios SET rosto = ?, rosto_em = "
               "datetime('now', 'localtime') WHERE id = ?",
               (situacao, usuario_id))


def rostos_aprovados(db):
    """{id: nome} de quem tem rosto aprovado (entra no modelo)."""
    return {r["id"]: r["nome"] for r in db.execute(
        "SELECT id, nome FROM usuarios WHERE rosto = 'aprovado'")}


# ---------------------------------------------------------------- salas

def criar_sala(db, nome):
    db.execute("INSERT INTO salas (nome, token) VALUES (?, ?)",
               (nome.strip(), secrets.token_urlsafe(18)))


def sala_por_token(db, token):
    return db.execute("SELECT * FROM salas WHERE token = ?",
                      (token or "",)).fetchone()


def pessoas_da_sala(db, sala_id):
    """Quem pode ter aula na sala: alunos matriculados e professores das
    disciplinas com horário nela, com rosto aprovado. O totem só baixa
    esses rostos (menos pessoas = menos confusão e menos dados no totem)."""
    return db.execute("""
        SELECT DISTINCT u.id, u.nome, u.rosto_em FROM usuarios u
        WHERE u.rosto = 'aprovado' AND u.id IN (
            SELECT m.aluno_id FROM matriculas m
            JOIN horarios h ON h.disciplina_id = m.disciplina_id
            WHERE h.sala_id = :sala
            UNION
            SELECT d.professor_id FROM disciplinas d
            JOIN horarios h ON h.disciplina_id = d.id
            WHERE h.sala_id = :sala)
        ORDER BY u.id""", {"sala": sala_id}).fetchall()


# ---------------------------------------------------------------- aulas

def _minutos(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def aula_vigente(db, sala_id, momento):
    """Horário com aula na sala nesse momento (com a antecedência), ou None."""
    agora = momento.hour * 60 + momento.minute
    for h in db.execute("""
            SELECT h.*, d.nome AS disciplina, d.codigo, d.professor_id
            FROM horarios h JOIN disciplinas d ON d.id = h.disciplina_id
            WHERE h.sala_id = ? AND h.dia_semana = ? ORDER BY h.inicio""",
            (sala_id, momento.weekday())):
        if _minutos(h["inicio"]) - ANTECEDENCIA_MIN <= agora <= _minutos(h["fim"]):
            return h
    return None


def situacao_no_horario(horario, momento):
    agora = momento.hour * 60 + momento.minute
    limite = _minutos(horario["inicio"]) + TOLERANCIA_MIN
    return "presente" if agora <= limite else "atrasado"


def registrar_leitura(db, sala_id, momento, usuario_id, resultado, confianca):
    db.execute("INSERT INTO leituras (sala_id, momento, usuario_id, resultado, "
               "confianca) VALUES (?, ?, ?, ?, ?)",
               (sala_id, momento.strftime("%Y-%m-%d %H:%M:%S"), usuario_id,
                resultado, confianca))


def registrar_presenca_totem(db, sala_id, usuario_id, confianca, momento=None):
    """Registra a presença de quem o totem reconheceu.

    Retorna dict com "resultado":
        registrado       presença registrada agora
        ja_registrado    já tinha presença nesta aula
        sem_aula         não há aula nesta sala agora
        nao_matriculado  a pessoa não é desta disciplina
    """
    momento = momento or datetime.now()
    u = usuario(db, usuario_id)
    if u is None:
        return {"resultado": "nao_matriculado", "nome": None}
    resp = {"nome": u["nome"], "hora": momento.strftime("%H:%M")}

    h = aula_vigente(db, sala_id, momento)
    if h is None:
        resp["resultado"] = "sem_aula"
    else:
        resp["disciplina"] = h["disciplina"]
        participa = u["id"] == h["professor_id"] or db.execute(
            "SELECT 1 FROM matriculas WHERE disciplina_id = ? AND aluno_id = ?",
            (h["disciplina_id"], u["id"])).fetchone()
        if not participa:
            resp["resultado"] = "nao_matriculado"
        else:
            data = momento.strftime("%Y-%m-%d")
            existente = db.execute(
                "SELECT * FROM presencas WHERE usuario_id = ? AND "
                "horario_id = ? AND data = ?", (u["id"], h["id"], data)).fetchone()
            if existente:
                resp.update(resultado="ja_registrado", hora=existente["hora"],
                            situacao=existente["situacao"])
            else:
                situacao = situacao_no_horario(h, momento)
                db.execute(
                    "INSERT INTO presencas (usuario_id, horario_id, data, hora, "
                    "situacao, origem, confianca) VALUES (?, ?, ?, ?, ?, 'totem', ?)",
                    (u["id"], h["id"], data, momento.strftime("%H:%M"),
                     situacao, confianca))
                resp.update(resultado="registrado", situacao=situacao)
    registrar_leitura(db, sala_id, momento, u["id"], resp["resultado"], confianca)
    return resp


# ---------------------------------------------------------------- chamada

def horarios_da_disciplina(db, disciplina_id):
    return db.execute("""
        SELECT h.*, s.nome AS sala FROM horarios h
        JOIN salas s ON s.id = h.sala_id
        WHERE h.disciplina_id = ? ORDER BY h.dia_semana, h.inicio""",
        (disciplina_id,)).fetchall()


def alunos_da_disciplina(db, disciplina_id):
    return db.execute("""
        SELECT u.* FROM usuarios u JOIN matriculas m ON m.aluno_id = u.id
        WHERE m.disciplina_id = ? ORDER BY u.nome""", (disciplina_id,)).fetchall()


def aulas_do_dia(db, disciplina_id, data):
    """Horários da disciplina no dia da semana da data."""
    dia = datetime.strptime(data, "%Y-%m-%d").weekday()
    return [h for h in horarios_da_disciplina(db, disciplina_id)
            if h["dia_semana"] == dia]


def chamada(db, horario_id, data, disciplina_id):
    """Lista de alunos com a presença (ou falta) em uma aula."""
    presencas = {p["usuario_id"]: p for p in db.execute(
        "SELECT * FROM presencas WHERE horario_id = ? AND data = ?",
        (horario_id, data))}
    lista = []
    for a in alunos_da_disciplina(db, disciplina_id):
        p = presencas.get(a["id"])
        lista.append({
            "id": a["id"], "nome": a["nome"], "matricula": a["matricula"],
            "rosto": a["rosto"],
            "situacao": p["situacao"] if p else "falta",
            "hora": p["hora"] if p else None,
            "origem": p["origem"] if p else None,
        })
    return lista


def marcar_manual(db, usuario_id, horario_id, data, situacao):
    """O professor corrige a chamada: presente, atrasado ou falta."""
    db.execute("DELETE FROM presencas WHERE usuario_id = ? AND horario_id = ? "
               "AND data = ?", (usuario_id, horario_id, data))
    if situacao in ("presente", "atrasado"):
        db.execute(
            "INSERT INTO presencas (usuario_id, horario_id, data, hora, "
            "situacao, origem) VALUES (?, ?, ?, ?, ?, 'manual')",
            (usuario_id, horario_id, data, datetime.now().strftime("%H:%M"),
             situacao))


def aulas_dadas(db, disciplina_id):
    """Aulas que aconteceram: (horário, data) com ao menos uma presença."""
    return db.execute("""
        SELECT DISTINCT p.horario_id, p.data, h.inicio FROM presencas p
        JOIN horarios h ON h.id = p.horario_id
        WHERE h.disciplina_id = ? ORDER BY p.data, h.inicio""",
        (disciplina_id,)).fetchall()


def frequencia(db, disciplina_id):
    """Frequência de cada aluno da disciplina nas aulas dadas."""
    aulas = aulas_dadas(db, disciplina_id)
    total = len(aulas)
    contagem = {r["usuario_id"]: r for r in db.execute("""
        SELECT p.usuario_id, COUNT(*) AS n,
               SUM(p.situacao = 'atrasado') AS atrasos
        FROM presencas p JOIN horarios h ON h.id = p.horario_id
        WHERE h.disciplina_id = ? GROUP BY p.usuario_id""", (disciplina_id,))}
    lista = []
    for a in alunos_da_disciplina(db, disciplina_id):
        c = contagem.get(a["id"])
        n = c["n"] if c else 0
        lista.append({
            "id": a["id"], "nome": a["nome"], "matricula": a["matricula"],
            "presencas": n, "atrasos": c["atrasos"] if c else 0,
            "faltas": total - n,
            "pct": round(100 * n / total) if total else None,
        })
    return total, lista


def presencas_do_aluno(db, aluno_id):
    """Por disciplina: aulas dadas e presenças do aluno."""
    resumo = []
    for d in db.execute("""
            SELECT d.* FROM disciplinas d JOIN matriculas m ON m.disciplina_id = d.id
            WHERE m.aluno_id = ? ORDER BY d.nome""", (aluno_id,)):
        total = len(aulas_dadas(db, d["id"]))
        n = db.execute("""
            SELECT COUNT(*) FROM presencas p JOIN horarios h ON h.id = p.horario_id
            WHERE h.disciplina_id = ? AND p.usuario_id = ?""",
            (d["id"], aluno_id)).fetchone()[0]
        resumo.append({"disciplina": d, "aulas": total, "presencas": n,
                       "pct": round(100 * n / total) if total else None})
    return resumo


def proximas_aulas(db, disciplina_ids, agora=None):
    """Próxima ocorrência de cada horário, ordenada (para os painéis).

    Uma aula de hoje que ainda não terminou conta como próxima; "agora"
    indica que o totem já está aceitando presença nela.
    """
    agora = agora or datetime.now()
    if not disciplina_ids:
        return []
    minuto = agora.hour * 60 + agora.minute
    marcas = ",".join("?" * len(disciplina_ids))
    lista = []
    for h in db.execute(f"""
            SELECT h.*, d.nome AS disciplina, s.nome AS sala
            FROM horarios h JOIN disciplinas d ON d.id = h.disciplina_id
            JOIN salas s ON s.id = h.sala_id
            WHERE h.disciplina_id IN ({marcas})""", list(disciplina_ids)):
        dias = (h["dia_semana"] - agora.weekday()) % 7
        if dias == 0 and minuto > _minutos(h["fim"]):
            dias = 7  # a de hoje já terminou: a próxima é semana que vem
        lista.append({
            **dict(h),
            "data": (agora + timedelta(days=dias)).date().isoformat(),
            "hoje": dias == 0,
            "agora": dias == 0 and minuto >= _minutos(h["inicio"]) - ANTECEDENCIA_MIN,
        })
    return sorted(lista, key=lambda a: (a["data"], a["inicio"]))
