# -*- coding: utf-8 -*-
"""
Totem de uma sala (Raspberry Pi + câmera + LED verde e LED vermelho).

O aluno passa na frente do totem; quando o rosto é reconhecido em vários
quadros seguidos, a luz VERDE acende e a presença é enviada ao servidor.
Rosto não reconhecido (ou sem aula / não matriculado) acende a VERMELHA.

- Só baixa do servidor os rostos de quem tem aula nesta sala e treina o
  modelo aqui mesmo (o reconhecimento não depende da rede).
- Sem rede, guarda as presenças numa fila e envia quando a conexão voltar.

Uso (o token da sala aparece em Administração > Salas):
    python totem.py --servidor http://192.168.0.10:5000 --token TOKEN
    python totem.py ... picamera                 # Pi Camera no Raspberry
    python totem.py ... 0 --tela                 # webcam, mostrando o vídeo
    python totem.py ... --led-verde 17 --led-vermelho 27   # pinos GPIO (BCM)
"""

import io
import os
import json
import time
import shutil
import argparse
import threading
import urllib.error
import urllib.request
from datetime import datetime

import cv2

import cripto
from modelo import (Decisor, Reconhecedor, apagar_fotos,
                    caminho_modelo_pessoa, tem_fotos, treinar_modelo)
from rosto import carregar_detector, detectar_rosto
from video import Camera, adicionar_argumentos_video

PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "totem_dados")
DATASET = os.path.join(PASTA, "rostos")
MODELO = os.path.join(PASTA, "modelo_lbph.yml.enc")
LABELS = os.path.join(PASTA, "labels.json")
VERSOES = os.path.join(PASTA, "versoes.json")   # versão de cada rosto baixado
FILA = os.path.join(PASTA, "fila.json")         # presenças ainda não enviadas

TEMPO_LUZ = 3            # segundos com a luz acesa
INTERVALO_SYNC = 60      # segundos entre as sincronizações com o servidor
INTERVALO_MESMA_PESSOA = 20  # não reenvia a mesma pessoa nesse intervalo


# ---------------------------------------------------------------- luzes

class Luzes:
    """LED verde e vermelho nos pinos GPIO. Fora do Raspberry (sem gpiozero)
    só escreve no terminal, para testar no notebook."""

    def __init__(self, pino_verde, pino_vermelho):
        try:
            from gpiozero import LED
            self.verde, self.vermelho = LED(pino_verde), LED(pino_vermelho)
        except Exception:  # sem gpiozero ou fora do Raspberry
            self.verde = self.vermelho = None
            print("(LEDs simulados: gpiozero não disponível)")
        self.apagar_em = 0.0
        self.cor = None

    def acender(self, cor):
        self.apagar()
        self.cor = cor
        led = self.verde if cor == "verde" else self.vermelho
        if led:
            led.on()
        self.apagar_em = time.time() + TEMPO_LUZ

    def atualizar(self):
        if self.cor and time.time() >= self.apagar_em:
            self.apagar()

    def apagar(self):
        self.cor = None
        for led in (self.verde, self.vermelho):
            if led:
                led.off()


# ---------------------------------------------------------------- servidor

class Servidor:
    def __init__(self, url, token):
        self.url = url.rstrip("/")
        self.token = token

    def _pedir(self, caminho, dados=None, timeout=5):
        corpo = json.dumps(dados).encode() if dados is not None else None
        req = urllib.request.Request(
            self.url + caminho, data=corpo,
            headers={"X-Totem-Token": self.token,
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()

    def json(self, caminho, dados=None):
        return json.loads(self._pedir(caminho, dados))

    def baixar(self, caminho):
        return self._pedir(caminho, timeout=30)


def ler_json(caminho, padrao):
    try:
        with open(caminho, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return padrao


def gravar_json(caminho, dados):
    with open(caminho + ".tmp", "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False)
    os.replace(caminho + ".tmp", caminho)


class Totem:
    def __init__(self, servidor):
        self.servidor = servidor
        self.trava = threading.Lock()
        os.makedirs(DATASET, exist_ok=True)
        self.fila = ler_json(FILA, [])
        self.sala = "?"

    # --- sincronização (roda numa thread separada)

    def sincronizar(self):
        """Baixa os rostos novos/alterados, apaga os que saíram e retreina."""
        resp = self.servidor.json("/api/totem/pessoas")
        self.sala = resp["sala"]
        versoes = ler_json(VERSOES, {})
        atuais = {str(p["id"]): p for p in resp["pessoas"]}
        mudou = False

        for pid in list(versoes):
            if pid not in atuais:
                shutil.rmtree(os.path.join(DATASET, pid), ignore_errors=True)
                del versoes[pid]
                mudou = True
        for pid, p in atuais.items():
            if versoes.get(pid, {}).get("versao") == p["versao"]:
                continue
            # só o modelo da pessoa (histogramas LBP), nunca as fotos
            dados = self.servidor.baixar(f"/api/totem/rosto/{pid}.npz")
            pasta = os.path.join(DATASET, pid)
            shutil.rmtree(pasta, ignore_errors=True)
            os.makedirs(pasta)
            # cifrado no disco com a chave deste totem (cripto.py)
            cripto.gravar(caminho_modelo_pessoa(pasta), dados)
            versoes[pid] = {"versao": p["versao"], "nome": p["nome"]}
            mudou = True

        if mudou or not os.path.exists(MODELO):
            gravar_json(VERSOES, versoes)
            n = treinar_modelo({int(k): v["nome"] for k, v in versoes.items()},
                               DATASET, MODELO, LABELS)
            # fotos baixadas por versões antigas do totem: o modelo da pessoa
            # já foi criado a partir delas pelo treinar_modelo
            for pid in versoes:
                if tem_fotos(os.path.join(DATASET, pid)):
                    apagar_fotos(os.path.join(DATASET, pid))
            print(f"Modelo da {self.sala}: {len(versoes)} pessoa(s), {n} amostras.")

    def enviar_fila(self):
        while True:
            with self.trava:
                if not self.fila:
                    return
                item = self.fila[0]
            self.servidor.json("/api/totem/presenca", item)
            with self.trava:
                self.fila.pop(0)
                gravar_json(FILA, self.fila)

    def laco_sincronizacao(self):
        while True:
            try:
                self.sincronizar()
                self.enviar_fila()
            except (urllib.error.URLError, OSError, ValueError) as e:
                print(f"Servidor indisponível ({e}); tentando de novo depois.")
            time.sleep(INTERVALO_SYNC)

    # --- decisões

    def presenca(self, usuario_id, distancia):
        """Envia a presença. Retorna (cor da luz, mensagem)."""
        item = {"usuario_id": usuario_id, "confianca": distancia,
                "momento": datetime.now().isoformat(timespec="seconds")}
        try:
            r = self.servidor.json("/api/totem/presenca", item)
        except (urllib.error.URLError, OSError, ValueError):
            with self.trava:
                self.fila.append(item)
                gravar_json(FILA, self.fila)
            return "verde", "Identificado (será enviado quando a rede voltar)"
        mensagens = {
            "registrado": ("verde", f"Presença registrada às {r.get('hora')}"),
            "ja_registrado": ("verde", f"Presença já registrada às {r.get('hora')}"),
            "sem_aula": ("vermelho", "Não há aula nesta sala agora"),
            "nao_matriculado": ("vermelho", "Não matriculado nesta aula"),
        }
        return mensagens.get(r["resultado"], ("vermelho", r["resultado"]))

    def desconhecido(self, distancia):
        try:
            self.servidor.json("/api/totem/leitura", {
                "confianca": distancia,
                "momento": datetime.now().isoformat(timespec="seconds")})
        except (urllib.error.URLError, OSError, ValueError):
            pass  # é só auditoria


def desenhar(frame, rosto, luzes, texto, progresso):
    cor = {"verde": (0, 200, 0), "vermelho": (0, 0, 230)}.get(luzes.cor,
                                                              (0, 220, 220))
    if rosto is not None:
        x, y, w, h = rosto["caixa"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), cor, 2)
    cv2.circle(frame, (40, 40), 22, cor if luzes.cor else (90, 90, 90), -1)
    linha = texto if luzes.cor else (f"Verificando {progresso}" if progresso
                                     else "Aproxime-se da camera")
    linha = linha.encode("ascii", "ignore").decode()  # putText não tem acento
    cv2.putText(frame, linha, (75, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor, 2)


def main():
    parser = argparse.ArgumentParser(description="Totem de presença da sala")
    adicionar_argumentos_video(parser)
    parser.add_argument("--servidor", required=True,
                        help="endereço do servidor, ex.: http://192.168.0.10:5000")
    parser.add_argument("--token", required=True, help="token da sala")
    parser.add_argument("--led-verde", type=int, default=17)
    parser.add_argument("--led-vermelho", type=int, default=27)
    parser.add_argument("--tela", action="store_true",
                        help="mostra o vídeo numa janela (notebook/monitor)")
    args = parser.parse_args()

    totem = Totem(Servidor(args.servidor, args.token))
    luzes = Luzes(args.led_verde, args.led_vermelho)
    try:
        totem.sincronizar()
    except (urllib.error.URLError, OSError, ValueError) as e:
        print(f"Servidor indisponível ({e}); usando os rostos já baixados.")
    threading.Thread(target=totem.laco_sincronizacao, daemon=True).start()

    reconhecedor = Reconhecedor(MODELO, LABELS)
    detector = carregar_detector()
    camera = Camera(args.fonte, args.rotacao)
    decisor = Decisor()
    ultimos = {}      # usuario_id -> quando foi enviado
    texto = ""
    print(f"Totem da {totem.sala} pronto. Ctrl+C para sair.")

    try:
        while True:
            luzes.atualizar()
            frame = camera.ler()
            if frame is None:
                continue
            if reconhecedor.recarregar_se_mudou():
                decisor.zerar()
            rosto = detectar_rosto(detector, frame)

            if rosto is None or not reconhecedor.pronto:
                decisor.zerar()
            elif not luzes.cor:  # com a luz acesa espera a pessoa passar
                id_pessoa, distancia = reconhecedor.identificar(frame, rosto)
                decisao = decisor.adicionar(id_pessoa, distancia)
                if decisao:
                    resultado, uid, media = decisao
                    if resultado == "reconhecido":
                        nome = reconhecedor.nomes[uid]
                        if time.time() - ultimos.get(uid, 0) < INTERVALO_MESMA_PESSOA:
                            cor, msg = "verde", "Presença já enviada"
                        else:
                            cor, msg = totem.presenca(uid, media)
                            ultimos[uid] = time.time()
                        texto = f"{nome}: {msg}"
                    else:
                        cor, texto = "vermelho", "Rosto não reconhecido"
                        threading.Thread(target=totem.desconhecido,
                                         args=(media,), daemon=True).start()
                    luzes.acender(cor)
                    print(f"[{datetime.now():%H:%M:%S}] {cor.upper()}: {texto}")

            if args.tela:
                desenhar(frame, rosto, luzes, texto, decisor.progresso)
                cv2.imshow(f"Totem {totem.sala} - q para sair", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        luzes.apagar()
        camera.fechar()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
