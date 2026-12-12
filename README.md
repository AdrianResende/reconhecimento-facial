# Chamada — Registro de presença por reconhecimento facial

Protótipo do TCC *Sistema de Reconhecimento Facial para Automatização do
Registro de Presença em Aulas Universitárias* (UNIPAC). Python + OpenCV
(detector **YuNet** + reconhecimento **LBPH**) e sistema web em Flask.

Na porta de cada sala fica um **totem** (Raspberry Pi + câmera + LED verde e
LED vermelho). O aluno passa na frente: **verde** = reconhecido e presença
registrada na aula; **vermelho** = não reconhecido (ou sem aula / não
matriculado). No **sistema web**, o aluno entra com matrícula e senha e
cadastra o próprio rosto; o professor acompanha e corrige a chamada.

## Arquitetura

```
                 ┌──────────────────────────────┐
                 │  Servidor (app.py)           │
                 │  login aluno / professor     │
                 │  cadastro do rosto           │
                 │  portal do professor         │
                 │  banco SQLite                │
                 └──────────────┬───────────────┘
            rostos da sala ▼    │    ▲ presenças
              ┌─────────────────┴────┴────────────┐
     ┌────────▼────────┐                 ┌────────▼────────┐
     │ Totem sala 101  │       ...       │ Totem sala 205  │
     │ totem.py        │                 │ totem.py        │
     │ Raspberry + cam │                 │ Raspberry + cam │
     │ LED verde/verm. │                 │ LED verde/verm. │
     └─────────────────┘                 └─────────────────┘
```

- **Fase 1 (protótipo):** o notebook faz os dois papéis. O servidor usa a
  câmera do notebook ou do celular (DroidCam), e a luz aparece na tela em
  *Administração > Salas > Totem nesta tela* ou pela chamada da disciplina.
- **Fase 2 (salas):** cada sala tem um Raspberry rodando `totem.py`.

## Instalação

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Raspberry: source venv/bin/activate)
pip install -r requirements.txt
```

> É necessário o `opencv-contrib-python` (não o `opencv-python` comum), pois
> o LBPH (`cv2.face`) só existe na versão contrib.

## Servidor web

```bash
python app.py                                      # webcam do notebook
python app.py http://192.168.0.102:4747/video 90  # celular como câmera (fase 1)
python app.py --https                              # alunos usando a câmera do celular
```

Abra **http://localhost:5000**. No primeiro uso entre com matrícula `admin` e
senha `admin`; o sistema pede para trocar a senha.

> **Câmera do celular no navegador:** o navegador só libera a câmera em
> páginas HTTPS (ou em `localhost`). Para os alunos cadastrarem o rosto pelo
> celular, inicie com `--https` e abra `https://IP-DO-SERVIDOR:5000`; o aviso
> de certificado aparece porque ele é temporário: toque em "Avançado" e
> continue.

### Perfis

| Perfil | O que faz |
|---|---|
| **Aluno** | *Primeiro acesso* com matrícula e senha; cadastra o rosto (cadastro guiado, como o Face ID, com termo de consentimento); vê a frequência por disciplina, as últimas entradas e as próximas aulas; pode apagar o próprio rosto. |
| **Professor** | Cria disciplinas, horários (dia, início, fim, sala) e matricula alunos (lista de matrículas). Vê a **chamada** de cada aula em tempo real e corrige com P / A / F. Vê a frequência e baixa a planilha (CSV). **Confere os rostos** dos seus alunos antes de eles valerem no totem. |
| **Administração** | Cria contas, redefine senhas, cria salas e mostra o **token** e o comando de cada totem. Acessa tudo, inclusive o módulo de testes do TCC. |

### Regras da chamada

- O totem só registra presença se houver aula na sala naquele momento:
  aceita a partir de **15 min antes** do início até o fim da aula.
- Até **15 min depois do início** conta como **presente (P)**; depois, como
  **atrasado (A)**. Quem não passou fica com **falta (F)**.
- A pessoa precisa estar matriculada na disciplina (ou ser o professor dela).
- Passar de novo pelo totem não duplica a presença.
- Conta como **aula dada** aquela em que alguém teve presença registrada.
- O rosto cadastrado pelo aluno só entra no reconhecimento depois de
  **aprovado** por um professor ou pela administração (evita que alguém
  cadastre a foto de um colega). Para desligar: `EXIGIR_APROVACAO = False`
  em `app.py`.

## Totem (Raspberry Pi)

Material: Raspberry Pi 4 ou 5, câmera (Pi Camera ou USB), LED verde, LED
vermelho e dois resistores de 220–330 Ω.

| LED | Pino GPIO (BCM) | Pino físico |
|---|---|---|
| Verde (+) | GPIO 17 | 11 |
| Vermelho (+) | GPIO 27 | 13 |
| (−) dos dois, via resistor | GND | 9 ou 14 |

```bash
pip install -r requirements.txt gpiozero      # no Raspberry
python totem.py picamera --servidor http://IP-DO-SERVIDOR:5000 --token TOKEN-DA-SALA
python totem.py 0 --servidor ... --token ... --tela   # câmera USB, mostrando o vídeo
```

O comando com o token de cada sala aparece em *Administração > Salas >
Como ligar o totem*. O totem:

- baixa do servidor **só os rostos de quem tem aula naquela sala** e treina o
  modelo localmente (menos pessoas = menos confusão; reconhece sem depender
  da rede);
- verifica mudanças a cada 60 s (rosto aprovado, aluno matriculado...);
- **sem rede**, acende o verde para quem foi reconhecido, guarda a presença
  em `totem_dados/fila.json` e envia com a hora original quando a rede voltar;
- registra no servidor também os rostos não reconhecidos (auditoria).

Para testar no notebook sem Raspberry, rode o `totem.py` com `--tela`: os
LEDs são simulados no terminal.

## Módulo de testes do TCC

Em **Testes** (administração), escolha o caso e o participante, clique em
*Iniciar tentativa* (ou barra de espaço) e o sistema registra a decisão,
quem foi reconhecido, o tempo e a distância, classificando como VP/FN/FP/VN.
As tentativas **não** entram na chamada. Gera o relatório em **.docx (ABNT)**
ou como **seção LaTeX do artigo SBC**.

Os participantes são as pessoas com **rosto aprovado**.

| Caso | Grupo | Condição | Presença esperada |
|------|-------|----------|----------|
| CT01 | Distância | Frontal a 50 cm (referência) | Registrada |
| CT02 | Distância | Muito perto, 25 cm | Registrada |
| CT03 | Distância | 1 m | Registrada |
| CT04 | Distância | 2 m | Registrada |
| CT05 | Ângulo | Rosto girado ~30° | Registrada |
| CT06 | Ângulo | Quase de perfil ~60° | Registrada |
| CT07 | Ângulo | Cabeça inclinada ~20° cima/baixo | Registrada |
| CT08 | Fraude | Foto do participante na tela de outro celular | Não registrada |
| CT09 | Fraude | Vídeo do participante na tela de outro celular | Não registrada |
| CT10 | Fraude | Pessoa não cadastrada (opcional) | Não registrada |

Cada participante faz 5 tentativas por caso. Use **Descartar** se uma
tentativa falhar por erro de procedimento. Pela linha de comando:
`python relatorio.py` (docx) ou `python relatorio.py latex`.

## Ajustes

Em `modelo.py`:
- `LIMIAR_CONFIANCA` (50): distância máxima do LBPH para aceitar o rosto.
  Menor = mais rigoroso.
- `FRAMES_PARA_CONFIRMAR` (10): quadros seguidos com o mesmo resultado para
  decidir.
- `ETAPAS`, `SETORES`, `SETORES_PARA_CONCLUIR`, `FOTOS_POR_LADO` e os
  limites de pose (`LADO_MIN`, `VERTICAL_MIN`, `LADO_GIRO`): cadastro guiado
  no estilo do Face ID (de frente, uma volta com a cabeça em círculo e o
  rosto virado ~30° para cada lado).

Em `banco.py`: `ANTECEDENCIA_MIN` e `TOLERANCIA_MIN` (15 min cada).

O detector **YuNet** é baixado na primeira execução. Ele encontra rostos
virados e inclinados e dá a posição dos olhos, usada para **alinhar** o
rosto antes do LBPH.

## Estrutura

```
├── app.py          # servidor web: login, aluno, professor, administração, API dos totens
├── banco.py        # banco SQLite e regras da chamada
├── camera_web.py   # câmera do servidor: totem na tela (fase 1) e módulo de testes
├── totem.py        # totem da sala (Raspberry + LEDs)
├── modelo.py       # cadastro guiado, treino, reconhecimento e decisão
├── rosto.py        # detector YuNet, pose e alinhamento do rosto
├── video.py        # câmera: webcam, celular (URL) ou Pi Camera
├── casos_teste.py  # casos de teste e métricas
├── relatorio.py    # relatório dos testes (.docx ABNT e LaTeX SBC)
├── templates/ static/
├── sistema.db      # gerado: banco de dados
├── segredo.key     # gerado: chave das sessões (não compartilhe)
├── dataset/<id>/   # gerado: fotos dos rostos, cifradas (chave em ~/.faceattend)
└── totem_dados/    # gerado no totem: rostos da sala, modelo e fila offline
```
