import time
import random
import subprocess
from pathlib import Path
from collections import deque

import cv2
from deepface import DeepFace


CAMERA = 0
INTERVALO = 1.0          # intervalo entre tentativas de análise (só ocorre se não houver música tocando)
JANELA = 6
DETECTOR = "opencv"

# Coloque suas músicas em subpastas com estes nomes:
# ~/Músicas/Emocoes/feliz, triste, raiva, medo, nojo, surpresa, neutro
PASTA_MUSICAS = Path.home() / "Músicas" / "Emocoes"
EXTENSOES_AUDIO = {".mp3", ".ogg", ".wav", ".flac", ".m4a", ".opus", ".aac"}


ROTULOS = {
    "angry": "raiva",
    "disgust": "nojo",
    "fear": "medo",
    "happy": "feliz",
    "sad": "triste",
    "surprise": "surpresa",
    "neutral": "neutro",
}


historico = deque(maxlen=JANELA)

emocao_atual = "..."
confianca = 0.0
regiao = None
ultima_analise = 0.0
processo_musica = None
pastas_sem_musica_avistadas = set()


def musica_esta_tocando():
    """Retorna True se houver uma música em andamento."""
    return processo_musica is not None and processo_musica.poll() is None


def tocar_musica_da_emocao(emocao):
    """Inicia a reprodução de uma música da pasta da emoção (sempre uma faixa completa)."""
    global processo_musica

    # Se já estiver tocando algo, não faz nada
    if musica_esta_tocando():
        return

    pasta = PASTA_MUSICAS / emocao

    if not pasta.is_dir():
        if emocao not in pastas_sem_musica_avistadas:
            print(f"Não encontrei a pasta de músicas para '{emocao}': {pasta}")
            pastas_sem_musica_avistadas.add(emocao)
        return

    faixas = [
        arquivo for arquivo in pasta.iterdir()
        if arquivo.is_file() and arquivo.suffix.lower() in EXTENSOES_AUDIO
    ]

    if not faixas:
        if emocao not in pastas_sem_musica_avistadas:
            print(f"Nenhum arquivo de áudio compatível na pasta: {pasta}")
            pastas_sem_musica_avistadas.add(emocao)
        return

    faixa = random.choice(faixas)
    try:
        # Requer mpv instalado no sistema (Arch Linux: sudo pacman -S mpv).
        processo_musica = subprocess.Popen(
            ["mpv", "--no-video", "--really-quiet", "--force-window=no", str(faixa)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"Emoção: {emocao} | Tocando (completa): {faixa.name}")
    except FileNotFoundError:
        processo_musica = None
        print("O programa 'mpv' não foi encontrado. Instale com: sudo pacman -S mpv")


# Abre a câmera
cap = cv2.VideoCapture(CAMERA)

if not cap.isOpened():
    raise SystemExit(
        f"Não foi possível abrir a câmera {CAMERA} (/dev/video{CAMERA})."
    )


# Configuração máxima conhecida da câmera
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)


# Descobre o que a câmera realmente aceitou
largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_camera = cap.get(cv2.CAP_PROP_FPS)


print("======================================")
print("       DEEPFACE - EMOÇÃO WEBCAM")
print("======================================")
print(f"Resolução: {largura}x{altura}")
print(f"FPS da câmera: {fps_camera:.1f}")
print("Análise pausada enquanto a música toca")
print("======================================")
print("Carregando modelo...")
print()


# Nome da janela
NOME_JANELA = "DeepFace - emocao (q para sair)"


# Tela cheia
cv2.namedWindow(
    NOME_JANELA,
    cv2.WINDOW_NORMAL
)

cv2.setWindowProperty(
    NOME_JANELA,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)


# Controle para calcular FPS real de exibição
contador_frames = 0
tempo_fps = time.time()
fps_real = 0.0


while True:

    ok, frame = cap.read()

    if not ok:
        print("Falha ao ler frame da câmera.")
        break

    agora = time.time()

    # ==============================
    # CALCULA FPS REAL
    # ==============================
    contador_frames += 1

    if agora - tempo_fps >= 1.0:
        fps_real = contador_frames / (agora - tempo_fps)
        contador_frames = 0
        tempo_fps = agora

    # ==============================
    # ANÁLISE DE EMOÇÃO
    # Só acontece se NÃO houver música tocando
    # ==============================
    if (not musica_esta_tocando()) and (agora - ultima_analise >= INTERVALO):

        ultima_analise = agora

        try:
            resultados = DeepFace.analyze(
                img_path=frame,
                actions=["emotion"],
                detector_backend=DETECTOR,
                enforce_detection=False,
                silent=True,
            )

            r = resultados[0]

            if r.get("face_confidence", 1) > 0:

                historico.append(
                    {
                        k: float(v)
                        for k, v in r["emotion"].items()
                    }
                )

                medias = {
                    k: sum(h[k] for h in historico) / len(historico)
                    for k in historico[0]
                }

                chave = max(medias, key=medias.get)

                emocao_atual = ROTULOS.get(chave, chave)
                confianca = medias[chave]
                regiao = r["region"]

                # Toca a música completa da emoção detectada
                tocar_musica_da_emocao(emocao_atual)

            else:
                regiao = None
                emocao_atual = "nenhum rosto"

        except Exception as e:
            print("Erro na análise:", e)

    # ==============================
    # DESENHA ROSTO
    # ==============================
    if regiao:
        x = regiao["x"]
        y = regiao["y"]
        w = regiao["w"]
        h = regiao["h"]

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 200, 0),
            2
        )

    # ==============================
    # TEXTO DA EMOÇÃO
    # ==============================
    status_musica = " | TOCANDO..." if musica_esta_tocando() else ""

    texto_emocao = (
        f"{emocao_atual} ({confianca:.0f}%){status_musica}"
        if regiao
        else emocao_atual
    )

    cv2.putText(
        frame,
        texto_emocao,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 200, 0),
        2,
        cv2.LINE_AA
    )

    # ==============================
    # INFORMAÇÕES DA CÂMERA
    # ==============================
    texto_camera = f"Camera: {largura}x{altura} | {fps_camera:.0f} FPS"

    cv2.putText(
        frame,
        texto_camera,
        (20, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    # FPS REAL DO PROGRAMA
    texto_fps = f"FPS real: {fps_real:.1f}"

    cv2.putText(
        frame,
        texto_fps,
        (20, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    # ==============================
    # MOSTRA A CÂMERA
    # ==============================
    cv2.imshow(NOME_JANELA, frame)

    # Q PARA SAIR
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==============================
# ENCERRAMENTO
# ==============================
cap.release()
cv2.destroyAllWindows()

if processo_musica is not None and processo_musica.poll() is None:
    processo_musica.terminate()
    try:
        processo_musica.wait(timeout=2)
    except subprocess.TimeoutExpired:
        processo_musica.kill()