import time
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import os
import sys
if sys.platform.startswith("linux"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
from deepface import DeepFace


CAMERA = 0
# Ajuste a frequência: intervalo inicial em segundos e análises por segundo durante a música.
INTERVALO_ANALISE_INICIAL = 1.0
FPS_ANALISE_MUSICA = 5.0  # use 5 a 10; mais análises exigem mais processamento
# Reduzir a resolução acelera a análise; aumente se a detecção ficar imprecisa.
LARGURA_CAMERA = 1920
ALTURA_CAMERA = 1080
# Detector mais robusto para rostos pequenos ou fora de posição frontal.
DETECTOR = "retinaface"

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


emocao_atual = "..."
confianca = 0.0
regiao = None
ultima_analise = 0.0
processo_musica = None
faixa_em_andamento = False
amostras_musica = []
futuro_analise = None
tipo_analise = None
pastas_sem_musica_avistadas = set()


def musica_esta_tocando():
    """Retorna True se houver uma música em andamento."""
    return processo_musica is not None and processo_musica.poll() is None


def analisar_frame(frame):
    """Analisa um quadro e retorna as emoções detectadas, ou None sem rosto."""
    # OpenCV entrega BGR; DeepFace espera imagens no formato RGB.
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resultados = DeepFace.analyze(
        img_path=frame_rgb,
        actions=["emotion"],
        detector_backend=DETECTOR,
        enforce_detection=False,
        silent=True,
    )
    if not resultados:
        return None

    resultado = resultados[0] if isinstance(resultados, list) else resultados
    regiao_detectada = resultado.get("region") or {}

    if (
        resultado.get("face_confidence", 0) <= 0
        or regiao_detectada.get("w", 0) <= 0
        or regiao_detectada.get("h", 0) <= 0
        or "emotion" not in resultado
    ):
        return None

    return {
        "emocoes": {
            chave: float(valor)
            for chave, valor in resultado["emotion"].items()
        },
        "regiao": regiao_detectada,
    }


def media_emocoes(amostras):
    """Calcula a média das probabilidades de emoção coletadas na faixa."""
    if not amostras:
        return None

    chaves = amostras[0].keys()
    return {
        chave: sum(amostra[chave] for amostra in amostras) / len(amostras)
        for chave in chaves
    }


def tocar_musica_da_emocao(emocao):
    """Inicia a reprodução de uma música da pasta da emoção (sempre uma faixa completa)."""
    global processo_musica, faixa_em_andamento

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
        faixa_em_andamento = True
        amostras_musica.clear()
        print(f"Emoção: {emocao} | Tocando (completa): {faixa.name}")
    except FileNotFoundError:
        processo_musica = None
        faixa_em_andamento = False
        print("O programa 'mpv' não foi encontrado. Instale com: sudo pacman -S mpv")


# Abre a câmera
cap = cv2.VideoCapture(CAMERA)

if not cap.isOpened():
    raise SystemExit(
        f"Não foi possível abrir a câmera {CAMERA} (/dev/video{CAMERA})."
    )


# Configuração máxima conhecida da câmera
cap.set(cv2.CAP_PROP_FRAME_WIDTH, LARGURA_CAMERA)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTURA_CAMERA)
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
print(f"Analisando emoções durante a música (até {FPS_ANALISE_MUSICA:.0f} análises/s)")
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

executor_analise = ThreadPoolExecutor(max_workers=1)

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

    # Atualiza o resultado da análise sem bloquear a captura e a exibição da câmera.
    if futuro_analise is not None and futuro_analise.done():
        try:
            resultado = futuro_analise.result()
            if resultado is None:
                regiao = None
                emocao_atual = "nenhum rosto"
            else:
                regiao = resultado["regiao"]
                if tipo_analise == "musica":
                    amostras_musica.append(resultado["emocoes"])
                    medias = media_emocoes(amostras_musica)
                else:
                    medias = resultado["emocoes"]

                chave = max(medias, key=medias.get)
                emocao_atual = ROTULOS.get(chave, chave)
                confianca = medias[chave]

                if tipo_analise == "inicial":
                    tocar_musica_da_emocao(emocao_atual)
        except Exception as e:
            print("Erro na análise:", e)
        finally:
            futuro_analise = None
            tipo_analise = None

    # Quando a faixa termina, espera a última análise iniciada durante ela.
    if faixa_em_andamento and not musica_esta_tocando() and futuro_analise is None:
        faixa_em_andamento = False
        quantidade_amostras = len(amostras_musica)
        medias = media_emocoes(amostras_musica)
        amostras_musica.clear()

        if medias:
            chave = max(medias, key=medias.get)
            emocao_atual = ROTULOS.get(chave, chave)
            confianca = medias[chave]
            print(
                f"Média da faixa: {emocao_atual} "
                f"({confianca:.0f}%, {quantidade_amostras} amostras)"
            )
            tocar_musica_da_emocao(emocao_atual)
        else:
            print("Faixa terminou sem amostras válidas de emoção.")
            ultima_analise = 0.0

    # Fora da música, procura a emoção inicial com a frequência anterior.
    # Durante a faixa, coleta quadros a cada 0,2 s (5 análises/s no máximo).
    if futuro_analise is None:
        if musica_esta_tocando():
            intervalo = 1.0 / FPS_ANALISE_MUSICA
            modo = "musica"
        else:
            intervalo = INTERVALO_ANALISE_INICIAL
            modo = "inicial"

        if agora - ultima_analise >= intervalo:
            ultima_analise = agora
            futuro_analise = executor_analise.submit(analisar_frame, frame.copy())
            tipo_analise = modo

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
    status_amostras = (
        f" | amostras: {len(amostras_musica)}"
        if musica_esta_tocando()
        else ""
    )

    texto_emocao = (
        f"{emocao_atual} ({confianca:.0f}%){status_musica}{status_amostras}"
        if regiao
        else f"{emocao_atual}{status_musica}{status_amostras}"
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
executor_analise.shutdown(wait=True, cancel_futures=True)

if processo_musica is not None and processo_musica.poll() is None:
    processo_musica.terminate()
    try:
        processo_musica.wait(timeout=2)
    except subprocess.TimeoutExpired:
        processo_musica.kill()

        # fazer com que o codigo ao longo de um certo tempo da musica ,capture cerca 5-10fps para calcular a emoção e ao final da musica fazer uma media de humor, e tocar a musica de acordo com o resultado da media
        
        # faze r como que tenha uma base de dados onde , reconheca apenas o seu "dono", para que evite que outras pessoas possam interromper o gosto e emoçõa do "dono"

        
        