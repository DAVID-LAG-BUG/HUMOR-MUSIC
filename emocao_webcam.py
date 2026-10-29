import time
from collections import deque

import cv2
from deepface import DeepFace


CAMERA = 0
INTERVALO =1.5       # análise a cada 0,5 segundo (~2 análises/s)
JANELA = 6
DETECTOR = "opencv"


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
print("Análises do DeepFace: ~5 por segundo")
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
    # ==============================

    if agora - ultima_analise >= INTERVALO:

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


                chave = max(
                    medias,
                    key=medias.get
                )


                emocao_atual = ROTULOS.get(
                    chave,
                    chave
                )


                confianca = medias[chave]

                regiao = r["region"]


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

    texto_emocao = (
        f"{emocao_atual} ({confianca:.0f}%)"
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

    cv2.imshow(
        NOME_JANELA,
        frame
    )


    # Q PARA SAIR

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==============================
# ENCERRAMENTO
# ==============================

cap.release()
cv2.destroyAllWindows()

