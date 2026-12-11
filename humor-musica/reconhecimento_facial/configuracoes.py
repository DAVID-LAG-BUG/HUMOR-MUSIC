from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dados_faciais"
PROFILES_DIR = DATA_DIR / "perfis"
ACTIVE_PROFILE_FILE = DATA_DIR / "perfil_ativo.json"
PROFILE_DIR = DATA_DIR / "pessoa_cadastrada"
PHOTOS_DIR = PROFILE_DIR / "fotos"
EMBEDDINGS_FILE = PROFILE_DIR / "embeddings.npz"
METADATA_FILE = PROFILE_DIR / "cadastro.json"
YUNET_MODEL = ROOT / "modelos" / "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
MAX_YUNET_MODEL_BYTES = 2 * 1024 * 1024

CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
POSES = ("frontal", "esquerda", "direita", "cima")
DEFAULT_FRAMES_PER_POSE = 15
DEFAULT_MATCH_THRESHOLD = 0.50  # limite conservador para priorizar evitar falsas aceitações
DEFAULT_MIN_CONFIDENCE = 0.60
DEFAULT_RECOGNITION_INTERVAL = 1.0
DEFAULT_EMOTION_INTERVAL_IDLE = 1.0
DEFAULT_EMOTION_FPS_MUSIC = 5.0
