from __future__ import annotations

import random
import subprocess
from pathlib import Path

from . import configuracoes as cfg

EXTENSOES_AUDIO = {".mp3", ".ogg", ".wav", ".flac", ".m4a", ".opus", ".aac"}
ROTULOS = {
    "angry": "raiva", "disgust": "nojo", "fear": "medo",
    "happy": "feliz", "sad": "triste", "surprise": "surpresa",
    "neutral": "neutro",
}


class MusicController:
    def __init__(self, music_dir=None):
        self.music_dir = Path(music_dir) if music_dir is not None else cfg.ROOT / "MUSICAS"
        self.music_dir.mkdir(parents=True, exist_ok=True)
        for emotion_folder in ROTULOS.values():
            (self.music_dir / emotion_folder).mkdir(exist_ok=True)
        self.process = None
        self.samples = []

    def is_playing(self):
        return self.process is not None and self.process.poll() is None

    def play_for_emotion(self, emotion_key):
        if self.is_playing():
            return None
        folder = self.music_dir / ROTULOS.get(emotion_key, emotion_key)
        tracks = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSOES_AUDIO] if folder.is_dir() else []
        if not tracks:
            return None
        track = random.choice(tracks)
        try:
            self.process = subprocess.Popen(
                ["mpv", "--no-video", "--really-quiet", "--force-window=no", str(track)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            self.process = None
            raise RuntimeError("mpv não encontrado. Instale com: sudo pacman -S mpv")
        self.samples.clear()
        return track

    @staticmethod
    def average(samples):
        if not samples:
            return None
        keys = samples[0].keys()
        return {key: sum(item[key] for item in samples) / len(samples) for key in keys}

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None
