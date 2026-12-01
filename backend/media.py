"""Local media services for v0.5-v0.7.

Models are loaded lazily and never concurrently. No audio or image leaves this process.
"""
import base64
import os
import threading
import tempfile
from pathlib import Path

import requests

_model_lock = threading.Lock()
_whisper = None
_whisper_model_name = None


def _release_models():
    global _whisper
    _whisper = None
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def transcribe_audio(audio: bytes, filename: str = "audio.webm") -> dict:
    global _whisper, _whisper_model_name
    if not audio:
        raise ValueError("El audio esta vacio")
    with _model_lock:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("Falta faster-whisper. Instala requirements-media.txt") from exc
        model_name = os.getenv("WHISPER_MODEL", "small")
        if _whisper is None or _whisper_model_name != model_name:
            _release_models()
            _whisper = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=4)
            _whisper_model_name = model_name
        with tempfile.NamedTemporaryFile(suffix=Path(filename).suffix or ".webm", delete=False) as tmp:
            tmp.write(audio)
            audio_path = tmp.name
        try:
            segments, info = _whisper.transcribe(audio_path, language="es", vad_filter=True)
            text = " ".join(segment.text.strip() for segment in segments).strip()
        finally:
            Path(audio_path).unlink(missing_ok=True)
    return {"text": text, "language": info.language, "model": model_name, "local": True}


def synthesize_speech(text: str) -> tuple[bytes, str]:
    if not text.strip():
        raise ValueError("El texto esta vacio")
    if os.getenv("TTS_ENGINE", "windows").lower() == "windows":
        import subprocess
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            output_path = tmp.name
        ps = (
            "Add-Type -AssemblyName System.Speech; "
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.SelectVoice('Microsoft Sabina Desktop'); "
            "$s.Rate=1; "
            "$s.SetOutputToWaveFile('" + output_path.replace("'", "''") + "'); "
            "$s.Speak([Console]::In.ReadToEnd()); $s.Dispose()"
        )
        try:
            result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps], input=text.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            if result.returncode:
                raise RuntimeError(result.stderr.decode("utf-8", "replace")[-500:])
            return Path(output_path).read_bytes(), "audio/wav"
        finally:
            Path(output_path).unlink(missing_ok=True)
    voice = os.getenv("PIPER_VOICE", "es_MX-ald-medium")
    command = os.getenv("PIPER_COMMAND", "piper")
    import subprocess
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        output_path = tmp.name
    try:
        result = subprocess.run([command, "--model", voice, "--output_file", output_path], input=text.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", "replace")[-500:])
        return Path(output_path).read_bytes(), "audio/wav"
    finally:
        Path(output_path).unlink(missing_ok=True)


def available_vision_model() -> str | None:
    url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    preferred = [x.strip() for x in os.getenv("VISION_MODEL_PREFERENCE", "qwen2.5vl:3b,qwen2.5-vl:3b,llava:7b,llava:latest").split(",")]
    response = requests.get(f"{url}/api/tags", timeout=10)
    response.raise_for_status()
    tags = {m.get("name", "") for m in response.json().get("models", [])}
    for name in preferred:
        if name in tags:
            return name
    for name in tags:
        if any(token in name.lower() for token in ("vl", "llava", "vision", "minicpm")):
            return name
    return None


def describe_image(image: bytes, prompt: str) -> dict:
    if not image:
        raise ValueError("La imagen esta vacia")
    model = available_vision_model()
    if not model:
        raise RuntimeError("No hay un modelo de vision Ollama instalado. Instala uno de los tags recomendados y reinicia.")
    encoded = base64.b64encode(image).decode("ascii")
    payload = {"model": model, "stream": False, "messages": [{"role": "user", "content": prompt or "Describe esta imagen en espanol.", "images": [encoded]}]}
    with _model_lock:
        response = requests.post(f"{os.getenv('OLLAMA_URL')}/api/chat", json=payload, timeout=180)
    response.raise_for_status()
    return {"response": response.json()["message"]["content"], "model": model, "local": True}
