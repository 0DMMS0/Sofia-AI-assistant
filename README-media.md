# Audio, visión, conversación automática y búsqueda local (v0.5.0–v0.9.6)

La interfaz no graba continuamente: el micrófono y la cámara solo se solicitan al pulsar sus botones y el navegador pide permiso. Las imágenes y grabaciones se envían únicamente al FastAPI local.

## Instalación en Windows

```powershell
cd C:\PersonalAI
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-media.txt
```

Para Piper TTS instala el ejecutable local y descarga una voz española. El proyecto espera el comando `piper` en `PATH`; también puede configurarse `PIPER_COMMAND` y `PIPER_VOICE` en `.env`. Por ejemplo, usa una voz `es_MX-*` o `es_ES-*` compatible con la instalación de Piper.

Para visión, consulta los tags realmente instalados:

```powershell
ollama list
ollama pull qwen2.5vl:3b
```

La aplicación verifica `/api/tags` y usa, en este orden, `qwen2.5vl:3b`, `qwen2.5-vl:3b`, `llava:7b`, `llava:latest` y después cualquier tag que contenga `vl`, `llava`, `vision` o `minicpm`. No se descarga nada automáticamente.

## Límites de recursos

Faster-Whisper usa `small`, CPU e `int8`. Piper usa CPU. La visión se ejecuta mediante Ollama y se serializa con un bloqueo para evitar cargas concurrentes; se recomienda cerrar el chat o esperar a que termine antes de otra inferencia pesada en una RTX 3060 de 6 GB.

Endpoints locales añadidos: `POST /audio/transcribe` (multipart `file`), `POST /audio/synthesize` (form `text`) y `POST /vision/describe` (multipart `file` y `prompt`). El proxy Next.js los expone bajo el mismo origen.
