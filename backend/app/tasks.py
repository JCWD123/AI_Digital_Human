from celery import Celery
import uuid
import os

celery = Celery(
    "tasks",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/0"
)

@celery.task
def batch_tts(scripts):
    results = []
    os.makedirs("static/batch", exist_ok=True)

    for s in scripts:
        audio_id = str(uuid.uuid4())
        path = f"static/batch/{audio_id}.mp3"
        with open(path, "wb") as f:
            f.write(b"FAKEAUDIO")
        results.append({
            "text": s["text"],
            "audio_url": f"/{path}"
        })
    return results
