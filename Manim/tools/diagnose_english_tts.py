"""Small, explicit service diagnostics using only the requested Andrew voice."""

import asyncio
import json
from pathlib import Path

from mixup_visuals.voiceover import VoiceoverSettings, _decode_wav


def main(config=None):
    import edge_tts
    settings = VoiceoverSettings.load(config)
    directory = settings.cache_dir / "diagnostics"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "service_access.json"
    report = {"voice": settings.voice, "language": settings.language, "rate": settings.rate,
              "pitch": settings.pitch, "volume": settings.volume,
              "text": "In machine learning, our goal is to build models that make accurate predictions on unseen data.",
              "final_cache_modified": False, "requests": []}

    async def run():
        try:
            voices = await edge_tts.list_voices()
            selected = [voice for voice in voices if voice.get("ShortName") == settings.voice]
            report["voice_catalog"] = {"count": len(voices), "requested_voice": selected}
        except Exception as exc:
            report["voice_catalog"] = {"error": f"{type(exc).__name__}: {exc}"}
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        for boundary in ("WordBoundary", "SentenceBoundary"):
            target = directory / f"andrew-{boundary}.mp3"
            row = {"boundary": boundary, "metadata_events": 0, "audio_bytes": 0}
            try:
                communicate = edge_tts.Communicate(report["text"], settings.voice, rate=settings.rate,
                                                   pitch=settings.pitch, volume=settings.volume,
                                                   boundary=boundary)
                with target.open("wb") as output:
                    async for event in communicate.stream():
                        if event["type"] == "audio":
                            output.write(event["data"])
                            row["audio_bytes"] += len(event["data"])
                        elif event["type"] == boundary:
                            row["metadata_events"] += 1
                row["decoded_seconds"] = _decode_wav(target, target.with_suffix(".wav"))
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            report["requests"].append(row)
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(row, flush=True)
    asyncio.run(run())
    print(f"Diagnostics: {path}", flush=True)
