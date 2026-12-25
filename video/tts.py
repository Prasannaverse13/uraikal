import asyncio, json, subprocess, sys
from pathlib import Path
import edge_tts, imageio_ffmpeg
sys.path.insert(0, str(Path(__file__).parent))
from script import SCENES, VOICE, RATE
OUT = Path(__file__).parent / "out" / "voice"; OUT.mkdir(parents=True, exist_ok=True)
FF = imageio_ffmpeg.get_ffmpeg_exe()
async def main():
    durs = {}
    for name, text in SCENES:
        mp3 = OUT / f"{name}.mp3"; wav = OUT / f"{name}.wav"
        await edge_tts.Communicate(text, VOICE, rate=RATE).save(str(mp3))
        subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(mp3), "-ac", "1", "-ar", "48000", str(wav)], check=True)
        import wave
        with wave.open(str(wav)) as w: durs[name] = w.getnframes() / w.getframerate()
        print(f"{name:10s} {durs[name]:5.1f}s")
    print("total voice", round(sum(durs.values()), 1))
    (OUT / "durations.json").write_text(json.dumps(durs, indent=1))
asyncio.run(main())
