import json
import os
import subprocess
import tempfile
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def _get_whisper_client() -> OpenAI:
    return OpenAI(
        base_url="https://api.lehmus-ai.oulu.fi/v1",
        api_key=os.environ["API_KEY"],
    )


def transcribe_audio(file_path: str) -> dict:
    """Transcribe an audio file using Lehmus AI Whisper Large v3 with segment timestamps and confidence scores.

    Args:
        file_path: Path to the audio file (e.g., 'samples/test.wav' or 'samples/meeting.mp3').

    Returns:
        Dictionary containing overall detected language, full text, and timestamped segments with confidence metadata.
    """
    audio_path = Path(file_path)
    if not audio_path.exists():
        return {"status": "error", "message": f"Audio file not found: {file_path}"}

    client = _get_whisper_client()
    with open(audio_path, "rb") as f:
        result = client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=f,
            response_format="verbose_json",
            timestamp_granularities=["segment"],
        )

    segments_data = []
    formatted_lines = []
    for seg in getattr(result, "segments", []):
        start = round(float(getattr(seg, "start", 0.0)), 2)
        end = round(float(getattr(seg, "end", 0.0)), 2)
        text = str(getattr(seg, "text", "")).strip()
        avg_logprob = round(float(getattr(seg, "avg_logprob", 0.0)), 3)
        compression_ratio = round(float(getattr(seg, "compression_ratio", 0.0)), 3)
        no_speech_prob = round(float(getattr(seg, "no_speech_prob", 0.0)), 3)

        segments_data.append({
            "start": start,
            "end": end,
            "text": text,
            "avg_logprob": avg_logprob,
            "compression_ratio": compression_ratio,
            "no_speech_prob": no_speech_prob,
            "low_confidence_flag": avg_logprob < -0.8 or compression_ratio > 2.4,
        })
        formatted_lines.append(f"[{start:06.2f}s - {end:06.2f}s] {text}")

    detected_lang = getattr(result, "language", "unknown")
    full_text = getattr(result, "text", "").strip()

    transcript_txt = (
        f"Source File: {file_path}\n"
        f"Primary Detected Language: {detected_lang}\n\n"
        + "\n".join(formatted_lines)
    )
    (OUTPUT_DIR / "transcript.txt").write_text(transcript_txt, encoding="utf-8")

    return {
        "status": "success",
        "file_path": file_path,
        "primary_language": detected_lang,
        "full_text": full_text,
        "segments": segments_data,
    }


def verify_audio_slice(file_path: str, start_sec: float, end_sec: float) -> dict:
    """Extract a short time window from the audio file and re-run Whisper Large v3 to verify the spoken language and wording.

    Args:
        file_path: Path to the source audio file.
        start_sec: Start timestamp in seconds.
        end_sec: End timestamp in seconds.

    Returns:
        Dictionary with the detected language and transcription for that specific audio window.
    """
    audio_path = Path(file_path)
    if not audio_path.exists():
        return {"status": "error", "message": f"Audio file not found: {file_path}"}

    duration = max(0.5, float(end_sec) - float(start_sec))
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            str(start_sec),
            "-t",
            str(duration),
            "-i",
            str(audio_path),
            "-ar",
            "16000",
            "-ac",
            "1",
            tmp.name,
        ]
        subprocess.run(cmd, check=True)

        client = _get_whisper_client()
        with open(tmp.name, "rb") as f:
            result = client.audio.transcriptions.create(
                model="whisper-large-v3",
                file=f,
                response_format="verbose_json",
            )

    return {
        "status": "success",
        "start_sec": start_sec,
        "end_sec": end_sec,
        "slice_language": getattr(result, "language", "unknown"),
        "slice_text": getattr(result, "text", "").strip(),
    }


def save_json_output(filename: str, json_content: str) -> dict:
    """Save structured JSON data to the outputs directory.

    Args:
        filename: Name of the JSON file (e.g., 'language_report.json' or 'action_items.json').
        json_content: Valid JSON string to save.

    Returns:
        Status dictionary with the saved file path.
    """
    safe_name = Path(filename).name
    if not safe_name.endswith(".json"):
        safe_name += ".json"

    try:
        parsed = json.loads(json_content)
        pretty = json.dumps(parsed, indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        pretty = json_content

    out_path = OUTPUT_DIR / safe_name
    out_path.write_text(pretty, encoding="utf-8")
    return {"status": "success", "saved_path": str(out_path)}


def save_markdown_output(filename: str, content: str) -> dict:
    """Save a Markdown report or briefing draft to the outputs directory.

    Args:
        filename: Name of the Markdown file (e.g., 'briefing_v1.md').
        content: Markdown text to write.

    Returns:
        Status dictionary with the saved file path.
    """
    safe_name = Path(filename).name
    if not safe_name.endswith(".md"):
        safe_name += ".md"

    out_path = OUTPUT_DIR / safe_name
    out_path.write_text(content, encoding="utf-8")
    return {"status": "success", "saved_path": str(out_path)}