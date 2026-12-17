import asyncio
import sys
from pathlib import Path
from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents import create_root_agent

load_dotenv()

APP_NAME = "whisper_multi_agent"
USER_ID = "student_user"
SESSION_ID = "run_001"
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


async def run_pipeline(audio_path: str) -> None:
    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID,
    )

    root_agent = create_root_agent()
    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
    )

    prompt = f"Process the audio file at: {audio_path}"
    user_message = types.Content(
        role="user",
        parts=[types.Part(text=prompt)],
    )

    log_lines = [f"=== Run started for: {audio_path} ===\n"]
    print(log_lines[0])

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=SESSION_ID,
        new_message=user_message,
    ):
        author = event.author or "system"
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    entry = f"\n[{author}]\n{part.text}\n"
                    print(entry)
                    log_lines.append(entry)
                if part.function_call:
                    entry = f"\n[{author} -> TOOL CALL] {part.function_call.name}({part.function_call.args})\n"
                    print(entry)
                    log_lines.append(entry)

    log_path = OUTPUT_DIR / "run_log.txt"
    log_path.write_text("".join(log_lines), encoding="utf-8")
    print(f"\n=== Done! Full log saved to {log_path} ===")


if __name__ == "__main__":
    audio = sys.argv[1] if len(sys.argv) > 1 else "samples/test.wav"
    asyncio.run(run_pipeline(audio))