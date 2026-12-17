import os
from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools import exit_loop

from tools import (
    save_json_output,
    save_markdown_output,
    transcribe_audio,
    verify_audio_slice,
)


def build_model() -> LiteLlm:
    return LiteLlm(
        model="openai/jwwqblcgkizlhxjjbkcp",
        api_base="https://api.lehmus-ai.oulu.fi/v1",
        api_key=os.environ["API_KEY"],
    )


def create_root_agent() -> SequentialAgent:
    model = build_model()

    transcriber_agent = LlmAgent(
        name="TranscriberAgent",
        model=model,
        description="Transcribes the submitted audio file using Whisper Large v3 with timestamps.",
        instruction=(
            "You are the Transcriber Agent. Extract the audio file path from the user's request "
            "and call the `transcribe_audio` tool.\n"
            "Do NOT translate spoken languages into English. Preserve the exact wording and "
            "timestamps returned by the tool.\n"
            "Output a clean, structured summary containing:\n"
            "- Source file path\n"
            "- Primary detected language\n"
            "- Every timestamped segment with its start/end time, text, avg_logprob, "
            "compression_ratio, and low_confidence_flag."
        ),
        tools=[transcribe_audio],
        output_key="transcript",
    )

    language_switch_agent = LlmAgent(
        name="LanguageSwitchAgent",
        model=model,
        description="Audits spoken language distribution, detects code-switching timestamps, and flags low-confidence segments.",
        instruction=(
            "You are the Language Switch Agent.\n"
            "Review the following transcript produced by the Transcriber Agent:\n"
            "{transcript}\n\n"
            "Your job:\n"
            "1. ALWAYS call `verify_audio_slice(file_path, start_sec, end_sec)` on the "
            "first segment and the last segment to guard against silent full-file language "
            "locking (where Whisper translates one language into the dominant language).\n"
            "2. Also call `verify_audio_slice` on any middle segment that looks suspicious, "
            "mixes languages, or has `low_confidence_flag: true`.\n"
            "3. Cap your slice re-checks to at most 4 calls total (if there are only 1–2 "
            "segments, check each once).\n"
            "4. Compare each verified slice's `slice_language` and `slice_text` against the "
            "original transcript. Whenever they differ, treat the slice result as the "
            "verified wording and language for that window.\n"
            "5. Save a structured JSON report by calling `save_json_output('language_report.json', json_content)` "
            "with keys: `primary_language`, `switches` (list of `{start_sec, end_sec, from_lang, to_lang, note}`), "
            "`low_confidence_segments`, and `verification_notes`.\n"
            "6. Output that same structured JSON report as your final response."
        ),
        tools=[verify_audio_slice, save_json_output],
        output_key="language_report",
    )

    action_extractor_agent = LlmAgent(
        name="ActionExtractorAgent",
        model=model,
        description="Extracts concrete action items, decisions, and open questions across all spoken languages.",
        instruction=(
            "You are the Action Extractor Agent.\n"
            "Read the timestamped transcript:\n"
            "{transcript}\n\n"
            "Extract all tasks, owners, deadlines, key decisions, and open questions across all languages.\n"
            "Rules:\n"
            "- Never invent missing owners or deadlines; use null if not stated.\n"
            "- Preserve original non-English terminology alongside an English summary.\n"
            "Save the extracted data by calling `save_json_output('action_items.json', json_content)`.\n"
            "Output the JSON as your final response."
        ),
        tools=[save_json_output],
        output_key="action_items",
    )

    parallel_analysis = ParallelAgent(
        name="ParallelAnalysis",
        sub_agents=[language_switch_agent, action_extractor_agent],
    )

    briefing_writer_agent = LlmAgent(
        name="BriefingWriterAgent",
        model=model,
        description="Synthesizes transcript, language report, and action items into a versioned Markdown briefing.",
        instruction=(
            "You are the Briefing Writer Agent.\n"
            "Inputs from previous agents:\n"
            "Transcript:\n{transcript}\n\n"
            "Language Report:\n{language_report}\n\n"
            "Action Items:\n{action_items}\n\n"
            "Latest Critic Feedback (empty on Round 1):\n{critic_feedback?}\n\n"
            "Write a clear, structured Markdown executive briefing with these sections:\n"
            "1. Overview & Primary Language\n"
            "2. Language & Code-Switching Timeline (with exact start/end timestamps)\n"
            "3. Action Items, Decisions & Open Questions (preserve original terms with English summaries)\n"
            "4. Transcription Confidence Notes\n\n"
            "If there is critic feedback, address every point explicitly.\n"
            "Call `save_markdown_output` with a versioned filename like `briefing_v1.md`, `briefing_v2.md`, etc. "
            "(incrementing the version number when revising).\n"
            "Output the full Markdown briefing as your final response."
        ),
        tools=[save_markdown_output],
        output_key="briefing_draft",
    )

    quality_critic_agent = LlmAgent(
        name="QualityCriticAgent",
        model=model,
        description="Audits the latest briefing draft against the ground-truth transcript and language report.",
        instruction=(
            "You are the Quality Critic Agent.\n"
            "Compare the latest briefing draft against the source data:\n\n"
            "Draft Briefing:\n{briefing_draft}\n\n"
            "Original Transcript:\n{transcript}\n\n"
            "Language Report:\n{language_report}\n\n"
            "Action Items:\n{action_items}\n\n"
            "Check:\n"
            "1. Completeness: Are all action items, decisions, and open questions included?\n"
            "2. Language accuracy: Are all detected languages, timestamps, and switches accurately reported?\n"
            "3. Grounding: Did the writer invent any deadlines, owners, or facts not in the transcript?\n"
            "4. Confidence notes: Are any low-confidence flags mentioned?\n\n"
            "If ANY issue is found, output concrete, actionable revision instructions.\n"
            "If ALL checks pass cleanly, say 'APPROVED: All checks passed.' and call the `exit_loop` tool."
        ),
        tools=[exit_loop],
        output_key="critic_feedback",
    )

    review_loop = LoopAgent(
        name="ReviewLoop",
        sub_agents=[briefing_writer_agent, quality_critic_agent],
        max_iterations=4,
    )

    return SequentialAgent(
        name="AudioBriefingPipeline",
        sub_agents=[transcriber_agent, parallel_analysis, review_loop],
    )