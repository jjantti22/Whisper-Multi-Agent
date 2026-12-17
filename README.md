# Multi-Agent Audio Transcription & Briefing System using Google ADK

This project turns spoken audio into a summary using Google ADK, LiteLLM, and Whisper Large v3. Separate agents handle transcription, language-switch checks, action item extraction, and a final writer-critic review loop.

## Project Structure

This project includes a sample run inside `outputs/`.

```text
├── samples/
│   └── test.wav               # 27-second bilingual (English/Finnish) test clip
├── outputs/                   # Outputs of the sample run
│   ├── transcript.txt         
│   ├── language_report.json   
│   ├── action_items.json      
│   ├── briefing_v1.md         
│   └── run_log.txt            
├── agents.py                  
├── tools.py                   
├── main.py                    
├── requirements.txt           
└── README.md
```

## Setup and Running Instructions

### Prerequisites
- Python 3.11 or newer
- `ffmpeg` installed on the system (used for slicing audio windows during language verification)
- By default, the project is configured for the University of Oulu Lehmus AI endpoint (which requires campus network or VPN access), though you can switch to another OpenAI-compatible provider by updating the base URL and model names in tools.py and agents.py.

### Installation
1. Clone the repository and enter the project directory:
   ```bash
   git clone <your-repo-url>
   cd whisper-multi-agent
   ```
2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Create a `.env` file in the project root with your API key:
   ```bash
   echo 'API_KEY="your_api_key_here"' > .env
   ```

### Execution
Run the pipeline on the default sample clip (`samples/test.wav`):
```bash
python main.py
```
To run on a different audio file, pass the path as an argument:
```bash
python main.py samples/your_clip.wav
```
All generated artifacts (`transcript.txt`, `language_report.json`, `action_items.json`, `briefing_v1.md`, and `run_log.txt`) are saved automatically inside `outputs/`.

Running the script again overwrites output files with the same names.

## Design Decisions

In `agents.py`, the pipeline combines ADK's `SequentialAgent`, `ParallelAgent`, and `LoopAgent` (max 4 iterations) to run transcription first, then language auditing and action extraction concurrently, and finally iterative drafting and review. All reasoning agents use Lehmus AI's Gemma 4 31B model via `LiteLlm` and share context through ADK session state, while only `QualityCriticAgent` holds `exit_loop` to stop the review loop once the briefing passes checks. In `tools.py`, `transcribe_audio` calls `whisper-large-v3` with `verbose_json` timestamps and confidence metrics, and `verify_audio_slice` uses `ffmpeg` to re-check the first, last, and any suspicious segments against language drift.

## Observations on the Sample Run

The sample run on `samples/test.wav` (27-second bilingual project update clip) finished in 1 review round before `QualityCriticAgent` called `exit_loop`. Whisper initially locked onto Finnish for the full clip, but `LanguageSwitchAgent`'s boundary verification caught the English switch from 19.0s to 27.0s and recovered both closing English sentences in `briefing_v1.md`. However, because `ActionExtractorAgent` reads the initial transcript in parallel, a few early translation artifacts (such as "within a week" instead of "Friday") still appeared in `action_items.json`.