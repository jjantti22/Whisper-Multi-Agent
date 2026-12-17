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

