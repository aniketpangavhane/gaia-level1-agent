# GAIA Level 1 Agent — Hugging Face Agents Course Unit 4

A multimodal AI agent built with **`smolagents` (`CodeAgent`)** and **Google Gemini** to solve the 20-question Level 1 GAIA validation subset via the course scoring API (`https://agents-course-unit4-scoring.hf.space`).

## Capabilities & Tools

- **Python Code Execution (`CodeAgent`)**: exact math, counting, filtering, sorting, decoding, date math, and spreadsheet analysis (`pandas`, `numpy`, `openpyxl`, `re`, `json`, `csv`, etc.)
- **Web Search (`DuckDuckGoSearchTool`)** + **Webpage Fetching (`visit_webpage`)**
- **Wikipedia Search (`wikipedia_search`)** & **arXiv Search (`arxiv_search`)**
- **Attachment Reader (`read_attachment`)**: `.xlsx`, `.xls`, `.csv`, `.tsv`, `.pdf`, `.docx`, `.txt`, `.md`, `.py`, `.json`, `.xml`, `.html`, images, and audio
- **Multimodal Vision (`analyze_image`)** & **Audio Transcription/QA (`transcribe_audio`)** via Gemini's REST API
- **YouTube Transcripts (`youtube_transcript`)**
- **Exact-Match Answer Cleaner**: strips accidental `FINAL ANSWER:` prefixes, outer quotes, markdown wrappers, and verbose phrasing

## Project Structure

- `agent.py` — `GAIAAgent` wrapper around `smolagents.CodeAgent` + Gemini
- `tools.py` — custom web, Wikipedia, arXiv, attachment, vision, audio, and YouTube tools
- `eval_local.py` — CLI runner to evaluate locally and submit directly to `POST /submit`
- `app.py` — optional Gradio UI (works locally or on a paid/ZeroGPU Gradio Space)
- `tests/test_smoke.py` — offline unit tests for helper functions

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then add your GEMINI_API_KEY
```

### Environment Variables

- `GEMINI_API_KEY` — your Google AI Studio API key (required)
- `GEMINI_MODEL` — optional model override (defaults to `gemini-3.8-flash`)

## Evaluate & Submit Locally (Free — No Paid Space Needed)

```powershell
# Run offline smoke tests
python -m unittest tests/test_smoke.py

# Test 1 random question (does NOT submit)
python eval_local.py --random

# Run all 20 questions and save answers
python eval_local.py --all --save results.json

# Inspect results.json, then submit directly to the leaderboard API
python eval_local.py --from-file results.json --submit `
  --username <YOUR_HF_USERNAME> `
  --agent-code <PUBLIC_REPO_OR_SPACE_URL>
```

## Optional Gradio UI

```powershell
python app.py
```

On a Hugging Face Gradio Space, set `GEMINI_API_KEY` under **Settings → Variables and secrets** and keep the Space public.
