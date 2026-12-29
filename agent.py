"""GAIA Level 1 agent powered by smolagents + Google Gemini."""

import os
import re
import time
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv
from smolagents import CodeAgent, DuckDuckGoSearchTool, OpenAIServerModel

from tools import (
    DEFAULT_GEMINI_MODEL,
    analyze_image,
    arxiv_search,
    call_gemini_generate_content,
    get_gemini_api_key,
    read_attachment,
    set_gemini_config,
    transcribe_audio,
    visit_webpage,
    wikipedia_search,
    youtube_transcript,
)

load_dotenv()

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"

GAIA_ANSWER_RULES = """You are solving a GAIA benchmark Level 1 question. Your final answer is graded by EXACT MATCH.

Follow these strict rules:
1. If an attachment file path is provided, ALWAYS inspect it first using `read_attachment` (or `analyze_image` / `transcribe_audio` / Python with pandas/openpyxl for exact calculations).
2. For factual or multi-hop questions, search with `wikipedia_search` and `web_search`, and verify details by calling `visit_webpage` on authoritative sources.
3. For math, counting, filtering, sorting, reversed text, or tabular aggregation, ALWAYS run Python code rather than guessing mentally.
4. When you call `final_answer(...)`, pass ONLY the exact concise answer and NOTHING else:
   - Do NOT include the text "FINAL ANSWER:" or any explanation/reasoning.
   - If the answer is a number, output plain digits without commas, dollar signs, or percent signs unless explicitly asked (e.g. `42`, not `$42`, `42.5`, not `42.5%` unless asked).
   - If the answer is a string, avoid leading articles (`a`, `an`, `the`), avoid abbreviations, and omit trailing periods.
   - If the answer is a comma-separated list, separate items with `, ` (single space after comma) in the exact requested order.
   - Follow any capitalization, pluralization, rounding, or formatting instruction in the question to the letter.
5. Before calling `final_answer(...)`, double-check every constraint in the question."""

FORMATTER_PROMPT = """Convert the candidate answer into the exact concise GAIA benchmark answer format.

Rules:
- Output ONLY the final answer string, nothing else.
- Do NOT write "FINAL ANSWER:", quotes, markdown, or explanation.
- Numbers: plain digits without commas, `$`, or `%` unless explicitly requested.
- Strings: concise, no leading articles unless part of a proper name, no trailing period.
- Lists: comma followed by a single space (`, `), preserving requested order.
- Obey all formatting instructions inside the question.

Question:
{question}

Candidate answer:
{raw_answer}

Exact formatted answer:"""


def clean_answer(raw: object) -> str:
    """Deterministically normalize an agent output for GAIA exact-match scoring."""
    text = str(raw if raw is not None else "").strip()
    if not text:
        return ""

    # Remove fenced code block wrappers if the entire answer is wrapped.
    fence_match = re.fullmatch(r"```(?:\w+)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    # Strip common answer prefixes emitted by LLMs.
    text = re.sub(
        r"^(?:FINAL\s+ANSWER|Final\s+Answer|Answer)\s*[:\-]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()

    # Repeatedly peel outer markdown/quote wrappers (e.g. **`foo`** or "foo").
    while text:
        prev = text
        bold_match = re.fullmatch(r"\*\*(.+?)\*\*", text, flags=re.DOTALL)
        if bold_match:
            text = bold_match.group(1).strip()
        if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"', "`"}:
            text = text[1:-1].strip()
        if text == prev:
            break

    # Collapse internal newlines to spaces for clean exact-match strings.
    text = re.sub(r"\s*\r?\n\s*", " ", text).strip()

    # Drop a lone trailing period on concise non-abbreviation answers.
    if text.endswith(".") and not text.endswith("..") and len(text) <= 80:
        if not re.search(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Jr|Sr|St|etc|e\.g|i\.e)\.$", text):
            text = text[:-1].rstrip()

    return text


def _needs_llm_formatting(text: str) -> bool:
    """Heuristic check for verbose or sentence-like outputs."""
    if not text:
        return False
    if len(text) > 90:
        return True
    lowered = text.lower()
    verbose_markers = (
        "the answer is",
        "therefore,",
        "according to",
        "based on",
        "in conclusion",
        "final answer",
    )
    return any(marker in lowered for marker in verbose_markers)


def download_task_file(
    api_url: str,
    task_id: str,
    file_name: Optional[str],
    dest_dir: str | Path,
) -> Optional[str]:
    """Download a task attachment from `/files/{task_id}` if `file_name` is set."""
    if not file_name:
        return None

    safe_name = Path(file_name).name
    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{task_id}_{safe_name}"

    if target_path.is_file() and target_path.stat().st_size > 0:
        return str(target_path)

    file_url = f"{api_url.rstrip('/')}/files/{task_id}"
    resp = requests.get(file_url, timeout=60)
    resp.raise_for_status()
    target_path.write_bytes(resp.content)
    return str(target_path)


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    retry_tokens = (
        "429",
        "rate limit",
        "resource_exhausted",
        "quota",
        "timeout",
        "503",
        "502",
        "500",
        "temporarily unavailable",
        "connection reset",
    )
    return any(token in msg for token in retry_tokens)


class GAIAAgent:
    """Wrapper around a smolagents CodeAgent using Google Gemini."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        api_key: Optional[str] = None,
        max_steps: int = 12,
        temperature: float = 0.0,
    ) -> None:
        self.api_key = (api_key or get_gemini_api_key()).strip()
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. "
                "Add it to your .env file locally or to Space Secrets on Hugging Face."
            )
        self.model_id = (
            model_id or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        ).strip()
        self.max_steps = max_steps
        self.temperature = temperature

        # Keep multimodal REST tools in sync with the agent's model & key.
        set_gemini_config(api_key=self.api_key, model_id=self.model_id)

        self.model = OpenAIServerModel(
            model_id=self.model_id,
            api_base=GEMINI_OPENAI_BASE_URL,
            api_key=self.api_key,
            temperature=self.temperature,
        )

        search_tool = DuckDuckGoSearchTool(max_results=8)
        self.tools = [
            search_tool,
            visit_webpage,
            wikipedia_search,
            arxiv_search,
            read_attachment,
            analyze_image,
            transcribe_audio,
            youtube_transcript,
        ]

        self.agent = CodeAgent(
            tools=self.tools,
            model=self.model,
            additional_authorized_imports=[
                "json",
                "csv",
                "re",
                "math",
                "datetime",
                "collections",
                "itertools",
                "statistics",
                "fractions",
                "decimal",
                "pandas",
                "numpy",
                "openpyxl",
                "urllib",
                "urllib.parse",
                "base64",
            ],
            max_steps=self.max_steps,
            instructions=GAIA_ANSWER_RULES,
        )

    def _build_prompt(
        self, question: str, file_path: Optional[str] = None
    ) -> str:
        prompt = question.strip()
        if file_path:
            prompt += (
                f"\n\nAttached file path on disk: {file_path}\n"
                "Inspect this file before answering."
            )
        return prompt

    def __call__(
        self,
        question: str,
        file_path: Optional[str] = None,
        max_retries: int = 3,
    ) -> str:
        """Run the agent on a single question and return a clean exact-match string."""
        task_prompt = self._build_prompt(question, file_path=file_path)
        last_error: Optional[Exception] = None
        raw_result: object = ""

        for attempt in range(max_retries):
            try:
                raw_result = self.agent.run(task_prompt, reset=True)
                break
            except Exception as exc:
                last_error = exc
                if _is_retryable_error(exc) and attempt < max_retries - 1:
                    wait_seconds = 5 * (2**attempt)
                    print(
                        f"[GAIAAgent] Retryable error ({exc}); "
                        f"sleeping {wait_seconds}s before retry {attempt + 2}/{max_retries}"
                    )
                    time.sleep(wait_seconds)
                    continue
                raise last_error

        cleaned = clean_answer(raw_result)
        if _needs_llm_formatting(cleaned):
            try:
                reformatted = call_gemini_generate_content(
                    parts=[
                        {
                            "text": FORMATTER_PROMPT.format(
                                question=question.strip(), raw_answer=cleaned
                            )
                        }
                    ],
                    model_id=self.model_id,
                    api_key=self.api_key,
                    temperature=0.0,
                )
                reformatted_clean = clean_answer(reformatted)
                if reformatted_clean:
                    return reformatted_clean
            except Exception as exc:
                print(f"[GAIAAgent] Formatter fallback skipped: {exc}")

        return cleaned
