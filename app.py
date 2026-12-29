"""Hugging Face Space Gradio app for Agents Course Unit 4 (GAIA Level 1)."""

import os
import tempfile
import traceback
from pathlib import Path
from typing import Iterator, Optional

import gradio as gr
import pandas as pd
import requests

from agent import DEFAULT_API_URL, GAIAAgent, download_task_file
from tools import DEFAULT_GEMINI_MODEL, get_gemini_api_key

MODEL_CHOICES = [
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
]


def _resolve_agent_code_url() -> str:
    space_id = os.getenv("SPACE_ID")
    if space_id:
        return f"https://huggingface.co/spaces/{space_id}/tree/main"
    return "https://huggingface.co/spaces/your-username/your-space/tree/main"


def _fetch_questions(api_url: str) -> list[dict]:
    resp = requests.get(f"{api_url.rstrip('/')}/questions", timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list) or not data:
        raise ValueError("Scoring API returned an empty or invalid questions list.")
    return data


def test_random_question(model_id: str) -> tuple[str, str, str, str]:
    """Fetch a single random GAIA question and run the agent without submitting."""
    if not get_gemini_api_key():
        return (
            "",
            "",
            "",
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY). Add it to Space Secrets or .env.",
        )

    try:
        resp = requests.get(f"{DEFAULT_API_URL}/random-question", timeout=25)
        resp.raise_for_status()
        item = resp.json()
        task_id = item.get("task_id", "")
        question = item.get("question", "")
        file_name = item.get("file_name") or ""

        agent = GAIAAgent(model_id=model_id or DEFAULT_GEMINI_MODEL)
        with tempfile.TemporaryDirectory(prefix="gaia_test_") as tmp_dir:
            file_path = None
            if file_name and task_id:
                try:
                    file_path = download_task_file(
                        DEFAULT_API_URL, task_id, file_name, tmp_dir
                    )
                except Exception as dl_err:
                    return (
                        f"{task_id} (attachment: {file_name})",
                        question,
                        "",
                        f"Failed to download attachment: {dl_err}",
                    )
            answer = agent(question, file_path=file_path)

        meta = f"{task_id}" + (f" (attachment: {file_name})" if file_name else "")
        return meta, question, answer, "Completed single-question test (not submitted)."
    except Exception as exc:
        traceback.print_exc()
        return "", "", "", f"Error during test run: {exc}"


def test_custom_question(question: str, model_id: str) -> tuple[str, str]:
    """Run the agent on a custom user-entered question."""
    if not question or not question.strip():
        return "", "Enter a question first."
    if not get_gemini_api_key():
        return (
            "",
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY). Add it to Space Secrets or .env.",
        )
    try:
        agent = GAIAAgent(model_id=model_id or DEFAULT_GEMINI_MODEL)
        answer = agent(question.strip())
        return answer, "Completed custom question."
    except Exception as exc:
        traceback.print_exc()
        return "", f"Error: {exc}"


def run_and_submit_all(
    model_id: str,
    profile: Optional[gr.OAuthProfile] = None,
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Run the agent on all 20 GAIA Level 1 questions and submit for scoring."""
    empty_df = pd.DataFrame(
        columns=["Task ID", "File", "Question", "Submitted Answer"]
    )

    if profile is None:
        yield (
            "Please log in to Hugging Face first using the Sign in button above.",
            empty_df,
        )
        return

    if not get_gemini_api_key():
        yield (
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY). "
            "Configure it in your Hugging Face Space Settings -> Variables and secrets.",
            empty_df,
        )
        return

    username = profile.username.strip()
    agent_code = _resolve_agent_code_url()
    selected_model = (model_id or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()

    try:
        agent = GAIAAgent(model_id=selected_model)
    except Exception as exc:
        yield f"Error initializing agent: {exc}", empty_df
        return

    yield f"Fetching questions from {DEFAULT_API_URL}/questions ...", empty_df
    try:
        questions_data = _fetch_questions(DEFAULT_API_URL)
    except Exception as exc:
        yield f"Error fetching questions: {exc}", empty_df
        return

    total = len(questions_data)
    answers_payload: list[dict[str, str]] = []
    results_log: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory(prefix="gaia_eval_") as tmp_dir:
        for idx, item in enumerate(questions_data, start=1):
            task_id = item.get("task_id")
            question_text = item.get("question")
            file_name = item.get("file_name") or ""

            if not task_id or question_text is None:
                continue

            yield (
                f"[{idx}/{total}] Running task {task_id}"
                + (f" (file: {Path(file_name).name})" if file_name else "")
                + f" with {selected_model} ...",
                pd.DataFrame(results_log),
            )

            file_path = None
            if file_name:
                try:
                    file_path = download_task_file(
                        DEFAULT_API_URL, task_id, file_name, tmp_dir
                    )
                except Exception as exc:
                    print(f"Warning: failed to download file for {task_id}: {exc}")

            try:
                submitted_answer = agent(question_text, file_path=file_path)
            except Exception as exc:
                traceback.print_exc()
                submitted_answer = f"AGENT ERROR: {exc}"

            answers_payload.append(
                {
                    "task_id": task_id,
                    "submitted_answer": submitted_answer,
                }
            )
            results_log.append(
                {
                    "Task ID": task_id,
                    "File": Path(file_name).name if file_name else "",
                    "Question": question_text,
                    "Submitted Answer": submitted_answer,
                }
            )

    results_df = pd.DataFrame(results_log)
    if not answers_payload:
        yield "No answers were generated; nothing submitted.", results_df
        return

    submission_data = {
        "username": username,
        "agent_code": agent_code,
        "answers": answers_payload,
    }

    yield (
        f"Submitting {len(answers_payload)} answers for user '{username}' ...",
        results_df,
    )

    try:
        submit_url = f"{DEFAULT_API_URL}/submit"
        resp = requests.post(submit_url, json=submission_data, timeout=60)
        resp.raise_for_status()
        result_data = resp.json()

        status_message = (
            "Submission Successful!\n"
            f"User: {result_data.get('username', username)}\n"
            f"Overall Score: {result_data.get('score', 'N/A')}% "
            f"({result_data.get('correct_count', '?')}/"
            f"{result_data.get('total_attempted', '?')} correct)\n"
            f"Message: {result_data.get('message', 'No message received.')}\n"
            f"Code URL: {agent_code}"
        )
        yield status_message, results_df
    except requests.exceptions.HTTPError as exc:
        detail = ""
        if exc.response is not None:
            detail = exc.response.text[:600]
        yield f"Submission failed (HTTP error): {exc}\n{detail}", results_df
    except Exception as exc:
        yield f"Submission failed: {exc}", results_df


default_model = os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL

with gr.Blocks(title="GAIA Level 1 Agent — Unit 4 Final Assignment") as demo:
    gr.Markdown(
        """
# GAIA Level 1 Agent — HF Agents Course Unit 4

Built with **`smolagents` (`CodeAgent`)** and **Google Gemini** (`GEMINI_API_KEY`).

### How to submit
1. Add your `GEMINI_API_KEY` secret in **Settings -> Variables and secrets** (or `.env` locally).
2. Click **Sign in with Hugging Face** below.
3. (Optional) Use the **Quick Test** tab to verify a single question before running all 20.
4. Click **Run Evaluation & Submit All Answers**. Running all 20 questions takes a few minutes.
5. Make sure this Space is **public** so your `agent_code` link is viewable on the leaderboard.
        """
    )

    model_selector = gr.Dropdown(
        choices=MODEL_CHOICES,
        value=default_model,
        allow_custom_value=True,
        label="Gemini Model",
        info="Defaults to GEMINI_MODEL env var or gemini-3.8-flash.",
    )

    with gr.Tab("Evaluate & Submit"):
        gr.LoginButton()
        run_button = gr.Button(
            "Run Evaluation & Submit All Answers", variant="primary"
        )
        status_output = gr.Textbox(
            label="Run Status / Submission Result", lines=6, interactive=False
        )
        results_table = gr.DataFrame(
            label="Questions & Submitted Answers",
            wrap=True,
            headers=["Task ID", "File", "Question", "Submitted Answer"],
        )
        run_button.click(
            fn=run_and_submit_all,
            inputs=[model_selector],
            outputs=[status_output, results_table],
        )

    with gr.Tab("Quick Test (No Submit)"):
        gr.Markdown("Fetch a random GAIA question or test your own prompt locally.")
        rand_btn = gr.Button("Test Random GAIA Question")
        rand_meta = gr.Textbox(label="Task ID / Attachment", interactive=False)
        rand_q = gr.Textbox(label="Question", lines=3, interactive=False)
        rand_a = gr.Textbox(label="Agent Answer", interactive=False)
        rand_status = gr.Textbox(label="Status", interactive=False)
        rand_btn.click(
            fn=test_random_question,
            inputs=[model_selector],
            outputs=[rand_meta, rand_q, rand_a, rand_status],
        )

        gr.Markdown("---")
        custom_q = gr.Textbox(
            label="Custom Question",
            placeholder="Ask a multi-step reasoning or web search question...",
            lines=2,
        )
        custom_btn = gr.Button("Run Custom Question")
        custom_a = gr.Textbox(label="Agent Answer", interactive=False)
        custom_status = gr.Textbox(label="Status", interactive=False)
        custom_btn.click(
            fn=test_custom_question,
            inputs=[custom_q, model_selector],
            outputs=[custom_a, custom_status],
        )


if __name__ == "__main__":
    print("\n--- Starting GAIA Unit 4 Space App ---")
    space_host = os.getenv("SPACE_HOST")
    space_id = os.getenv("SPACE_ID")
    if space_id:
        print(f"SPACE_ID: {space_id}")
    if space_host:
        print(f"SPACE_HOST: {space_host}")
    print(f"Default Gemini model: {default_model}")
    print(f"GEMINI_API_KEY configured: {bool(get_gemini_api_key())}\n")
    demo.queue().launch()
