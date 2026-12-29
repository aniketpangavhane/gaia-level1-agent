"""Local CLI runner to evaluate and optionally submit the GAIA agent.

No paid Gradio/Docker Space is required when running and submitting locally.

Examples:
    python eval_local.py --random
    python eval_local.py --limit 3
    python eval_local.py --task-id <task_id>
    python eval_local.py --all --save results.json
    python eval_local.py --from-file results.json --submit --username Aniiket25 --agent-code https://huggingface.co/spaces/Aniiket25/gaia-agent/tree/main
    python eval_local.py --all --save results.json --submit --username Aniiket25 --agent-code https://github.com/Aniiket25/gaia-agent
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import requests

from agent import DEFAULT_API_URL, GAIAAgent, download_task_file


def fetch_questions(api_url: str, random_only: bool = False) -> list[dict]:
    endpoint = "/random-question" if random_only else "/questions"
    resp = requests.get(f"{api_url.rstrip('/')}{endpoint}", timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return [data] if isinstance(data, dict) else data


def submit_results(
    api_url: str,
    username: str,
    agent_code: str,
    results: list[dict],
) -> None:
    """POST evaluated answers directly to the Unit 4 scoring API."""
    answers_payload = [
        {
            "task_id": item["task_id"],
            "submitted_answer": item.get("submitted_answer", ""),
        }
        for item in results
        if item.get("task_id")
    ]
    if not answers_payload:
        raise SystemExit("No answers to submit.")

    payload = {
        "username": username.strip(),
        "agent_code": agent_code.strip(),
        "answers": answers_payload,
    }
    submit_url = f"{api_url.rstrip('/')}/submit"
    print(f"Submitting {len(answers_payload)} answers to {submit_url} ...")
    resp = requests.post(submit_url, json=payload, timeout=60)
    if not resp.ok:
        print(f"Submission failed (HTTP {resp.status_code}): {resp.text[:800]}")
        resp.raise_for_status()

    data = resp.json()
    print("\n=== Submission Result ===")
    print(f"User:    {data.get('username', username)}")
    print(
        f"Score:   {data.get('score', 'N/A')}% "
        f"({data.get('correct_count', '?')}/{data.get('total_attempted', '?')} correct)"
    )
    print(f"Message: {data.get('message', '')}")
    print(f"Code:    {agent_code}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Locally evaluate (and optionally submit) the GAIA Level 1 agent."
    )
    parser.add_argument(
        "--api-url", default=DEFAULT_API_URL, help="Scoring API base URL."
    )
    parser.add_argument("--model", default=None, help="Override GEMINI_MODEL.")
    parser.add_argument(
        "--random", action="store_true", help="Fetch and run one random question."
    )
    parser.add_argument(
        "--task-id", default=None, help="Run only a specific task_id."
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit number of questions to run."
    )
    parser.add_argument(
        "--all", action="store_true", help="Run all 20 questions locally."
    )
    parser.add_argument(
        "--save", default=None, help="Optional JSON file path to save results."
    )
    parser.add_argument(
        "--from-file",
        default=None,
        help="Load previously saved results JSON instead of re-running the agent.",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Submit answers directly to /submit (requires --username and --agent-code).",
    )
    parser.add_argument(
        "--username",
        default=None,
        help="Your Hugging Face username (e.g., Aniiket25).",
    )
    parser.add_argument(
        "--agent-code",
        default=None,
        help="Public URL to your agent code (HF Space .../tree/main or GitHub repo).",
    )
    args = parser.parse_args()

    if args.submit and (not args.username or not args.agent_code):
        raise SystemExit(
            "--submit requires both --username and --agent-code."
        )

    if args.from_file:
        results = json.loads(Path(args.from_file).read_text(encoding="utf-8"))
        if not isinstance(results, list):
            raise SystemExit(f"Expected a JSON list in {args.from_file}")
        print(f"Loaded {len(results)} saved result(s) from {args.from_file}")
        if args.submit:
            submit_results(args.api_url, args.username, args.agent_code, results)
        return

    questions = fetch_questions(args.api_url, random_only=args.random)
    if args.task_id:
        questions = [q for q in questions if q.get("task_id") == args.task_id]
        if not questions:
            raise SystemExit(f"Task ID not found: {args.task_id}")
    elif not args.random and not args.all:
        limit = args.limit if args.limit is not None else 1
        questions = questions[:limit]
    elif args.limit is not None:
        questions = questions[: args.limit]

    agent = GAIAAgent(model_id=args.model)
    print(f"Using model: {agent.model_id} | Running {len(questions)} question(s)\n")

    results: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="gaia_local_") as tmp_dir:
        for idx, item in enumerate(questions, start=1):
            task_id = item.get("task_id", "")
            question = item.get("question", "")
            file_name = item.get("file_name") or ""

            print(f"=== [{idx}/{len(questions)}] {task_id} ===")
            if file_name:
                print(f"Attachment: {file_name}")
            print(f"Q: {question}")

            file_path = None
            dl_error = None
            if file_name:
                try:
                    file_path = download_task_file(
                        args.api_url, task_id, file_name, tmp_dir
                    )
                except Exception as dl_exc:
                    dl_error = f"Attachment unavailable ({dl_exc})"
                    print(f"WARNING: {dl_error}")

            start = time.time()
            if dl_error:
                answer = ""
                error = dl_error
            else:
                try:
                    answer = agent(question, file_path=file_path)
                    error = None
                except Exception as exc:
                    answer = ""
                    error = str(exc)
            elapsed = time.time() - start

            if error:
                print(f"ERROR ({elapsed:.1f}s): {error}\n")
            else:
                print(f"A ({elapsed:.1f}s): {answer}\n")

            results.append(
                {
                    "task_id": task_id,
                    "file_name": file_name,
                    "question": question,
                    "submitted_answer": answer,
                    "elapsed_sec": round(elapsed, 2),
                    "error": error,
                }
            )
            if args.save:
                Path(args.save).write_text(json.dumps(results, indent=2), encoding="utf-8")

    if args.save:
        out_path = Path(args.save)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved {len(results)} result(s) to {out_path}")

    if args.submit:
        submit_results(args.api_url, args.username, args.agent_code, results)


if __name__ == "__main__":
    main()
