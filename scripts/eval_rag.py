"""Run RAG-E1 (chunking) and RAG-E2 (embeddings) experiments on GD10-GD18."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.rag.experiments import RagEvalCase, evaluate_rag_config

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "tests" / "golden_dataset.json"
RESULTS_DIR = ROOT / "results" / "rag"
SOURCE_FILE_RE = re.compile(r"(?:official_guide|travel_blog|community_forum)/[a-z0-9_]+\.md")


def load_rag_eval_cases(golden_path: Path = GOLDEN_PATH) -> list[RagEvalCase]:
    raw_cases = json.loads(golden_path.read_text(encoding="utf-8"))["cases"]
    eval_cases: list[RagEvalCase] = []
    for case in raw_cases:
        tid = case["test_id"]
        if not ("GD10" <= tid <= "GD18"):
            continue
        notes = (case.get("context") or {}).get("notes", "")
        expected = tuple(dict.fromkeys(SOURCE_FILE_RE.findall(notes)))
        eval_cases.append(
            RagEvalCase(
                test_id=tid,
                query=case["user_request"],
                expected_files=expected,
                expect_refusal=(tid == "GD18" or not expected),
            )
        )
    return eval_cases


def _format_markdown_table(rows: list[dict]) -> str:
    header = "| Experiment | Config | Chunks | Hit Rate@3 | MRR | GD18 Unfiltered Refusal (Top Score) | Index (s) | Avg Query (ms) |"
    sep = "|---|---|---:|---:|---:|---|---:|---:|"
    lines = [header, sep]
    for exp_label, res in rows:
        gd18 = next((c for c in res["cases"] if c["test_id"] == "GD18"), None)
        gd18_str = (
            f"{'Yes' if gd18['refused_unfiltered'] else 'No'} ({gd18['top_score']:.4f})"
            if gd18
            else "-"
        )
        lines.append(
            f"| {exp_label} | {res['name']} | {res['num_chunks']} | "
            f"{res['hit_rate_at_3']:.2f} | {res['mrr']:.4f} | {gd18_str} | "
            f"{res['index_seconds']:.2f} | {res['avg_query_ms']:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    cases = load_rag_eval_cases()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # RAG-E1: Chunking comparison with all-MiniLM-L6-v2
    e1_fixed = evaluate_rag_config(
        name="fixed_300w_minilm",
        chunking="fixed_words",
        model_name="all-MiniLM-L6-v2",
        cases=cases,
    )
    e1_heading = evaluate_rag_config(
        name="heading_aware_minilm",
        chunking="heading_aware",
        model_name="all-MiniLM-L6-v2",
        cases=cases,
    )

    best_chunking = (
        "heading_aware"
        if (e1_heading["mrr"], e1_heading["hit_rate_at_3"]) >= (e1_fixed["mrr"], e1_fixed["hit_rate_at_3"])
        else "fixed_words"
    )

    # RAG-E2: Embedding comparison using winning chunking from E1
    e2_minilm = e1_heading if best_chunking == "heading_aware" else e1_fixed
    e2_bge = evaluate_rag_config(
        name=f"{best_chunking}_bge_base",
        chunking=best_chunking,
        model_name="BAAI/bge-base-en-v1.5",
        cases=cases,
    )

    summary = {
        "rag_e1": {"fixed_words": e1_fixed, "heading_aware": e1_heading, "winner": best_chunking},
        "rag_e2": {"all-MiniLM-L6-v2": e2_minilm, "BAAI/bge-base-en-v1.5": e2_bge},
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = (
        "# RAG-E1 & RAG-E2 Comparison\n\n"
        + _format_markdown_table([
            ("RAG-E1", e1_fixed),
            ("RAG-E1", e1_heading),
            ("RAG-E2", e2_minilm),
            ("RAG-E2", e2_bge),
        ])
        + "\n"
    )
    (RESULTS_DIR / "comparison.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
