"""Run RAG-E1 (chunking), RAG-E2 (embeddings), and RAG-E3 (hybrid + rerank) experiments."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from src.config import EMBEDDING_MODEL_NAME, RAG_CHUNKING_STRATEGY, RAG_RERANKER_MODEL
from src.rag.experiments import (
    RagEvalCase,
    evaluate_rag_config,
    evaluate_retrieval_modes,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "tests" / "golden_dataset.json"
PROPER_NOUN_PATH = ROOT / "tests" / "rag_proper_noun_cases.json"
RESULTS_DIR = ROOT / "results" / "rag"
SOURCE_FILE_RE = re.compile(r"(?:official_guide|travel_blog|community_forum)/[a-z0-9_]+\.md")


def load_rag_eval_cases(
    golden_path: Path = GOLDEN_PATH,
    *,
    dev_only: bool = False,
) -> list[RagEvalCase]:
    raw_cases = json.loads(golden_path.read_text(encoding="utf-8"))["cases"]
    eval_cases: list[RagEvalCase] = []
    for case in raw_cases:
        tid = case["test_id"]
        if not ("GD10" <= tid <= "GD18"):
            continue
        if dev_only and case.get("split") != "dev":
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


def load_proper_noun_cases(path: Path = PROPER_NOUN_PATH) -> list[RagEvalCase]:
    raw_cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    return [
        RagEvalCase(
            test_id=c["test_id"],
            query=c["query"],
            expected_files=tuple(c.get("expected_files", [])),
            expect_refusal=bool(c.get("expect_refusal", False)),
            city=c.get("city"),
        )
        for c in raw_cases
    ]


def _format_refusal_cell(res: dict[str, Any]) -> str:
    refusals = [c for c in res["cases"] if c.get("expect_refusal")]
    if not refusals:
        return "-"
    if res.get("mode") == "hybrid":
        scores = ", ".join(f"{c['top_score']:.4f}" for c in refusals)
        return f"N/A (RRF: {scores})"
    passed = sum(1 for c in refusals if c.get("refused_unfiltered"))
    scores = ", ".join(f"{c['top_score']:.4f}" for c in refusals)
    return f"{passed}/{len(refusals)} (top: {scores})"


def _format_markdown_table(rows: list[tuple[str, dict[str, Any]]]) -> str:
    header = (
        "| Experiment | Config | Chunks | Hit@3 | Prec@3 | MRR | "
        "Unfiltered Refusals | Avg Query (ms) |"
    )
    sep = "|---|---|---:|---:|---:|---:|---|---:|"
    lines = [header, sep]
    for exp_label, res in rows:
        lines.append(
            f"| {exp_label} | {res['name']} | {res['num_chunks']} | "
            f"{res['hit_rate_at_3']:.2f} | {res['precision_at_3']:.2f} | "
            f"{res['mrr']:.4f} | {_format_refusal_cell(res)} | "
            f"{res['avg_query_ms']:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG-E1, RAG-E2, and RAG-E3 benchmarks.")
    parser.add_argument(
        "--only-e3",
        action="store_true",
        help="Run only RAG-E3 (Dense vs. Hybrid BM25 vs. Hybrid + Rerank) without re-running E1/E2.",
    )
    parser.add_argument(
        "--dev-only",
        action="store_true",
        help="Use only the dev split of GD10-GD18 (excludes held_out GD13/GD18).",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    golden_cases = load_rag_eval_cases(dev_only=args.dev_only)
    proper_noun_cases = load_proper_noun_cases()

    summary: dict[str, Any] = {}
    if args.only_e3 and (RESULTS_DIR / "summary.json").exists():
        summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))

    e1_e2_rows: list[tuple[str, dict[str, Any]]] = []
    best_chunking = RAG_CHUNKING_STRATEGY

    if not args.only_e3:
        e1_fixed = evaluate_rag_config(
            name="fixed_300w_minilm",
            chunking="fixed_words",
            model_name=EMBEDDING_MODEL_NAME,
            cases=golden_cases,
        )
        e1_heading = evaluate_rag_config(
            name="heading_aware_minilm",
            chunking="heading_aware",
            model_name=EMBEDDING_MODEL_NAME,
            cases=golden_cases,
        )
        best_chunking = (
            "heading_aware"
            if (e1_heading["mrr"], e1_heading["hit_rate_at_3"])
            >= (e1_fixed["mrr"], e1_fixed["hit_rate_at_3"])
            else "fixed_words"
        )
        e2_minilm = e1_heading if best_chunking == "heading_aware" else e1_fixed
        e2_bge = evaluate_rag_config(
            name=f"{best_chunking}_bge_base",
            chunking=best_chunking,
            model_name="BAAI/bge-base-en-v1.5",
            cases=golden_cases,
        )
        summary["rag_e1"] = {"fixed_words": e1_fixed, "heading_aware": e1_heading, "winner": best_chunking}
        summary["rag_e2"] = {EMBEDDING_MODEL_NAME: e2_minilm, "BAAI/bge-base-en-v1.5": e2_bge}
        e1_e2_rows = [
            ("RAG-E1", e1_fixed),
            ("RAG-E1", e1_heading),
            ("RAG-E2", e2_minilm),
            ("RAG-E2", e2_bge),
        ]

    # RAG-E3: Dense vs. Hybrid (BM25 + RRF) vs. Hybrid + Cross-Encoder Rerank
    e3_golden = evaluate_retrieval_modes(
        chunking=best_chunking,
        model_name=EMBEDDING_MODEL_NAME,
        reranker_model=RAG_RERANKER_MODEL,
        cases=golden_cases,
    )
    e3_proper = evaluate_retrieval_modes(
        chunking=best_chunking,
        model_name=EMBEDDING_MODEL_NAME,
        reranker_model=RAG_RERANKER_MODEL,
        cases=proper_noun_cases,
    )
    summary["rag_e3_golden"] = e3_golden
    summary["rag_e3_proper_nouns"] = e3_proper

    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    sections: list[str] = []
    if e1_e2_rows:
        sections.append("## RAG-E1 (Chunking) & RAG-E2 (Embeddings)\n\n" + _format_markdown_table(e1_e2_rows))

    e3_golden_rows = [("RAG-E3 (Golden)", e3_golden[m]) for m in ("dense", "hybrid", "hybrid_rerank")]
    e3_proper_rows = [("RAG-E3 (Proper Nouns)", e3_proper[m]) for m in ("dense", "hybrid", "hybrid_rerank")]

    sections.append(
        "## RAG-E3: Retrieval Mode Comparison (Golden RAG Cases)\n\n"
        + _format_markdown_table(e3_golden_rows)
    )
    sections.append(
        "## RAG-E3: Multi-City Proper-Noun & Refusal Benchmark (Rome, Paris, London)\n\n"
        + _format_markdown_table(e3_proper_rows)
    )

    md = "# RAG Experiments Comparison\n\n" + "\n\n".join(sections) + "\n"
    (RESULTS_DIR / "comparison.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
