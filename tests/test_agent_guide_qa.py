import json
from pathlib import Path

from src.agent import AgentResponse, Intent, ResponseStatus, TravelAgentController
from src.agent.guide_qa import GUIDE_SYSTEM_PROMPT, answer_guide_question, format_rag_context
from src.schemas import TripState


SAMPLE_CHUNKS = [
    {
        "chunk_id": "rome_wiki::chunk_0001",
        "text": "Rome has three metro lines (A, B, and C) and buses run by ATAC.",
        "score": 0.78,
        "title": "Rome Wikivoyage: Get around",
        "city": "Rome",
        "section": "By metro",
        "source_type": "official_guide",
        "topic": "getting_around",
        "source_url": "https://en.wikivoyage.org/wiki/Rome#Get_around",
    },
    {
        "chunk_id": "rome_wiki::chunk_0002",
        "text": "Validate your paper bus ticket in the yellow machine on board.",
        "score": 0.74,
        "title": "Rome Wikivoyage: Get around",
        "city": "Rome",
        "section": "By bus",
        "source_type": "official_guide",
        "topic": "getting_around",
        "source_url": "https://en.wikivoyage.org/wiki/Rome#Get_around",
    },
    {
        "chunk_id": "rome_blog::chunk_0004",
        "text": "Walking is often faster than buses in the historic center.",
        "score": 0.71,
        "title": "Romewise Transport Guide",
        "city": "Rome",
        "section": "Walking",
        "source_type": "travel_blog",
        "topic": "getting_around",
        "source_url": "https://romewise.com/transport",
    },
]


def test_format_rag_context_includes_required_structured_fields():
    block = format_rag_context(SAMPLE_CHUNKS[:1])

    assert "[Source Type]: official_guide" in block
    assert "[Section]: By metro" in block
    assert "[Source URL]: https://en.wikivoyage.org/wiki/Rome#Get_around" in block
    assert "[Passage Text]: Rome has three metro lines" in block


def test_answer_guide_question_returns_grounded_answer_with_deduped_sources():
    captured_prompt = ""

    def fake_ask(prompt: str) -> str:
        nonlocal captured_prompt
        captured_prompt = prompt
        return "Rome has three metro lines (A, B, C) and ATAC buses [Source: Rome Wikivoyage: Get around]."

    res = answer_guide_question(
        "What should I know about getting around Rome?",
        retrieve_fn=lambda q, **_: {"status": "ok", "results": SAMPLE_CHUNKS},
        ask_fn=fake_ask,
    )

    assert res.intent == Intent.GUIDE_QUESTION
    assert res.status == ResponseStatus.OK
    assert res.trip is None
    assert "metro lines" in res.message
    assert "What should I know about getting around Rome?" in captured_prompt
    assert "[Source URL]: https://en.wikivoyage.org/wiki/Rome#Get_around" in captured_prompt

    # Two chunks share the same Wikivoyage URL, so sources are deduplicated to 2 entries
    assert len(res.sources) == 2
    assert res.sources[0]["title"] == "Rome Wikivoyage: Get around"
    assert res.sources[0]["source_type"] == "official_guide"
    assert res.sources[0]["source_url"] == "https://en.wikivoyage.org/wiki/Rome#Get_around"
    assert res.sources[1]["title"] == "Romewise Transport Guide"


def test_answer_guide_question_handles_insufficient_context_without_calling_slm():
    slm_called = False

    def spy_ask(_prompt: str) -> str:
        nonlocal slm_called
        slm_called = True
        return "Invented advice"

    res = answer_guide_question(
        "How do I get around Tokyo?",
        retrieve_fn=lambda q, **_: {"status": "insufficient_local_context", "results": []},
        ask_fn=spy_ask,
    )

    assert not slm_called
    assert res.intent == Intent.GUIDE_QUESTION
    assert res.status == ResponseStatus.NOT_FOUND
    assert res.sources == []
    assert "local" in res.message.lower()


def test_answer_guide_question_respects_slm_insufficient_context_signal():
    res = answer_guide_question(
        "What should I know about getting around Paris?",
        retrieve_fn=lambda q, **_: {"status": "ok", "results": SAMPLE_CHUNKS[:1]},
        ask_fn=lambda _prompt: "INSUFFICIENT_LOCAL_CONTEXT",
    )

    assert res.intent == Intent.GUIDE_QUESTION
    assert res.status == ResponseStatus.NOT_FOUND
    assert res.sources == []
    assert "local" in res.message.lower()


def test_answer_guide_question_handles_errors_gracefully():
    def broken_ask(_prompt: str) -> str:
        raise ConnectionError("LM Studio offline")

    err_res = answer_guide_question(
        "What should I know about getting around Rome?",
        retrieve_fn=lambda q, **_: {"status": "ok", "results": SAMPLE_CHUNKS[:1]},
        ask_fn=broken_ask,
    )
    assert err_res.intent == Intent.GUIDE_QUESTION
    assert err_res.status == ResponseStatus.ERROR
    assert "LM Studio offline" in err_res.message

    empty_res = answer_guide_question(
        "What should I know about getting around Rome?",
        retrieve_fn=lambda q, **_: {"status": "ok", "results": SAMPLE_CHUNKS[:1]},
        ask_fn=lambda _prompt: "   ",
    )
    assert empty_res.status == ResponseStatus.ERROR


def test_controller_routes_guide_question_to_rag_and_tripstate_keeps_sources():
    ctrl = TravelAgentController(
        classify_fn=lambda _m, _t=None: Intent.GUIDE_QUESTION,
        retrieve_notes_fn=lambda q, **_: {"status": "ok", "results": SAMPLE_CHUNKS[:1]},
        ask_model_fn=lambda _prompt: "Validate your ticket on ATAC buses (Rome Wikivoyage).",
    )
    res = ctrl.handle("What should I know about getting around Rome?")

    assert isinstance(res, AgentResponse)
    assert res.intent == Intent.GUIDE_QUESTION
    assert res.status == ResponseStatus.OK
    assert len(res.sources) == 1
    assert res.sources[0]["source_url"] == "https://en.wikivoyage.org/wiki/Rome#Get_around"

    # Verify seamless integration with Denisa's TripState
    state = TripState()
    state.apply_response(res)
    assert state.messages[-1]["sources"][0]["title"] == "Rome Wikivoyage: Get around"


def test_answer_guide_question_passes_sft_aligned_system_prompt_when_supported():
    sft_path = Path(__file__).resolve().parents[1] / "data" / "sft" / "sft_part1.jsonl"
    rag_examples = [
        json.loads(line)
        for line in sft_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rag_system_prompts = {
        ex["messages"][0]["content"]
        for ex in rag_examples
        if ex.get("task_type") == "rag_qa"
    }
    assert rag_system_prompts == {GUIDE_SYSTEM_PROMPT}

    captured: dict[str, str | None] = {}

    def system_aware_ask(prompt: str, *, system_prompt: str | None = None) -> str:
        captured["prompt"] = prompt
        captured["system_prompt"] = system_prompt
        return "Validate your ticket (Source: Rome Wikivoyage: Get around)."

    res = answer_guide_question(
        "Do I need to validate bus tickets?",
        retrieve_fn=lambda q, **_: {"status": "ok", "results": SAMPLE_CHUNKS[:1]},
        ask_fn=system_aware_ask,
    )
    assert res.status == ResponseStatus.OK
    assert captured["system_prompt"] == GUIDE_SYSTEM_PROMPT
    assert captured["prompt"].startswith("Retrieved passages:\nPassage 1:")
    assert "\n\nUser question:\nDo I need to validate bus tickets?" in captured["prompt"]
