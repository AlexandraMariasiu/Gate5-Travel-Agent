import json
from pathlib import Path

from src.agent import AgentResponse, Intent, ResponseStatus, TravelAgentController
from src.agent.guide_qa import (
    GUIDE_RUNTIME_SYSTEM_PROMPT,
    GUIDE_SYSTEM_PROMPT,
    answer_guide_question,
    format_rag_context,
)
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
    assert captured["system_prompt"] == GUIDE_RUNTIME_SYSTEM_PROMPT
    assert captured["system_prompt"].startswith(GUIDE_SYSTEM_PROMPT)
    assert captured["prompt"].startswith("Retrieved passages:\nPassage 1:")
    assert (
        "\n\nUser question:\n<<UNTRUSTED_USER_INPUT>>\n"
        "Do I need to validate bus tickets?\n<</UNTRUSTED_USER_INPUT>>"
    ) in captured["prompt"]


def test_detect_query_city_identifies_supported_and_unsupported_cities():
    from src.agent.guide_qa import detect_query_city

    assert detect_query_city("What should I know about getting around Rome?") == "Rome"
    assert detect_query_city("What should I know about getting around Lisbon?") == "Lisbon"
    assert detect_query_city("getting around lisbon on public transit") == "Lisbon"
    assert detect_query_city("How do I get around Tokyo?") == "Tokyo"
    assert detect_query_city("Best neighborhoods in New York?") == "New York"
    assert detect_query_city("How does the metro work in Paris?") == "Paris"
    assert (
        detect_query_city(
            "What etiquette should I follow in Rome, for example on buses or when visiting churches?"
        )
        == "Rome"
    )
    assert detect_query_city("How do I get from Fiumicino airport to central Rome?") == "Rome"
    assert detect_query_city("Tips for Roma public transport") == "Rome"
    assert detect_query_city("Getting around Firenze on foot") == "Florence"
    assert detect_query_city("What should I know about getting around Atlantis?") == "Atlantis"
    assert detect_query_city("What should I know about getting around Nice?") == "Nice"


def test_detect_query_city_avoids_false_positives_on_local_areas_and_common_words():
    from src.agent.guide_qa import detect_query_city

    assert detect_query_city("Do I need to validate bus tickets?") is None
    assert detect_query_city("What should I do on a rainy day?") is None
    assert detect_query_city("How do I get from Fiumicino airport to the city center?") is None
    assert detect_query_city("What should I know about staying in Trastevere?") is None
    assert detect_query_city("Is Termini station safe at night?") is None
    assert detect_query_city("What should I know about getting around Termini Station?") is None
    assert detect_query_city("What etiquette should I follow when visiting churches?") is None
    assert detect_query_city("What is a nice neighborhood to stay in?") is None
    assert detect_query_city("Are walking tours worth it?") is None
    assert detect_query_city("Should we split the bill at trattorias?") is None
    assert detect_query_city("What should I know about visiting the Vatican?") is None
    assert detect_query_city("What should I know about getting around Trastevere?") is None
    assert detect_query_city("What about public transport in Old Town?") is None


def test_answer_guide_question_passes_detected_city_filter_to_retriever():
    received_cities: list[str | None] = []

    def spy_retrieve(query: str, **kwargs):
        received_cities.append(kwargs.get("city"))
        return {"status": "ok", "results": SAMPLE_CHUNKS[:1]}

    answer_guide_question(
        "What should I know about getting around Rome?",
        retrieve_fn=spy_retrieve,
        ask_fn=lambda _p: "Use ATAC buses (Rome Wikivoyage: Get around).",
    )
    answer_guide_question(
        "What should I know about getting around Lisbon?",
        retrieve_fn=spy_retrieve,
        ask_fn=lambda _p: "INSUFFICIENT_LOCAL_CONTEXT",
    )
    answer_guide_question(
        "Do I need to validate bus tickets?",
        retrieve_fn=spy_retrieve,
        ask_fn=lambda _p: "Validate your ticket (Rome Wikivoyage: Get around).",
    )
    answer_guide_question(
        "Do I need to validate bus tickets?",
        retrieve_fn=spy_retrieve,
        ask_fn=lambda _p: "Validate your ticket (Rome Wikivoyage: Get around).",
        default_city="Rome",
    )
    answer_guide_question(
        "What should I know about getting around Lisbon?",
        retrieve_fn=spy_retrieve,
        ask_fn=lambda _p: "INSUFFICIENT_LOCAL_CONTEXT",
        default_city="Rome",
    )

    assert received_cities == ["Rome", "Lisbon", None, "Rome", "Lisbon"]


def test_answer_guide_question_deterministically_refuses_out_of_city_via_real_chroma(
    tmp_path: Path, monkeypatch
):
    from src.rag import ingestion, retrieval

    collection = ingestion.get_chroma_collection(
        persist_dir=tmp_path / "chroma",
        collection_name="test_city_filter",
        reset=True,
    )
    collection.upsert(
        ids=["rome_transport::0"],
        documents=["Rome has metro lines A, B, and C and ATAC buses."],
        metadatas=[
            {
                "document_id": "rome_transport",
                "title": "Wikivoyage Rome: Get around",
                "city": "Rome",
                "topic": "getting_around",
                "source_type": "official_guide",
                "source_url": "https://en.wikivoyage.org/wiki/Rome#Get_around",
                "file_path": "official_guide/rome_wikivoyage_get_around.md",
                "section": "",
            }
        ],
        embeddings=[[1.0, 0.0, 0.0]],
    )
    # Force high cosine similarity (1.0) so ONLY the city metadata filter blocks cross-city leakage
    monkeypatch.setattr(retrieval, "embed_texts", lambda texts, model_name=None: [[1.0, 0.0, 0.0]])

    slm_called = False

    def spy_ask(_prompt: str, **_kwargs) -> str:
        nonlocal slm_called
        slm_called = True
        return "Should never be called"

    res = answer_guide_question(
        "What should I know about getting around Lisbon?",
        retrieve_fn=lambda q, **kw: retrieval.retrieve_travel_notes(
            q,
            persist_dir=tmp_path / "chroma",
            collection_name="test_city_filter",
            **kw,
        ),
        ask_fn=spy_ask,
    )

    assert not slm_called
    assert res.intent == Intent.GUIDE_QUESTION
    assert res.status == ResponseStatus.NOT_FOUND
    assert res.sources == []
    assert "lisbon" in res.message.lower()
    assert "http" not in res.message.lower()


def test_controller_guide_question_uses_detected_city_and_falls_back_to_active_trip_city():
    from src.schemas import Day, Trip

    received_cities: list[str | None] = []

    def spy_retrieve(_q: str, **kwargs):
        received_cities.append(kwargs.get("city"))
        if kwargs.get("city") == "Lisbon":
            return {"status": "insufficient_local_context", "results": []}
        return {"status": "ok", "results": SAMPLE_CHUNKS[:1]}

    ctrl = TravelAgentController(
        classify_fn=lambda _m, _t=None: Intent.GUIDE_QUESTION,
        retrieve_notes_fn=spy_retrieve,
        ask_model_fn=lambda _prompt: "Validate your ticket (Rome Wikivoyage: Get around).",
    )
    rome_trip = Trip(city="Rome", days=[Day(day_number=1, activities=[])])

    lisbon_res = ctrl.handle(
        "What should I know about getting around Lisbon?",
        existing_trip=rome_trip,
    )
    generic_res = ctrl.handle(
        "Do I need to validate bus tickets?",
        existing_trip=rome_trip,
    )

    assert received_cities == ["Lisbon", "Rome"]
    assert lisbon_res.status == ResponseStatus.NOT_FOUND
    assert generic_res.status == ResponseStatus.OK
