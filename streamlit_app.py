from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import chromadb
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import CHROMA_DIR, COLLECTION_NAME, DATA_DIR
from app.corpus import generate_corpus, save_corpus
from app.indexer import ingest_json
from app.llm import answer_question, compare_sentiment_before_after, summarize_negative_news
from app.query_intent import (
    analyze_query,
    merge_user_and_inferred_filters,
)
from app.retriever import hybrid_retrieve

st.set_page_config(page_title="Ask the Brand", page_icon=":speech_balloon:", layout="wide")
st.title("Ask the Brand - Acme Co.")

SUGGESTED_QUESTIONS = [
    "Was there contradictory reporting about Acme One overheating incidents?",
    
    "How did sentiment about the new launch change before vs after 2025-04-10?",
    "Show negative news before 2025-02-10.",
    "What changed in social sentiment after 2026-01-01?",
   
]


def _is_change_query(question: str) -> bool:
    q = question.lower()
    return "what changed" in q or "change" in q or "shift" in q or "trend" in q


def _corpus_date_range(corpus_path: Path) -> tuple[str, str] | None:
    if not corpus_path.exists():
        return None
    raw = corpus_path.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    try:
        docs = json.loads(raw)
    except json.JSONDecodeError:
        return None
    posted_dates = sorted(d["posted_at"] for d in docs if d.get("posted_at"))
    if not posted_dates:
        return None
    return posted_dates[0], posted_dates[-1]


def _answer_overlap_score(model_answer: str, reference_answer: str) -> float:
    stop = {"there", "which", "about", "after", "before", "with", "from", "that", "this", "were", "was"}
    model_tokens = {t for t in re.findall(r"[a-z0-9]+", model_answer.lower()) if len(t) > 3 and t not in stop}
    ref_tokens = {t for t in re.findall(r"[a-z0-9]+", reference_answer.lower()) if len(t) > 3 and t not in stop}
    if not ref_tokens:
        return 0.0
    overlap = len(model_tokens.intersection(ref_tokens))
    return overlap / len(ref_tokens)


def _existing_doc_ids_in_db(doc_ids: list[str]) -> set[str]:
    if not doc_ids:
        return set()
    try:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = client.get_or_create_collection(name=COLLECTION_NAME)
        # Read only metadata and collect existing doc_id values.
        snap = collection.get(include=["metadatas"])
        existing = {m["doc_id"] for m in snap.get("metadatas", []) if m and "doc_id" in m}
        return set(doc_ids).intersection(existing)
    except Exception:
        return set()


def _resp_text(item: dict) -> str:
    return (
        item.get("model_response")
        or item.get("human_response")
        or item.get("response")
        or item.get("answer")
        or ""
    )


def _resp_citations(item: dict) -> list[str]:
    cites = item.get("citation_doc_ids") or item.get("citations") or []
    return [str(c) for c in cites] if isinstance(cites, list) else []

with st.sidebar:
    st.header("Corpus")
    corpus_path = DATA_DIR / "acme_corpus.json"
    uploaded_corpus_path = DATA_DIR / "acme_corpus_uploaded.json"
    active_corpus_path = Path(st.session_state.get("active_corpus_path", str(corpus_path)))

    st.subheader("Upload Corpus")
    st.caption("Paste corpus JSON directly")
    pasted_json = st.text_area(
        "Paste corpus JSON",
        value="",
        height=140,
        placeholder='[{"id":"acme-0001","source":"news","posted_at":"2026-04-01","author":"TechDaily","body":"...","url":"https://...","sentiment":"neutral"}]',
        key="paste_corpus_json",
    )
    if st.button("Save Pasted Corpus JSON", key="save_pasted_corpus"):
        raw = pasted_json.strip()
        if not raw:
            st.error("Paste JSON content first.")
        else:
            try:
                pasted_docs = json.loads(raw)
                # Accept either one document object or a list of documents.
                if isinstance(pasted_docs, dict):
                    pasted_docs = [pasted_docs]
                if not isinstance(pasted_docs, list):
                    st.error("Pasted JSON must be a document object or a list of documents.")
                else:
                    pasted_ids = [str(d.get("id", "")).strip() for d in pasted_docs if isinstance(d, dict)]
                    already_exists = _existing_doc_ids_in_db([pid for pid in pasted_ids if pid])
                    if already_exists and len(already_exists) == len([pid for pid in pasted_ids if pid]):
                        st.warning(
                            "This doc id is already in DB metadata. Skipping save to avoid duplicate ingestion."
                        )
                        st.caption(f"Existing ids: {', '.join(sorted(already_exists))}")
                    else:
                        uploaded_corpus_path.write_text(json.dumps(pasted_docs, indent=2), encoding="utf-8")
                        st.session_state["active_corpus_path"] = str(uploaded_corpus_path)
                        active_corpus_path = uploaded_corpus_path
                        st.success(f"Pasted corpus saved -> {uploaded_corpus_path}")
                        if already_exists:
                            st.info(
                                "Some pasted doc ids already exist in DB and will be skipped during ingestion: "
                                + ", ".join(sorted(already_exists))
                            )
            except json.JSONDecodeError:
                st.error("Invalid pasted JSON. Please fix format and try again.")

    if st.button("Use Default Saved Corpus"):
        st.session_state["active_corpus_path"] = str(corpus_path)
        active_corpus_path = corpus_path
    st.caption(f"Active corpus for ingestion: `{active_corpus_path.name}`")

    n_docs = st.number_input("Docs to generate", min_value=100, max_value=5000, value=1500, step=100)
    if st.button("Generate Corpus"):
        docs = generate_corpus(n_docs=int(n_docs))
        out = corpus_path
        save_corpus(out, docs)
        st.session_state["active_corpus_path"] = str(corpus_path)
        active_corpus_path = corpus_path
        st.success(f"Generated {len(docs)} docs -> {out}")

    if st.button("Run Ingestion"):
        raw_text = active_corpus_path.read_text(encoding="utf-8").strip() if active_corpus_path.exists() else ""
        if not raw_text:
            st.error("Active corpus JSON is empty. Upload or generate corpus first.")
        else:
            try:
                docs = json.loads(raw_text)
                if not isinstance(docs, list):
                    st.error("Corpus JSON must be a list of documents. Regenerate corpus and try again.")
                else:
                    # Save raw corpus snapshot so the exact ingested source is preserved.
                    raw_snapshot_path = DATA_DIR / "acme_corpus_raw_snapshot.json"
                    raw_snapshot_path.write_text(json.dumps(docs, indent=2), encoding="utf-8")
                    stats = ingest_json(active_corpus_path)
                    st.success(f"Raw JSON saved -> {raw_snapshot_path}")
                    if stats.get("new_docs", 0) == 0 and stats.get("updated_docs", 0) == 0:
                        st.warning(
                            "No new/updated docs found. Existing documents are already embedded in ChromaDB."
                        )
                    else:
                        st.success(
                            f"Embedded only incremental changes: new={stats.get('new_docs', 0)}, "
                            f"updated={stats.get('updated_docs', 0)}, "
                            f"skipped={stats.get('skipped_docs', 0)}, "
                            f"embedded_chunks={stats.get('embedded_chunks', 0)}"
                        )
                    st.caption(f"Ingestion stats: {stats}")
            except json.JSONDecodeError:
                st.error("Corpus JSON is invalid. Regenerate corpus and try ingestion again.")

    date_range = _corpus_date_range(corpus_path)
    if date_range:
        st.caption(f"Corpus date range: {date_range[0]} to {date_range[1]}")
        st.caption("Date query examples: 'negative news before 2025-02-10', 'after 2025-04-01'")
    else:
        st.caption("Generate corpus first to show available date range.")

    st.header("Filters")
    source = st.selectbox("Source", ["all", "social", "news"])
    sentiment = st.selectbox("Sentiment", ["all", "positive", "neutral", "negative"])
    top_k = st.slider("Top K", min_value=2, max_value=20, value=6)

    st.header("Evaluation")
    run_model_eval = st.button("Model Evaluate", key="run_model_eval")

with st.form("ask_form", clear_on_submit=False):
    st.caption("Suggested questions:")
    st.code("\n".join(f"- {q}" for q in SUGGESTED_QUESTIONS))
    question = st.text_input(
        "Enter your question",
        value="Was there contradictory reporting about Acme One overheating?",
        placeholder="Type any Acme Co. question here...",
    )
    ask = st.form_submit_button("Ask")

if ask and question.strip():
    # Build optional metadata filters from sidebar controls.
    user_filters = {}
    if source != "all":
        user_filters["source"] = source
    if sentiment != "all":
        user_filters["sentiment"] = sentiment
    analysis = analyze_query(question)
    inferred_filters = analysis.get("filters", {})
    filters = merge_user_and_inferred_filters(user_filters, inferred_filters)
    mode = analysis.get("mode", "qa")
    split_date = analysis.get("comparison_date")
    if mode == "qa" and split_date and (analysis.get("is_comparison") or _is_change_query(question)):
        base_filters = {k: v for k, v in filters.items() if k not in {"start_date", "end_date", "sentiment"}}
        before_filters = {**base_filters, "end_date": split_date}
        after_filters = {**base_filters, "start_date": split_date}
        before = hybrid_retrieve(question, filters=before_filters or None, top_k=max(top_k * 2, 10))
        after = hybrid_retrieve(question, filters=after_filters or None, top_k=max(top_k * 2, 10))
        result = compare_sentiment_before_after(split_date, before, after)
        result["retrieved"] = before[:3] + after[:3]
        applied_filters = {"before": before_filters, "after": after_filters}
    elif mode == "qa" and _is_change_query(question) and (filters.get("start_date") or filters.get("end_date")):
        base_filters = {k: v for k, v in filters.items() if k not in {"start_date", "end_date", "sentiment"}}
        boundary = filters.get("start_date") or filters.get("end_date")
        before_filters = {**base_filters, "end_date": boundary}
        after_filters = {**base_filters, "start_date": boundary}
        before = hybrid_retrieve(question, filters=before_filters or None, top_k=max(top_k * 2, 10))
        after = hybrid_retrieve(question, filters=after_filters or None, top_k=max(top_k * 2, 10))
        result = compare_sentiment_before_after(boundary, before, after)
        result["retrieved"] = before[:3] + after[:3]
        applied_filters = {"before": before_filters, "after": after_filters}
    else:
        retrieved = hybrid_retrieve(question, filters=filters or None, top_k=top_k)
        applied_filters = filters
        if mode == "summarize_negative_news":
            answer = summarize_negative_news(retrieved)
            result = {"answer": answer, "citations": [r["doc_id"] for r in retrieved[:5]], "retrieved": retrieved}
        else:
            # QA mode performs grounded answer generation over retrieved evidence.
            result = answer_question(question, retrieved)
            result["retrieved"] = retrieved

    st.subheader("Answer")
    st.write(result["answer"])

    st.subheader("Citations")
    citations = result.get("citations", [])
    if citations:
        citation_rows = []
        by_doc = {}
        for item in result.get("retrieved", []):
            by_doc[item["doc_id"]] = item
        for cid in citations:
            hit = by_doc.get(cid, {})
            citation_rows.append(f"- `{cid}` | {hit.get('url', 'no-url')}")
        st.markdown("\n".join(citation_rows))
    else:
        st.write([])

    st.caption(f"Applied filters: {applied_filters if applied_filters else 'none'}")

    st.subheader("Retrieved Context")
    for item in result.get("retrieved", []):
        st.markdown(
            f"- **{item['doc_id']}** | {item['source']} | {item['posted_at']} | {item['sentiment']}  \n"
            f"  {item['chunk_text']}"
        )

if run_model_eval:
    human_path = DATA_DIR / "human_response.json"
    active_model_path = DATA_DIR / "model_res.json"
    if not human_path.exists():
        st.error(f"Missing human file: {human_path}")
    elif not active_model_path.exists():
        st.error(f"Missing model file: {active_model_path}")
        st.caption("Create `data/model_res.json` with question + model_response + citation_doc_ids.")
    else:
        try:
            human_rows = json.loads(human_path.read_text(encoding="utf-8"))
            model_rows = json.loads(active_model_path.read_text(encoding="utf-8"))
            if not isinstance(human_rows, list) or not isinstance(model_rows, list):
                st.error("Both files must contain JSON arrays.")
            else:
                by_q = {str(r.get("question", "")).strip(): r for r in model_rows if isinstance(r, dict)}
                rows = []
                quality_counts = {"good": 0, "partial": 0, "low": 0}
                answer_hit_count = 0
                retrieval_hit_count = 0
                for human in human_rows:
                    if not isinstance(human, dict):
                        continue
                    q = str(human.get("question", "")).strip()
                    model = by_q.get(q)
                    if not q or not model:
                        continue
                    h_text = _resp_text(human)
                    m_text = _resp_text(model)
                    h_cites = set(_resp_citations(human))
                    m_cites = set(_resp_citations(model))
                    overlap_score = _answer_overlap_score(m_text, h_text)
                    citation_overlap = (len(h_cites.intersection(m_cites)) / len(h_cites)) if h_cites else 0.0
                    # Human response is treated as expected response.
                    answer_hit = overlap_score >= 0.35
                    retrieval_hit = citation_overlap > 0.0
                    quality = "good" if overlap_score >= 0.35 else "partial" if overlap_score >= 0.2 else "low"
                    quality_counts[quality] += 1
                    if answer_hit:
                        answer_hit_count += 1
                    if retrieval_hit:
                        retrieval_hit_count += 1
                    rows.append(
                        {
                            "question": q,
                            "human_response": h_text,
                            "model_response": m_text,
                            "human_citations": ", ".join(sorted(h_cites)) if h_cites else "-",
                            "model_citations": ", ".join(sorted(m_cites)) if m_cites else "-",
                            "answer_overlap_score": f"{overlap_score:.2f}",
                            "citation_overlap_score": f"{citation_overlap:.2f}",
                            "answer_hit": answer_hit,
                            "retrieval_hit": retrieval_hit,
                            "retrieval_rate": f"{citation_overlap:.2f}",
                            "evaluation": quality,
                        }
                    )
                if not rows:
                    st.warning(f"No matching questions found between {human_path.name} and {active_model_path.name}.")
                else:
                    avg_answer = sum(float(r["answer_overlap_score"]) for r in rows) / len(rows)
                    avg_citation = sum(float(r["citation_overlap_score"]) for r in rows) / len(rows)
                    answer_hit_rate = answer_hit_count / len(rows)
                    retrieval_hit_rate = retrieval_hit_count / len(rows)
                    st.subheader("Model Evaluation")
                    st.caption(f"Using model file: `{active_model_path.name}`")
                    st.write(f"Compared questions: {len(rows)}")
                    st.write(f"Avg answer overlap: {avg_answer:.2f}")
                    st.write(f"Avg citation overlap: {avg_citation:.2f}")
                    st.write(f"Human-vs-model answer hit-rate: {answer_hit_rate:.2f}")
                    st.write(f"Retrieval hit-rate (citation overlap > 0): {retrieval_hit_rate:.2f}")
                    st.bar_chart(quality_counts)
                    st.markdown(
                        "**How this evaluation works:**\n"
                        "- **Question match:** join records by exact `question` text from both files.\n"
                        "- **Answer overlap score:** token-overlap ratio between model response and human response.\n"
                        "- **Answer hit-rate:** `%` of questions where answer overlap >= 0.35.\n"
                        "- **Citation overlap score:** overlap ratio between model `citation_doc_ids` and human `citation_doc_ids`.\n"
                        "- **Retrieval hit-rate:** `%` of questions where citation overlap > 0.\n"
                        "- **Quality label:** `good` (>=0.35), `partial` (>=0.20), else `low`."
                    )
                    st.dataframe(rows, use_container_width=True)
        except json.JSONDecodeError as e:
            st.error(f"Invalid JSON in human/model response file: {e}")
