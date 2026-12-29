"""Streamlit interface for the voice RAG assistant."""

from __future__ import annotations

import html
import logging

import streamlit as st

import pipeline
import voice
from ingest import IngestError, SourceIndex, extract_file, fetch_url

MAX_AUDIO_REPLIES = 10  # older replies keep their text but free their audio
BADGES = {"docs": "📄 Docs", "web": "🌐 Web", "hybrid": "🔀 Hybrid", "chat": "💬 Chat"}
AVATARS = {"user": ":material/person:", "assistant": ":material/graphic_eq:"}
INTERRUPTED = "This answer was interrupted. Please ask again."
ICONS = {"doc": "📄", "web": "🌐"}

CSS = """
<style>
#MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stDecoration"] {display: none;}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 720px; padding-top: 3rem;}
h1 {font-size: 1.5rem !important; letter-spacing: -0.02em; padding: 0 !important; text-align: center;}
.st-key-voice_out {display: none;}
.st-key-live {
  background: #fff; border: 1px solid #e7e7ee; border-radius: 20px; padding: 1.25rem 1.4rem;
}
.asked {margin: 0; color: #6b6b7b; font-size: .95rem;}
.st-key-live [data-testid="stMarkdownContainer"] p {font-size: 1.15rem; line-height: 1.55;}
.pill {
  display: inline-block; max-width: 100%; margin: 0 .35rem .35rem 0; padding: .15rem .65rem;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; vertical-align: top;
  border-radius: 999px; background: #eef0ff; color: #3730a3; font-size: .8rem; font-weight: 500;
}
</style>
"""

log = logging.getLogger("voice-rag")


def init_state() -> None:
    state = st.session_state
    state.setdefault("index", SourceIndex())
    state.setdefault("messages", [])
    state.setdefault("notices", [])
    state.setdefault("turn", 0)
    state.setdefault("widget_round", 0)  # changing a widget's key empties it


def pill(text: str) -> str:
    return f'<span class="pill" title="{html.escape(text)}">{html.escape(text)}</span>'


def safe_markdown(text: str) -> str:
    """Stop model output from rendering as LaTeX or loading remote images."""
    return text.replace("$", "\\$").replace("![", "[")


def add_source(name: str, kind: str, load) -> None:
    """Load and index one source, queueing a message for the visitor."""
    notices = st.session_state.notices
    try:
        name, pages = load()
        if st.session_state.index.add(name, kind, pages, pipeline.embed):
            notices.append(("success", f"Added {name}"))
        else:
            notices.append(("info", f"{name} is already added"))
    except IngestError as exc:
        notices.append(("error", str(exc)))
    except Exception:
        log.exception("Could not add source")
        notices.append(
            ("error", f"Something went wrong adding {name}. Please try again.")
        )


def sidebar() -> None:
    state = st.session_state
    with st.sidebar:
        st.subheader("Sources")
        files = st.file_uploader(
            "Upload PDF or TXT",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key=f"files_{state.widget_round}",
        )
        with st.form("url_form", clear_on_submit=True, border=False):
            url = st.text_input("Web page", placeholder="https://example.com/article")
            submitted = st.form_submit_button("Add URL", width="stretch")

        if files:
            with st.spinner("Reading files…"):
                for file in files:
                    add_source(
                        file.name,
                        "doc",
                        lambda f=file: (f.name, extract_file(f.name, f.getvalue())),
                    )
            state.widget_round += 1
            st.rerun()
        if submitted and url.strip():
            with st.spinner("Reading the site…"):
                add_source("that page", "web", lambda: fetch_url(url))
            st.rerun()

        for level, message in state.notices:
            getattr(st, level)(message)
        state.notices = []

        if state.index.sources:
            st.html(
                "".join(pill(f"{ICONS[k]} {name}") for k, name in state.index.sources)
            )
            if st.button(
                "Clear", width="stretch", help="Remove all sources and the chat"
            ):
                state.index = SourceIndex()
                state.messages = []
                state.widget_round += 1
                st.rerun()


def show_sources(sources: list[tuple[str, str]]) -> None:
    if sources:
        with st.expander("Sources used"):
            for n, (label, snippet) in enumerate(sources, 1):
                st.text(f"[{n}] {label}\n{snippet}")


def show_message(message: dict) -> None:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        if message["role"] == "user":
            st.text(message["text"])
            return
        if message.get("route"):
            st.html(pill(BADGES[message["route"]]))
        st.markdown(safe_markdown(message["text"]))
        show_sources(message.get("sources", []))
        if message.get("audio"):
            st.audio(message["audio"], format="audio/wav")


def past_turns() -> list[tuple[str, str]]:
    """Return completed (question, answer) pairs since the chat was last cleared."""
    messages = st.session_state.messages
    return [
        (asked["text"], pipeline.strip_citations(reply["text"]))
        for asked, reply in zip(messages[::2], messages[1::2], strict=True)
        if reply["route"] and not reply["small_talk"] and reply["text"] != INTERRUPTED
    ]


def show_exchange(asked: dict, reply: dict) -> None:
    """Show the current question and answer as captions under the orb."""
    with st.container(key="live"):
        st.html(f'<p class="asked">“{html.escape(asked["text"])}”</p>')
        st.markdown(safe_markdown(reply["text"]))
        if reply["route"] and not reply["small_talk"]:
            st.html(pill(BADGES[reply["route"]]))
        show_sources(reply["sources"])


def speak(out: voice.Reply, text: str) -> None:
    """Say one or more sentences. Captions still work if speech fails."""
    try:
        out.say(pipeline.synthesize(text))
    except Exception:
        log.exception("Could not synthesize speech")


def answer_from_sources(
    question: str, history: list, reply: dict, out: voice.Reply, body
) -> None:
    """Answer from the visitor's sources, speaking each sentence as it is written."""
    index = st.session_state.index
    if history and pipeline.is_about_chat(question):
        route, chunks = "chat", []
    else:
        vectors = pipeline.embed_query(question, index, history)
        route = pipeline.route(vectors, index)
        chunks = pipeline.retrieve(vectors, index, route)
    reply["route"] = route
    for event, text in pipeline.stream_answer(question, chunks, history):
        if event == "say":
            speak(out, text)
            continue
        body.markdown(safe_markdown(text))
        if event == "final":
            reply["text"] = text
            if text != pipeline.NOT_FOUND:
                reply["sources"] = [(c.label, c.text[:240] + "…") for c in chunks]


def respond(question: str, out: voice.Reply) -> None:
    """Reply to one spoken or typed message, with live captions."""
    state = st.session_state
    last = next(
        (m["text"] for m in state.messages[::-1] if m["role"] == "assistant"), ""
    )
    chat = pipeline.small_talk(
        question, pipeline.strip_citations(last), has_sources=len(state.index) > 0
    )
    # Saved up front: speaking again stops this run wherever it is.
    reply = {
        "role": "assistant",
        "text": INTERRUPTED,
        "route": None,
        "sources": [],
        "audio": None,
        "small_talk": bool(chat),
    }
    history = past_turns()
    state.messages += [{"role": "user", "text": question}, reply]
    ending = False
    with st.container(key="live"):
        st.html(f'<p class="asked">“{html.escape(question)}”</p>')
        # Reserved up front, so nothing from the previous answer lingers below this one.
        body, badge, used = st.empty(), st.empty(), st.empty()
        body.caption("Thinking…")
        try:
            if chat:
                reply["text"], ending = chat
                reply["route"] = "chat"
                body.markdown(safe_markdown(reply["text"]))
                speak(out, reply["text"])
            else:
                answer_from_sources(question, history, reply, out, body)
                badge.html(pill(BADGES[reply["route"]]))
        except Exception:
            log.exception("Could not answer")
            reply["text"] = "Something went wrong while answering. Please try again."
            reply["sources"] = []
            body.markdown(reply["text"])
            speak(out, reply["text"])
        with used.container():
            show_sources(reply["sources"])
    out.finish(end=ending)
    reply["audio"] = pipeline.join_wavs(out.clips)
    for old in [m for m in state.messages if m.get("audio")][:-MAX_AUDIO_REPLIES]:
        old["audio"] = None


def hear(recording: bytes, out: voice.Reply) -> str:
    """Transcribe a recording. Returns "" after telling the orb what went wrong."""
    note = "I didn't catch that. Please say it again."
    try:
        if text := pipeline.transcribe(recording):
            return text
    except ValueError as exc:
        note = str(exc)
    except Exception:
        log.exception("Could not transcribe")
    out.finish(note=note)
    return ""


def main() -> None:
    st.set_page_config(
        page_title="Voice RAG Assistant", page_icon="🎙️", layout="centered"
    )
    st.html(CSS)
    init_state()

    st.title("Voice Assistant")

    try:
        with st.spinner(
            "Waking up the models. The first start can take a few minutes…"
        ):
            pipeline.warm_up()
    except Exception:
        log.exception("Could not load models")
        st.error("The models couldn't be loaded. Please refresh in a minute.")
        st.stop()

    sidebar()
    state = st.session_state
    recording = voice.listen()
    typed = st.chat_input("Or type a message", max_chars=pipeline.MAX_QUESTION_CHARS)

    live = st.container()
    active = bool(typed or recording)
    earlier = state.messages if active else state.messages[:-2]
    if earlier:
        with st.expander(f"Earlier in this conversation ({len(earlier) // 2})"):
            for message in earlier:
                show_message(message)

    with live:
        if active:
            state.turn += 1
            out = voice.Reply(state.turn)
            question = (typed or hear(recording, out)).strip()
            if question:
                respond(question[: pipeline.MAX_QUESTION_CHARS], out)
                return
        if state.messages:
            show_exchange(*state.messages[-2:])
        elif not state.index.sources:
            st.info(
                "Add a PDF, TXT file or web page in the sidebar, then ask me about it."
            )


main()
