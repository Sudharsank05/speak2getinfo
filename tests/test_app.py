import io
import socket
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import requests
import streamlit as st
from conftest import fake_embed
from pypdf import PdfWriter
from streamlit.testing.v1 import AppTest

import ingest
import pipeline
import voice
from ingest import IngestError, SourceIndex

APP = str(Path(__file__).parents[1] / "app.py")
PUBLIC_IP = "93.184.215.14"


# --- Files and chunking ---


def pdf_bytes(password=None):
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    if password:
        writer.encrypt(password)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_txt_extraction_handles_bom_and_legacy_encoding():
    assert ingest.extract_file("a.txt", b"\xef\xbb\xbfhello") == [(None, "hello")]
    assert ingest.extract_file("a.TXT", "café".encode("cp1252")) == [(None, "café")]


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("a.txt", b"", "empty"),
        ("a.txt", b"  \n", "no text"),
        ("a.docx", b"x", "not a PDF or TXT"),
        ("a.pdf", b"not a pdf", "could not be read"),
        ("a.pdf", pdf_bytes(), "looks like a scan"),
        ("a.pdf", pdf_bytes("secret"), "password-protected"),
        ("a.txt", b"x" * (ingest.MAX_FILE_BYTES + 1), "larger than 10 MB"),
    ],
)
def test_bad_files_get_a_specific_message(name, data, message):
    with pytest.raises(IngestError, match=message):
        ingest.extract_file(name, data)


def test_chunks_overlap_and_cover_everything():
    words = [f"w{i}" for i in range(400)]
    chunks = [c.split() for c in ingest.chunk_text(" ".join(words))]
    assert chunks[0][-ingest.CHUNK_OVERLAP :] == chunks[1][: ingest.CHUNK_OVERLAP]
    assert set(words) == {w for c in chunks for w in c}
    assert max(map(len, chunks)) == ingest.CHUNK_WORDS
    assert ingest.chunk_text("  ") == []


# --- Web pages ---


@pytest.fixture
def web(monkeypatch):
    """Serve canned responses by URL; every host resolves to a public address."""
    pages = {}

    def getaddrinfo(host, port, **_):
        ip = host if host.replace(".", "").isdigit() else PUBLIC_IP
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    def get(self, url, **_):
        result = pages[url]
        if isinstance(result, Exception):
            raise result
        status, headers, body = result
        resp = requests.Response()
        resp.status_code, resp.raw = status, io.BytesIO(body)
        resp.headers.update(headers)
        return resp

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(requests.Session, "get", get)
    return pages


HTML = {"content-type": "text/html"}
ARTICLE = (
    b"<html><body><article><p>"
    + b"Vector search finds similar text. " * 20
    + b"</p></article>"
)


def test_fetch_follows_redirects_and_names_the_source(web):
    web["https://example.com"] = (
        301,
        {"location": "https://www.example.com/post/"},
        b"",
    )
    web["https://www.example.com/post/"] = (200, HTML, ARTICLE)
    name, pages = ingest.fetch_url("example.com")
    assert name == "example.com/post"
    assert len(pages) == 1  # an article is read alone, without crawling the site
    assert "Vector search" in pages[0][1]


def page(text):
    return (200, HTML, f"<article><p>{text}</p></article>".encode())


def test_homepage_also_reads_the_sites_main_pages(web):
    base = "https://shop.com"
    sitemap = "".join(
        f"<url><loc>https://www.shop.com/{p}</loc><priority>{w}</priority></url>"
        for p, w in [
            ("contact", 0.5),
            ("aws-course", 0.9),
            ("private/x", 0.9),
            ("brochure.pdf", 1),
        ]
    )
    web[base] = (
        200,
        HTML,
        ARTICLE + b'<a href="/python-course#top">x</a><a href="//evil.com">y</a>',
    )
    web[f"{base}/robots.txt"] = (
        200,
        {"content-type": "text/plain"},
        b"User-agent: *\nDisallow: /private/",
    )
    web[f"{base}/sitemap.xml"] = (
        200,
        {"content-type": "application/xml"},
        f"<urlset>{sitemap}</urlset>".encode(),
    )
    web["https://www.shop.com/aws-course"] = page("Learn EC2 and S3 in the cloud. " * 8)
    web["https://www.shop.com/contact"] = (500, HTML, b"")  # skipped, not fatal
    web[f"{base}/python-course"] = page("Learn Python from the very start. " * 8)
    name, pages = ingest.fetch_url(base)
    by_name = dict(pages)
    assert name == "shop.com"
    assert set(by_name) == {
        None,
        "shop.com (page list)",
        "shop.com/aws-course",
        "shop.com/python-course",
    }
    assert "Aws Course; Python Course." in by_name["shop.com (page list)"]


def test_homepage_without_sitemap_or_links_still_works(web):
    web["https://example.com"] = (200, HTML, ARTICLE)
    for path in ("robots.txt", "sitemap.xml"):
        web[f"https://example.com/{path}"] = (404, HTML, b"")
    assert len(ingest.fetch_url("https://example.com")[1]) == 1


def test_beautifulsoup_fallback(monkeypatch):
    monkeypatch.setattr(ingest.trafilatura, "extract", lambda *a, **k: None)
    text = ingest.html_to_text(
        b"<nav>menu</nav><script>x()</script><div>Body text</div>"
    )
    assert text == "Body text"


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ((403, HTML, b""), "blocks automated access"),
        ((429, HTML, b""), "blocks automated access"),
        ((500, HTML, b""), "returned an error"),
        ((200, {"content-type": "image/png"}, b"x"), "isn't a web page"),
        ((200, HTML, b"<div id=root></div>"), "may need JavaScript"),
        ((200, HTML, b"x" * (ingest.MAX_PAGE_BYTES + 1)), "too large"),
        ((302, {"location": "https://example.com/a"}, b""), "redirects too many"),
        ((302, {"location": "http://127.0.0.1/admin"}, b""), "Private and internal"),
        (requests.Timeout(), "too long"),
        (requests.ConnectionError(), "Couldn't connect"),
    ],
)
def test_bad_pages_get_a_specific_message(web, response, message):
    web["https://example.com/a"] = response
    with pytest.raises(IngestError, match=message):
        ingest.fetch_url("https://example.com/a")


@pytest.mark.parametrize(
    "ip", ["127.0.0.1", "10.0.0.5", "169.254.169.254", "192.168.1.1"]
)
def test_private_addresses_are_rejected(web, ip):
    with pytest.raises(IngestError, match="Private and internal"):
        ingest.fetch_url(f"http://{ip}/")


@pytest.mark.parametrize(
    "url", ["ftp://example.com", "file:///etc/passwd", "http://", "http://[x"]
)
def test_non_web_addresses_are_rejected(web, url):
    with pytest.raises(IngestError):
        ingest.fetch_url(url)


# --- Index ---


def test_index_searches_one_kind_and_skips_duplicates(index):
    vector = fake_embed(["FAISS vector library"])[0]
    assert {c.kind for _, c in index.search(vector, "web", 4)} == {"web"}
    assert {c.kind for _, c in index.search(vector, "doc", 4)} == {"doc"}
    assert not index.add(
        "copy", "web", [(None, "FAISS is a vector library.")], fake_embed
    )
    assert len(index.sources) == 2


def test_index_enforces_the_size_cap(monkeypatch):
    monkeypatch.setattr(ingest, "MAX_CHUNKS", 1)
    with pytest.raises(IngestError, match="too long"):
        SourceIndex().add("big.txt", "doc", [(None, "word " * 400)], fake_embed)


# --- Routing, retrieval and answering ---


def test_one_kind_of_source_needs_no_comparison():
    idx = SourceIndex()
    idx.add("a.txt", "doc", [(None, "hello")], fake_embed)
    assert pipeline.route(pipeline.embed_query("unrelated", idx, []), idx) == "docs"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Priya built search systems", "docs"),
        ("FAISS vector library", "web"),
        ("Priya FAISS", "hybrid"),
        ("zebra migration", "hybrid"),
    ],
)
def test_router_compares_both_sides(index, question, expected):
    assert pipeline.route(pipeline.embed_query(question, index, []), index) == expected


def test_retrieval_respects_route_and_relevance(index):
    vector = pipeline.embed_query("Which vector library is FAISS?", index, [])
    assert [c.kind for c in pipeline.retrieve(vector, index, "web")] == ["web"]
    unrelated = pipeline.embed_query("zebra migration", index, [])
    assert pipeline.retrieve(unrelated, index, "hybrid") == []


def test_no_passages_means_no_llm_call():
    assert list(pipeline.generate("q", [])) == [pipeline.NOT_FOUND]


def test_prompt_numbers_passages_and_bounds_their_length(monkeypatch, index):
    class FakeLLM:
        def tokenize(self, data, add_bos):
            return data.split()

        def detokenize(self, tokens):
            return b" ".join(tokens)

        def create_chat_completion(self, messages, **_):
            self.prompt = messages[-1]["content"]
            yield {"choices": [{"delta": {"role": "assistant"}}]}
            yield {"choices": [{"delta": {"content": "Yes [1]."}}]}

    llm = FakeLLM()
    monkeypatch.setattr(pipeline, "load_llm", lambda: llm)
    chunk = ingest.Chunk("word " * 5000, "cv.pdf", "doc", 3)
    assert "".join(pipeline.generate("Why?", [chunk])) == "Yes [1]."
    assert "[1] (cv.pdf, p. 3)" in llm.prompt
    assert llm.prompt.count("word") == pipeline.MAX_PASSAGE_TOKENS


def test_citations_match_sentences_to_passages(index):
    chunks = [index.chunks["doc"][0], index.chunks["web"][0]]
    text = "Priya built search systems. FAISS is a vector library [1]. This was cut o"
    expected = "Priya built search systems [1]. FAISS is a vector library [2]."
    assert pipeline.add_citations(text, chunks) == expected
    assert pipeline.add_citations("Priya built", chunks) == "Priya built [1]."
    assert pipeline.add_citations(pipeline.NOT_FOUND, chunks) == pipeline.NOT_FOUND
    assert pipeline.add_citations(" ", chunks) == pipeline.NOT_FOUND


def test_made_up_and_missing_answers_become_not_found(index):
    chunks = [index.chunks["doc"][0]]
    for text in ("The capital is Lima.", "The passages do not contain the answer."):
        assert pipeline.add_citations(text, chunks) == pipeline.NOT_FOUND


def test_sentences_are_not_split_after_abbreviations():
    text = "Xplore IT Corp. offers AWS. Dr. Rao teaches it."
    assert pipeline.split_sentences(text) == [
        "Xplore IT Corp. offers AWS.",
        "Dr. Rao teaches it.",
    ]


def test_follow_up_is_searched_in_context(index):
    alone = pipeline.embed_query("Tell me more", index, [])
    assert pipeline.retrieve(alone, index, "hybrid") == []
    history = [("What is the FAISS vector library?", "")]
    in_context = pipeline.embed_query("Tell me more", index, history)
    assert [c.kind for c in pipeline.retrieve(in_context, index, "hybrid")] == ["web"]


def test_new_topic_is_not_pulled_back_to_the_last_one(index):
    history = [("Priya built search systems", "Priya built search systems in Python.")]
    vectors = pipeline.embed_query("FAISS vector library", index, history)
    assert pipeline.route(vectors, index) == "web"


def test_history_keeps_first_recent_and_related_turns():
    turns = [(f"question{i} topic{i}", "a") for i in range(10)]
    picked = pipeline.pick_history(turns, "more on topic4")
    assert picked == [turns[i] for i in (0, 4, 7, 8, 9)]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What was the first question I asked?", True),
        ("What did we talk about?", True),
        ("Which course should I take first?", False),
    ],
)
def test_questions_about_the_chat(question, expected):
    assert pipeline.is_about_chat(question) is expected


# --- Speech ---


def test_tiny_recording_is_treated_as_silence():
    assert pipeline.transcribe(b"") == ""


@pytest.mark.parametrize(
    ("segments", "expected"),
    [([], ""), ([" . "], ""), ([" Who is", " Priya?"], "Who is Priya?")],
)
def test_transcript_cleanup(monkeypatch, segments, expected):
    result = ([SimpleNamespace(text=t) for t in segments], SimpleNamespace(duration=2))
    asr = SimpleNamespace(transcribe=lambda *a, **k: result)
    monkeypatch.setattr(pipeline, "load_asr", lambda: asr)
    assert pipeline.transcribe(b"x" * 2000) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("She led **7** teams [1][2].", "She led seven teams."),
        ("Up 98% in 1998.", "Up ninety-eight percent in nineteen ninety-eight."),
        ("It cost $1,200.", "It cost one thousand, two hundred dollars."),
        ("Scored 9.5 & rising", "Scored nine point five and rising"),
    ],
)
def test_speakable(text, expected):
    assert pipeline.speakable(text) == expected


def test_tts_tokens_put_blanks_between_known_characters():
    assert pipeline.tts_tokens("Hi!", {"h": 6, "i": 18}) == [0, 6, 0, 18, 0]


def test_synthesize_returns_wav(monkeypatch):
    session = SimpleNamespace(run=lambda *_: [np.zeros((1, 1600), dtype="float32")])
    monkeypatch.setattr(pipeline, "load_tts", lambda: (session, {"o": 22, "n": 29}))
    with wave.open(io.BytesIO(pipeline.synthesize("One. Two."))) as wav:
        assert wav.getframerate() == pipeline.SAMPLE_RATE
        assert wav.getnframes() == 2 * (1600 + 4000)
    assert pipeline.synthesize("[1]") is None


def test_speech_starts_before_the_answer_is_finished(monkeypatch, index):
    pieces = ["Priya built ", "search systems. She", " used Python", "."]
    monkeypatch.setattr(pipeline, "generate", lambda *_: iter(pieces))
    events = list(pipeline.stream_answer("q", index.chunks["doc"], []))
    kinds = [kind for kind, _ in events]
    assert events[kinds.index("say")] == ("say", "Priya built search systems.")
    assert kinds.index("say") < kinds.index("final")
    assert events[-1] == ("say", "She used Python.")


def test_made_up_answer_is_never_spoken(monkeypatch, index):
    monkeypatch.setattr(
        pipeline, "generate", lambda *_: iter(["The capital is Lima. ", "It is big."])
    )
    events = list(pipeline.stream_answer("q", index.chunks["doc"], []))
    assert [text for kind, text in events if kind == "say"] == [pipeline.NOT_FOUND]


@pytest.mark.parametrize(
    ("text", "reply", "ends"),
    [
        ("Hello there!", "Hello! What", False),
        ("Thank you so much.", "You're welcome", False),
        ("Okay, thank you, goodbye.", "Goodbye", True),
        ("That’s all.", "Goodbye", True),
        ("Can you repeat that, please?", "Last answer.", False),
        ("Who are you?", "I'm your voice assistant", False),
    ],
)
def test_small_talk(text, reply, ends):
    said, ending = pipeline.small_talk(text, "Last answer.", has_sources=True)
    assert said.startswith(reply)
    assert ending is ends


def test_real_questions_are_not_small_talk():
    for text in ("How do I stop a Kafka consumer?", "Hello, who created Redis?"):
        assert pipeline.small_talk(text, "", has_sources=True) is None
    assert "any sources yet" in pipeline.small_talk("Who created Redis?", "", False)[0]


def test_join_wavs():
    def clip(frames):
        out = io.BytesIO()
        with wave.open(out, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(b"\0\0" * frames)
        return out.getvalue()

    with wave.open(io.BytesIO(pipeline.join_wavs([clip(100), clip(50)]))) as wav:
        assert wav.getnframes() == 150
    assert pipeline.join_wavs([]) is None


# --- Interface ---


@pytest.fixture
def recordings():
    """Recordings the orb will deliver, one per run."""
    return []


@pytest.fixture
def app(monkeypatch, recordings):
    monkeypatch.setattr(pipeline, "warm_up", lambda: None)
    monkeypatch.setattr(
        pipeline,
        "generate",
        lambda q, c, h: iter(["Priya ", "earns $5 search systems."]),
    )
    monkeypatch.setattr(pipeline, "synthesize", lambda text: b"RIFF-fake")
    monkeypatch.setattr(pipeline, "join_wavs", lambda clips: b"".join(clips) or None)
    monkeypatch.setattr(
        voice, "listen", lambda: recordings.pop(0) if recordings else None
    )
    return AppTest.from_file(APP, default_timeout=15)


def markdown(at):
    return " ".join(m.value for m in at.markdown)


def test_empty_app_explains_what_to_do(app):
    at = app.run()
    assert not at.exception
    assert "in the sidebar" in at.info[0].value
    at = at.chat_input[0].set_value("Who is Priya?").run()
    assert "any sources yet" in markdown(at)


def test_question_gets_answer_sources_and_history(app, index):
    app.session_state["index"] = index
    at = app.run()
    at = at.chat_input[0].set_value("Priya search systems?").run()
    assert not at.exception
    assert r"Priya earns \$5 search systems [1]." in markdown(at)
    reply = at.session_state["messages"][-1]
    assert reply["route"] == "docs"
    assert reply["sources"][0][0] == "resume.pdf, p. 1"
    assert reply["audio"] == b"RIFF-fake"
    assert len(at.run().session_state["messages"]) == 2  # a rerun doesn't ask again


def test_speech_failure_keeps_the_text_answer(app, index, monkeypatch):
    def broken(text):
        raise RuntimeError

    monkeypatch.setattr(pipeline, "synthesize", broken)
    app.session_state["index"] = index
    at = app.run().chat_input[0].set_value("Priya search systems?").run()
    assert not at.exception
    assert "Priya earns" in markdown(at)


def test_voice_conversation(app, index, recordings, monkeypatch):
    heard = iter(["Priya search systems?", "", "Goodbye."])
    finished = []
    real_finish = voice.Reply.finish

    def finish(self, note="", end=False):
        finished.append((len(self.clips), note[:16], end))
        real_finish(self, note, end)

    monkeypatch.setattr(voice.Reply, "finish", finish)
    monkeypatch.setattr(pipeline, "transcribe", lambda audio: next(heard))
    app.session_state["index"] = index
    at = app.run()
    for _ in range(3):
        recordings.append(b"wav")
        at = at.run()
        assert not at.exception
    # Answered, not understood (so listen again), then ended.
    assert finished == [(1, "", False), (0, "I didn't catch t", False), (1, "", True)]
    assert len(at.session_state["messages"]) == 4


def test_small_talk_is_left_out_of_the_llm_history(app, index, monkeypatch):
    seen = []
    monkeypatch.setattr(
        pipeline,
        "generate",
        lambda q, c, h: seen.append(h) or iter(["Priya built search."]),
    )
    app.session_state["index"] = index
    at = app.run()
    for text in ("Hello", "Priya search?"):
        at = at.chat_input[0].set_value(text).run()
    assert seen == [[]]


def test_chat_is_remembered_until_cleared(app, index, monkeypatch):
    seen = []

    def generate(question, chunks, history):
        seen.append([q for q, _ in history])
        yield "Priya built search systems."

    monkeypatch.setattr(pipeline, "generate", generate)
    app.session_state["index"] = index
    at = app.run()
    for n in range(12):
        at = at.chat_input[0].set_value(f"Priya search {n}?").run()
    assert seen[-1] == [f"Priya search {n}?" for n in range(11)]
    messages = at.session_state["messages"]
    assert len(messages) == 24
    assert sum(bool(m.get("audio")) for m in messages) <= 11  # old audio is freed
    at = next(b for b in at.sidebar.button if b.label == "Clear").click().run()
    assert at.session_state["messages"] == []


def test_interrupted_answer_is_marked(app, index, monkeypatch):
    monkeypatch.setattr(pipeline, "generate", lambda q, c, h: st.stop())
    app.session_state["index"] = index
    at = app.run().chat_input[0].set_value("Priya search systems?").run()
    assert "interrupted" in markdown(at.run())


def test_add_url_then_clear(app, monkeypatch):
    monkeypatch.setattr(
        "ingest.fetch_url", lambda url: ("example.com/a", [(None, "Some page text.")])
    )
    at = app.run()
    at.sidebar.text_input[0].set_value("example.com/a")
    at = at.sidebar.button[0].click().run()
    assert at.success[0].value == "Added example.com/a"
    at = next(b for b in at.sidebar.button if b.label == "Clear").click().run()
    assert at.session_state["index"].sources == []


def test_blocked_url_shows_the_reason(app, monkeypatch):
    def blocked(url):
        raise IngestError("example.com blocks automated access.")

    monkeypatch.setattr("ingest.fetch_url", blocked)
    at = app.run()
    at.sidebar.text_input[0].set_value("example.com")
    at = at.sidebar.button[0].click().run()
    assert "blocks automated access" in at.error[0].value


def test_sessions_do_not_share_sources(app, index):
    app.session_state["index"] = index
    app.run()
    other = AppTest.from_file(APP, default_timeout=15).run()
    assert len(other.session_state["index"]) == 0
