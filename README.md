# 🎙️ Speak2GetInfo

**A hands-free voice assistant that answers questions about your documents and web pages.**

Tap once and talk. It listens, answers out loud with sources on screen, then listens again. All four AI models are open and run on an ordinary CPU, with no paid AI APIs.

![The assistant speaking an answer about Apache Kafka, with captions below the voice orb](docs/screenshot.png)

*The résumé in the screenshot is fictional.*

## At a glance

| | |
|---|---|
| **What it is** | Voice-based retrieval-augmented generation (RAG): answers come from sources you add, not the model's general knowledge |
| **Built with** | Python, Streamlit, JavaScript, FAISS, Whisper, Qwen2.5, llama.cpp, ONNX Runtime |
| **How it was made** | I directed it and tested it; [Claude Code wrote the code](#how-i-built-this-with-ai) |
| **Tests** | 80 automated tests, plus full conversations run in Chrome |
| **Status** | Works locally on a Mac. Designed for Streamlit Community Cloud, not deployed yet |

## What you can do

- Upload PDF or TXT files, or add a web address.
- Ask by voice or by typing, then ask follow-ups such as "What is his degree?"
- See which passages each answer is based on.
- Tap to interrupt, say "repeat that", or say "goodbye" to finish.

## How it works

```mermaid
flowchart LR
    F[PDF / TXT] --> X[Extract text<br/>pypdf]
    U[Web page] --> S[Scrape<br/>trafilatura, BeautifulSoup]
    X --> C[Chunk and embed<br/>BGE small]
    S --> C
    C --> D[(Docs index<br/>FAISS)]
    C --> W[(Web index<br/>FAISS)]

    V[Voice question] --> A[Speech to text<br/>Whisper tiny.en]
    A --> R{Router}
    T[Typed question] --> R
    R -->|📄 Docs| D
    R -->|🌐 Web| W
    R -->|🔀 Hybrid| D & W
    D --> L[Write the answer<br/>Qwen2.5 1.5B]
    W --> L
    L --> P[Check, cite and speak<br/>MMS-TTS]
```

| File | Purpose |
|---|---|
| `app.py` | Page layout, conversation and visitor sessions |
| `voice.py`, `voice_orb/` | Hands-free microphone and speaker, as a custom Streamlit component |
| `pipeline.py` | Models, routing, search, answers, citations and speech |
| `ingest.py` | Reading files and websites, chunking and indexing |
| `tests/` | Automated tests, with every model mocked |

## How I built this with AI

I built this project with **Claude Code**, Anthropic's AI coding agent. It wrote the code, the tests and the first draft of this README. I'm stating that plainly so you can judge my part fairly.

| My part | Claude Code's part |
|---|---|
| Set the goal, features, model choices and free-hosting requirement | Researched hosting limits and package versions, and proposed a plan |
| Approved the plan before any code was written | Wrote the Python, JavaScript, CSS and tests |
| Chose the trade-offs, such as changing the stack to stay free | Measured memory, speed and accuracy, and fixed the bugs it found |
| Used the app, reported what felt wrong and asked for changes | Diagnosed the causes and made the fixes |
| Asked for the move from a chat page to a voice-first design | Designed and built the voice orb and listening loop |

**Problems I found by using it**

| What I noticed | Cause | Fix |
|---|---|---|
| I couldn't ask a second question by voice | The recorder kept the previous recording | It resets after each question; later replaced by the hands-free loop |
| It couldn't name the courses on a training website | The homepage loads that list with JavaScript | It now also reads the site's main pages from its sitemap |
| It forgot earlier questions | Each question was handled alone | Follow-ups now use the conversation, which is kept until it's cleared |

**AI inside the app** is separate from the AI that helped build it. The app runs these open models itself:

| Job | Model | Licence |
|---|---|---|
| Speech to text | [faster-whisper-tiny.en](https://huggingface.co/Systran/faster-whisper-tiny.en) | MIT |
| Search | [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | MIT |
| Writing answers | [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | Apache 2.0 |
| Text to speech | [mms-tts-eng](https://huggingface.co/facebook/mms-tts-eng), as [ONNX](https://huggingface.co/Xenova/mms-tts-eng) | CC BY-NC 4.0 (non-commercial only) |

## Decisions backed by measurements

These come from small tests on one 8 GB Apple Silicon Mac. Treat them as a guide, not a benchmark.

- **Routing without the LLM.** On 16 test questions, asking the LLM which source to search was right 6 times. Comparing search scores was right 15 times, and faster.
- **Keeping the larger model.** Qwen 1.5B uses more memory than 0.5B, but the smaller one gave a false answer in testing. Changing how the weights load brought peak memory from 2.2 GB to between 1.3 and 1.8 GB.
- **Speaking while writing.** Each sentence is spoken as soon as it's ready. Replies to real questions started in about 4 to 12 seconds, where full answers had taken 15 to 20.
- **Checking answers in code.** The model once answered an unrelated question from general knowledge and added a false citation. Answers that don't resemble any retrieved passage are now blocked.

It also refuses private network addresses, follows `robots.txt` when reading extra pages, and keeps each visitor's sources and chat in their own session.

## Known limits

- The small model gets some details wrong. Citations point to the closest passage; they don't prove a claim.
- Whisper tiny can mishear names. English only.
- Scanned PDFs aren't supported, and neither is text that exists only in JavaScript. Files can be up to 10 MB.
- Visitors share one copy of the models, so answers are written one at a time.
- Voice was tested with recorded speech through a simulated microphone, so noisy rooms are less proven.
- It hasn't run on a cloud server yet, where I expect it to be slower.

## Run it yourself

You need Python 3.12 and about 1.5 GB of disk space. The models download on first start.

```bash
git clone https://github.com/Sudharsank05/speak2getinfo.git
cd speak2getinfo
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
```

On an Apple Silicon Mac, install this too (Linux x86_64 already has it):

```bash
pip install https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38/llama_cpp_python-0.3.38-py3-none-macosx_11_0_arm64.whl
```

Run the checks with `ruff check .` and `pytest`.

**To deploy it free,** create an app at [share.streamlit.io](https://share.streamlit.io) from this repository, with `app.py` as the main file and Python 3.12 under **Advanced settings**. Optional settings are in `.env.example`.
