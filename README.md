# 🎬 YouTube RAG Chat

Paste a YouTube link, ask questions about the video, 
and jump to the part where it was said.

Built with **LangChain**, **Groq**, **HuggingFace embeddings**, **Chroma** and **Streamlit**.

## Features

- Paste any YouTube URL (with captions) and start chatting
- Answers based on the video's transcript
- Clickable timestamps that seek the video
- Follow-up questions using chat history
- Quick buttons: Main idea, Key tips, Quiz me
- Indexed videos are saved and reused

## How it works

1. Fetch the transcript.
2. Split it into chunks that keep their start time.
3. Convert each chunk into an embedding.
4. Store the embeddings in Chroma.
5. For each question, retrieve the 5 closest chunks.
6. Send them with the question to an LLM on Groq.

## Tech stack

| Part | Choice |
|---|---|
| Orchestration | LangChain (LCEL) |
| LLM | Groq, `openai/gpt-oss-20b` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface` |
| Vector store | Chroma (HNSW index), one collection per video |
| Transcripts | `youtube-transcript-api` |
| UI | Streamlit |

## Run it locally

You need Python 3.12 and a free
API key from
[Groq](https://console.groq.com).

**1. Clone the repo**

```bash
git clone https://github.com/USERNAME/my_first_rag_project.git
cd youtube_rag_project
```

**2. Create a virtual environment**

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python -m venv venv
source venv/bin/activate
```

**3. Install the libraries**

```bash
pip install -r requirements.txt
```

**4. Add your API key**

Copy `.env.example` to `.env` and put your key in it:

```text
GROQ_API_KEY=your_key_here
```

**5. Run the app**

```bash
streamlit run app.py
```

Paste a YouTube link, click
**Open video**, and ask a question.
The first run also downloads the
embedding model (about 90 MB).

## Example Questions

- What is this video about?
- Summarize the important points.
- Explain the main concepts discussed.
- What steps does the speaker recommend?
- What does the speaker say about a particular topic?
- Where does the speaker discuss a specific concept?

## Project Objective

The objective of this project is to explore practical applications of Large Language Models, embeddings, vector databases, semantic search, and Retrieval-Augmented Generation.

It is also a hands-on implementation of how different AI components can work together to build an interactive application.