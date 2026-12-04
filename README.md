# ChatTube

ChatTube is a Streamlit app for asking questions about a YouTube video's transcript. It retrieves relevant transcript passages and asks a local Ollama model to answer using those passages (RAG: retrieval-augmented generation).

## Features

- Accepts standard YouTube watch, short, embed, and `/v/` links.
- Retrieves English captions when available, with a fallback to another available transcript language.
- Splits the transcript into overlapping chunks and indexes them in an in-memory Chroma vector store.
- Uses local sentence-transformers embeddings and a local Ollama chat model. Chat generation does not require a hosted LLM account or API token.
- Keeps the active transcript and chat history in Streamlit session state; reprocess a video after restarting the app.

## Requirements

- Python 3.10 or newer.
- [Ollama](https://ollama.com/download) installed and running.
- An Ollama model with enough memory for your machine. The default is `llama3.2`; use another installed chat model if needed.
- Internet access to retrieve YouTube captions/page metadata and to download Python packages and the initial embedding model. The chat model itself runs locally.

## Setup

### 1. Install and prepare Ollama

Start Ollama, then download the default model:

```bash
ollama pull llama3.2
```

Confirm Ollama responds:

```bash
ollama list
```

### 2. Set up Python

From the project root, create and activate a virtual environment.

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure the model (optional)

The defaults use model `llama3.2` at `http://localhost:11434`. To change them, copy `.env.example` to `.env` and set:

```dotenv
CHAT_TUBE_OLLAMA_MODEL=llama3.2
CHAT_TUBE_OLLAMA_BASE_URL=http://localhost:11434
```

The chosen model must already be available in Ollama. The app does not automatically download it. `.env` is ignored by Git.

## Run

From the project root with the virtual environment activated:

```bash
streamlit run src/chat_tube/app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`). Paste a YouTube URL, choose **Process video**, wait for transcript indexing, then ask a question in the chat box.

## Project layout

```text
.
├── .env.example              # Example local Ollama settings
├── .gitignore                # Local environment and generated files
├── README.md                 # Setup and usage guide
├── requirements.txt          # Python dependencies
└── src/
    └── chat_tube/
        ├── __init__.py       # Package marker
        ├── app.py            # Streamlit interface and session state
        └── backend.py        # Transcript, embeddings, retrieval, and Ollama chain
```

## How the app works

1. The backend parses the YouTube video ID and fetches transcript text. It tries the configured transcript endpoint first and falls back to `youtube-transcript-api`.
2. LangChain splits the transcript into chunks (1,500 characters with 200 characters of overlap).
3. `all-MiniLM-L6-v2` turns each chunk into an embedding; Chroma stores those vectors for the current session.
4. For each question, Chroma retrieves the five most relevant chunks. The prompt asks Ollama to ground its answer in this context and say when the transcript does not contain the answer.

## Troubleshooting

- **Ollama connection refused:** Start the Ollama service/application and check `CHAT_TUBE_OLLAMA_BASE_URL`. The default endpoint is `http://localhost:11434`.
- **Model not found:** Run `ollama pull <model-name>` and ensure `CHAT_TUBE_OLLAMA_MODEL` exactly matches a name shown by `ollama list`.
- **Slow responses or memory errors:** Choose a smaller Ollama model or a quantized variant compatible with your hardware.
- **Transcript unavailable:** The video needs captions accessible to the transcript service. Some videos disable captions or restrict access; try another video with captions.
- **First run takes a while:** The embedding model is downloaded the first time it is used and then cached by sentence-transformers.

## Privacy and data

Chat generation uses the local Ollama endpoint configured on your machine. Transcript retrieval currently contacts the third-party `tubetext.vercel.app` endpoint first and requests the public YouTube page for its title; if the transcript endpoint fails, transcript retrieval uses the Python library. Avoid assuming transcript content remains only on your machine while the external transcript fallback is enabled.

## License

No license is specified yet. Add one before distributing or reusing this project publicly.
