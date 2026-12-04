"""
All the "engine" logic for ChatTube lives here. Nothing in this file talks to
Streamlit — it's pure Python functions the frontend (app.py) calls into.

Pipeline, step by step:
1. get_video_id       -> pull the video ID out of any YouTube URL format
2. fetch_details_custom -> scrape the video title (for display only)
3. safe_load_transcript -> fetch the transcript text as a LangChain Document
4. build_vector_store  -> split transcript into chunks, embed them, store in Chroma
5. build_rag_chain     -> wire up retriever + local Ollama model + prompt
6. ask_question        -> run one question through the chain
"""

import os
import re
import requests
from urllib.parse import urlparse, parse_qs

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from dotenv import load_dotenv
load_dotenv()

OLLAMA_MODEL = os.getenv("CHAT_TUBE_OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.getenv("CHAT_TUBE_OLLAMA_BASE_URL", "http://localhost:11434")


# 1. Extract the 11-character video ID out of any YouTube URL format
def get_video_id(url: str):
    """
    Handles:
        https://www.youtube.com/watch?v=abcd1234efg
        https://youtu.be/abcd1234efg
        https://www.youtube.com/embed/abcd1234efg
        https://www.youtube.com/v/abcd1234efg
    Returns just the ID string, e.g. "abcd1234efg".
    """
    query = urlparse(url)
    if query.hostname == 'youtu.be':
        return query.path[1:]
    if query.hostname in ('www.youtube.com', 'youtube.com'):
        if query.path == '/watch':
            p = parse_qs(query.query)
            return p['v'][0]
        if query.path[:7] == '/embed/':
            return query.path.split('/')[2]
        if query.path[:3] == '/v/':
            return query.path.split('/')[2]
    return None


# 2. Grab the video's title (only used to show a nice label in the UI)

def fetch_details_custom(url: str):
    """
    Scrapes the <title> tag from the raw YouTube page HTML — a lightweight
    way to get the title without needing a YouTube Data API key.
    """
    try:
        response = requests.get(url, timeout=10)
        matches = re.findall(r'<title>(.*?)</title>', response.text)
        title = matches[0].replace(" - YouTube", "") if matches else "Unknown Video"
        return title, "Unknown Author"
    except Exception:
        return "Unknown Video", "Unknown Author"


# 3. Fetch the transcript text for the video
def safe_load_transcript(url: str):
    """
    Two-tier fallback for getting the transcript:
      Attempt 1: a third-party API (tubetext.vercel.app) — fast, zero setup.
      Attempt 2: the local `youtube_transcript_api` library, handling both
                 its newer object-oriented interface and its older static
                 method (the library's API changed between versions).

    Returns a list containing one LangChain `Document` — the standard
    "text + metadata" object the rest of the pipeline (splitter, embeddings,
    Chroma) expects as input.
    """
    video_id = get_video_id(url)
    if not video_id:
        raise ValueError("Could not parse Video ID")

    # --- Attempt 1: external transcript API ---
    api_url = f"https://tubetext.vercel.app/youtube/transcript?video_id={video_id}"
    try:
    response = requests.get(api_url, timeout=20)
        if response.status_code == 200:
            data = response.json()
            full_text = " ".join([item.get('text', '') for item in data])
        else:
            raise Exception(f"API Error {response.status_code}")

    except Exception as e:
        # --- Attempt 2: local youtube_transcript_api library ---
        print(f"External API failed ({e}), trying local library...")
        from youtube_transcript_api import YouTubeTranscriptApi

        try:
            # Newer versions expose an object-oriented interface
            api = YouTubeTranscriptApi()
            transcript_list = api.list(video_id)
            try:
                transcript = transcript_list.find_transcript(['en', 'en-US'])
            except Exception:
                transcript = next(iter(transcript_list))

            data = transcript.fetch()
            full_text = " ".join([item.text for item in data])

        except AttributeError:
            # Older versions expose a simple static method instead
            data = YouTubeTranscriptApi.get_transcript(video_id)
            full_text = " ".join([item['text'] for item in data])

    title, author = fetch_details_custom(url)

    return [Document(page_content=full_text, metadata={"source": url, "title": title, "author": author})]


# ---------------------------------------------------------------------------
# 4. Split transcript into chunks + embed them into a Chroma vector DB
# ---------------------------------------------------------------------------
def build_vector_store(docs):
    """
    - Splits the transcript into ~1500-character chunks (200-char overlap so
      sentences aren't cut mid-thought at chunk boundaries).
    - Embeds each chunk into a vector using a free, local HuggingFace model
      (all-MiniLM-L6-v2 — runs on CPU, no API key needed).
    - Stores the vectors in an in-memory Chroma DB so we can later search for
      the chunks most relevant to a user's question.
    """
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vector_store = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        collection_name="chat_tube_session"
    )
    return vector_store


# ---------------------------------------------------------------------------
# 5. One-shot pipeline combining steps 3 & 4 (kept for convenience)
# ---------------------------------------------------------------------------
def process_video(url: str):
    """
    Full ingestion pipeline: transcript -> chunks -> embeddings -> vector store.
    Returns (vector_store, title).
    """
    docs = safe_load_transcript(url)
    title = docs[0].metadata.get("title", "Video")
    vector_store = build_vector_store(docs)
    return vector_store, title


# ---------------------------------------------------------------------------
# 6. Build the RAG (Retrieval-Augmented Generation) chain
# ---------------------------------------------------------------------------
def build_rag_chain(vector_store):
    """
    Wires together:
      retriever  - pulls the 5 most relevant transcript chunks for a question
      llm        - local Ollama chat model
      prompt     - instructs the model to answer ONLY from the given context
      rag_chain  - full pipeline: question -> retrieve chunks -> ask LLM
    """
    # Chat generation stays on the machine running Ollama; no API token is needed.
    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.3,
        num_predict=512,
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 5})

    system_prompt = (
        "You are a helpful assistant designed to answer questions about a YouTube video based on its transcript. "
        "Use the provided context to answer the user's question accurately. "
        "If the answer is not in the context, clearly state that you don't know based on the video info. "
        "Keep the tone friendly and informative."
        "\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    return rag_chain


# ---------------------------------------------------------------------------
# 7. Ask a question through the RAG chain
# ---------------------------------------------------------------------------
def ask_question(rag_chain, question: str) -> str:
    """Runs one question through the RAG chain, returns just the answer text."""
    response = rag_chain.invoke({"input": question})
    return response["answer"]
