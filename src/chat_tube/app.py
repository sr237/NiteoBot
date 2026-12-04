"""
Streamlit FRONTEND only. Handles page layout, styling, user input, and
displaying results. All RAG/LLM/embedding logic lives in backend.py —
this file never imports LangChain, Chroma, or the model directly.

"""

import streamlit as st
import backend  # <- all RAG/LLM logic

st.set_page_config(page_title="ChatTube", page_icon="📹", layout="wide")

# --- Styling ---
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    .stTextInput > div > div > input {
        background-color: #262730;
        color: #fafafa;
    }
    .stButton > button {
        background-color: #ff4b4b;
        color: white;
        border-radius: 5px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #ff6b6b;
    }
</style>
""", unsafe_allow_html=True)

st.title("📹 Chat with YouTube Content")
st.markdown("### Paste a video link, extract wisdom, and chat with a local Ollama model.")

# --- Sidebar: show the local model configuration ---
with st.sidebar:
    st.markdown("---")
    st.markdown("**Powered by:**")
    st.markdown("- 🦜 LangChain")
    st.markdown(f"- 🧠 {backend.OLLAMA_MODEL} (Ollama, local)")
    st.markdown("- 🔍 ChromaDB")
    st.markdown("- 🤗 HuggingFace Embeddings")

# --- Session state: values that must survive across Streamlit reruns ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "processed_url" not in st.session_state:
    st.session_state.processed_url = ""

# --- Input row: URL box + Process button ---
col1, col2 = st.columns([3, 1])
with col1:
    youtube_url = st.text_input("YouTube Video URL", placeholder="https://www.youtube.com/watch?v=...")
with col2:
    process_btn = st.button("Process Video", type="primary")

# --- Handle "Process Video" click ---
if process_btn:
    if not youtube_url:
        st.error("Please enter a valid YouTube URL.")
    else:
        with st.status("Processing video...", expanded=True) as status:
            try:
                st.write("📥 Fetching transcript...")
                docs = backend.safe_load_transcript(youtube_url)
                title = docs[0].metadata.get("title", "Video")
                st.write(f"✅ Found: **{title}**")

                st.write("✂️ Splitting text chunks & 🧠 generating embeddings...")
                vector_store = backend.build_vector_store(docs)

                st.write("💾 Building the chat chain...")
                rag_chain = backend.build_rag_chain(vector_store)

                # Save everything the chat UI needs
                st.session_state.vector_store = vector_store
                st.session_state.rag_chain = rag_chain
                st.session_state.processed_url = youtube_url
                st.session_state.chat_history = []

                status.update(label="Complete! Ready to chat.", state="complete", expanded=False)
                st.rerun()

            except Exception as e:
                status.update(label="Failed", state="error", expanded=True)
                st.error(f"Error occurred: {str(e)}")

# --- Chat interface (only shown once a video has been processed) ---
if st.session_state.vector_store:
    st.markdown("---")
    st.markdown(f"#### 💬 Chatting about: *{st.session_state.processed_url}*")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if user_input := st.chat_input("Ask a question about the video..."):
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing context..."):
                answer = backend.ask_question(st.session_state.rag_chain, user_input)
                st.markdown(answer)
                st.session_state.chat_history.append({"role": "assistant", "content": answer})

elif not st.session_state.vector_store and not process_btn:
    st.info("👆 Enter a YouTube link and click 'Process Video' to start!")
