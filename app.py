import streamlit as st
import os
import time
import re
import logging
import hashlib
from urllib.parse import urlparse, parse_qs
from dotenv import load_dotenv
import yt_dlp
from groq import Groq

# Modern LangChain Imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from gtts import gTTS
from io import BytesIO

# --- Constants & Config ---
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MAX_AUDIO_CHARS = 1500
MODEL_NAME = "gemini-2.5-flash"  
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
VECTOR_STORE_DIR = "faiss_cache"

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load and Validate Environment
load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    st.error("🚨 Missing GOOGLE_API_KEY in environment variables.")
    st.stop()
if not os.getenv("GROQ_API_KEY"):
    st.error("🚨 Missing GROQ_API_KEY in environment variables.")
    st.stop()

# Initialize API Clients
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Streamlit config
st.set_page_config(page_title="EchoYT Summary Chatbot", layout="centered")
st.title("🎥 EchoYT: Video Summarizer & Chatbot")

# Styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar Settings
with st.sidebar:
    st.header("⚙️ Settings")
    st.subheader("🎵 Audio Settings")
    enable_audio = st.checkbox("Enable Audio Responses", value=True)
    st.info("Audio is powered by Google TTS (100% Free)")
    st.divider()

# Initialization
if "chat_ui_history" not in st.session_state:
    st.session_state.chat_ui_history = []
if "llm_history" not in st.session_state:
    st.session_state.llm_history = []
if "ready" not in st.session_state:
    st.session_state.ready = False
if "current_video_id" not in st.session_state:
    st.session_state.current_video_id = None

def extract_video_id(url):
    """Robust extraction including mobile, shorts, and embed formats."""
    if not url: return None
    try:
        query = urlparse(url)
        if query.hostname == 'youtu.be': return query.path[1:]
        if query.hostname in ('www.youtube.com', 'youtube.com', 'm.youtube.com'):
            if query.path == '/watch': return parse_qs(query.query).get('v', [None])[0]
            elif query.path.startswith('/embed/'): return query.path.split('/')[2]
            elif query.path.startswith('/v/'): return query.path.split('/')[2]
            elif query.path.startswith('/shorts/'): return query.path.split('/')[2]
    except Exception as e:
        logger.error(f"URL parsing error: {e}")
    return None

def extract_audio(video_url):
    """Downloads the smallest raw audio format (m4a)."""
    temp_filename = "temp_audio.m4a"
    
    if os.path.exists(temp_filename):
        os.remove(temp_filename)
        
    ydl_opts = {
        'format': 'm4a/bestaudio/best',
        'outtmpl': temp_filename,
        'quiet': False, # Kept False so you can see any IP blocks in terminal
        'no_warnings': False
    }
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_url])
        return temp_filename
    except Exception as e:
        logger.error(f"Audio extraction failed: {e}")
        return None

def transcribe_with_groq(file_path):
    """Sends the audio file to Groq's Whisper API."""
    try:
        with open(file_path, "rb") as file:
            transcription = groq_client.audio.transcriptions.create(
                file=(file_path, file.read()),
                model="whisper-large-v3",
                response_format="text", 
                language="en"
            )
        os.remove(file_path)
        return transcription
    except Exception as e:
        logger.error(f"Groq transcription failed: {e}")
        if os.path.exists(file_path):
            os.remove(file_path)
        return "ERROR: Could not transcribe video audio."

def generate_safe_audio(text):
    """Generate TTS ending at a clean sentence boundary."""
    if not enable_audio or not text.strip():
        return None
    try:
        if len(text) > MAX_AUDIO_CHARS:
            safe_text = text[:MAX_AUDIO_CHARS]
            match = re.search(r'[.!?][^.!?]*$', safe_text)
            if match:
                safe_text = safe_text[:match.start() + 1]
        else:
            safe_text = text

        tts = gTTS(text=safe_text, lang='en', slow=False)
        fp = BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return fp.read()
    except Exception as e:
        logger.error(f"TTS generation failed: {e}")
        return None

def process_video(video_id):
    """Process audio with Groq, cache vector store, and setup LCEL chains."""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        logger.info(f"Processing video ID: {video_id}")
        
        config_string = f"{EMBEDDING_MODEL}_{CHUNK_SIZE}_{CHUNK_OVERLAP}"
        config_hash = hashlib.md5(config_string.encode()).hexdigest()[:8]
        cache_path = os.path.join(VECTOR_STORE_DIR, f"{video_id}_{config_hash}")
        
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        
        if os.path.exists(cache_path):
            status_text.text("📦 Loading from cache...")
            vector_store = FAISS.load_local(cache_path, embeddings, allow_dangerous_deserialization=True)
            progress_bar.progress(60)
        else:
            status_text.text("🎬 Downloading audio from YouTube...")
            progress_bar.progress(20)
            
            full_url = f"https://www.youtube.com/watch?v={video_id}"
            audio_file_path = extract_audio(full_url)
            
            if not audio_file_path:
                st.error("❌ Failed to extract audio. The video might be age-restricted or private.")
                return False
                
            status_text.text("🤖 Groq Whisper is transcribing (this is fast!)...")
            progress_bar.progress(40)
            transcript = transcribe_with_groq(audio_file_path)
            
            if transcript.startswith("ERROR"):
                st.error(f"❌ {transcript}")
                return False
                
            status_text.text("📝 Processing and chunking transcript...")
            progress_bar.progress(60)
            splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
            chunks = splitter.create_documents([transcript])
            
            status_text.text("🧠 Creating embeddings with Gemini...")
            progress_bar.progress(80)
            vector_store = FAISS.from_documents(chunks, embeddings)
            
            os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
            vector_store.save_local(cache_path)
            
        retriever = vector_store.as_retriever(search_kwargs={"k": 4})
        
        status_text.text("⚡ Setting up AI assistant...")
        progress_bar.progress(90)
        
        # --- NEW LCEL ARCHITECTURE ---
        llm = ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=0.7)
        
        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", "Given a chat history and the latest user question which might reference context in the chat history, formulate a standalone question which can be understood without the chat history. Do NOT answer the question, just reformulate it if needed and otherwise return it as is."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)
        
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, say that you don't know.\n\n{context}"),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        qa_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
        # -----------------------------
        
        progress_bar.progress(100)
        status_text.text("✅ Ready to chat!")
        
        st.session_state.qa_chain = qa_chain
        st.session_state.ready = True
        st.session_state.current_video_id = video_id
        
        time.sleep(1)
        progress_bar.empty()
        status_text.empty()
        return True
        
    except Exception as e:
        progress_bar.empty()
        status_text.empty()
        logger.error(f"Processing exception: {e}")
        st.error("❌ An unexpected error occurred while processing the video.")
        return False

# --- UI Layout ---
video_url = st.text_input("📺 Paste YouTube URL", placeholder="https://www.youtube.com/watch?v=... or https://youtube.com/shorts/...")

col1, col2 = st.columns([3, 1])
with col1:
    if st.button("🔍 Analyze Video"):
        vid_id = extract_video_id(video_url)
        if not vid_id:
            st.error("Invalid YouTube URL format. Please check the link.")
        elif vid_id != st.session_state.current_video_id:
            with st.spinner("Initializing pipeline..."):
                st.session_state.chat_ui_history = []
                st.session_state.llm_history = []
                success = process_video(vid_id)
                if success:
                    st.success("🎉 Video processed! Start asking questions below.")
        else:
            st.info("Video already loaded! Ask your questions below.")

with col2:
    if st.session_state.ready:
        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_ui_history = []
            st.session_state.llm_history = []
            st.rerun()

# --- Chat Interface ---
if st.session_state.ready:
    st.divider()
    
    # Display history
    for chat_item in st.session_state.chat_ui_history:
        question, answer, audio_bytes = chat_item
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            st.write(answer)
            if enable_audio and audio_bytes:
                st.audio(audio_bytes, format="audio/mp3")
                
    # Input box
    if user_question := st.chat_input("Ask a question about the video..."):
        with st.chat_message("user"):
            st.write(user_question)
            
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = None
                for attempt in range(3):
                    try:
                        # Convert history tuples to strict LCEL message objects
                        lc_history = []
                        for hq, ha in st.session_state.llm_history:
                            lc_history.extend([HumanMessage(content=hq), AIMessage(content=ha)])
                            
                        answer_data = st.session_state.qa_chain.invoke({
                            "input": user_question,
                            "chat_history": lc_history
                        })
                        answer = answer_data["answer"]
                        break
                    except Exception as e:
                        if attempt == 2:
                            logger.error(f"Chat generation failed: {e}")
                            st.error("Failed to generate an answer. The API might be rate-limited, please try again.")
                        time.sleep(2)
                
                if answer:
                    st.write(answer)
                    audio_bytes = generate_safe_audio(answer) if enable_audio else None
                    if audio_bytes:
                        st.audio(audio_bytes, format="audio/mp3")
                    
                    st.session_state.chat_ui_history.append((user_question, answer, audio_bytes))
                    st.session_state.llm_history.append((user_question, answer))

elif not video_url:
    st.info("👆 Enter a YouTube URL above and click Analyze Video to get started!")