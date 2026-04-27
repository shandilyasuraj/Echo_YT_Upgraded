import streamlit as st
import os
import time
import re
import logging
import hashlib
from urllib.parse import urlparse, parse_qs
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from gtts import gTTS
from io import BytesIO

# --- Constants & Config ---
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MAX_AUDIO_CHARS = 1500
MODEL_NAME = "gemini-2.5-flash-latest"  
EMBEDDING_MODEL = "models/embedding-001"
VECTOR_STORE_DIR = "faiss_cache"

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load and Validate Environment
load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    st.error("🚨 Missing GOOGLE_API_KEY in environment variables. Please check your .env file.")
    st.stop()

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

def get_transcript_with_retry(video_id, retries=3):
    """Fetch transcript with translation fallback and rate limit retries."""
    for attempt in range(retries):
        try:
            transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
            
            try:
                transcript = transcript_list.find_transcript(['en', 'en-US', 'en-GB'])
            except NoTranscriptFound:
                transcript = next(iter(transcript_list))
                if not transcript.language_code.startswith('en'):
                    logger.info(f"Translating transcript from {transcript.language_code} to en")
                    transcript = transcript.translate('en')
            
            transcript_data = transcript.fetch()
            return " ".join(entry['text'] for entry in transcript_data)
            
        except TranscriptsDisabled:
            return "ERROR: Transcripts are disabled for this video."
        except Exception as e:
            if attempt == retries - 1:
                logger.error(f"Final transcript fetch failure: {e}")
                return "ERROR: Could not fetch transcript. Please try another video."
            time.sleep(2)
    return None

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
    """Process and cache vector store with version-aware cache invalidation."""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        logger.info(f"Processing video ID: {video_id}")
        
        # Hash config for cache invalidation
        config_string = f"{EMBEDDING_MODEL}_{CHUNK_SIZE}_{CHUNK_OVERLAP}"
        config_hash = hashlib.md5(config_string.encode()).hexdigest()[:8]
        cache_path = os.path.join(VECTOR_STORE_DIR, f"{video_id}_{config_hash}")
        
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        
        # Load from cache if valid
        if os.path.exists(cache_path):
            status_text.text("📦 Loading from cache...")
            # Note: Safe here as we solely control the creation of these local cache files.
            vector_store = FAISS.load_local(cache_path, embeddings, allow_dangerous_deserialization=True)
            progress_bar.progress(60)
        else:
            status_text.text("🎬 Fetching video transcript...")
            progress_bar.progress(20)
            transcript = get_transcript_with_retry(video_id)
            
            if not transcript or transcript.startswith("ERROR"):
                st.error(f"❌ {transcript}")
                return False
                
            status_text.text("📝 Processing and chunking transcript...")
            progress_bar.progress(40)
            splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
            chunks = splitter.create_documents([transcript])
            
            status_text.text("🧠 Creating embeddings with Gemini...")
            progress_bar.progress(60)
            vector_store = FAISS.from_documents(chunks, embeddings)
            
            os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
            vector_store.save_local(cache_path)
            
        retriever = vector_store.as_retriever(search_kwargs={"k": 4})
        
        status_text.text("⚡ Setting up Gemini AI assistant...")
        progress_bar.progress(80)
        
        qa_chain = ConversationalRetrievalChain.from_llm(
            llm=ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=0.7),
            retriever=retriever,
            return_source_documents=True
        )
        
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
                # Add retry logic for LLM invocations to handle rate limits
                for attempt in range(3):
                    try:
                        answer_data = st.session_state.qa_chain.invoke({
                            "question": user_question,
                            "chat_history": st.session_state.llm_history
                        })
                        answer = answer_data["answer"]
                        break
                    except Exception as e:
                        if attempt == 2:
                            logger.error(f"Chat generation failed after 3 attempts: {e}")
                            st.error("Failed to generate an answer. The API might be rate-limited, please try again in a moment.")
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