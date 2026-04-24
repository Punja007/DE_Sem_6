import streamlit as st
import os
import re
import json
from youtube_transcript_api import YouTubeTranscriptApi
from youtubesearchpython import VideosSearch
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- ✅ LOAD SECRETS INTO ENV (CRITICAL FIX) ---
os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
os.environ["LANGCHAIN_TRACING_V2"] = str(st.secrets["LANGCHAIN_TRACING_V2"])
os.environ["LANGCHAIN_ENDPOINT"] = st.secrets["LANGCHAIN_ENDPOINT"]
os.environ["LANGCHAIN_API_KEY"] = st.secrets["LANGCHAIN_API_KEY"]
os.environ["LANGCHAIN_PROJECT"] = st.secrets["LANGCHAIN_PROJECT"]

st.set_page_config(page_title="YouTube Learning Bot", layout="wide", page_icon="🤖")

st.title("🎓 YouTube Video Learning Bot")
st.markdown("Learn from any YouTube video instantly! Paste a link or search a topic to get started.")

# --- SESSION STATE ---
if "transcript" not in st.session_state:
    st.session_state.transcript = ""
if "video_title" not in st.session_state:
    st.session_state.video_title = ""
if "video_url" not in st.session_state:
    st.session_state.video_url = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = None
if "summary" not in st.session_state:
    st.session_state.summary = ""

# --- FUNCTIONS ---
def extract_video_id(url):
    pattern = r'(?:v=|\/)([0-9A-Za-z_-]{11}).*'
    match = re.search(pattern, url)
    return match.group(1) if match else None

def get_transcript(video_id):
    try:
        fetched = YouTubeTranscriptApi().fetch(video_id)
        return " ".join([snippet.text for snippet in fetched])
    except Exception as e:
        return f"Error: {e}"

def search_youtube(topic):
    videosSearch = VideosSearch(topic, limit=1)
    result = videosSearch.result()
    if result and result['result']:
        return result['result'][0]['link'], result['result'][0]['title']
    return None, None

def get_llm():
    return ChatGroq(
        temperature=0.3,
        model_name="llama-3.3-70b-versatile",
        groq_api_key=st.secrets["GROQ_API_KEY"]
    )

# --- SIDEBAR ---
with st.sidebar:
    st.header("Search or Link")
    input_method = st.radio("Choose input method:", ("Paste URL", "Search Topic"))
    
    if input_method == "Paste URL":
        video_url = st.text_input("YouTube URL:")
        if st.button("Load Video"):
            if video_url:
                video_id = extract_video_id(video_url)
                if video_id:
                    with st.spinner("Fetching transcript..."):
                        transcript = get_transcript(video_id)
                        if "Error:" not in transcript:
                            st.session_state.transcript = transcript
                            st.session_state.video_url = video_url
                            st.session_state.video_title = "Loaded from URL"
                            st.session_state.chat_history = []
                            st.session_state.quiz_data = None
                            st.session_state.summary = ""
                            st.success("Transcript loaded successfully!")
                        else:
                            st.error(transcript)
                else:
                    st.error("Invalid YouTube URL.")
    else:
        topic = st.text_input("Enter Topic:")
        if st.button("Search & Load"):
            if topic:
                with st.spinner(f"Searching for '{topic}'..."):
                    url, title = search_youtube(topic)
                    if url:
                        video_id = extract_video_id(url)
                        transcript = get_transcript(video_id)
                        if "Error:" not in transcript:
                            st.session_state.transcript = transcript
                            st.session_state.video_url = url
                            st.session_state.video_title = title
                            st.session_state.chat_history = []
                            st.session_state.quiz_data = None
                            st.session_state.summary = ""
                            st.success(f"Found and loaded: {title}")
                        else:
                            st.error(transcript)
                    else:
                        st.error("No video found.")

# --- MAIN APP ---
if st.session_state.transcript:
    st.info(f"**Current Video:** {st.session_state.video_title} | [Watch Video]({st.session_state.video_url})")
    
    doc = Document(page_content=st.session_state.transcript)

    tab1, tab2, tab3 = st.tabs(["📝 Summary", "👨‍🏫 Tutor Chatbot", "❓ Interactive Quiz"])
    
    # --- SUMMARY ---
    with tab1:
        st.header("Video Summary")
        if not st.session_state.summary:
            if st.button("Generate Summary"):
                with st.spinner("Generating..."):
                    llm = get_llm()
                    prompt = ChatPromptTemplate.from_template(
                        "Summarize the transcript with overview, key points, and takeaways.\n\nTranscript: {transcript}"
                    )
                    chain = prompt | llm | StrOutputParser()
                    st.session_state.summary = chain.invoke({"transcript": doc.page_content})
                    st.rerun()
        else:
            st.markdown(st.session_state.summary)

    # --- CHATBOT ---
    with tab2:
        st.header("Tutor Chatbot")

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Ask something"):
            st.session_state.chat_history.append({"role": "user", "content": prompt})

            with st.chat_message("assistant"):
                llm = get_llm()
                chat_prompt = ChatPromptTemplate.from_messages([
                    ("system", "Answer based on transcript.\n\n{transcript}"),
                    ("human", "{question}")
                ])
                chain = chat_prompt | llm | StrOutputParser()
                response = chain.invoke({
                    "transcript": doc.page_content,
                    "question": prompt
                })
                st.markdown(response)
                st.session_state.chat_history.append({"role": "assistant", "content": response})

    # --- QUIZ ---
    with tab3:
        st.header("Quiz")

        if st.session_state.quiz_data is None:
            if st.button("Generate Quiz"):
                llm = get_llm()
                prompt = ChatPromptTemplate.from_template(
                    'Return JSON quiz:\n{{"questions":[{{"question":"","options":["","","",""],"answer":""}}]}}\n\n{transcript}'
                )
                chain = prompt | llm | StrOutputParser()
                response = chain.invoke({"transcript": doc.page_content})

                try:
                    response = response.strip().replace("```json", "").replace("```", "")
                    st.session_state.quiz_data = json.loads(response)
                    st.session_state.user_answers = {}
                    st.rerun()
                except:
                    st.error("Invalid quiz format")

        else:
            with st.form("quiz"):
                for i, q in enumerate(st.session_state.quiz_data["questions"]):
                    ans = st.radio(q["question"], q["options"], key=i)
                    st.session_state.user_answers[str(i)] = ans
                submit = st.form_submit_button("Submit")

            if submit:
                score = 0
                for i, q in enumerate(st.session_state.quiz_data["questions"]):
                    if st.session_state.user_answers[str(i)] == q["answer"]:
                        score += 1
                st.success(f"Score: {score}")