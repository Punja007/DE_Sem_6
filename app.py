import streamlit as st
import os
import re
import json
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from youtubesearchpython import VideosSearch
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

st.set_page_config(page_title="YouTube Learning Bot", layout="wide", page_icon="🤖")

# # Custom CSS for better aesthetics
# st.markdown("""
# <style>
#     .main {
#         background-color: #f8f9fa;
#     }
#     .stTabs [data-baseweb="tab-list"] {
#         gap: 24px;
#     }
#     .stTabs [data-baseweb="tab"] {
#         height: 50px;
#         white-space: pre-wrap;
#         background-color: #e9ecef;
#         border-radius: 4px 4px 0px 0px;
#         gap: 1px;
#         padding-top: 10px;
#         padding-bottom: 10px;
#     }
#     .stTabs [aria-selected="true"] {
#         background-color: #ffffff;
#         border-bottom: 2px solid #ff4b4b;
#     }
# </style>
# """, unsafe_allow_html=True)

st.title("🎓 YouTube Video Learning Bot")
st.markdown("Learn from any YouTube video instantly! Paste a link or search a topic to get started.")

# Initialize Session State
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

def extract_video_id(url):
    pattern = r'(?:v=|\/)([0-9A-Za-z_-]{11}).*'
    match = re.search(pattern, url)
    return match.group(1) if match else None

def get_transcript(video_id):
    try:
        fetched = YouTubeTranscriptApi().fetch(video_id)
        transcript = " ".join([snippet.text for snippet in fetched])
        return transcript
    except Exception as e:
        return f"Error: {e}"

def search_youtube(topic):
    videosSearch = VideosSearch(topic, limit=1)
    result = videosSearch.result()
    if result and result['result']:
        return result['result'][0]['link'], result['result'][0]['title']
    return None, None

def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("Please add your GROQ_API_KEY to the .env file.")
        st.stop()
    return ChatGroq(
        temperature=0.3,
        model_name="llama-3.3-70b-versatile",
        groq_api_key=api_key
    )

# --- Sidebar / Input Section ---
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
                            # Reset states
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
                            # Reset states
                            st.session_state.chat_history = []
                            st.session_state.quiz_data = None
                            st.session_state.summary = ""
                            st.success(f"Found and loaded: {title}")
                        else:
                            st.error(transcript)
                    else:
                        st.error("No video found for that topic.")

if st.session_state.transcript:
    st.info(f"**Current Video:** {st.session_state.video_title} | [Watch Video]({st.session_state.video_url})")
    
    # Load transcript into Langchain Document (as requested)
    doc = Document(page_content=st.session_state.transcript, metadata={"source": st.session_state.video_url})
    
    # Define Tabs
    tab1, tab2, tab3 = st.tabs(["📝 Summary", "👨‍🏫 Tutor Chatbot", "❓ Interactive Quiz"])
    
    # --- TAB 1: SUMMARY ---
    with tab1:
        st.header("Video Summary")
        if not st.session_state.summary:
            if st.button("Generate Summary"):
                with st.spinner("Generating comprehensive summary..."):
                    llm = get_llm()
                    prompt = ChatPromptTemplate.from_template(
                        "You are an expert educational assistant. Summarize the following video transcript in detail. "
                        "Provide a structured summary with: \n"
                        "1. A brief overview\n"
                        "2. Key bullet points\n"
                        "3. Main conclusions or takeaways\n\n"
                        "Transcript: {transcript}"
                    )
                    chain = prompt | llm | StrOutputParser()
                    st.session_state.summary = chain.invoke({"transcript": doc.page_content})
                    st.rerun()
        else:
            st.markdown(st.session_state.summary)
            if st.button("Regenerate Summary"):
                st.session_state.summary = ""
                st.rerun()

    # --- TAB 2: TUTOR CHATBOT ---
    with tab2:
        st.header("Tutor Chatbot")
        st.write("Ask any questions about the video!")
        
        # Display chat history
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat input
        if prompt := st.chat_input("What is your doubt?"):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    llm = get_llm()
                    chat_prompt = ChatPromptTemplate.from_messages([
                        ("system", "You are a helpful, expert tutor. You have been provided with the transcript of a video. "
                                   "Answer the user's questions based primarily on the transcript. If the answer is not in the transcript, "
                                   "you can use your general knowledge but mention that it wasn't explicitly covered in the video.\n\n"
                                   "Transcript: {transcript}"),
                        ("human", "{question}")
                    ])
                    chain = chat_prompt | llm | StrOutputParser()
                    response = chain.invoke({
                        "transcript": doc.page_content,
                        "question": prompt
                    })
                    st.markdown(response)
                    st.session_state.chat_history.append({"role": "assistant", "content": response})

    # --- TAB 3: INTERACTIVE QUIZ ---
    with tab3:
        st.header("Interactive Quiz")
        if st.session_state.quiz_data is None:
            if st.button("Generate Quiz"):
                with st.spinner("Generating quiz questions from transcript..."):
                    llm = get_llm()
                    quiz_prompt = ChatPromptTemplate.from_template(
                        "You are an expert educator. Create a 3-question multiple choice quiz based strictly on the following transcript. "
                        "Return ONLY a valid JSON object in this exact format (do not include any other text, markdown formatting like ```json, or explanations):\n"
                        '{{"questions": [{{"question": "What is...?", "options": ["A", "B", "C", "D"], "answer": "B"}}]}}\n\n'
                        "Transcript: {transcript}"
                    )
                    chain = quiz_prompt | llm | StrOutputParser()
                    response = chain.invoke({"transcript": doc.page_content})
                    try:
                        # Clean up response in case LLM added markdown code blocks
                        response = response.strip()
                        if response.startswith("```json"):
                            response = response[7:]
                        if response.startswith("```"):
                            response = response[3:]
                        if response.endswith("```"):
                            response = response[:-3]
                            
                        quiz_json = json.loads(response.strip())
                        st.session_state.quiz_data = quiz_json
                        # Initialize user answers
                        st.session_state.user_answers = {}
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to generate quiz. The AI returned an invalid format. Please try again. Error: {e}")
                        st.write("Raw response:", response)
        else:
            st.write("Test your knowledge!")
            with st.form("quiz_form"):
                for i, q in enumerate(st.session_state.quiz_data.get("questions", [])):
                    st.markdown(f"**Q{i+1}. {q['question']}**")
                    user_ans = st.radio(f"Options for Q{i+1}", q['options'], key=f"q_{i}")
                    st.session_state.user_answers[str(i)] = user_ans
                    st.write("---")
                
                submitted = st.form_submit_button("Submit Answers")
                
            if submitted:
                score = 0
                for i, q in enumerate(st.session_state.quiz_data.get("questions", [])):
                    correct_ans = q['answer']
                    user_ans = st.session_state.user_answers[str(i)]
                    if user_ans == correct_ans:
                        score += 1
                        st.success(f"**Q{i+1}: Correct!** ({correct_ans})")
                    else:
                        st.error(f"**Q{i+1}: Incorrect.** You chose '{user_ans}', but the correct answer is '{correct_ans}'.")
                
                st.info(f"**Your Score: {score} / {len(st.session_state.quiz_data.get('questions', []))}**")
                
            if st.button("Generate New Quiz"):
                st.session_state.quiz_data = None
                st.rerun()
else:
    st.info("👈 Please enter a YouTube URL or search a topic in the sidebar to load the video transcript.")
