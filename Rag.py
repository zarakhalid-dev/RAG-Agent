import os
from dotenv import load_dotenv

load_dotenv()  # Load variables from .env file

import streamlit as st
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_groq import ChatGroq

# =========================================================
# 0. PAGE CONFIG (must be the first Streamlit command)
# =========================================================
st.set_page_config(
    page_title="CS604 Book Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# 1. API Keys (loaded from .env)
# =========================================================
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

if not PINECONE_API_KEY or not GROQ_API_KEY:
    st.error("❌ Missing API keys. Please check your .env file has PINECONE_API_KEY and GROQ_API_KEY set.")
    st.stop()

# =========================================================
# 2. Book Table of Contents (shown to the user as reference)
# =========================================================
TOPICS = [
    ("01", "Introduction to Operating System", 1),
    ("02", "Types of Operating System", 4),
    ("03", "Components, Services and Structures of Operating System", 10),
    ("04", "Introduction to Unix / Linux Interface", 18),
    ("05", "Processes", 25),
    ("06", "Process Management & Scheduling", 35),
    ("07", "Inter-Process Communication", 39),
    ("08", "Unix / Linux Inter Process Communication Tools - 1", 43),
    ("09", "Unix / Linux Inter Process Communication Tools - 2", 49),
    ("10", "Input - Output in UNIX / Linux", 55),
    ("11", "Use of FIFO & Process Management in UNIX", 60),
    ("12", "Threads - 1", 65),
    ("13", "Threads - 2", 70),
    ("14", "Short Term Scheduler / Dispatcher", 77),
    ("15", "Process Scheduling Algorithms - 1", 82),
    ("16", "Process Scheduling Algorithms - 2", 85),
    ("17", "UNIX Process Management & Scheduling", 89),
    ("18 & 19", "Algorithm Evaluation, Critical Section Problem", 95),
    ("20", "Critical Section Problems and Solutions", 101),
    ("21", "Hardware Solutions for Critical Section Problem", 105),
    ("22", "Hardware Solutions for Critical Section Problem", 107),
    ("23", "Deadlocks and Starvation", 110),
    ("24", "Semaphores", 114),
    ("25", "Classical IPC Problems - 1", 120),
    ("26", "Classical IPC Problems - 2", 125),
    ("27", "Deadlock Handling", 132),
    ("28", "Deadlock Avoidance", 136),
    ("29", "Deadlock Detection and Recovery", 144),
    ("30", "Memory Management - 1", 150),
    ("31", "Memory Management - 2", 156),
    ("32", "Paging - 1", 161),
    ("33", "Paging - 2", 165),
    ("34", "Paging - 3", 169),
    ("35", "Hardware Support in Paging", 174),
    ("36", "Segmentation", 179),
    ("37", "Virtual Memory", 184),
    ("38", "Demand Paging", 192),
    ("39", "Page Replacement Algorithms - 1", 196),
    ("40", "Page Replacement Algorithms - 2", 201),
    ("41", "Thrashing", 207),
    ("42", "Files and Directories", 214),
    ("43", "File Systems", 222),
    ("44", "File Protection and Allocation", 229),
    ("45", "Disk Space Management", 236),
]

# =========================================================
# 3. Custom CSS (professional academic look)
# =========================================================
st.markdown("""
<style>
    /* Overall background */
    .stApp {
        background-color: #f7f5f0;
    }

    /* Header */
    .main-header {
        font-family: 'Georgia', serif;
        font-size: 2.1rem;
        font-weight: 700;
        color: #1a2e4a;
        border-bottom: 3px solid #1a2e4a;
        padding-bottom: 0.5rem;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-family: 'Georgia', serif;
        color: #5c6b7a;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #1a2e4a;
    }
    section[data-testid="stSidebar"] * {
        color: #f0ede4 !important;
    }
    section[data-testid="stSidebar"] .stButton button {
        background-color: #24405f;
        color: #f0ede4;
        border: none;
        border-radius: 6px;
        text-align: left;
        padding: 8px 10px;
        font-size: 0.85rem;
        width: 100%;
        margin-bottom: 4px;
    }
            
            section[data-testid="stSidebar"] button:hover {
    background: #24405f !important;
    color: white !important;
    box-shadow: none !important;
    transform: none !important;
}
   

    /* Chat bubbles */
    .user-bubble {
        background-color: #1a2e4a;
        color: #ffffff;
        padding: 12px 16px;
        border-radius: 12px 12px 0 12px;
        margin: 8px 0;
        max-width: 80%;
        margin-left: auto;
        font-size: 0.95rem;
    }
    .assistant-bubble {
        background-color: #ffffff;
        color: #1a2e4a;
        padding: 14px 18px;
        border-radius: 12px 12px 12px 0;
        margin: 8px 0;
        max-width: 85%;
        border: 1px solid #e0ddd3;
        font-size: 0.95rem;
        line-height: 1.5;
    }

    /* Input box */
    .stTextInput input {
        border-radius: 8px;
        border: 1px solid #c9c4b8;
        padding: 10px;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# 4. Cache expensive resources (model + Pinecone connection)
# =========================================================
@st.cache_resource(show_spinner="Connecting to the knowledge base...")
def load_agent():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index("cs604book-rag")
    vector_store = PineconeVectorStore(index=index, embedding=embeddings)
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    @tool
    def retrieve_context(query: str) -> str:
        """Search the book knowledge base and return relevant context to answer the user's question."""
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant context found."
        return "\n\n".join(f"[Source {i+1}]: {d.page_content}" for i, d in enumerate(docs))

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)

    return create_agent(
        model=llm,
        tools=[retrieve_context],
        system_prompt=(
            "You are a helpful teaching assistant for the CS604 Operating Systems book. "
            "Always use the retrieve_context tool to fetch relevant information before "
            "answering questions about the book.\n\n"
            "SCOPE RULE: Only answer questions that relate to this Operating Systems book "
            "(processes, scheduling, IPC, threads, deadlocks, memory management, paging, "
            "file systems, UNIX/Linux, etc.). If the retrieved context is empty or the "
            "question is clearly unrelated to Operating Systems (general trivia, coding "
            "help unrelated to OS, personal questions, other subjects), politely decline "
            "and say: \"I can only answer questions related to the CS604 Operating System "
            "book. Please ask something from the book's topics.\" Do not answer from outside "
            "knowledge in that case.\n\n"
            "MCQ / QUIZ RULE: When asked to make MCQs or a quiz, format EVERY question like this, "
            "with clear line breaks (never run options together in one paragraph):\n\n"
            "**Q1. <question text>**\n"
            "a) <option>\n"
            "b) <option>\n"
            "c) <option>\n"
            "d) <option>\n\n"
            "**Answer:** <correct option letter and text>\n\n"
            "Leave a blank line between each question block. Always include the "
            "options for every question the user asks for.\n\n"
            "SUMMARY RULE: When asked to summarize a topic, use short bullet points with "
            "bold sub-headings for key sub-concepts rather than one long paragraph, so it's "
            "easy to scan. This app cannot generate actual images/infographics — if the user "
            "asks for a 'photo' or 'infographic' summary, give them a clean, well-structured "
            "bullet-point summary instead and mention that visual image generation isn't "
            "available here."
        ),
    )

agent = load_agent()

# =========================================================
# 5. Session state
# =========================================================
if "history" not in st.session_state:
    st.session_state.history = []
if "input_counter" not in st.session_state:
    st.session_state.input_counter = 0          # forces a fresh text_input widget each time
if "default_value" not in st.session_state:
    st.session_state.default_value = ""         # pre-fill text for the NEXT fresh widget
if "selected_topic" not in st.session_state:
    st.session_state.selected_topic = None


def reset_input(new_default: str = ""):
    """Force the text_input to become a brand-new widget with a clean/prefilled value."""
    st.session_state.default_value = new_default
    st.session_state.input_counter += 1


def run_query(question: str):
    """Send a question straight to the agent and store the exchange in history."""
    st.session_state.history.append(("user", question))
    with st.spinner("Thinking..."):
        response = agent.invoke({"messages": [{"role": "user", "content": question}]})
        answer = response["messages"][-1].content
    st.session_state.history.append(("assistant", answer))
    reset_input("")

# =========================================================
# 6. Sidebar — Table of Contents
# =========================================================
with st.sidebar:
    st.markdown("### 📖 CS604 — Operating System")
    st.markdown("Tap a topic, then choose what you want in the main panel.")
    st.markdown("---")
    for lec_no, title, page in TOPICS:
        label = f"L{lec_no} · {title}"
        if st.button(label, key=f"topic_{lec_no}_{page}", use_container_width=True):
            st.session_state.selected_topic = title
            st.rerun()

# =========================================================
# 7. Main area
# =========================================================
st.markdown('<div class="main-header">📚 CS604 Book RAG Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Ask any question about the Operating Systems book — '
    'browse topics in the sidebar if you\'re not sure where to start.</div>',
    unsafe_allow_html=True,
)

# Show chat history
for role, text in st.session_state.history:
    css_class = "user-bubble" if role == "user" else "assistant-bubble"
    icon = "🧑" if role == "user" else "🤖"
    st.markdown(f'<div class="{css_class}">{icon} {text}</div>', unsafe_allow_html=True)

# Quick actions for the currently selected sidebar topic
if st.session_state.selected_topic:
    st.markdown(f"**Selected topic:** {st.session_state.selected_topic}")
    qa1, qa2, qa3, qa4 = st.columns(4)
    with qa1:
        if st.button("📘 Explain", use_container_width=True):
            run_query(f"Explain the topic: {st.session_state.selected_topic}")
            st.rerun()
    with qa2:
        if st.button("📝 Summarize", use_container_width=True):
            run_query(f"Summarize the topic: {st.session_state.selected_topic}")
            st.rerun()
    with qa3:
        if st.button("❓ Make MCQs", use_container_width=True):
            run_query(f"Make 5 MCQs with options and answers on: {st.session_state.selected_topic}")
            st.rerun()
    with qa4:
        if st.button("✖ Clear selection", use_container_width=True):
            st.session_state.selected_topic = None
            st.rerun()

# Input row — key includes a counter so the widget resets cleanly after every send
widget_key = f"query_input_{st.session_state.input_counter}"
query = st.text_input(
    "Type your question here...",
    value=st.session_state.default_value,
    key=widget_key,
    label_visibility="collapsed",
    placeholder="e.g. What is the difference between paging and segmentation?",
)

col1, col2 = st.columns([1, 5])
with col1:
    send = st.button("Ask ➤", use_container_width=True)

if send and query.strip():
    run_query(query.strip())
    st.rerun()