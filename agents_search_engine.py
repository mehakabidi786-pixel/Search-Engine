import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun
from langchain.agents import initialize_agent, AgentType
from langchain.callbacks import StreamlitCallbackHandler
import os
from dotenv import load_dotenv
import ddgs

# Load environment variables
load_dotenv()

# UI Custom Styling
st.markdown(
    """
    <style>
    h1 {
        font-size: 24px !important;
        text-align: left;
        text-decoration: underline;
    }
    .stMarkdown, .stTextInput, .stChatMessage, .stSidebar {
        font-size: 14px !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Wrappers
arxiv_wrapper = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=500)
arxiv = ArxivQueryRun(api_wrapper=arxiv_wrapper)

wiki_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=500)
wiki = WikipediaQueryRun(api_wrapper=wiki_wrapper)

search = DuckDuckGoSearchRun(name="Search")

# Title
st.title("Search Engine using Tools and Agents")

# Sidebar Settings
st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Please enter Groq API Key:", type="password")

#Multi-Chat Tabs
st.sidebar.title("Conversations")

if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = {
        "Default Chat": [
            {"role": "assistant", "content": "Hi, I am your assistant. How can I help you?"}
        ]
    }
    st.session_state.active_chat = "Default Chat"

# Select active chat
chat_names = list(st.session_state.chat_sessions.keys())
selected_chat = st.sidebar.radio("Select Chat", chat_names)

if selected_chat != st.session_state.active_chat:
    st.session_state.active_chat = selected_chat

# Create new chat
new_chat_name = st.sidebar.text_input("New Chat Name")
if st.sidebar.button("➕ Create New Chat") and new_chat_name:
    if new_chat_name not in st.session_state.chat_sessions:
        st.session_state.chat_sessions[new_chat_name] = [
            {"role": "assistant", "content": "New chat started! How can I help you?"}
        ]
        st.session_state.active_chat = new_chat_name

# Active messages shortcut
messages = st.session_state.chat_sessions[st.session_state.active_chat]

#Display Messages 
for msg in messages:
    st.chat_message(msg["role"]).write(msg["content"])

#User Input
if prompt := st.chat_input(placeholder="Please type your question here"):
    messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    llm = ChatGroq(groq_api_key=api_key, model_name="gemma2-9b-it")
    tools = [search, arxiv, wiki]

    search_agent = initialize_agent(
        tools,
        llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        handle_parsing_errors=True
    )

    with st.chat_message("assistant"):
        st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)

        response = search_agent.run(prompt, callbacks=[st_cb])

        messages.append({"role": "assistant", "content": response})
        st.write(response)

st.markdown(
    """
    <style>
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: #f9f9f9;
        color: #666;
        text-align: center;
        font-size: 13px;
        padding: 8px 0;
        border-top: 1px solid #eaeaea;
        z-index: 100;
    }
    </style>
    <div class="footer">
        Developed by <b>Mehak Abidi</b>
    </div>
    """,
    unsafe_allow_html=True
)








