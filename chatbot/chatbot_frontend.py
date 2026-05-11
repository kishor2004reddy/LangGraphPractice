import streamlit as st
from chatbot_backend import chatbot, get_thread_ids
from langchain.messages import HumanMessage, AIMessage
import uuid
import os

os.environ["LANGCHAIN_PROJECT"] = "chatbot"


# CONFIG = {'configurable': {"thread_id": THREAD_ID}}

# **************** Util Functions *******************

def generate_thread_id():
    thread_id = str(uuid.uuid4())
    st.session_state["threads"].append(thread_id)
    return thread_id

def get_thread_name(thread_id):
    """Get a friendly name for the thread based on first user message"""
    config = {"configurable": {"thread_id": thread_id}}
    try:
        msg_history = chatbot.get_state(config=config).values["messages"]
        # Find first human message
        for msg in msg_history:
            if isinstance(msg, HumanMessage):
                # Take first 50 characters of first message
                return msg.content[:50] + ("..." if len(msg.content) > 50 else "")
    except KeyError:
        pass
    return thread_id[:8] + "..."  # Fallback to shortened ID

# ************* Session setup *************

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

if "threads" not in st.session_state:
    st.session_state["threads"] = get_thread_ids()

if "thread_id" not in st.session_state:
    st.session_state ["thread_id"] = generate_thread_id()




# *********************** Side Bar UI ************************

st.sidebar.title("Langgraph Chatbot")

if st.sidebar.button("New Chat"):
    thread_id = generate_thread_id()
    st.session_state["chat_history"] = []
    st.session_state["thread_id"] = thread_id

st.sidebar.divider()
st.sidebar.header("Recent Chats")

for thread_id in st.session_state["threads"][::-1]:
    thread_name = get_thread_name(thread_id)
    if st.sidebar.button(thread_name, key=thread_id):
        
        st.session_state["chat_history"] = []
        st.session_state["thread_id"] = thread_id

        config = {"configurable": {"thread_id": thread_id}}
        try:
            msg_history = chatbot.get_state(config=config).values["messages"]
        except KeyError:
            msg_history = []
            
        chat_history = []
        for msg in msg_history:
            if isinstance(msg, HumanMessage):
                chat_history.append({"role": "human", "content": msg.content})
            elif isinstance(msg, AIMessage):
                chat_history.append({"role": "assistant", "content": msg.content})

        st.session_state["chat_history"] = chat_history

# Display all previous messages
for message in st.session_state["chat_history"]:
    with st.chat_message(name=message["role"]):
        st.write(message["content"])


# ************** Main UI *************************
user_input = st.chat_input("Type here")

if user_input:
    # Add and display user message
    st.session_state["chat_history"].append({"role": "human", "content": user_input})
    with st.chat_message("human"):
        st.write(user_input)

    # Generate and display AI response
    with st.chat_message("assistant"):
        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config={"configurable": {"thread_id": st.session_state["thread_id"]}},
                stream_mode="messages"
            ):
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())
    
    # Add AI response to history AFTER displaying it
    st.session_state["chat_history"].append({"role": "assistant", "content": ai_message})
