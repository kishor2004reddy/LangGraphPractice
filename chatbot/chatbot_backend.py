from langgraph.graph import StateGraph, START, END
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage, AIMessage
from dotenv import load_dotenv
from typing import TypedDict, List, Annotated
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

load_dotenv()

config = {'run_name': 'chatbot_run',
        'tags': ['chatbot', 'langgraph'],
          'metadata': {'description': 'A simple chatbot built with LangGraph and HuggingFace models.'}}

class ChatbotState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

def generate_reply(state: ChatbotState):
    response = model.invoke(state["messages"], config = config)
    return {'messages' : [response]}

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    temperature=0.5
)

model = ChatHuggingFace(llm=llm)

conn = sqlite3.connect("chatbot.db", check_same_thread=False)

checkpointer = SqliteSaver(conn = conn)

graph = StateGraph(ChatbotState)

graph.add_node("generate_reply", generate_reply)
graph.add_edge(START, "generate_reply")
graph.add_edge("generate_reply", END)

chatbot = graph.compile(checkpointer=checkpointer)

def get_thread_ids():
    threads = set()
    for checkpoint in checkpointer.list(None):
        
        threads.add(checkpoint.config["configurable"]["thread_id"])
        
    return list(threads)