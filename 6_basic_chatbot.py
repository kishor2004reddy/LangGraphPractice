from langgraph.graph import StateGraph, START, END
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from typing import TypedDict, List, Annotated
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

class ChatbotState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

def generate_reply(state: ChatbotState):
    
    response = model.invoke(state["messages"]).content
    return {'messages' : [AIMessage(response)]}

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    temperature=0.5
)

model = ChatHuggingFace(llm=llm)

checkpoint = MemorySaver()

graph = StateGraph(ChatbotState)

graph.add_node("generate_reply", generate_reply)
graph.add_edge(START, "generate_reply")
graph.add_edge("generate_reply", END)

workflow = graph.compile(checkpointer=checkpoint)

thread_id = 1

while True:
    user_input = input("User : ")
    if user_input.strip().lower() in ['exit', 'quit', 'bye']:
        break
    config = {'configurable': {'thread_id': thread_id}}
    state = workflow.invoke({"messages": [HumanMessage(content=user_input)]}, config=config)
    response = state["messages"][-1].content
    print("AI : ", response)
    
state_snapshot = workflow.get_state(
    config={"configurable": {"thread_id": thread_id}}
)

print(state_snapshot.values["messages"])