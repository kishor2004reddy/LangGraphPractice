from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from typing import TypedDict

class BlogState(TypedDict):
    topic: str
    outline: str
    blog_content: str

def get_topic(state: BlogState) -> BlogState:
    topic = input("Enter the Blog Topic: ")
    state["topic"] = topic
    return state

def outline_blog(state: BlogState) -> BlogState:
    prompt = f"You are a Excellent Blog Outliner. You plan, organize and structure a topic and create a blog outline. This is the Topic: {state['topic']}. Generate a Blog Outline."
    state["outline"] = model.invoke(prompt).content
    return state

def generate_blog(state: BlogState) -> BlogState:
    prompt = f"You are a Blog Generator. This is the topic {state['topic']} and this is outline of the blog {state['outline']}. Generate a blog."
    state["blog_content"] = model.invoke(prompt).content
    return state

load_dotenv()

llm = HuggingFaceEndpoint(repo_id = "meta-llama/Meta-Llama-3-8B-Instruct", temperature=0.7)
model = ChatHuggingFace(llm=llm)


graph = StateGraph(BlogState)

graph.add_node("Get_Topic", get_topic)
graph.add_node("Blog_Outliner", outline_blog)
graph.add_node("Blog_Generator", generate_blog)

graph.add_edge(START, "Get_Topic")
graph.add_edge("Get_Topic", "Blog_Outliner")
graph.add_edge("Blog_Outliner", "Blog_Generator")
graph.add_edge("Blog_Generator", END)

workflow = graph.compile()

output_state = workflow.invoke({})
print("Outline********************************\n", output_state["outline"])
print("Blog********************************\n", output_state["blog_content"])