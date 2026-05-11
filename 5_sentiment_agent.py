from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from typing import Literal, Optional

from langgraph.graph import StateGraph, START, END

load_dotenv()

class SentimentOutput(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(description="The sentiment of the text")

class DiagnosisSchema(BaseModel):
    issue_type: str = Field(description="The type of the issue according to the review")
    tone: str = Field(description="Tone of the review")
    urgency: int = Field(description="Urgency of the review in scale 0 to 10", ge=0, le=10)


class AgentState(BaseModel):
    review: str = Field(description="The review text")
    sentiment: Literal['positive', 'negative'] = Field(description="The sentiment of the review", default=None)
    issue_type: Optional[str] = Field(description="The type of the issue according to the review", default=None)
    tone: Optional[str] = Field(description="Tone of the review", default=None)
    urgency: Optional[int] = Field(description="Urgency of the review in scale 0 to 10", ge=0, le=10, default=None)
    reply: str = Field(description="Reply to the review", default=None)

def find_sentiment(state: AgentState):
    chain = template1 | model | parser
    result = chain.invoke({'text': state.review})
    return {'sentiment': result.sentiment}

def check_sentiment(state: AgentState):
    if state.sentiment == 'positive':
        return "positive_response"
    elif  state.sentiment == 'negative':
        return "run_diagnosis"

def positive_response(state: AgentState):
    template = PromptTemplate(
        template="Give a reply for this review - {review}",
        input_variables=['review']
    )
    prompt = template.invoke({'review': state.review})
    result = model.invoke(prompt).content
    return {'reply': result}

def run_diagnosis(state: AgentState):
    diagnosis_parser = PydanticOutputParser(pydantic_object=DiagnosisSchema)
    template = PromptTemplate(
        template="Give a diagnosis(issue type, tone, urgency) for this review - {review} \n {format_instructions}",
        input_variables=['review'],
        partial_variables={'format_instructions' : diagnosis_parser.get_format_instructions()}
    )
    prompt = template.invoke({'review': state.review})
    result = model.invoke(prompt).content
    diagnosis = diagnosis_parser.invoke(result)
    return {
        'issue_type': diagnosis.issue_type,
        'tone': diagnosis.tone,
        'urgency': diagnosis.urgency
    }

def negative_response(state: AgentState):
    template = PromptTemplate(
        template="Give a 5 lines reply for this review - {review} \n The review has the following issue type - {issue_type}, tone - {tone} and urgency - {urgency}",
        input_variables=['review', 'issue_type', 'tone', 'urgency']
    )
    prompt = template.invoke({
        'review': state.review,
        'issue_type': state.issue_type,
        'tone': state.tone,
        'urgency': state.urgency
    })
    result = model.invoke(prompt).content
    return {'reply': result}

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

parser = PydanticOutputParser(pydantic_object=SentimentOutput)

template1 = PromptTemplate(
    template="Give the sentiment of the following text - {text} \n {format_instructions}",
    input_variables= ['text'],
    partial_variables={'format_instructions' : parser.get_format_instructions()}
)

graph = StateGraph(AgentState)

graph.add_node("find_sentiment", find_sentiment)
graph.add_node("positive_response", positive_response)
graph.add_node("run_diagnosis", run_diagnosis)
graph.add_node("negative_response", negative_response)

graph.add_edge(START, "find_sentiment")
graph.add_conditional_edges("find_sentiment", check_sentiment)
graph.add_edge("positive_response", END)
graph.add_edge("run_diagnosis", "negative_response")
graph.add_edge("negative_response", END)

workflow = graph.compile()

text = "I was disappointed with this shirt. The fabric feels rough and uncomfortable on the skin, and it doesn’t breathe well, making it unpleasant to wear for long periods. The stitching is poor, with loose threads visible after just a few uses. The fit is also inconsistent—it runs tighter than expected and doesn’t match the size chart. After a couple of washes, the color started fading and the shirt lost its original shape. Overall, the quality does not justify the price, and I wouldn’t recommend it."

result = workflow.invoke({'review': text})
print(result)
print(result['sentiment'])
print(result['issue_type'])
print(result['tone'])
print(result['urgency'])
print(result['reply'])


