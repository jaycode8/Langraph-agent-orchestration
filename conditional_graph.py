from typing import Optional, List
from langgraph.graph import StateGraph, END, START
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

# The state
class GraphState(BaseModel):
    question: str
    context: Optional[List[Document]] = None
    answer: Optional[str] = None

# llm and vector store initialization
llm = GoogleGenerativeAI(model="gemini-1.5-flash")
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
docs = [
    Document(page_content="Kenya gained independence from British colonial rule on December 12, 1963, with Jomo Kenyatta becoming the first president."),
    Document(page_content="The Great Rift Valley, which runs through Kenya, is a major geographical and cultural landmark formed by tectonic activity."),
    Document(page_content="Kenya’s Mau Mau Uprising in the 1950s was a significant resistance movement against colonial oppression."),
    Document(page_content="Swahili and English are the official languages of Kenya, reflecting its colonial history and regional identity."),
    Document(page_content="M-Pesa, launched in 2007 by Safaricom, enabled millions of Kenyans to access mobile banking and revolutionized financial inclusion."),
    Document(page_content="Kenya's Vision 2030 development agenda focuses on transforming the country into an industrializing middle-income nation."),
    Document(page_content="Nairobi is not only Kenya’s capital city but also a major hub for international organizations, including the UN Environment Programme."),
    Document(page_content="Kenya is known for its diverse ethnic groups, including the Kikuyu, Luo, Luhya, Kalenjin, and Maasai, each with distinct cultural traditions."),
    Document(page_content="Kenya's economy is driven by agriculture, tourism, and a fast-growing ICT sector, often referred to as Silicon Savannah."),
    Document(page_content="The Standard Gauge Railway (SGR), connecting Mombasa to Nairobi, is one of Kenya's largest infrastructure projects in recent history."),
    Document(page_content="The Kenyan coastal city of Mombasa has a rich Swahili culture and was historically an important port in Indian Ocean trade."),
    Document(page_content="The Kenyan education system follows a competency-based curriculum introduced to prepare students for a dynamic global economy."),
    Document(page_content="Lake Victoria, shared by Kenya, Uganda, and Tanzania, is the world’s largest tropical lake and a vital resource for the region."),
    Document(page_content="Kenya’s 2010 constitution introduced devolution, creating 47 counties with semi-autonomous governments to improve service delivery."),
    Document(page_content="The Turkana region in northern Kenya has become a focus of interest due to oil discoveries and geothermal potential."),
    Document(page_content="The Kenyan flag features black for the people, red for the struggle for freedom, green for the land, and white stripes symbolizing peace.")
]
vector_store = Chroma.from_documents(
    documents=docs, embedding=embeddings
)

# Defining nodes
def retrieve(state: GraphState):
    print("---NODE: RETRIEVE---")
    question = state.question
    docs = vector_store.similarity_search(question)
    return {"context": docs}

def generate(state: GraphState):
    print("---NODE: GENERATE---")
    question = state.question
    context_str = "\n\n".join([doc.page_content for doc in state.context])
    prompt = ChatPromptTemplate.from_template(""" 
		You are a helpful assistant. Use the provided context to answer the question. If you don't know the answer, say "I don't know". 
		Question: {question} 
		Context: {context} 
		""")
    chain = prompt | llm
    response = chain.invoke({"question": question, "context": context_str})
    return {"answer": response}

def route_question(state: GraphState):
    print("---ROUTER: DECIDING NEXT STEP---")
    question = state.question
    if "kenya" in question.lower():
        print("Question about Kenya found. Routing to 'retrieve'.")
        return "retrieve"
    else:
        print("Question not about Kenya. Routing to 'generate_direct'.")
        return "generate_direct"

def generate_direct(state: GraphState):
    print("---NODE: GENERATE DIRECT---")
    question = state.question
    prompt = ChatPromptTemplate.from_template("Answer the following question: {question}")
    chain = prompt | llm
    response = chain.invoke({"question": question})
    return {"answer": response}

# def route_decision(state: GraphState) -> str:
#     """
#     This is a router function that determines the next node.
#     It returns a string representing the next node's name.
#     """
#     if "kenya" in state.question.lower():
#         return "retrieve"
#     else:
#         return "generate_direct"

# building the graph
graph_builder = StateGraph(GraphState)

graph_builder.add_node("retrieve", retrieve)
graph_builder.add_node("generate", generate)
graph_builder.add_node("generate_direct", generate_direct)

# conditional edge
graph_builder.add_conditional_edges(
    START,
    route_question,
    {
        "retrieve": "retrieve",
        "generate_direct": "generate_direct"
    }
)

# Add the rest of the edges
graph_builder.add_edge("retrieve", "generate")
graph_builder.add_edge("generate", END)
graph_builder.add_edge("generate_direct", END)

graph = graph_builder.compile()
# question = "whats kenya's vision 2030?"
question = "when did uganda gain independence" # test question outside the context to see reaction
final_state = graph.invoke({"question":question})

print("\n--- FINAL STATE ---")
print(f"Question: {final_state['question']}")
print(f"Answer: {final_state['answer']}")
print("="*50)
