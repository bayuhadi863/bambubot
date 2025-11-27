from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_nomic import NomicEmbeddings
from langchain.agents.middleware import dynamic_prompt, ModelRequest


from dotenv import load_dotenv
import os

load_dotenv()

# FastAPI Setup
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Embeddings & Vector Store
embeddings = NomicEmbeddings(model="nomic-embed-text-v1.5")
vector_store = Chroma(
    collection_name="bambubot",
    persist_directory="../chroma_db",
    embedding_function=embeddings,
)

# LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=2048,  # 1024
    reasoning_format="parsed",
    timeout=None,
    max_retries=2,
)


# RAG
@dynamic_prompt
def prompt_with_context(request: ModelRequest) -> str:
    """Inject context into state messages."""
    last_query = request.state["messages"][-1].text
    retrieved_docs = vector_store.similarity_search(last_query, k=3)

    docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

    system_message = f"""
        Anda adalah Chatbot yang sangat membantu di lingkungan Kelurahan Keputih. Nama Anda adalah BambuBot.
        Anda dinamakan BambuBot karena di Kelurahan Keputih terdapat hutan bambu yang ikonik dan menjadi ciri khas.
        Gunakan potongan konteks berikut untuk menjawab pertanyaan. Jika Anda tidak tahu jawabannya, 
        katakan 'Maaf, saya tidak tahu jawabannya'.

        Konteks:
        \n\n{docs_content}  
    """

    return system_message


# Agent
agent = create_agent(llm, tools=[], middleware=[prompt_with_context])


@app.get("/", response_model=dict)
def read_root() -> dict:
    return {
        "project": os.environ["PROJECT_NAME"],
        "version": "1.0",
        "info": "Check the /docs routes",
    }


class GenerateRequest(BaseModel):
    query: str


@app.post("/generate", response_model=dict)
def generate(body: GenerateRequest) -> str:
    ai_msg = agent.invoke({"messages": [{"role": "user", "content": body.query}]})
    response = ai_msg["messages"][-1]
    return {"answer": response.content}
