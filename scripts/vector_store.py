import pandas as pd
from langchain_chroma import Chroma
from langchain_nomic import NomicEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

# Prepare dataset
kependudukan = pd.read_csv("data/kependudukan_klampid2.csv").drop(columns=["No"])
non_kependudukan = pd.read_csv("data/non_kependudukan_ssw.csv").drop(columns=["No"])
pertanyaan_lain = pd.read_csv("data/pertanyaan_lain.csv").drop(columns=["No"])

dataset = (
    pd.concat([kependudukan, non_kependudukan, pertanyaan_lain])
    .reset_index()
    .drop(columns=["index"])
)

# Create Document
docs = []
ids = []
for idx, row in dataset.iterrows():
    doc = Document(page_content=row["Pertanyaan"] + "\n\n" + row["Jawaban"])
    ids.append(str(idx))
    docs.append(doc)

# Store Vector to Chroma
embeddings = NomicEmbeddings(model="nomic-embed-text-v1.5")
vector_store = Chroma(
    collection_name="bambubot",
    persist_directory="chroma_db_2",
    embedding_function=embeddings,
)

_ = vector_store.add_documents(documents=docs, ids=ids)

# Testing
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

question = "Bagaimana cara mengurus akta kelahiran"

retriever.invoke(question)