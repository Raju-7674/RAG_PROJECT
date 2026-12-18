from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_classic.retrievers import BM25Retriever,EnsembleRetriever
from langchain_core.documents import Document
import os
from dotenv import load_dotenv

load_dotenv()

embeddings = OllamaEmbeddings(model="embeddinggemma", base_url=os.getenv("OLLAMA_BASE_URL"))

from langchain_core.documents import Document

documents = [
    Document(
        page_content="Vector search finds relevant documents using numerical embeddings and semantic similarity.",
        metadata={"topic": "vectors"}
    ),
    Document(
        page_content="BM25 is a keyword-based search algorithm that ranks documents based on matching terms.",
        metadata={"topic": "keywords"}
    ),
    Document(
        page_content="Ensemble retrieval combines multiple search methods to improve retrieval accuracy.",
        metadata={"topic": "ensemble"}
    ),
    Document(
        page_content="Semantic search understands the meaning of queries instead of matching exact words.",
        metadata={"topic": "semantics"}
    ),
    Document(
        page_content="Transaction ID: TX901, Account ID: A501, Amount: 12000, Status: Successful",
        metadata={"topic": "transactions"}
    ),
    Document(
        page_content="Server ID: S301, IP Address: 172.16.0.5, Port: 8080, Status: Running",
        metadata={"topic": "servers"}
    )
]

print(f"loaded {len(documents)} documents")

vector_store = Chroma.from_documents(
    documents,
    embeddings,
    collection_name="hybrid_test"
)

vector_retriever = vector_store.as_retriever(search_kwargs={"k":3})

print("Vector Retriever Ready")


BM25_retriever = BM25Retriever.from_documents(
    documents,
    k=3
)

print("BM25 Retriever ready")

ensemble = EnsembleRetriever(
    retrievers=[BM25_retriever,vector_retriever],
    weights=[0.5,0.5]
)

print("hybrid retriever ready")

def test_query(query,name,retriever):
    results = retriever.invoke(query)
    print(f"{name}-{query}\n")
    for i,doc in enumerate(results[:3]):
        preview  = doc.page_content[:80]
        print(f"{i+1}. {preview}")
    return results

test_queries = [
    "how does semantic search find relavant documents?",
"Explain keyword-based document ranking using BM25.",
"Find information about transaction ID TX901.",
" Which server has IP address 172.16.0.5?",
" How does ensemble retrieval improve search accuracy?"
]

for query in test_queries:

    print("=" *60)
    vector_results = test_query(query,"Vector",vector_retriever)
    BM25results=test_query(query,"BM25",BM25_retriever)
    nsemble_results=test_query(query,"ENSEMBLE",ensemble)
