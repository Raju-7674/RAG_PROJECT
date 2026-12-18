from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel,Field
from typing import List
from dotenv import __main__, load_dotenv
import tempfile
import os

from typer import prompt

load_dotenv()

embedding_model = OllamaEmbeddings(
    model="embeddinggemma",
    base_url=os.getenv("OLLAMA_BASE_URL")
)


KNOWLEDGE_BASE = """
LangChain is a framework for developing applications powered by large language models.
It provides tools and components to connect LLMs with external data sources and APIs.
LangChain supports different language models such as OpenAI, Gemini, and Ollama models.
A prompt template helps structure instructions and user inputs before sending them to an LLM.
Document loaders are used to load information from PDFs, text files, websites, and other sources.
Text splitters divide large documents into smaller chunks for efficient processing.
RecursiveCharacterTextSplitter splits text using a hierarchy of separators.
Chunk size determines the maximum size of each text chunk.
Chunk overlap maintains some repeated text between consecutive chunks.
Embeddings convert text into numerical vectors that represent semantic meaning.
Embedding models are used to generate vectors for documents and user queries.
Vector databases store embeddings and help retrieve semantically related information.
ChromaDB is an open-source vector database used in AI applications.
FAISS is a library developed for efficient similarity search and clustering of dense vectors.
Similarity search retrieves document chunks that are semantically related to a query.
Cosine similarity compares the direction of two embedding vectors.
Euclidean distance measures the distance between two vectors in a vector space.
Metadata provides additional information about documents, such as source, topic, and author.
Metadata filtering restricts retrieval to documents that satisfy specified conditions.
Retrieval Augmented Generation combines information retrieval with language model generation.
RAG retrieves relevant external information before generating an answer with an LLM.
The retrieved documents are added to the prompt as context for the language model.
A retriever is a component responsible for finding relevant documents from a data source.
LangGraph helps build stateful workflows involving multiple LLM calls and decision-making steps.
A RAG application can reduce unsupported answers by grounding responses in retrieved information.
"""

def create_kb():

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    doc = Document(page_content=KNOWLEDGE_BASE,
                   metadata={"source": "langchain_knowledge_base.md"})

    chunks = splitter.split_documents([doc])

    vector_store = Chroma.from_documents(
        documents=chunks, 
        embedding=embedding_model,
        persist_directory=tempfile.mkdtemp())

    return vector_store

def demo_basic_rag():

    vector_storer = create_kb()
    retriever = vector_storer.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    llm = init_chat_model(
        model="llama2",
        model_provider="ollama",
        temperature=0.7, 
        base_url=os.getenv("OLLAMA_BASE_URL")
    )

    prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:
         {context}
        Question : {question}
        Answer : 
        
        
        
    Make sure to answer in a concise manner, 
    and if you don't konw the answer, just say "I don't know".
    """
    )

    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt_template
        | llm
        | StrOutputParser()
    )
    question = [
        "What is LangChain?",
        "What is the purpose of a prompt template?",
        "What is the difference between cosine similarity and Euclidean distance?",
    ]

    for q in question:
        answer = rag_chain.invoke(q)
        print(f"Question: {q}\n")
        print(f"Answer: {answer}\n")


if __name__ == "__main__":
    demo_basic_rag()