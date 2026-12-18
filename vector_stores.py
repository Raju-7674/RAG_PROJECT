from langchain_chroma import vectorstores
from langchain_core.documents import Document
from langchain_core.documents import Document

def chroma_basics():
    # Create a Chroma vector store
    vector_store = vectorstores.Chroma()

    # Add documents to the vector store
    documents = [
            Document(page_content="Langchain is a framework for building applications with LLMs.",
                     metadata={"source": "Langchain_docs", "topic":"overview"}),
            Document(page_content="Langgraph is a library for building stateful, multi-actor LLM applications.",
                     metadata={"source": "Langgraph_docs", "topic":"overview"}),
            Document(page_content="Vector stores are database optimized for storing and retrieving vector embeddings.",
                         metadata={"source": "Vector_guide", "topic":"database"}),
            Document(page_content="RAG combines retrieval with generation for more accurate LLM responses.",
                     metadata={"source": "RAG_guide", "topic":"Architecture"}),
            Document(page_content="Embeddings convert text into numerical vectors for semantic similarity.",
                     metadata={"source": "Embeddings_guide", "topic":"fundamentals"}),
            Document(page_content="Chroma is an open-source database for AI-applications.",
                     metadata={"source": "Chroma_docs", "topic":"Database"}),
            Document(page_content="FAISS is a library for efficient similarity search and clustering of dense vectors.",
                    metadata={"source": "FAISS_docs", "topic":"database"}),
            Document(page_content="pinecone is a managed vector database service for producton applications.",
                     metadata={"source": "pinecone_docs", "topic":"Database"})
        ]
    vector_store.add_documents(documents)

    # Perform a similarity search
    query = "framework for building applications with LLMs"
    results = vector_store.similarity_search(query)

    # Print the results
    for result in results:
        print(f"Document: {result.page_content}, Metadata: {result.metadata}")

def similarity_search_with_scores():
    # Create a Chroma vector store
    vector_store = vectorstores.Chroma()

    # Add documents to the vector store
    documents = [
            Document(page_content="Langchain is a framework for building applications with LLMs.",
                     metadata={"source": "Langchain_docs", "topic":"overview"}),
            Document(page_content="Langgraph is a library for building stateful, multi-actor LLM applications.",
                     metadata={"source": "Langgraph_docs", "topic":"overview"}),
            Document(page_content="Vector stores are database optimized for storing and retrieving vector embeddings.",
                     metadata={"source": "Vector_guide", "topic":"database"}),
            Document(page_content="RAG combines retrieval with generation for more accurate LLM responses.",
                     metadata={"source": "RAG_guide", "topic":"Architecture"}),
            Document(page_content="Embeddings convert text into numerical vectors for semantic similarity.",
                     metadata={"source": "Embeddings_guide", "topic":"fundamentals"}),
            Document(page_content="Chroma is an open-source database for AI-applications.",
                     metadata={"source": "Chroma_docs", "topic":"Database"}),
            Document(page_content="FAISS is a library for efficient similarity search and clustering of dense vectors.",
                     metadata={"source": "FAISS_docs", "topic":"database"}),
            Document(page_content="pinecone is a managed vector database service for producton applications.",
                     metadata={"source": "pinecone_docs", "topic":"Database"})
        ]
    vector_store.add_documents(documents)

    # Perform a similarity search with scores
    query = "Storing and retrieving vector embeddings"
    results_with_scores = vector_store.similarity_search_with_score(query)

    # Print the results with scores
    for result, score in results_with_scores:
        print(f"Document: {result.page_content}, Metadata: {result.metadata}, Score: {score}")

def metadata_filtering_with_scores():
    # Create a Chroma vector store
    vector_store = vectorstores.Chroma()

    # Add documents with metadata to the vector store
    documents = [
            Document(page_content="Langchain is a framework for building applications with LLMs.",
                     metadata={"source": "Langchain_docs", "topic":"overview"}),
            Document(page_content="Langgraph is a library for building stateful, multi-actor LLM applications.",
                     metadata={"source": "Langgraph_docs", "topic":"overview"}),
            Document(page_content="Vector stores are database optimized for storing and retrieving vector embeddings.",
                     metadata={"source": "Vector_guide", "topic":"database"}),
            Document(page_content="RAG combines retrieval with generation for more accurate LLM responses.",
                     metadata={"source": "RAG_guide", "topic":"Architecture"}),
            Document(page_content="Embeddings convert text into numerical vectors for semantic similarity.",
                     metadata={"source": "Embeddings_guide", "topic":"fundamentals"}),
            Document(page_content="Chroma is an open-source database for AI-applications.",
                     metadata={"source": "Chroma_docs", "topic":"Database"}),
            Document(page_content="FAISS is a library for efficient similarity search and clustering of dense vectors.",
                     metadata={"source": "FAISS_docs", "topic":"database"}),
            Document(page_content="pinecone is a managed vector database service for producton applications.",
                     metadata={"source": "pinecone_docs", "topic":"Database"})
        ]
    vector_store.add_documents(documents)

    # Perform a similarity search with metadata filtering
    query = "numerical vectors"
    filter_criteria = {"topic": "fundamentals"}
    results_with_filter = vector_store.similarity_search(query,k=5, filter=filter_criteria)

    # Print the filtered results
    for result in results_with_filter:
        print(f"Document: {result.page_content}, Metadata: {result.metadata}")

if __name__ == "__main__":
    print("Chroma Basics:")
    chroma_basics()
    print("\nSimilarity Search with Scores:")
    similarity_search_with_scores()
    print("\nMetadata Filtering with Scores:")
    metadata_filtering_with_scores()