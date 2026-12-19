Document-Based RAG Application Using LangChain and ChromaDB

📌 Project Overview

This project is a Retrieval-Augmented Generation (RAG) application that allows users to interact with their documents and obtain context-aware answers to their questions.

It uses LangChain to build the RAG pipeline, ChromaDB to store and retrieve document embeddings, Ollama to run local language models, and EmbeddingGemma to generate embeddings.

Users can ask questions about uploaded documents, and the application retrieves relevant information to generate meaningful answers.

🚀 Key Features

- PDF Document Loading: Extracts text from PDF documents.
- Text Chunking: Splits large documents into smaller, manageable chunks.
- Embedding Generation: Converts text chunks into numerical vector representations using EmbeddingGemma.
- Vector Storage: Stores document embeddings in ChromaDB.
- Semantic Search: Retrieves relevant document chunks based on user queries.
- Context-Aware Generation: Uses retrieved information to generate answers with Llama 2 through Ollama.
- Interactive Question Answering: Allows users to ask multiple questions through the terminal.

🛠️ Technologies Used

- Python
- LangChain
- ChromaDB
- Ollama
- Llama 2
- EmbeddingGemma
- PyPDF
- UV Package Manager

⚙️ RAG Workflow

1. Load a PDF document.
2. Extract text from the document.
3. Split the extracted text into smaller chunks.
4. Generate embeddings for each chunk.
5. Store the embeddings in ChromaDB.
6. Accept a user query.
7. Retrieve relevant chunks using semantic similarity search.
8. Pass the retrieved context and query to the LLM.
9. Generate and display the final answer.

💻 Installation and Setup

1. Clone the Repository

git clone https://github.com/Raju-7674/RAG_PROJECT.git
cd RAG_PROJECT

2. Install Dependencies

uv sync

3. Pull Ollama Models

ollama pull llama2
ollama pull embeddinggemma

4. Configure Environment Variables

Create a ".env" file:

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_LLM_MODEL=llama2
OLLAMA_EMBEDDING_MODEL=embeddinggemma

5. Run the Application

uv run main.py

📂 Project Structure

RAG/
│
├── Documents/
├── src/
│   └── rag_project/
│       └── __init__.py
│
├── main.py
├── document_loader.py
├── doc_loader.py
├── chunking_strategy.py
├── text_splitters.py
├── Embeddings_text.py
├── vector_stores.py
├── rag_pipelines.py
├── prod_hybrid_search.py
│
├── .env
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md

🎯 Learning Outcomes

- Understanding Retrieval-Augmented Generation.
- Working with document loaders and text splitters.
- Generating and managing text embeddings.
- Implementing vector similarity search.
- Building RAG pipelines using LangChain.
- Integrating local LLMs using Ollama.
- Managing vector databases using ChromaDB.

🔮 Future Improvements

- Support for multiple document formats.
- Display source documents and page numbers.
- Implement hybrid retrieval using BM25 and vector search.
- Add a web-based user interface.
- Implement conversation history.

👨‍💻 Author

Simhadri Kanaka Raju

GitHub: "Raju-7674" (https://github.com/Raju-7674)

---

This project was developed as a hands-on learning implementation of Retrieval-Augmented Generation using open-source tools and local language models.
