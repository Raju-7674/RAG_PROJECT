from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
    MarkdownHeaderTextSplitter,
    Language
)
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv

SAMPLE_TEXT="""
# Artificial Intelligence

Artificial Intelligence enables machines to perform tasks that normally require human intelligence.

## Machine Learning

Machine Learning allows computers to learn patterns from data and make predictions.

### Types of Machine Learning
- Supervised Learning
- Unsupervised Learning
- Reinforcement Learning

## Deep Learning

Deep Learning uses artificial neural networks with multiple layers to learn complex patterns.

### Applications
- Image Recognition
- Speech Recognition
- Natural Language Processing

## Natural Language Processing

NLP enables computers to understand, process, and generate human language.

## Large Language Models

LLMs are trained on large amounts of text data to generate human-like responses.

### Examples
- GPT
- Llama
- Gemini
- Mistral

## Retrieval-Augmented Generation

RAG combines information retrieval with language generation. It retrieves relevant documents and provides them as context to an LLM.

### RAG Pipeline
1. Load Documents
2. Split Text into Chunks
3. Generate Embeddings
4. Store Vectors
5. Retrieve Relevant Documents
6. Generate Answers

## Vector Databases

Vector databases store numerical representations called embeddings and support similarity search.

### Examples
- ChromaDB
- FAISS
- Pinecone

## LangChain

LangChain is a framework for building applications using language models. It provides document loaders, text splitters, embeddings, retrievers, and prompt templates.
"""

SAMPLE_CODE='''
def linear_search(arr, target):
    """
    Linear Search is a simple searching algorithm
    that checks each element of an array one by one
    until the target element is found.
    """
    for i in range(len(arr)):
        if arr[i] == target:
            return i

    return -1


def binary_search(arr, target):
    """
    Binary Search is an efficient searching algorithm
    that finds an element in a sorted array by repeatedly
    dividing the search range into two halves.
    """
    low = 0
    high = len(arr) - 1

    while low <= high:
        mid = (low + high) // 2

        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1

    return -1

'''

def recursive_example():

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n","\n"," ",""]
    )
    chunks = splitter.split_text(SAMPLE_TEXT)

    print(f"Original Text Length : {len(SAMPLE_TEXT)}")
    print(f"\nNumber of chunks : {len(chunks)}")
    print(f"\nChunks-Sizes : {[len(c) for c in chunks]}")
    print(f"\n First Chunk Preview : \n {chunks[0][:200]}")

def overlap_importance():

    text = " The quick brown fox jumpss over an lazy dog." *10

    no_overlap = RecursiveCharacterTextSplitter(
        chunk_size=50,
        chunk_overlap=0
    )

    with_overlap = RecursiveCharacterTextSplitter(
        chunk_size=50,
        chunk_overlap=10
    )

    chunks_no_overlap = no_overlap.split_text(text)
    chunks_with_overlap = with_overlap.split_text(text)

    print("Without Overlap")
    print(f" Chunk 1 end: {chunks_no_overlap[0][-20:]}")
    print(f" Chunk 2 start: {chunks_no_overlap[1][:20]}")

    print("With Overlap")
    print(f" Chunk 1 end: {chunks_with_overlap[0][-20:]}")
    print(f" Chunk 2 start: {chunks_with_overlap[0][:20]}")

if __name__ == "__main__":
    #recursive_example()
    overlap_importance()