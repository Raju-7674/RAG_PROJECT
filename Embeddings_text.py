from langchain_ollama import OllamaEmbeddings
import numpy as np
import os
from dotenv import load_dotenv

load_dotenv()

embeddings = OllamaEmbeddings( model="embeddinggemma" , base_url=os.getenv("OLLAMA_BASE_URL"))

def basic_embeddings():

    text = "What os machine learning?"
    single_embedding = embeddings.embed_query(text)
    print(f"Vector_Dimensions : {len(single_embedding)}")
    print(f"First 5 Values : {single_embedding[:5]}")
    print(f"Vector_Norm : {np.linalg.norm(single_embedding):.4f}")

def batch_embeddings():

    text = [
        "What is machine learning?",
        "Explain the concept of overfitting in ML?",
        "How does nueral network work?"
    ]

    batch_embeddings=embeddings.embed_documents(text)

    for i,emb in enumerate(batch_embeddings):
        print(f"Text {i+1} - Vector_Dimensions: {len(emb)}")
        print(f"Text {i+1} - first 5 values: {emb[:5]}")
        print(f"Text {i+1} - vector norm: {np.linalg.norm(emb):.4f}")


if __name__ == "__main__":
   #basic_embeddings()
   batch_embeddings()