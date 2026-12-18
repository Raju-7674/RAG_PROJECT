from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from doc_loader import pdf_loader
from chunking_strategy import chunking
from dotenv import load_dotenv
from pathlib import Path
import tempfile
import os 

load_dotenv()

base_dir = Path(__file__).resolve().parent
pdf_path = base_dir/ "Documents" / "AI Unit - 2 A.pdf"

embeddings = OllamaEmbeddings(model = "embeddinggemma" , base_url = os.getenv("OLLAMA_BASE_URL"))

document = pdf_loader(pdf_path)
chunks = chunking(document)

vector_store = Chroma.from_documents(
    documents = chunks,
    embedding = embeddings,
    persist_directory = tempfile.mkdtemp()
)

retriever = vector_store.as_retriever(search_type = "similarity", search_kwargs = {"k":3})

llm = init_chat_model(
    model = "llama2",
    model_provider = "Ollama",
    temparature = 0.7,
    base_url = os.getenv("OLLAMA_BASE_URL")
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


def format_docs(doc):
    return "\n\n".join([i.page_content for i in doc])

rag_chain = (
    {"context" : retriever|format_docs , "question":RunnablePassthrough()}
    |prompt_template
    |llm
    |StrOutputParser()
)

def ask():

    while(True):
        query = input("\nAsk a question (or type 'q' to exit):\n")

        if query.lower() == "q" :
            break
        
        answer = rag_chain.invoke(query)

        print(f"\nQuestion : {query}")
        print(f"\nAnswer : {answer}\n")


if __name__ == "__main__" :
    ask()