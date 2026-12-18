from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from doc_loader import pdf_loader
from dotenv import load_dotenv

load_dotenv()

def chunking(document):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 800,
        chunk_overlap = 200,
        separators = ["\n\n","\n"," ",""]
    )

    chunks = splitter.split_documents(document)

    print(f"Loaded {len(chunks)} chunks")

    return chunks
