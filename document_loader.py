import os
import tempfile
from pathlib import Path
from langchain_community.document_loaders import (PyPDFLoader,TextLoader,DirectoryLoader)
from dotenv import load_dotenv
load_dotenv()

def load_pdf_file(file_path: str):
    # Create a temporary directory to store the PDF file
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_pdf_path = Path(temp_dir) / "temp.pdf"
        
        # Copy the PDF file to the temporary directory
        with open(file_path, "rb") as src_file:
            with open(temp_pdf_path, "wb") as dst_file:
                dst_file.write(src_file.read())
        
        # Load the PDF using PyPDFLoader
        try:
            loader = PyPDFLoader(str(temp_pdf_path))
            documents = loader.load()

            print(f"Loaded {len(documents)} pages from the PDF.")
            print(f"First page content: {documents[0].page_content[:100]}...")  # Print first 100 characters of the first page  
            print(f"Metadata of first page: {documents[0].metadata}")  # Print metadata of the first page   

            return documents
        except Exception as e:
            print(f"Error loading PDF: {e}")
            return []
        finally:
            os.remove(temp_pdf_path)  # Clean up the temporary PDF file

def load_text_file(file_path: str):
    try:
        loader = TextLoader(file_path)
        documents = loader.load()

        print(f"Loaded {len(documents)} documents from the text file.")
        print(f"First document content: {documents[0].page_content[:100]}...")  # Print first 100 characters of the first document
        print(f"Metadata of first document: {documents[0].metadata}")  # Print metadata of the first document

        return documents
    except Exception as e:
        print(f"Error loading text file: {e}")
        return []
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)  # Clean up the text file if needed

def doc_structure():
    # Example usage of DirectoryLoader to load documents from a directory
    directory_path = "path/to/your/documents"  # Replace with your directory path
    try:
        loader = DirectoryLoader(directory_path, glob="**/*.txt")  # Load all text files in the directory
        documents = loader.load()

        print(f"Loaded {len(documents)} documents from the directory.")
        for i, doc in enumerate(documents):
            print(f"Document {i+1} content: {doc.page_content[:100]}...")  # Print first 100 characters of each document
            print(f"Metadata of document {i+1}: {doc.metadata}")  # Print metadata of each document

        return documents
    except Exception as e:
        print(f"Error loading documents from directory: {e}")
        return []
    