import os
import tempfile
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv

load_dotenv()

def pdf_loader(file_path : str):
     with tempfile.TemporaryDirectory() as temp_dir:
          temp_pdf_path = Path(temp_dir) / "temp.pdf"

          with open(file_path , "rb") as src_file : 
               with open(temp_pdf_path , "wb") as dst_file:
                    dst_file.write(src_file.read())
          try:
               loader = PyPDFLoader(str(temp_pdf_path))
               document = loader.load()

               print(f"Loaded {len(document)} from the document")
               print(f"First page content : {document[0].page_content[:100]}")
               print(f"Metadata : {document[0].metadata}")

               return document
          except Exception as e:
               print(f"error loading pdf")
               return []
          finally:
               os.remove(temp_pdf_path)
          