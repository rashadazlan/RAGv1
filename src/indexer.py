from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from src.config import CHROMA_DB_PATH, DATA_PATH, MODEL_NAME

def index_documents():
    print("Loading PDFs...")
    loader = PyPDFDirectoryLoader(DATA_PATH)
    documents = loader.load()

    print(f"Splitting {len(documents)} pages into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)

    print(f"Storing {len(chunks)} chunks in ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=OllamaEmbeddings(model=MODEL_NAME),
        persist_directory=CHROMA_DB_PATH
    )

    print("Done indexing!")
    return vectorstore