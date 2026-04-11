from src.indexer import index_documents
from src.chatbot import ask, load_vectorstore
import os

def main():
    # Index documents if ChromaDB is empty
    if not os.path.exists("./chroma_db") or not os.listdir("./chroma_db"):
        print("No index found, indexing documents first...")
        vectorstore = index_documents()
    else:
        print("Index found, loading...")
        vectorstore = load_vectorstore()

    # Chat loop
    print("\nChatbot ready! Type 'quit' to exit.\n")
    while True:
        question = input("You: ")
        if question.lower() == "quit":
            break
        answer = ask(question, vectorstore)
        print(f"\nBot: {answer}\n")

if __name__ == "__main__":
    main()