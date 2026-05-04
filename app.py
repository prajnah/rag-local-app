import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

# Load env (optional)
load_dotenv()

# ---------------------------
# STEP 1: Load documents
# ---------------------------
def load_documents():
    docs = []
    for file in os.listdir("data"):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(f"data/{file}")
            docs.extend(loader.load())
    return docs

# ---------------------------
# STEP 2: Split documents
# ---------------------------
def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_documents(docs)

# ---------------------------
# STEP 3: Create vector store
# ---------------------------
def create_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    return FAISS.from_documents(chunks, embeddings)

# ---------------------------
# STEP 4: Setup RAG pipeline
# ---------------------------
def setup_rag(vectorstore):
    retriever = vectorstore.as_retriever()

    llm = Ollama(model="llama3")

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever
    )

    return qa

# ---------------------------
# MAIN
# ---------------------------
def main():
    print("🔹 Loading documents...")
    docs = load_documents()

    print("🔹 Splitting...")
    chunks = split_documents(docs)

    print("🔹 Creating vector store...")
    vectorstore = create_vector_store(chunks)

    print("🔹 Starting chatbot (type 'exit' to quit)\n")

    qa = setup_rag(vectorstore)

    while True:
        query = input("Ask: ")

        if query.lower() == "exit":
            break

        result = qa.run(query)
        print("\nAnswer:", result, "\n")


if __name__ == "__main__":
    main()