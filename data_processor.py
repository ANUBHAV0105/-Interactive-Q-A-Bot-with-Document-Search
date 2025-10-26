import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader, UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import config

# Mapping file extensions to their respective loaders
LOADER_MAPPING = {
    ".pdf": (PyPDFLoader, {}),
    ".md": (UnstructuredMarkdownLoader, {}),
    ".txt": (TextLoader, {"encoding": "utf-8"}),
}

def load_documents(source_dir: str):
    """
    Loads all documents from the source directory, using different loaders
    based on file extensions.
    """
    all_files = []
    for ext, (loader_cls, loader_args) in LOADER_MAPPING.items():
        # Find all files with the current extension
        files = [f for f in os.listdir(source_dir) if f.endswith(ext)]
        for file in files:
            file_path = os.path.join(source_dir, file)
            try:
                loader = loader_cls(file_path, **loader_args)
                all_files.extend(loader.load())
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                
    print(f"Loaded {len(all_files)} documents from {source_dir}")
    return all_files

def main():
    """
    Main function to process data and create the vector store.
    """
    print("Starting data processing...")
    
    # 1. Load documents
    if not os.path.exists(config.DATA_PATH):
        print(f"Data directory '{config.DATA_PATH}' not found. Please create it and add your documents.")
        return
        
    documents = load_documents(config.DATA_PATH)
    if not documents:
        print("No documents loaded. Exiting.")
        return

    # 2. Chunk documents
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    chunks = text_splitter.split_documents(documents)
    print(f"Split documents into {len(chunks)} chunks.")

    # 3. Create embeddings
    # We use a popular, lightweight, and local embedding model.
    print("Generating embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDINGS_MODEL_NAME)

    # 4. Store in FAISS
    # This creates a local vector store and saves it to disk.
    print("Creating vector store...")
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(config.DB_FAISS_PATH)
    print(f"Vector store created successfully at {config.DB_FAISS_PATH}")

if __name__ == "__main__":
    main()

