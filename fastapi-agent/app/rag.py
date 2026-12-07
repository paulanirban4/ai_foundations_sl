from pathlib import Path

from langchain.tools import tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCUMENTS_DIR = Path(__file__).resolve().parent / "documents"


def build_rag_tool(directory=DOCUMENTS_DIR):
    documents = []
    for path in sorted(directory.iterdir()):
        if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".pdf":
            continue
        for document in PyPDFLoader(str(path)).load():
            if document.page_content.strip():
                document.metadata["source"] = path.name
                documents.append(document)

    retriever = None
    if documents:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=100, separators=["\n\n", "\n", ".", " ", ""]
        )
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        store = FAISS.from_documents(splitter.split_documents(documents), embeddings)
        retriever = store.as_retriever(search_kwargs={"k": 4})

    @tool
    def rag_tool(question: str) -> str:
        """Retrieve relevant passages from the project's local PDFs."""
        if retriever is None:
            return "No searchable PDFs are available in app/documents."
        passages = []
        for index, document in enumerate(retriever.invoke(question), start=1):
            source = document.metadata["source"]
            page = document.metadata["page"] + 1
            passages.append(
                f"Chunk {index} | Source: {source} | Page: {page}\n{document.page_content}"
            )
        return "\n\n".join(passages) or "No relevant passages found."

    return rag_tool
