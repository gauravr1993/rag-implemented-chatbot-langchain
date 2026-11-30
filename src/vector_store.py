import os
import shutil
from pathlib import Path
from tempfile import mkdtemp

from filelock import FileLock
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from src.config import EMBEDDING_MODEL, VECTORSTORE_PATH
from utils.documentIDUtils import filter_new_docs, generate_doc_id


def indexed_documents(store):
    return [store.docstore.search(key) for key in store.index_to_docstore_id.values()]


def _index_root():
    return Path(__file__).resolve().parent.parent / VECTORSTORE_PATH


def _load(root, embeddings):
    pointer = root / "CURRENT"
    directory = root / pointer.read_text().strip() if pointer.exists() else root
    if pointer.exists() or (directory / "index.faiss").exists():
        return FAISS.load_local(directory, embeddings, allow_dangerous_deserialization=True)
    return None


def load_vector_store():
    root = _index_root()
    root.mkdir(parents=True, exist_ok=True)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    with FileLock(root / ".ingest.lock"):
        return _load(root, embeddings)


def update_vector_store(new_docs):
    """Append unseen chunk content and publish both FAISS files together."""
    root = _index_root()
    root.mkdir(parents=True, exist_ok=True)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    with FileLock(root / ".ingest.lock"):
        store = _load(root, embeddings)
        existing = indexed_documents(store) if store is not None else []
        pending = filter_new_docs(new_docs, {generate_doc_id(doc) for doc in existing})
        if not pending:
            if store is None:
                raise ValueError("Cannot initialize an empty vector store")
            return store

        if store is None:
            store = FAISS.from_documents(pending, embeddings)
        else:
            store.add_documents(pending)

        pointer = root / "CURRENT"
        previous = pointer.read_text().strip() if pointer.exists() else None
        snapshot = Path(mkdtemp(prefix="snapshot-", dir=root))
        try:
            store.save_local(snapshot)
            temporary = root / "CURRENT.tmp"
            temporary.write_text(snapshot.name)
            os.replace(temporary, pointer)
        except Exception:
            shutil.rmtree(snapshot)
            raise
        if previous and previous.startswith("snapshot-") and Path(previous).name == previous:
            shutil.rmtree(root / previous, ignore_errors=True)
        return store
