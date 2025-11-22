import os
from sentence_transformers import CrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

class Retriever:
    def __init__(self, db_path="rag_chroma_db", embedding_model="intfloat/e5-large-v2"):
        self.db_path = db_path
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        
        # Load FAISS index if it exists
        if os.path.exists(db_path):
            self.db = FAISS.load_local(db_path, self.embeddings, allow_dangerous_deserialization=True)
        else:
            self.db = None

    def retrieve(self, query, top_k=5, rerank=True):
        """Retrieve documents using FAISS vector store"""
        if self.db is None:
            return [], []
        
        # Initial retrieval - get more documents for reranking
        retrieval_count = top_k * 2 if rerank else top_k
        results = self.db.similarity_search(query, k=retrieval_count)
        
        if not results:
            return [], []
        
        documents = [doc.page_content for doc in results]
        metadatas = [doc.metadata for doc in results]
        
        if not rerank or len(documents) <= top_k:
            return documents[:top_k], metadatas[:top_k]
        
        # Rerank using cross-encoder
        pairs = [[query, doc] for doc in documents]
        scores = self.reranker.predict(pairs)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        
        reranked_docs = [documents[i] for i in ranked_indices[:top_k]]
        reranked_metas = [metadatas[i] for i in ranked_indices[:top_k]]
        
        return reranked_docs, reranked_metas

# Usage
if __name__ == "__main__":
    retriever = Retriever()
    if retriever.db is not None:
        docs, metas = retriever.retrieve("T4 TDP power")
        print(docs)
    else:
        print("Vector database not found. Run: python rag_engine.py --build")