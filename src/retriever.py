from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import torch 


class MedicalRetriever:
    def __init__(self, retrieval_type="dense", model_name="all-MiniLM-L6-v2"):
        """Initializes the retriever for the Medical QA Project"""
        self.retrieval_type = retrieval_type.lower()
        self.corpus_chunks = []

        if self.retrieval_type == "dense":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = SentenceTransformer(model_name, device=self.device)
            self.corpus_embeddings = None
        elif self.retrieval_type == "sparse":
            self.bm25 = None
        else:
            raise ValueError("retrieval_type must be 'dense' or 'sparse'")

    def _chunk_text(self, text: str, chunk_size=300, overlap=30):
        """Simple word-based chunker"""
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk:
                chunks.append(chunk)
        return chunks

    def build_index(self, documents: list[str]):
        """Takes a list of full documents, chunks them, and builds the search index."""
        self.corpus_chunks = []

        for doc in documents:
            if isinstance(doc, str) and doc.strip():
                self.corpus_chunks.extend(self._chunk_text(doc))

        if self.retrieval_type == "dense":
            self.corpus_embeddings = self.model.encode(self.corpus_chunks, convert_to_tensor=True,
                                                       show_progress_bar=True)
        elif self.retrieval_type == "sparse":
            tokenized_corpus = [chunk.split(" ") for chunk in self.corpus_chunks]
            self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, k: int = 5):
        """Retrieves the top-K chunks for a given query."""
        if k == 0:
            return []

        if self.retrieval_type == "dense":
            query_embedding = self.model.encode(query, convert_to_tensor=True)
            cos_scores = torch.nn.functional.cosine_similarity(query_embedding.unsqueeze(0), self.corpus_embeddings)
            top_results = torch.topk(cos_scores, k=k)
            return [self.corpus_chunks[idx] for idx in top_results.indices]

        elif self.retrieval_type == "sparse":
            tokenized_query = query.split(" ")
            return self.bm25.get_top_n(tokenized_query, self.corpus_chunks, n=k)

    def calculate_retrieval_metrics(self, retrieved_chunks: list[str], true_answer: str) -> dict:
        """Calculates Precision@k and Recall@k"""
        if not retrieved_chunks:
            return {"precision_at_k": 0.0, "recall_at_k": 0.0}

        k = len(retrieved_chunks)
        true_answer_lower = str(true_answer).lower()

        relevant_retrieved = sum(1 for chunk in retrieved_chunks if true_answer_lower in chunk.lower())
        precision_at_k = relevant_retrieved / k
        recall_at_k = 1.0 if relevant_retrieved > 0 else 0.0

        return {
            f"precision_at_{k}": round(precision_at_k, 4),
            f"recall_at_{k}": round(recall_at_k, 4)
        }


if __name__ == "__main__":
    retriever = MedicalRetriever(retrieval_type="sparse")
    sample_docs = ["Myocardial infarction is a heart attack.", "A broken bone is a fracture."]
    retriever.build_index(sample_docs)

    query = "What is a heart attack?"
    results = retriever.retrieve(query, k=1)
    print("Retrieved:", results)
    print("Metrics:", retriever.calculate_retrieval_metrics(results, "Myocardial infarction"))