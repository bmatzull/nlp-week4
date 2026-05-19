import sys
import os
import pandas as pd
import json
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.dataset import QADatasetLoader
from src.retriever import MedicalRetriever
from src.model import MedicalQAPipeline
from src.evaluate import evaluate_all


def run_rag_experiment(variation="V2", retrieval_type="sparse", k_values=[0, 1, 5, 10], num_samples=200):

    loader = QADatasetLoader()
    df = loader.load_pubmed_qa(max_samples=num_samples)

    corpus = df["context"].unique().tolist()
    retriever = MedicalRetriever(retrieval_type=retrieval_type)
    retriever.build_index(corpus)

    pipeline = MedicalQAPipeline(variation=variation)

    results = []
    for k in k_values:
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Generating (K={k})"):

            retrieved_chunks = retriever.retrieve(row["question"], k=k)
            ret_metrics = retriever.calculate_retrieval_metrics(retrieved_chunks, row["true_answer"])
            joined_context = " ".join(retrieved_chunks)

            if k > 0:
                prompt = f"Use the following medical context to answer the question.\n\nContext: {joined_context}\n\nQuestion: {row['question']}\nAnswer:"
            else:
                prompt = f"Answer the following medical question.\nQuestion: {row['question']}\nAnswer:"

            prediction = pipeline.generate_answer(prompt, max_new_tokens=50)

            results.append({
                "id": row["id"],
                "question": row["question"],
                "k": k,
                "true_answer": row["true_answer"],
                "prediction": prediction,
                f"precision_at_{k}": ret_metrics.get(f"precision@{k}", 0.0),
                f"recall_at_{k}": ret_metrics.get(f"recall@{k}", 0.0),
                "retrieved_context": joined_context
            })

    results_df = pd.DataFrame(results)
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'results'), exist_ok=True)

    output_path = os.path.join(os.path.dirname(__file__), '..', 'results',
                               f"{variation}_{retrieval_type}_rag_results.csv")
    results_df.to_csv(output_path, index=False)

    preds = results_df["prediction"].tolist()
    refs  = results_df["true_answer"].tolist()
    contexts = results_df["retrieved_context"].fillna("").tolist()
    groups = results_df.get("yes_no_maybe", pd.Series(["unknown"] * len(results_df))).fillna("unknown").tolist()
    metrics = evaluate_all(preds, refs, contexts=contexts, groups=groups, label=f"{variation}_{retrieval_type}_rag")
    json_path = output_path.replace(".csv", "_metrics.json")
    json.dump(metrics, open(json_path, "w"), indent=2)


if __name__ == "__main__":
    for variation in ["V1", "V2", "V3", "V4"]:
        print(f"Running RAG {variation}")
        run_rag_experiment(variation=variation, retrieval_type="sparse",
                           k_values=[0, 1, 3], num_samples=200)