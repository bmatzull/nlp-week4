import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import pandas as pd
from tqdm import tqdm
from src.dataset import QADatasetLoader
from src.model import MedicalQAPipeline
from src.evaluate import evaluate_all

def run_experiment(variation="V2", dataset_name="pubmed", num_samples=200):
    loader = QADatasetLoader()
    df = loader.load_pubmed_qa(max_samples=num_samples)
    pipeline = MedicalQAPipeline(variation=variation)

    results = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Generating {variation}"):
        prompt = f"Answer the following medical question. \nQuestion: {row['question']}Answer:"

        prediction = pipeline.generate_answer(prompt, max_new_tokens=50)
        results.append({
            "id": row["id"],
            "question": row["question"],
            "true_answer": row["true_answer"],
            "prediction": prediction,
            "k": 0,
            "retrieved_context": ""
        })

    results_df = pd.DataFrame(results)
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'results'), exist_ok=True)
    output_path = os.path.join(os.path.dirname(__file__), '..', 'results', f"{variation}_{dataset_name}_results.csv")

    results_df.to_csv(output_path, index=False)
    preds = results_df["prediction"].tolist()
    refs = results_df["true_answer"].tolist()
    contexts = results_df["retrieved_context"].tolist()
    groups = df["yes_no_maybe"].tolist()
    metrics = evaluate_all(preds, refs, contexts=contexts, groups=groups, label=f"{variation}_{dataset_name}")
    json_path = output_path.replace(".csv", "_metrics.json")
    json.dump(metrics, open(json_path, "w"), indent=2)

if __name__ == "__main__":
    for variation in ["V1", "V2", "V3", "V4"]:
        for dataset in ["pubmed", "bioasq"]:
            print(f"Running {variation} on {dataset}")
            run_experiment(variation=variation, dataset_name=dataset, num_samples=200)