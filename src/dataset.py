from datasets import load_dataset
import pandas as pd

class QADatasetLoader:
    def __init__(self):
        """Initializes the dataset loader for the Medical QA Project"""
        self.datasets = {}

    def load_general_dataset(self, split="validation", max_samples=500):
        """Loads TriviaQA as the general baseline"""
        dataset = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split=split)

        df = pd.DataFrame({
            "id": dataset["question_id"][:max_samples],
            "question": dataset["question"][:max_samples],
            "context": ["" for _ in range(max_samples)],
            "true_answer": [ans["value"] for ans in dataset["answer"][:max_samples]],
        })
        return df

    def load_pubmed_qa(self, split="train", max_samples=500):
        """Loads PubMedQA as the primary medical dataset"""
        dataset = load_dataset("pubmed_qa", "pqa_labeled", split=split)

        df = pd.DataFrame({
            "id": dataset["pubid"][:max_samples],
            "question": dataset["question"][:max_samples],
            "context": [" ".join(ctx["contexts"]) for ctx in dataset["context"][:max_samples]],
            "true_answer": dataset["long_answer"][:max_samples],
            "yes_no_maybe": dataset["final_decision"][:max_samples]
        })
        return df

    def load_bioasq(self, max_samples=500):
        """Loads BioASQ as the secondary medical dataset"""
        try:
            dataset = load_dataset("khalidalt/BioASQ-10b", split="train")
            df = pd.DataFrame({
                "id": dataset["id"][:max_samples],
                "question": dataset["body"][:max_samples],
                "context": dataset["documents"][:max_samples],
                "true_answer": dataset["ideal_answer"][:max_samples]
            })
            return df
        except Exception as e:
            print("BioASQ requires permission or failed. Falling back to MedQA...")
            dataset = load_dataset("medalpaca/medical_meadow_medqa", split="train")
            df = pd.DataFrame({
                "id": range(max_samples),
                "question": dataset["input"][:max_samples],
                "context": ["" for _ in range(max_samples)],
                "true_answer": dataset["output"][:max_samples]
            })
            return df

if __name__ == "__main__":
    loader = QADatasetLoader()
    pubmed_df = loader.load_pubmed_qa(max_samples=200)
    print("Loaded PubMedQA Successfully!")
    print(pubmed_df.head())