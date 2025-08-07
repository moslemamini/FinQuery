# --------------------------------------------------------------------------
# 1. Install Required Libraries
# --------------------------------------------------------------------------
# In a real project, these should be in a requirements.txt file.
# !pip install FlagEmbedding transformers datasets torch accelerate --quiet

import json
import os
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoModel,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
)
from tqdm.notebook import tqdm

# Setup basic logging
logging.basicConfig(level=logging.INFO)


# --------------------------------------------------------------------------
# 2. Define Script Arguments (Inspired by FlagEmbedding scripts)
# --------------------------------------------------------------------------

@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune from.
    """
    model_name_or_path: str = field(
        default='BAAI/bge-small-en-v1.5',
        metadata={"help": "Path to pre-trained model or model identifier from huggingface.co/models"}
    )
    normalized: bool = field(
        default=True,
        metadata={"help": "Whether to normalize embeddings."}
    )
    temperature: float = field(
        default=0.02,
        metadata={"help": "Temperature for contrastive loss."}
    )


@dataclass
class DataArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    """
    train_data: str = field(
        default='data/triplets_sample.jsonl',
        metadata={"help": "Path to the training data file (.jsonl format)."}
    )
    query_max_len: int = field(
        default=64,
        metadata={"help": "Maximum sequence length for queries."}
    )
    passage_max_len: int = field(
        default=256,
        metadata={"help": "Maximum sequence length for passages. bge-small supports up to 512."}
    )


# --------------------------------------------------------------------------
# 3. Custom Dataset and Data Collator
# --------------------------------------------------------------------------

class TripletTrainDataset(Dataset):
    """Dataset for training with triplet data (query, positive_passage, negative_passage)."""

    def __init__(self, data_args: DataArguments, tokenizer: AutoTokenizer):
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.samples = self._load_data(data_args.train_data)

    def _load_data(self, file_path):
        samples = []
        if not os.path.exists(file_path):
            logging.error(f"Error: Dataset file not found at {file_path}")
            return samples

        with open(file_path, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="Loading TripletTrainDataset"):
                try:
                    data = json.loads(line.strip())
                    query = data.get("query")
                    pos = data.get("pos")
                    neg = data.get("neg")
                    if query and pos and neg:
                        samples.append({"query": query, "pos": pos, "neg": neg})
                except json.JSONDecodeError:
                    logging.warning(f"Skipping invalid JSON line: {line.strip()}")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        query_tokens = self.tokenizer(sample["query"], max_length=self.data_args.query_max_len, truncation=True,
                                      padding=False)
        pos_tokens = self.tokenizer(sample["pos"], max_length=self.data_args.passage_max_len, truncation=True,
                                    padding=False)
        neg_tokens = self.tokenizer(sample["neg"], max_length=self.data_args.passage_max_len, truncation=True,
                                    padding=False)

        return {
            "query_input_ids": query_tokens["input_ids"],
            "query_attention_mask": query_tokens["attention_mask"],
            "pos_input_ids": pos_tokens["input_ids"],
            "pos_attention_mask": pos_tokens["attention_mask"],
            "neg_input_ids": neg_tokens["input_ids"],
            "neg_attention_mask": neg_tokens["attention_mask"],
        }


@dataclass
class TripletDataCollator:
    """
    Data collator that dynamically pads the inputs for queries, positive, and negative passages.
    """
    tokenizer: AutoTokenizer

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        padded_queries = self.tokenizer.pad(
            {
                "input_ids": [f["query_input_ids"] for f in features],
                "attention_mask": [f["query_attention_mask"] for f in features]
            },
            padding=True,
            return_tensors="pt",
        )

        padded_pos = self.tokenizer.pad(
            {
                "input_ids": [f["pos_input_ids"] for f in features],
                "attention_mask": [f["pos_attention_mask"] for f in features]
            },
            padding=True,
            return_tensors="pt",
        )

        padded_neg = self.tokenizer.pad(
            {
                "input_ids": [f["neg_input_ids"] for f in features],
                "attention_mask": [f["neg_attention_mask"] for f in features]
            },
            padding=True,
            return_tensors="pt",
        )

        return {
            "query_input_ids": padded_queries["input_ids"],
            "query_attention_mask": padded_queries["attention_mask"],
            "pos_input_ids": padded_pos["input_ids"],
            "pos_attention_mask": padded_pos["attention_mask"],
            "neg_input_ids": padded_neg["input_ids"],
            "neg_attention_mask": padded_neg["attention_mask"],
        }


# --------------------------------------------------------------------------
# 4. Custom Training Model (Inspired by DenseModel in FlagEmbedding)
# --------------------------------------------------------------------------

def pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor, pool_type: str = "cls"):
    if pool_type == "cls":
        return last_hidden_state[:, 0]
    elif pool_type == "mean":
        s = torch.sum(last_hidden_state * attention_mask.unsqueeze(-1).float(), dim=1)
        d = attention_mask.sum(dim=1, keepdim=True).float()
        return s / d
    else:
        raise ValueError(f"Unsupported pooling type: {pool_type}")


class DenseModelForTripletTrain(nn.Module):
    """A custom model wrapper for triplet training using contrastive loss."""

    def __init__(self, model_args: ModelArguments):
        super().__init__()
        self.model_args = model_args
        self.hf_model = AutoModel.from_pretrained(model_args.model_name_or_path)
        self.cross_entropy_loss = nn.CrossEntropyLoss()

    def get_embeddings(self, input_ids, attention_mask):
        outputs = self.hf_model(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = pooling(outputs.last_hidden_state, attention_mask, pool_type="cls")
        if self.model_args.normalized:
            embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings

    def forward(self, query_input_ids, query_attention_mask,
                pos_input_ids, pos_attention_mask,
                neg_input_ids, neg_attention_mask, **kwargs):
        query_emb = self.get_embeddings(query_input_ids, query_attention_mask)
        pos_emb = self.get_embeddings(pos_input_ids, pos_attention_mask)
        neg_emb = self.get_embeddings(neg_input_ids, neg_attention_mask)

        # Contrastive Loss (InfoNCE-style, common in FlagEmbedding)
        # We want to maximize similarity with the positive and minimize it with the negative.
        scores_pos = torch.sum(query_emb * pos_emb, dim=1, keepdim=True)
        scores_neg = torch.sum(query_emb * neg_emb, dim=1, keepdim=True)

        scores = torch.cat([scores_pos, scores_neg], dim=1)
        scores = scores / self.model_args.temperature  # Scale by temperature

        # The first column (positive) should have the highest score.
        labels = torch.zeros(scores.size(0), dtype=torch.long, device=scores.device)
        loss = self.cross_entropy_loss(scores, labels)

        return {"loss": loss}


# --------------------------------------------------------------------------
# 5. Training Execution
# --------------------------------------------------------------------------

def main():
    # Use HfArgumentParser to parse command-line arguments.
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    logging.info(f"Training/evaluation parameters: {training_args}")
    logging.info(f"Model arguments: {model_args}")
    logging.info(f"Data arguments: {data_args}")

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    train_dataset = TripletTrainDataset(data_args=data_args, tokenizer=tokenizer)

    if not train_dataset.samples:
        logging.error("No samples found in the dataset. Exiting training.")
        return

    data_collator = TripletDataCollator(tokenizer=tokenizer)
    model_for_train = DenseModelForTripletTrain(model_args)

    trainer = Trainer(
        model=model_for_train,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer
    )

    logging.info("Starting training...")
    trainer.train()

    # Save the base Hugging Face model, not the entire custom wrapper.
    # This allows it to be loaded later with AutoModel.from_pretrained or FlagModel.
    trainer.model.hf_model.save_pretrained(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)
    logging.info(f"Fine-tuned model's base saved to {training_args.output_dir}")


if __name__ == "__main__":
    main()