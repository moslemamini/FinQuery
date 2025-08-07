import os
import json
import logging
import numpy as np
import faiss
from FlagEmbedding import FlagModel
from dotenv import load_dotenv
from tqdm import tqdm

# --- 1. Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
load_dotenv()

# Load paths from environment variables
KNOWLEDGE_BASE_PATH = os.getenv("KNOWLEDGE_BASE_PATH")
MODEL_PATH = os.getenv("MODEL_OUTPUT_PATH", "BAAI/bge-small-en-v1.5")  # Default to base model if not fine-tuned
INDEX_PATH = os.getenv("INDEX_PATH")
INDEX_DATA_PATH = os.getenv("INDEX_DATA_PATH")


def create_search_index():
    """
    A one-time script to build the knowledge base index.
    It reads a raw dataset, generates vector embeddings for each entry,
    and saves a searchable FAISS index and the corresponding data to disk.
    """
    logger.info("--- Starting Knowledge Base Index Creation ---")

    # --- Validate Paths ---
    if not all([KNOWLEDGE_BASE_PATH, INDEX_PATH, INDEX_DATA_PATH]):
        logger.critical(
            "One or more essential paths (KNOWLEDGE_BASE_PATH, INDEX_PATH, INDEX_DATA_PATH) are not set in .env")
        return

    if not os.path.exists(KNOWLEDGE_BASE_PATH):
        logger.critical(f"Knowledge base file not found at: {KNOWLEDGE_BASE_PATH}")
        return

    # --- 2. Load Embedding Model ---
    logger.info(f"[1/4] Loading embedding model from: {MODEL_PATH}")
    try:
        # Set use_fp16=True if you have a GPU for faster processing
        model = FlagModel(MODEL_PATH, use_fp16=False)
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.critical(f"Failed to load model: {e}", exc_info=True)
        return

    # --- 3. Read and Prepare Knowledge Base Data ---
    logger.info(f"[2/4] Reading knowledge base from: {KNOWLEDGE_BASE_PATH}")
    questions_to_embed = []
    qa_records = []
    try:
        with open(KNOWLEDGE_BASE_PATH, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="Processing knowledge base file"):
                record = json.loads(line.strip())
                if record.get("anchor_question") and record.get("response"):
                    questions_to_embed.append(record["anchor_question"])
                    qa_records.append({"question": record["anchor_question"], "answer": record["response"]})
    except Exception as e:
        logger.critical(f"Failed to read or parse knowledge base file: {e}", exc_info=True)
        return

    if not questions_to_embed:
        logger.critical("No valid question-answer pairs found in the knowledge base.")
        return

    # --- 4. Generate Embeddings ---
    logger.info(f"[3/4] Generating embeddings for {len(questions_to_embed)} questions...")
    try:
        embeddings = model.encode(questions_to_embed, batch_size=32)
        embedding_dimension = embeddings.shape[1]
        logger.info(f"Embeddings created successfully. Vector dimension: {embedding_dimension}")
    except Exception as e:
        logger.critical(f"Failed to generate embeddings: {e}", exc_info=True)
        return

    # --- 5. Build and Save FAISS Index ---
    logger.info("[4/4] Building and saving the FAISS index...")
    try:
        # Using IndexFlatIP for cosine similarity with normalized embeddings
        index = faiss.IndexFlatIP(embedding_dimension)
        index.add(np.array(embeddings, dtype='float32'))

        # Ensure output directories exist
        os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
        os.makedirs(os.path.dirname(INDEX_DATA_PATH), exist_ok=True)

        # Save the index and the corresponding text data
        faiss.write_index(index, INDEX_PATH)
        with open(INDEX_DATA_PATH, 'w', encoding='utf-8') as f:
            json.dump(qa_records, f, ensure_ascii=False, indent=4)

        logger.info(f"FAISS index with {index.ntotal} vectors saved to: {INDEX_PATH}")
        logger.info(f"Knowledge base text data saved to: {INDEX_DATA_PATH}")

    except Exception as e:
        logger.critical(f"Failed to build or save FAISS index: {e}", exc_info=True)
        return

    logger.info("✅ --- Knowledge Base index creation completed successfully! ---")


if __name__ == "__main__":
    create_search_index()