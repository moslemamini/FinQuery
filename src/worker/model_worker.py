import os
import json
import logging
import numpy as np
import faiss
from FlagEmbedding import FlagModel
from kafka import KafkaProducer, KafkaConsumer
from dotenv import load_dotenv
import traceback

# --- 1. Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
load_dotenv()

# Kafka Topics and Broker
KAFKA_BROKER = os.getenv("KAFKA_BROKER", "kafka:9092")
USER_QUERIES_TOPIC = os.getenv("QUERIES_TOPIC", "queries_topic")
BOT_RESPONSES_TOPIC = os.getenv("REPLIES_TOPIC", "replies_topic")
CONSUMER_GROUP_ID = "model_worker_group"

# Model and Index Paths
MODEL_PATH = os.getenv("MODEL_OUTPUT_PATH", "BAAI/bge-small-en-v1.5")
INDEX_PATH = os.getenv("INDEX_PATH")
INDEX_DATA_PATH = os.getenv("INDEX_DATA_PATH")
SIMILARITY_THRESHOLD = 0.75  # Confidence threshold to provide an answer

# --- 2. Global Variables ---
embedding_model = None
faiss_index = None
kb_data = []
is_ready = False


# --- 3. Initialization Functions ---
def initialize_service():
    """Loads all necessary components (model, index, data) into memory."""
    global embedding_model, faiss_index, kb_data, is_ready

    logger.info("--- Initializing FinQuery Model Worker ---")
    try:
        logger.info(f"[1/3] Loading embedding model from: {MODEL_PATH}")
        embedding_model = FlagModel(MODEL_PATH, use_fp16=False)  # Set to True for GPU

        logger.info(f"[2/3] Loading FAISS index from: {INDEX_PATH}")
        faiss_index = faiss.read_index(INDEX_PATH)

        logger.info(f"[3/3] Loading knowledge base data from: {INDEX_DATA_PATH}")
        with open(INDEX_DATA_PATH, 'r', encoding='utf-8') as f:
            kb_data = json.load(f)

        logger.info(f"Initialization complete. Index contains {faiss_index.ntotal} vectors.")
        is_ready = True
        return True

    except Exception as e:
        logger.critical(f"Initialization failed: {e}", exc_info=True)
        is_ready = False
        return False


def process_query(user_query: str) -> str:
    """Finds the best answer for a given query using the loaded index."""
    if not is_ready:
        logger.warning("Service received a query but is not ready.")
        return "The AI model is still initializing. Please try again in a moment."

    try:
        # Encode the user's query
        query_embedding = embedding_model.encode([user_query])
        query_vector = np.array(query_embedding, dtype='float32').reshape(1, -1)

        # Search the FAISS index
        scores, indices = faiss_index.search(query_vector, k=1)
        best_match_index = indices[0][0]
        best_score = scores[0][0]

        logger.info(f"Query: '{user_query}' -> Best match index: {best_match_index}, Score: {best_score:.4f}")

        # Check if the similarity score meets our confidence threshold
        if best_score < SIMILARITY_THRESHOLD:
            return "I'm sorry, I couldn't find a confident answer to your question. Could you please try rephrasing it?"

        # Retrieve and return the best answer
        return kb_data[best_match_index]["answer"]

    except Exception as e:
        logger.error(f"Error during query processing: {e}", exc_info=True)
        return "An unexpected error occurred while processing your request."


# --- 4. Main Kafka Loop ---
def main():
    """Initializes the service and starts the Kafka consumer loop."""
    if not initialize_service():
        logger.critical("Shutting down due to initialization failure.")
        return

    try:
        consumer = KafkaConsumer(
            USER_QUERIES_TOPIC,
            bootstrap_servers=[KAFKA_BROKER],
            auto_offset_reset='earliest',
            group_id=CONSUMER_GROUP_ID,
            value_deserializer=lambda v: json.loads(v.decode('utf-8')),
        )
        producer = KafkaProducer(
            bootstrap_servers=[KAFKA_BROKER],
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
        logger.info("Kafka consumer and producer connected. Worker is ready for messages.")
    except Exception as e:
        logger.critical(f"Failed to connect to Kafka: {e}", exc_info=True)
        return

    try:
        for message in consumer:
            data = message.value
            correlation_id = data.get('correlation_id')
            user_query = data.get('query')

            if not all([correlation_id, user_query]):
                logger.warning(f"Invalid message received (missing fields): {data}")
                continue

            logger.info(f"Processing query for correlation_id: {correlation_id}")
            answer = process_query(user_query)

            response_payload = {"answer": answer, "correlation_id": correlation_id}
            producer.send(BOT_RESPONSES_TOPIC, value=response_payload)
            producer.flush()
            logger.info(f"Response sent for correlation_id: {correlation_id}")

    except KeyboardInterrupt:
        logger.info("Shutdown signal received.")
    except Exception as e:
        logger.critical(f"An unexpected error occurred in the main loop: {e}", exc_info=True)
    finally:
        logger.info("Closing Kafka connections...")
        consumer.close()
        producer.close()
        logger.info("Model worker shut down gracefully.")


if __name__ == "__main__":
    main()