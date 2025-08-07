import asyncio
import json
import os
import uuid
import traceback
import logging
from threading import Thread
from dotenv import load_dotenv

from pyrogram import Client, filters, idle as pyrogram_idle
from pyrogram.types import Message
from pyrogram.enums import ParseMode
from kafka import KafkaProducer, KafkaConsumer
import nest_asyncio

# Apply nest_asyncio to allow running a new event loop in a separate thread
nest_asyncio.apply()

# --- 1. Configuration and Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
load_dotenv()

# Load credentials from .env file
API_ID = os.getenv("API_ID")
API_HASH = os.getenv("API_HASH")
BOT_TOKEN = os.getenv("BOT_TOKEN")
KAFKA_BROKER = os.getenv("KAFKA_BROKER", "kafka:9092")
USER_QUERIES_TOPIC = os.getenv("QUERIES_TOPIC", "queries_topic")
BOT_RESPONSES_TOPIC = os.getenv("REPLIES_TOPIC", "replies_topic")
TELEGRAM_CONSUMER_GROUP_ID = "telegram_bot_group"

# A dictionary to track requests sent to the model worker
pending_requests = {}

# --- 2. Initialize Clients ---
# Initialize Pyrogram Client
pyrogram_client = Client("finquery_bot_session", api_id=API_ID, api_hash=API_HASH, bot_token=BOT_TOKEN)

# Initialize Kafka Producer
kafka_producer = None
try:
    kafka_producer = KafkaProducer(
        bootstrap_servers=[KAFKA_BROKER],
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )
    logger.info(f"Kafka Producer connected to broker at {KAFKA_BROKER}")
except Exception as e:
    logger.error(f"Failed to connect Kafka Producer: {e}")


# --- 3. Telegram Message Handlers ---
@pyrogram_client.on_message(filters.command(['start', 'help']) & filters.private)
async def start_command_handler(client: Client, message: Message):
    """Handles the /start and /help commands."""
    await message.reply_text(
        "Hello! 👋 I am FinQuery, your AI banking assistant.\n"
        "Just ask your question, and I'll do my best to find an answer. Processing may take a moment.",
        quote=True
    )


@pyrogram_client.on_message(filters.text & filters.private & ~filters.command(['start', 'help']))
async def message_handler(client: Client, message: Message):
    """Handles user queries, sending them to Kafka and acknowledging receipt."""
    if not kafka_producer:
        await message.reply_text("⚠️ System is currently unavailable. Please try again later.", quote=True)
        return

    correlation_id = str(uuid.uuid4())
    logger.info(
        f">>> Received message from user {message.from_user.id}: '{message.text}', correlation_id: {correlation_id}")

    try:
        ack_message = await message.reply_text("⏳ Processing your query, please wait...", quote=True)
        pending_requests[correlation_id] = {
            "chat_id": message.chat.id,
            "ack_message_id": ack_message.id
        }
    except Exception as e:
        logger.error(f"Failed to send acknowledgment message: {e}")
        await message.reply_text("⚠️ A problem occurred while starting your request.", quote=True)
        return

    payload = {"query": message.text, "correlation_id": correlation_id}

    try:
        kafka_producer.send(USER_QUERIES_TOPIC, value=payload)
        kafka_producer.flush()
        logger.info(f"Message with correlation_id '{correlation_id}' sent to topic '{USER_QUERIES_TOPIC}'.")
    except Exception as e:
        logger.error(f"Failed to send message to Kafka: {e}")
        if correlation_id in pending_requests:
            info = pending_requests.pop(correlation_id)
            try:
                await client.edit_message_text(
                    chat_id=info["chat_id"],
                    message_id=info["ack_message_id"],
                    text="⚠️ A problem occurred while sending your query to the processing system. Please try again."
                )
            except Exception as e_edit:
                logger.error(f"Failed to edit message after Kafka send failure: {e_edit}")
        else:
            await message.reply_text("⚠️ A problem occurred while sending your query.", quote=True)


# --- 4. Kafka Consumer Thread ---
def kafka_response_listener():
    """
    Runs in a separate thread to listen for responses from the model worker
    and sends them back to the user on Telegram.
    """
    logger.info("Kafka response listener thread started.")
    listener_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(listener_loop)
    consumer = None

    async def send_response_to_user(chat_id, message_id, text, corr_id):
        """A helper to edit the original 'please wait' message with the final answer."""
        try:
            if pyrogram_client.is_connected:
                await pyrogram_client.edit_message_text(
                    chat_id=chat_id,
                    message_id=message_id,
                    text=text,
                    parse_mode=ParseMode.MARKDOWN
                )
                logger.info(f"Successfully edited message for correlation_id {corr_id}.")
            else:
                logger.warning(f"Telegram client not connected. Cannot send response for {corr_id}.")
        except Exception as e:
            logger.error(f"Failed to edit message for {corr_id}: {e}. Trying to send as new message.")
            try:
                await pyrogram_client.send_message(chat_id=chat_id, text=text, parse_mode=ParseMode.MARKDOWN)
            except Exception as e_fallback:
                logger.error(f"Fallback send message also failed for {corr_id}: {e_fallback}")

    try:
        consumer = KafkaConsumer(
            BOT_RESPONSES_TOPIC,
            bootstrap_servers=[KAFKA_BROKER],
            auto_offset_reset='earliest',
            group_id=TELEGRAM_CONSUMER_GROUP_ID,
            value_deserializer=lambda v: json.loads(v.decode('utf-8'))
        )
        logger.info(f"Kafka response consumer connected to topic '{BOT_RESPONSES_TOPIC}'.")

        for message in consumer:
            logger.info(f"Received response from Kafka: {message.value}")
            data = message.value
            correlation_id = data.get('correlation_id')

            if correlation_id in pending_requests:
                request_info = pending_requests.pop(correlation_id)
                answer = data.get('answer', "No answer found.")

                listener_loop.run_until_complete(
                    send_response_to_user(
                        request_info['chat_id'],
                        request_info['ack_message_id'],
                        answer,
                        correlation_id
                    )
                )
            else:
                logger.warning(f"Received response with unknown correlation_id: '{correlation_id}'. Message ignored.")

    except Exception as e:
        logger.error(f"Major error in Kafka listener thread: {e}\n{traceback.format_exc()}")
    finally:
        if consumer:
            consumer.close()
        listener_loop.close()
        logger.info("Kafka response listener thread stopped.")


# --- 5. Main Application Runner ---
async def main():
    """Starts all components of the bot."""
    logger.info("🚀 Starting FinQuery Telegram Bot (Kafka Version)...")
    if not kafka_producer:
        logger.critical("Kafka producer is not initialized. The bot cannot send messages to the model worker.")

    # Start the Kafka listener in a separate thread
    listener_thread = Thread(target=kafka_response_listener, daemon=True)
    listener_thread.start()

    try:
        await pyrogram_client.start()
        bot_info = await pyrogram_client.get_me()
        logger.info(f"✅ Bot '{bot_info.first_name}' (@{bot_info.username}) is connected and running.")
        await pyrogram_idle()
    except Exception as e:
        logger.error(f"🚫 An unexpected error occurred in the main bot loop: {e}\n{traceback.format_exc()}")
    finally:
        logger.info("🔌 Shutting down the bot...")
        if pyrogram_client.is_connected:
            await pyrogram_client.stop()
        if kafka_producer:
            kafka_producer.close()
        logger.info("🛑 Bot stopped.")


if __name__ == "__main__":
    if not all([API_ID, API_HASH, BOT_TOKEN]):
        logger.error("CRITICAL: API_ID, API_HASH, or BOT_TOKEN is not set in the environment variables.")
    else:
        asyncio.run(main())