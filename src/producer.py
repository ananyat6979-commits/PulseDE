from kafka import KafkaProducer
import json
import requests
from config.settings import KAFKA_BROKER, KAFKA_TOPIC, NEWS_API_KEY
import logging

logger = logging.getLogger(__name__)

def fetch_and_produce():
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BROKER,
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )
    
    response = requests.get(
        "https://newsapi.org/v2/everything",
        params={"q": "stock market"},
        headers={"X-Api-Key": NEWS_API_KEY},
        timeout=10,
    )
    response.raise_for_status()
    articles = response.json().get("articles", [])
    
    for article in articles[:5]:
        message = {"headline": article["title"]}
        producer.send(KAFKA_TOPIC, value=message)
        print(f"Produced: {article['title'][:60]}...")
    
    producer.flush()
    print("All messages sent to Kafka.")

if __name__ == "__main__":
    fetch_and_produce()
