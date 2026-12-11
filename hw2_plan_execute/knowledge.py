"""База знань подорожей (ChromaDB) та інструмент search_knowledge для Agentic RAG.

Агент сам вирішує, коли викликати search_knowledge: інструмент описано в docstring,
і LLM обирає його для довідкових питань (правила, ціни, поради), а для погоди,
розрахунків чи бронювання — інші інструменти.

Вибір мови: embedding-модель ChromaDB за замовчуванням (all-MiniLM-L6-v2) навчена
переважно англійською. Перевірка показала, що українські запити до україномовної бази
дають нерелевантні результати (відстань ~0.8), тому база англійською, а запит
LLM формулює англійською (це вказано в docstring інструмента).
"""

from pathlib import Path
from typing import Any

import chromadb
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field


HW2_DIR = Path(__file__).resolve().parent
DEFAULT_CHROMA_PATH = HW2_DIR / "chroma_db"
COLLECTION_NAME = "travel_knowledge"  # ChromaDB вимагає назву від 3 символів

# 11 документів доменної області «подорожі»: візи, страхування, Париж, транспорт, бюджет, безпека.
# Ціни та години роботи — орієнтовні; перед поїздкою їх варто перевірити на офіційних сайтах.
KNOWLEDGE_DOCS = [
    {
        "id": "visa-schengen-90-days",
        "topic": "visa",
        "text": (
            "Ukrainian citizens holding a biometric passport can travel visa-free to the Schengen area "
            "for up to 90 days within any 180-day period. The 90 days count all Schengen countries together, "
            "not each country separately. Check the entry rules on the official border service site before each trip."
        ),
    },
    {
        "id": "insurance-eu-medical",
        "topic": "insurance",
        "text": (
            "Travel medical insurance is required for short-stay Schengen visas. The policy must cover at least "
            "30,000 euros for emergency medical treatment and repatriation and be valid for the whole stay in the EU. "
            "Carry the policy document with you during the trip."
        ),
    },
    {
        "id": "paris-eiffel-tower",
        "topic": "attractions",
        "text": (
            "The Eiffel Tower in Paris is open every day of the year. Tickets cost roughly 17 to 26 euros depending "
            "on the access level, and the summit is the most expensive option. Booking a time slot online in advance "
            "helps avoid long queues, especially in high season."
        ),
    },
    {
        "id": "paris-louvre-museum",
        "topic": "attractions",
        "text": (
            "The Louvre is the largest art museum in the world and is closed on Tuesdays. A standard ticket costs "
            "about 22 euros, and visitors under 18 usually enter for free. The Mona Lisa and the Venus de Milo draw "
            "the biggest crowds, so a morning or evening slot is best."
        ),
    },
    {
        "id": "paris-metro-transport",
        "topic": "transport",
        "text": (
            "The Paris metro has 16 lines that cover the whole city and the inner suburbs. A single ticket works on "
            "the metro and buses, and a one-day travel pass costs about 16 euros. Trains run from early morning "
            "until about one o'clock after midnight."
        ),
    },
    {
        "id": "paris-best-season",
        "topic": "planning",
        "text": (
            "The best time to visit Paris is April to June and September to October. The weather is mild and there "
            "are fewer crowds than in July and August. Shops hold winter and summer sales in January and July with "
            "discounts of up to 70 percent."
        ),
    },
    {
        "id": "paris-accommodation-prices",
        "topic": "budget",
        "text": (
            "Typical accommodation prices in Paris are 30 to 50 euros per night in a hostel and 80 to 150 euros per "
            "night in a three-star hotel. Prices rise during fashion weeks and large exhibitions. Hotels a few stops "
            "away from the center near metro stations are usually cheaper."
        ),
    },
    {
        "id": "paris-safety-pickpockets",
        "topic": "safety",
        "text": (
            "Pickpocketing is common in the metro, at railway stations, and around major tourist sites such as the "
            "Eiffel Tower and Montmartre. Keep bags closed and in front of you, and do not leave phones on café "
            "tables. Report any loss to the police and ask for a report for your insurance."
        ),
    },
    {
        "id": "ukraine-train-kyiv-lviv",
        "topic": "transport",
        "text": (
            "Intercity trains connect Kyiv and Lviv in about 5 to 7 hours depending on the train category. Buy night "
            "train tickets in advance because compartment seats sell out first. Buses take about 8 hours and are a "
            "cheaper option."
        ),
    },
    {
        "id": "packing-documents",
        "topic": "planning",
        "text": (
            "Keep scanned copies of your passport, insurance policy, and hotel confirmations in a cloud folder and on "
            "your phone. Store the originals separately from the copies. Carry a printed list of emergency numbers and "
            "the address of the nearest embassy or consulate."
        ),
    },
    {
        "id": "hotel-cancellation-policy",
        "topic": "booking",
        "text": (
            "Hotel bookings differ in cancellation terms. Flexible rates allow free cancellation up to 48 hours before "
            "check-in, while non-refundable rates charge the full amount at booking. Confirm the rate type before paying "
            "because a non-refundable booking cannot be undone."
        ),
    },
]

# Кеш колекцій за шляхом: щоб не переіндексовувати базу при кожному виклику інструмента
_collections: dict[str, Any] = {}


def get_knowledge_collection(path: Path | str = DEFAULT_CHROMA_PATH):
    """Повертає колекцію ChromaDB з документами бази знань.

    PersistentClient зберігає індекс і embedding-кеш на диску між запусками.
    Перше звернення завантажує embedding-модель (~80 MB), далі вона береться з кешу.
    """
    key = str(path)
    if key not in _collections:
        client = chromadb.PersistentClient(path=key)
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # косинусна відстань: relevance = 1 - distance
        )
        # upsert ідемпотентний: повторне завантаження тих самих ID не дублює документи
        collection.upsert(
            ids=[doc["id"] for doc in KNOWLEDGE_DOCS],
            documents=[doc["text"] for doc in KNOWLEDGE_DOCS],
            metadatas=[{"topic": doc["topic"]} for doc in KNOWLEDGE_DOCS],
        )
        _collections[key] = collection
    return _collections[key]


class KnowledgeQueryInput(BaseModel):
    """Схема аргументів для пошуку по базі знань."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(
        min_length=3,
        description=(
            "Пошуковий запит АНГЛІЙСЬКОЮ мовою: коротке питання або ключові слова, "
            "наприклад 'Louvre ticket price' або 'visa-free stay for Ukrainians in the EU'"
        ),
    )


@tool(args_schema=KnowledgeQueryInput)
def search_knowledge(query: str) -> str:
    """Пошук довідкової інформації в базі знань подорожей (3 найближчі документи).

    Використовуйте, коли потрібні ФАКТИ або ПРАВИЛА з довідника: візові вимоги, обов'язкове
    страхування, орієнтовні ціни на квитки та проживання, години роботи музеїв, транспорт
    у місті, поради з безпеки чи пакування документів.
    НЕ використовуйте для погоди (get_weather), розрахунку бюджету (calculate_budget),
    пошуку рейсів (find_transport) або бронювання (book_hotel).
    Запит формулюйте АНГЛІЙСЬКОЮ мовою.

    Args:
        query: Пошуковий запит англійською.

    Returns:
        Три найрелевантніших документи з ідентифікатором і оцінкою релевантності.
    """
    collection = get_knowledge_collection()
    result = collection.query(query_texts=[query], n_results=3)
    lines = [
        f"[{doc_id}] (релевантність {1 - distance:.2f}) {text}"
        for doc_id, text, distance in zip(
            result["ids"][0], result["documents"][0], result["distances"][0]
        )
    ]
    return "\n".join(lines)
