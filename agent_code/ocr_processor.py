import os
import json
import base64
import requests
from datetime import datetime
from logger.logger import logger

# Try to get API KEY from environment
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-001")

def extract_transactions_from_image(image_bytes: bytes, filename: str) -> list[tuple]:
    """
    Use OpenRouter (Gemini model) to extract handwritten ledger entries and format them as transactions.
    Returns: list of (transaction_date, type, category, amount, description)
    """
    if not OPENROUTER_API_KEY:
        logger.error("OPENROUTER_API_KEY not found in environment. OCR extraction failed.")
        raise ValueError("Missing OPENROUTER_API_KEY for handwriting extraction.")

    # Encode image to base64
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")
    
    # MIME type detection
    ext = os.path.splitext(filename)[1].lower()
    mime_type = "image/jpeg"
    if ext == ".png":
        mime_type = "image/png"
    elif ext == ".webp":
        mime_type = "image/webp"

    # OpenRouter API Endpoint
    url = "https://openrouter.ai/api/v1/chat/completions"
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "HTTP-Referer": "http://localhost:3000",
        "X-Title": "ProfitPilot Business Agent"
    }

    prompt = """
    Extract all transaction data from this handwritten ledger or receipt image. 
    Format the output as a JSON list of objects.
    Each object must have:
    - "date": Date in YYYY-MM-DD format. If only day/month is mentioned, use the current year (2026).
    - "type": "Revenue" for income/sales or "Expense" for costs/payments.
    - "category": Short category (e.g., Sales, Rent, Inventory, Food, Transport).
    - "amount": Numerical value (no currency symbols).
    - "description": Brief description of the transaction.

    Respond ONLY with the JSON array. No preamble or markdown code blocks.
    """

    payload = {
        "model": "google/gemini-2.0-flash-001", # High quality vision model on OpenRouter
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{image_base64}"
                        }
                    }
                ]
            }
        ],
        "response_format": {"type": "json_object"}
    }

    try:
        logger.info(f"Sending image OCR request to OpenRouter for {filename}...")
        response = requests.post(url, headers=headers, json=payload, timeout=45)
        response.raise_for_status()
        
        resp_json = response.json()
        
        if "choices" in resp_json and len(resp_json["choices"]) > 0:
            text_result = resp_json["choices"][0]["message"]["content"]
            logger.info("Successfully received OCR response from OpenRouter.")
            
            try:
                # Remove markdown code fences if LLM accidentally included them
                if "```" in text_result:
                    cleaned = text_result.split("```")[1]
                    if cleaned.startswith("json"): cleaned = cleaned[4:]
                    text_result = cleaned.strip()
                
                data = json.loads(text_result)
                if isinstance(data, dict) and "transactions" in data:
                    data = data["transactions"]
                elif not isinstance(data, list):
                    # If it's a single object, wrap it
                    data = [data]
                
                transactions = []
                for idx, item in enumerate(data):
                    try:
                        dt_str = item.get("date", "")
                        if not dt_str: continue 
                        
                        d = datetime.strptime(dt_str, "%Y-%m-%d").date()
                        t = str(item.get("type", "Revenue")).capitalize()
                        c = str(item.get("category", "General"))[:100]
                        a = float(item.get("amount", 0))
                        desc = str(item.get("description", c))[:500]
                        
                        transactions.append((d, t, c, a, desc))
                    except Exception as e:
                        logger.warning(f"Skipping row {idx} due to parsing error: {e}")
                        continue
                
                return transactions
            except json.JSONDecodeError as e:
                logger.error(f"JSON Decode Error: {text_result}")
                raise ValueError(f"AI returned unreadable data: {str(e)[:100]}")
        else:
            raise ValueError("OpenRouter could not read this notebook page.")

    except Exception as e:
        logger.error(f"Error during OpenRouter OCR processing: {str(e)}", exc_info=True)
        raise e