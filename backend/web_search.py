import os
import requests

def search_web(query: str, limit: int = 5) -> list[dict]:
    base = os.getenv("SEARXNG_URL", "http://127.0.0.1:8080").rstrip("/")
    r = requests.get(f"{base}/search", params={"q": query, "format": "json", "language": "es", "categories": "general"}, timeout=20)
    r.raise_for_status()
    return [{"title": x["title"], "url": x["url"], "content": x.get("content", "")[:500]} for x in r.json().get("results", [])[:limit] if x.get("title") and x.get("url")]
