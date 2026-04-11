import requests, time, random
from bs4 import BeautifulSoup
from seo_agent.config import HEADERS, DEFAULT_DELAY, REQUEST_TIMEOUT

def scrape_page(url: str) -> dict:
    response = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "lxml")

    return {
        "url":        url,
        "title":      soup.find("title").get_text(strip=True) if soup.find("title") else "",
        "h1":         [h.get_text(strip=True) for h in soup.find_all("h1")],
        "paragraphs": [p.get_text(strip=True) for p in soup.find_all("p") if p.get_text(strip=True)],
        "links":      [a["href"] for a in soup.find_all("a", href=True) if a["href"].startswith("http")],
    }

def scrape_many(urls: list[str], delay: float = DEFAULT_DELAY) -> list[dict]:
    results = []
    for url in urls:
        try:
            results.append(scrape_page(url))
            print(f"[OK] {url}")
        except Exception as e:
            print(f"[ERR] {url} — {e}")
        time.sleep(delay + random.uniform(0, 0.5))
    return results