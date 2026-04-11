import requests, time
from bs4 import BeautifulSoup
from seo_agent.config import HEADERS, REQUEST_TIMEOUT

def scrape_products(base_url: str, pages: int = 3) -> list[dict]:
    all_products = []

    for page_num in range(1, pages + 1):
        url  = f"{base_url}?page={page_num}"
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")

        for card in soup.select(".product-card"):
            name_el   = card.select_one(".product-title")
            price_el  = card.select_one(".product-price")
            rating_el = card.select_one(".rating")
            all_products.append({
                "name":   name_el.get_text(strip=True)   if name_el   else "N/A",
                "price":  price_el.get_text(strip=True)  if price_el  else "N/A",
                "rating": rating_el.get_text(strip=True) if rating_el else "N/A",
                "page":   page_num,
            })

        print(f"Page {page_num}: {len(all_products)} products so far")
        time.sleep(1.5)

    return all_products