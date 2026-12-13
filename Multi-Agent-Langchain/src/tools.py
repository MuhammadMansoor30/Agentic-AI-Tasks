from langchain.tools import tool
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from bs4 import BeautifulSoup
from readability import Document
from tavily import TavilyClient
import trafilatura, os, re, requests

load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query : str):
    """Search the web for recent and accurate information about topic and return its title, URL and content."""
    results = tavily.search(query=query, max_results=1)

    output = [
        f"Title: {result['title']}\n"
        f"URL: {result['url']}\n"
        f"Snippet: {result['content'][:300]}\n"
        for result in results['results']
    ]
    
    return "\n----\n".join(output)

@tool
def scrape_url(url: str) -> str:
    """
    Scrape and extract clean readable content from a URL.
    Uses multiple extraction strategies for better reliability.
    """

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.google.com/",
    }

    try:
        # ── Fetch page ─────────────────────────────────────
        response = requests.get(url, headers=headers, timeout=15)

        response.raise_for_status()

        html = response.text

        # ──────────────────────────────────────────────────
        # Strategy 1 → trafilatura (BEST for articles/blogs)
        # ──────────────────────────────────────────────────
        extracted = trafilatura.extract(html, include_comments=False, include_tables=False)

        if extracted and len(extracted.strip()) > 200:
            cleaned = re.sub(r'\s+', ' ', extracted)
            return cleaned[:5000]

        # ──────────────────────────────────────────────────
        # Strategy 2 → readability
        # ──────────────────────────────────────────────────
        doc = Document(html)
        clean_html = doc.summary()

        soup = BeautifulSoup(clean_html, "html.parser")

        for tag in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "form"
        ]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)

        if text and len(text.strip()) > 200:
            cleaned = re.sub(r'\s+', ' ', text)
            return cleaned[:5000]

        # ──────────────────────────────────────────────────
        # Strategy 3 → fallback full page extraction
        # ──────────────────────────────────────────────────
        soup = BeautifulSoup(html, "html.parser")

        for tag in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "form"
        ]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)

        cleaned = re.sub(r'\s+', ' ', text)

        if cleaned:
            return cleaned[:5000]

        return "Could not extract meaningful content from the page."

    except requests.exceptions.Timeout:
        return "Request timed out while scraping the URL."

    except requests.exceptions.HTTPError as e:
        return f"HTTP error occurred: {str(e)}"

    except Exception as e:
        return f"Could not scrape URL: {str(e)}"


# Langchain Tavily usage:
search_tool = TavilySearch(max_results = 1)

# res = search_tool.invoke("Give me some latest news about AI")

# for data in res['results']:
#     print(data)

# Note:
# Will use the tavily python package here to fetch the web results just to learn how tavily python works.
# Langchain tavily and tavily python return similar results only difference being how results are passed to llm.
# Langchain tavily passes the result to llm in a dict format which LLM can work on and generate a response.
# Tavily python also return a python dict which we have to manually handle and pass the data to LLM like we are doing above by converting the dict to a string.
