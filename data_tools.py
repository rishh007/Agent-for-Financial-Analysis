# agents/data_tools.py

import os
import yfinance as yf
import requests
from bs4 import BeautifulSoup
from sec_api import ExtractorApi
from newsapi import NewsApiClient
from langchain.agents import tool
from dotenv import load_dotenv

load_dotenv()

@tool
def get_stock_data(ticker: str) -> dict:
    """
    Fetches historical market data and key financial metrics for a given stock ticker using yfinance.
    """
    stock = yf.Ticker(ticker)
    
    # Get historical market data for the last year
    hist = stock.history(period="1y")
    
    # Get key financial info
    info = stock.info
    
    # Prepare a summary
    market_data = {
        "current_price": info.get("currentPrice"),
        "market_cap": info.get("marketCap"),
        "pe_ratio": info.get("trailingPE"),
        "eps": info.get("trailingEps"),
        "52_week_high": info.get("fiftyTwoWeekHigh"),
        "52_week_low": info.get("fiftyTwoWeekLow"),
        "price_history_df": hist.to_json() # Store history as JSON for easy use
    }
    return market_data

@tool
def get_financial_news(company_name: str) -> list:
    """
    Fetches recent financial news articles for a given company name.
    It returns a list of dictionaries, each containing the title, URL, and a snippet of the article content.
    """
    newsapi = NewsApiClient(api_key=os.getenv("NEWS_API_KEY"))
    
    # Fetch top headlines
    top_headlines = newsapi.get_everything(
        q=company_name,
        language='en',
        sort_by='publishedAt',
        page_size=10 # Limit to 10 recent articles
    )
    
    articles_summary = []
    for article in top_headlines['articles']:
        try:
            # Simple scrape to get the first paragraph of content
            response = requests.get(article['url'], timeout=5)
            soup = BeautifulSoup(response.content, 'html.parser')
            first_paragraph = soup.find('p').get_text() if soup.find('p') else "No content preview available."
            
            articles_summary.append({
                "title": article['title'],
                "url": article['url'],
                "content_snippet": first_paragraph[:250] + "..." # Truncate for brevity
            })
        except Exception as e:
            # Skip articles that can't be fetched or parsed
            print(f"Skipping article {article['url']} due to error: {e}")
            continue
            
    return articles_summary

@tool
def get_sec_filing_section(ticker: str, filing_type: str, section: str) -> str:
    """
    Extracts a specific section from the most recent SEC filing of a given type (e.g., 10-K, 10-Q) for a company.
    Valid sections are: '1', '1A', '1B', '2', '3', '4', '5', '6', '7', '7A', '8', '9', '9A', '9B', '10', '11', '12', '13', '14', '15'.
    '1A' is 'Risk Factors', '7' is 'Management's Discussion and Analysis'.
    """
    extractorApi = ExtractorApi(os.getenv("SEC_API_KEY"))
    
    # URL of the latest filing of the specified type
    filing_url = extractorApi.get_filing_url(ticker=ticker, form_type=filing_type)
    
    if not filing_url:
        return f"No recent {filing_type} found for {ticker}."
    
    # Extract the text of the specified section
    try:
        section_text = extractorApi.get_section(filing_url=filing_url, section=section, return_type="text")
        return section_text[:4000] # Truncate to stay within context limits
    except Exception as e:
        return f"Could not extract section {section} from {filing_type} for {ticker}. Error: {e}"