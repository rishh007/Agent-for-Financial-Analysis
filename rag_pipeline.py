# core/rag_pipeline.py

import os
import requests # Import the requests library
from sec_api import QueryApi
from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
# from langchain_community.embeddings import OllamaEmbeddings  # local embedding model 
from langchain_ollama import OllamaEmbeddings 
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import UnstructuredHTMLLoader

def download_and_process_filing(ticker: str, filing_type: str = "10-K") -> object:
    """
    Downloads the latest filing, processes it, splits it into chunks,
    embeds the chunks, and stores them in a FAISS vector store.
    Returns the vector store as a retriever object.
    """
    queryApi = QueryApi(api_key=os.getenv("SEC_API_KEY"))
    filings_dir = "./filings"
    os.makedirs(filings_dir, exist_ok=True)
    
    try:
        # 1. Use QueryApi to find the URL of the latest filing
        query = {
          "query": { "query_string": { "query": f"ticker:{ticker} AND formType:\"{filing_type}\"" } },
          "from": "0",
          "size": "1",
          "sort": [{ "filedAt": { "order": "desc" } }]
        }
        filings = queryApi.get_filings(query)
        
        if not filings['filings']:
             # If 10-K fails, try to find the international equivalent, 20-F
            query["query"]["query_string"]["query"] = f"ticker:{ticker} AND formType:\"20-F\""
            filings = queryApi.get_filings(query)
            if not filings['filings']:
                raise Exception(f"No 10-K or 20-F found for {ticker}")

        filing_url = filings['filings'][0]['linkToFilingDetails']
        
        # 2. Use the requests library to download the HTML from the URL
        headers = {'User-Agent': 'Financial Analyst Agent pranaybhagwat04@gmail.com'}
        response = requests.get(filing_url, headers=headers)
        response.raise_for_status() # Raise an exception for bad status codes
        filing_html = response.text
        
        # 3. Save the downloaded HTML to a local file
        file_name = f"{ticker}_{filing_type}_{filings['filings'][0]['id']}.html"
        file_path = os.path.join(filings_dir, file_name)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(filing_html)
        print(f"Downloaded and saved {file_path}")

    except Exception as e:
        print(f"Error during filing download/processing: {e}")
        return None

    # 4. Load, chunk, and embed the document
    loader = UnstructuredHTMLLoader(file_path)
    docs = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunked_docs = text_splitter.split_documents(docs)
    


    # embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    embeddings = OllamaEmbeddings(model="nomic-embed-text") # using locally installed model instead of api based (great as you dont need to worry bout api tokens)
    db = FAISS.from_documents(chunked_docs, embeddings)
    
    return db.as_retriever(search_kwargs={"k": 3})