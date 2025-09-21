# core/agent_creator.py

from langchain.prompts import PromptTemplate
from langchain_community.agent_toolkits.json.base import create_json_agent
from langchain.memory import ConversationBufferWindowMemory
from langchain.tools.retriever import create_retriever_tool
from langchain_community.agent_toolkits import JsonToolkit
from langchain_community.tools.json.tool import JsonSpec

from agents.data_tools import get_stock_data, get_financial_news, get_sec_filing_section
from agents.chart_tool import create_price_chart
from core.rag_pipeline import download_and_process_filing
from langchain_ollama import OllamaLLM

from langchain.output_parsers import PydanticOutputParser, OutputFixingParser
from pydantic import BaseModel, Field

import os
from dotenv import load_dotenv

load_dotenv()


# ---------- Schema ----------
class AgentResponse(BaseModel):
    thoughts: dict = Field(..., description="The reasoning process of the agent")
    action: dict = Field(..., description="The tool the agent wants to call")


def create_financial_agent(ticker: str):
    """
    Creates and returns a financial analysis agent for a specific company ticker.
    """

    # 1. Define the LLM
    llm = OllamaLLM(model="llama2")  # keep your current setup

    # JSON parser with auto-fix
    base_parser = PydanticOutputParser(pydantic_object=AgentResponse)
    parser = OutputFixingParser.from_llm(llm=llm, parser=base_parser)

    # 2. Setup the RAG retriever tool
    retriever = download_and_process_filing(ticker)
    if retriever is None:
        print(f"Could not create RAG retriever for {ticker}. Proceeding without it.")
        filing_retriever_tool = []
    else:
        retriever_tool = create_retriever_tool(
            retriever,
            "sec_filing_retriever",
            "Searches and returns relevant information from the company's most recent 10-K or 20-F filing. Use for deep, specific questions about risks, financials, and business overview.",
        )
        filing_retriever_tool = [retriever_tool]

    # 3. Define tool specifications
    tools_spec = {
    "get_stock_data": "Get current stock data for a ticker",
    "get_financial_news": "Get recent financial news for a company",
    "get_sec_filing_section": "Get specific sections from SEC filings",
    "create_price_chart": "Create a price chart for analysis",
}


    # 4. JSON Toolkit
    json_spec = JsonSpec(dict_=tools_spec)
    json_toolkit = JsonToolkit(spec=json_spec)

    # 5. Combine all tools
    tools = [
        get_stock_data,
        get_financial_news,
        get_sec_filing_section,
        create_price_chart,
    ] + filing_retriever_tool

    # 6. JSON Prompt Template
    prompt_template = """
You are a financial analyst specializing in the company with ticker: {ticker}.

You MUST respond with a single valid JSON object that follows this schema:

{
  "thoughts": {
    "text": "string — your immediate thought",
    "reasoning": "string — reasoning behind your thought",
    "plan": "string — short step plan",
    "criticism": "string — self-criticism or caution"
  },
  "action": {
    "name": "string — name of the tool to call",
    "args": {
      // Arguments for the tool
      // For JSON tools:
      //   json_spec_list_keys: { "object": "data" }
      //   json_spec_get_value: { "path": "data['get_stock_data']" }
      // For external tools like get_stock_data: { "ticker": "AAPL" }
    }
  }
}

IMPORTANT RULES:
1. DO NOT add backticks (`) or quotes around tool names or arguments.
2. Only one JSON object is allowed—no markdown, explanations, or extra text.
3. Always call `json_spec_list_keys` first, then `json_spec_get_value`, then external tools.
4. Stop iterating once a final answer can be given.

Human: {input}
"""





    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["input", "ticker"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    ).partial(ticker=ticker)

    # 7. Memory
    memory = ConversationBufferWindowMemory(k=5, return_messages=True)

    # 8. Create JSON Agent Executor
    agent_executor = create_json_agent(
    llm=llm,
    toolkit=json_toolkit,
    tools=tools,
    prompt=prompt,
    memory=memory,
    verbose=True,
    handle_parsing_errors=True,  # 👈 this alone handles bad outputs
    max_iterations=5,
)


    return agent_executor
