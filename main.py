# main.py

import json
from core.agent_creator import create_financial_agent


def main():
    # --- Prompt user for company ticker ---
    # company_ticker = input("Please enter the company ticker (e.g., AAPL, MSFT, NVDA): ").upper().strip()
    company_ticker = "AAPL"  # hardcoded for now
    # --------------------------------------

    if not company_ticker:
        print("No ticker entered. Exiting.")
        return

    print(f"Initializing financial analyst agent for {company_ticker}...")
    analyst_agent = create_financial_agent(company_ticker)

    if analyst_agent is None:
        print(f"Failed to initialize agent for {company_ticker}. Please check the ticker and your API keys.")
        return

    print("Agent is ready. Ask your financial questions. Type 'exit' to quit.")

    while True:
        user_query = input("Your question: ")
        if user_query.lower() == "exit":
            break

        try:
            response = analyst_agent.invoke({"input": user_query})

            print("\n--- Analyst Report (JSON) ---\n")

            # Try to pretty-print JSON if it's structured
            if isinstance(response, dict):
                try:
                    # if output is nested under "output", extract it
                    output = response.get("output", response)
                    print(json.dumps(output, indent=4))
                except Exception:
                    print(response)  # fallback to raw response
            else:
                print(response)

            print("\n-----------------------------\n")

        except Exception as e:
            print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()
