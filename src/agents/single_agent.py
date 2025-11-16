"""Phase 1: Single Agent"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json, os
import pandas as pd
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from utils.config import config
from utils.prompts import SINGLE_AGENT
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

class SingleAgent:
    def __init__(self):
        self.llm = ChatGroq(
            groq_api_key=api_key,
            model_name=config.get("llm.model"),
            temperature=config.get("llm.temperature"),
            model_kwargs={"response_format": {"type": "json_object"}}
        )
    
    def process(self, ticket):
        prompt = SINGLE_AGENT.format(
            customer_name=ticket['customer_name'],
            subject=ticket['subject'],
            message=ticket['message']
        )
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        
        # Try to parse JSON
        try:
            result = json.loads(response.content)
        except json.JSONDecodeError:
            # If not JSON, extract from content
            content = response.content
            result = {
                "category": "general",
                "sentiment": "neutral", 
                "urgency": "medium",
                "response": content,
                "raw_response": content
            }
        
        return result

def main():
    print("=== Phase 1: Single Agent ===\n")
    
    # Load tickets
    tickets_path = config.get_path("tickets_file")
    df = pd.read_csv(tickets_path)
    
    agent = SingleAgent()
    
    for i, ticket in df.head(3).iterrows():
        print(f"[{ticket['ticket_id']}] {ticket['subject']}")
        result = agent.process(ticket)
        print(f"→ {result.get('category')} | {result.get('sentiment')} | {result.get('urgency')}")
        print(f"Response: {result.get('response', 'N/A')[:100]}...\n")

if __name__ == "__main__":
    main()