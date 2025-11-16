"""Phase 2: Multi-Agent System with LangGraph"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import pandas as pd
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

from utils.config import config
from utils.prompts import CLASSIFIER, ROUTER, RESPONSE, SUPERVISOR
from tools.knowledge_search import KnowledgeBase

# Initialize
llm = ChatGroq(
    groq_api_key=config.api_key, 
    model_name=config.get("llm.model"), 
    temperature=config.get("llm.temperature")
)
kb = KnowledgeBase(config)

class State(TypedDict):
    ticket_id: str
    customer_name: str
    subject: str
    message: str
    category: Optional[str]
    sentiment: Optional[str]
    urgency: Optional[str]
    route: Optional[str]
    kb_context: Optional[str]
    response: Optional[str]
    approved: Optional[bool]

def classifier(state: State) -> State:
    prompt = "Return valid JSON format: " + CLASSIFIER.format(message=state['message'])
    response = llm.invoke([HumanMessage(content=prompt)])
    
    try:
        result = json.loads(response.content)
    except json.JSONDecodeError:
        result = {"category": "general", "sentiment": "neutral", "urgency": "medium"}
    
    state.update(result)
    return state

def router(state: State) -> State:
    prompt = "Return valid JSON format: " + ROUTER.format(category=state['category'], sentiment=state['sentiment'], urgency=state['urgency'])
    response = llm.invoke([HumanMessage(content=prompt)])
    
    try:
        result = json.loads(response.content)
    except json.JSONDecodeError:
        result = {"route": "knowledge", "reason": "default"}
    
    state['route'] = result['route']
    return state

def knowledge(state: State) -> State:
    state['kb_context'] = kb.get_context(state['message'], state['category'])
    return state

def respond(state: State) -> State:
    prompt = RESPONSE.format(
        customer_name=state['customer_name'],
        category=state['category'],
        sentiment=state['sentiment'],
        urgency=state['urgency'],
        message=state['message'],
        kb_context=state.get('kb_context', '')
    )
    state['response'] = llm.invoke([HumanMessage(content=prompt)]).content
    return state

def supervisor(state: State) -> State:
    prompt = "Return valid JSON format: " + SUPERVISOR.format(message=state['message'], response=state['response'])
    response = llm.invoke([HumanMessage(content=prompt)])
    
    try:
        result = json.loads(response.content)
        state['approved'] = result.get('approved', True)
    except json.JSONDecodeError:
        state['approved'] = True
    
    return state

def route_decision(state: State) -> str:
    return 'knowledge' if state['route'] in ['knowledge', None] else 'respond'

def build_graph():
    graph = StateGraph(State)
    
    graph.add_node("classifier", classifier)
    graph.add_node("router", router)
    graph.add_node("knowledge", knowledge)
    graph.add_node("respond", respond)
    graph.add_node("supervisor", supervisor)
    
    graph.add_edge("classifier", "router")
    graph.add_conditional_edges("router", route_decision, {"knowledge": "knowledge", "respond": "respond"})
    graph.add_edge("knowledge", "respond")
    graph.add_edge("respond", "supervisor")
    graph.add_edge("supervisor", END)
    
    graph.set_entry_point("classifier")
    return graph.compile()

class MultiAgent:
    def __init__(self):
        self.app = build_graph()
    
    def process(self, ticket):
        state = State(
            ticket_id=ticket['ticket_id'],
            customer_name=ticket['customer_name'],
            subject=ticket['subject'],
            message=ticket['message'],
            category=None, sentiment=None, urgency=None,
            route=None, kb_context=None, response=None, approved=None
        )
        return self.app.invoke(state)

def main():
    print("=== Phase 2: Multi-Agent System ===\n")
    
    tickets_path = config.get_path("tickets_file")
    df = pd.read_csv(tickets_path)
    
    agent = MultiAgent()
    results = []
    
    for i, ticket in df.head(3).iterrows():
        print(f"[{ticket['ticket_id']}] {ticket['subject']}")
        result = agent.process(ticket)
        print(f"→ {result['category']} | {result['sentiment']} | {result['urgency']} | Route: {result['route']}")
        print(f"Response: {result['response'][:100]}...")
        print(f"Approved: {result['approved']}\n")
        
        results.append(result)
    
    # Save results to output folder
    from pathlib import Path
    import os
    
    # Get output directory from config
    output_path = config.get("paths.output_dir")
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create timestamped filename
    timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    output_file = output_dir / f"multi_agent_results_{timestamp}.json"
    
    # Write results to file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n✓ Results saved to: {output_file}")
    print(f"✓ Total tickets processed: {len(results)}")

if __name__ == "__main__":
    main()