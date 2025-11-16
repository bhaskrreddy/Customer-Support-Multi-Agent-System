"""LLM Prompts"""

SINGLE_AGENT = """Analyze ticket and respond in JSON:
Customer: {customer_name}
Subject: {subject}
Message: {message}

Return: {{"category": "technical|billing|shipping|product|general", "sentiment": "positive|neutral|frustrated|angry", "urgency": "low|medium|high", "response": "professional response"}}"""

CLASSIFIER = """Classify ticket into JSON:
Message: {message}

Return: {{"category": "technical|billing|shipping|product|general", "sentiment": "positive|neutral|frustrated|angry", "urgency": "low|medium|high"}}"""

ROUTER = """Route based on: Category={category}, Sentiment={sentiment}, Urgency={urgency}
Rules: technical/product→knowledge, critical/angry→escalate, simple→direct

Return: {{"route": "knowledge|direct|escalate", "reason": "why"}}"""

RESPONSE = """Generate response for:
Customer: {customer_name}
Category: {category}, Sentiment: {sentiment}, Urgency: {urgency}
Message: {message}
{kb_context}

Write professional, empathetic response with clear steps."""

SUPERVISOR = """Review response quality:
Issue: {message}
Response: {response}

Return: {{"approved": true|false, "confidence": 0.0-1.0, "feedback": "if not approved"}}"""
