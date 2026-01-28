# Vehicle Recommendation Agent 

An end-to-end production-ready conversational AI agent that helps users find their ideal vehicle through intelligent multi-turn conversations.

## Project Overview

This project demonstrates a production-grade GenAI system using agentic architecture to provide personalized vehicle recommendations. The system orchestrates multiple specialized agents to understand user preferences, search inventory, and explain trade-offs.

## Key Features

### 1. Multi-Turn Conversation Agent
- Extracts user preferences (budget, usage, family size, fuel type)
- Handles ambiguous requests with clarifying questions
- Maintains conversation context across interactions

### 2. Agentic Architecture
- **Reasoning Agent**: Interprets user needs and determines next steps
- **Preference Extractor**: Analyzes conversation to build user profile
- **Vehicle Matcher**: Queries inventory and ranks recommendations
- **Comparison Agent**: Explains trade-offs between options

### 3. Production-Ready Design
- Multi-LLM provider support (OpenAI + Anthropic Claude fallback)
- Comprehensive evaluation framework
- Structured logging and monitoring
- Docker containerization
- Cost tracking per conversation
- Error handling and graceful degradation

### 4. Evaluation & Testing
- 15+ realistic conversation scenarios
- Metrics: relevance, efficiency, user satisfaction proxy
- A/B testing framework for prompt optimization

## Architecture

```
┌─────────────────────────────────────────────────┐
│           FastAPI Backend (REST API)            │
└─────────────────────┬───────────────────────────┘
                      │
        ┌─────────────▼──────────────┐
        │  Conversation Orchestrator  │
        └─────────────┬───────────────┘
                      │
        ┌─────────────┼──────────────┐
        │             │              │
   ┌────▼────┐  ┌────▼────┐  ┌─────▼─────┐
   │Preference│  │ Vehicle │  │Comparison │
   │Extractor │  │ Matcher │  │   Agent   │
   └─────┬────┘  └────┬────┘  └─────┬─────┘
         │            │              │
         └────────────┼──────────────┘
                      │
              ┌───────▼────────┐
              │ LLM Provider   │
              │ (Multi-backend)│
              └────────────────┘
```

## Quick Start

### Prerequisites
- Python 3.9+
- Docker & Docker Compose (optional)
- OpenAI API key (required)
- Anthropic API key (optional, for fallback)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/vehicle-recommendation-agent.git
cd vehicle-recommendation-agent
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your API keys
```

5. Run the API:
```bash
uvicorn api.fastapi_app:app --reload
```

### Using Docker

```bash
docker-compose up --build
```

## Usage

### API Endpoints

**Start a new conversation:**
```bash
curl -X POST http://localhost:8000/conversation/start
```

**Send a message:**
```bash
curl -X POST http://localhost:8000/conversation/message \
  -H "Content-Type: application/json" \
  -d '{"session_id": "xxx", "message": "I need a family car under $30k"}'
```

**Get recommendations:**
```bash
curl -X GET http://localhost:8000/conversation/{session_id}/recommendations
```

### Python Client Example

```python
from agents.conversation_agent import ConversationAgent

agent = ConversationAgent()
session_id = agent.start_conversation()

response = agent.process_message(
    session_id,
    "I'm looking for a reliable car for my family of 4, budget around $35,000"
)

print(response['message'])
print(response['recommendations'])
```

## Evaluation

Run the evaluation suite:
```bash
python -m pytest tests/
python evaluation/test_scenarios.py
```

View metrics:
```bash
python evaluation/metrics.py --report
```

## Key Metrics Tracked

- **Conversation Efficiency**: Average turns to recommendation
- **Relevance Score**: Match between preferences and recommendations
- **User Satisfaction Proxy**: Based on clarification needs
- **Cost Per Conversation**: Token usage and API costs
- **Latency**: Response time per message

## Technical Stack

- **Framework**: LangChain for agent orchestration
- **LLM Providers**: OpenAI (primary), Anthropic Claude (fallback)
- **API**: FastAPI with async support
- **Data Storage**: JSON (demo), easily extendable to PostgreSQL/Snowflake
- **Containerization**: Docker & Docker Compose
- **Testing**: Pytest with conversation scenarios
- **Monitoring**: Structured logging with cost tracking

## Project Structure

```
vehicle-recommendation-agent/
├── agents/
│   ├── __init__.py
│   ├── conversation_agent.py      # Main orchestrator
│   ├── preference_extractor.py    # User preference extraction
│   └── vehicle_matcher.py         # Inventory matching logic
├── llm/
│   ├── __init__.py
│   ├── prompts.py                 # Prompt templates
│   └── multi_provider.py          # LLM provider abstraction
├── data/
│   ├── sample_vehicles.json       # Mock inventory
│   └── models.py                  # Data models (Pydantic)
├── evaluation/
│   ├── test_scenarios.py          # Test conversations
│   └── metrics.py                 # Evaluation metrics
├── api/
│   ├── __init__.py
│   └── fastapi_app.py             # REST API
├── tests/
│   ├── test_agents.py
│   ├── test_llm.py
│   └── test_api.py
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── .env.example
└── README.md
```

## Key Learning Outcomes

This project demonstrates:

1. **Production GenAI Engineering**: Multi-provider LLM integration with fallbacks
2. **Agentic Architecture**: Orchestration of specialized agents for complex tasks
3. **Evaluation-Driven Development**: Systematic testing and metrics
4. **Scalability**: Containerized, stateless API design
5. **Cost Awareness**: Token tracking and optimization strategies

## Production Considerations

- **Latency Optimization**: Async operations, streaming responses
- **Cost Management**: Prompt caching, model selection strategy
- **Error Handling**: Graceful degradation with fallback providers
- **Monitoring**: Structured logs for conversation analysis
- **Security**: API key management, rate limiting

## Future Enhancements

- [ ] Add Streamlit/Gradio UI for demo
- [ ] Integrate with real inventory APIs
- [ ] Implement conversation memory with vector database
- [ ] Add user feedback collection
- [ ] Deploy to AWS Lambda for serverless architecture
- [ ] Integrate with Snowflake for analytics

## Author

**Cedric Emmanuel KIRE**
- Building production-grade GenAI systems
- Focused on enterprise AI deployment and evaluation

## 📄 License

MIT License - feel free to use this project for learning and interviews!

---

*Built to demonstrate production-ready GenAI agent systems for enterprise applications.*
