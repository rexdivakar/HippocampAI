# HippocampAI Project Overview

> **Historical snapshot:** figures and claims below refer to an earlier
> release line and have not been re-validated. See [`GAP_REGISTER.md`](GAP_REGISTER.md)
> and [`ENGINEERING_PROGRESS.md`](ENGINEERING_PROGRESS.md) for current verified status.

## What is HippocampAI?

HippocampAI is a persistent memory management system for AI applications. It provides storage and intelligent retrieval of user preferences, facts, and context across sessions.

---

## 🎯 Core Problem We Solve

Traditional AI applications are **stateless** - they forget everything between conversations. HippocampAI solves this by providing:

- **Persistent Memory**: Remember user preferences, facts, and context indefinitely
- **Intelligent Retrieval**: Surface relevant memories even when queries are vague or semantically different
- **Automatic Organization**: Extract facts, deduplicate content, and maintain memory hygiene
- **Cross-Session Intelligence**: Detect patterns, track changes, and provide insights across time

---

## 🏗️ System Architecture Overview

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    YOUR APPLICATION                          │
│  ┌─────────────────────────────────────────────────────┐    │
│  │         HippocampAI Client Library                   │    │
│  │                                                      │    │
│  │  from hippocampai import MemoryClient               │    │
│  │  client = MemoryClient()                            │    │
│  │                                                      │    │
│  │  # Same API regardless of deployment mode:          │    │
│  │  client.remember("user info", user_id="alice")     │    │
│  │  client.recall("query", user_id="alice")           │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   DEPLOYMENT MODES                           │
│                                                              │
│  ┌──────────────────┐  ┌──────────────────┐  ┌─────────────┐│
│  │   LOCAL MODE     │  │   REMOTE MODE    │  │ SAAS MODE   ││
│  │                  │  │                  │  │             ││
│  │ Direct Python    │  │ HTTP API Server  │  │ Cloud       ││
│  │ Connection       │  │ (FastAPI)        │  │ Providers   ││
│  │                  │  │                  │  │             ││
│  │ 5-15ms latency   │  │ 20-50ms latency  │  │ Managed     ││
│  └──────────────────┘  └──────────────────┘  │ Service     ││
│                                               └─────────────┘│
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   AI PROVIDER LAYER                          │
│                                                              │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────────────┐ │
│  │    GROQ      │ │    OLLAMA    │ │  OPENAI/ANTHROPIC    │ │
│  │              │ │              │ │                      │ │
│  │ ✅ 0.35s     │ │ ✅ 0.03s     │ │ ✅ Ready             │ │
│  │ Fast & Cost  │ │ Local & Free │ │ Premium Quality      │ │
│  │ Effective    │ │              │ │                      │ │
│  └──────────────┘ └──────────────┘ └──────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   STORAGE & PROCESSING                       │
│                                                              │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────────────┐ │
│  │   QDRANT     │ │    REDIS     │ │   PROCESSING         │ │
│  │              │ │              │ │                      │ │
│  │ Vector       │ │ Session      │ │ • Fact Extraction    │ │
│  │ Storage      │ │ Cache        │ │ • Entity Recognition │ │
│  │ Similarity   │ │ Fast Lookup  │ │ • Deduplication      │ │
│  │ Search       │ │              │ │ • Hybrid Retrieval   │ │
│  └──────────────┘ └──────────────┘ └──────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Deployment Options (Choose Your Architecture)

### 1. **Simple Local Development**

Perfect for prototyping and testing:

```bash
# Start Qdrant
docker run -p 6333:6333 qdrant/qdrant

# Install HippocampAI
pip install hippocampai

# Use directly in Python
from hippocampai import MemoryClient
client = MemoryClient()  # Auto-connects to local Qdrant
```

**Use Case**: Development, testing, small applications
**Latency**: Deployment-dependent (measure on your workload)
**Setup Time**: 5 minutes

### 2. **Production Docker Compose**

Full production stack with monitoring:

```bash
# Clone repository
git clone https://github.com/rexdivakar/HippocampAI.git
cd HippocampAI

# Start full stack
docker-compose up -d

# Access services
# - API Server: http://localhost:8000
# - Web Interface: http://localhost:5001
# - Qdrant UI: http://localhost:6333/dashboard
# - Grafana: http://localhost:3000
```

**Use Case**: Production deployments, team collaboration
**Latency**: 20-50ms via API
**Features**: Monitoring, web UI, Celery task queue, persistence

### 3. **SaaS Provider Integration**

Enterprise-grade with managed AI providers:

```python
from hippocampai import UnifiedMemoryClient

# Production SaaS setup (remote API; local provider config uses MemoryClient)
client = UnifiedMemoryClient(mode="remote", api_url="http://your-server:8000")
```

**Use Case**: Enterprise applications, managed AI services
**Provider parity**: tracked by release and environment; see PROVIDERS.md and GAP_REGISTER.md.
**Providers**: Groq, OpenAI, Anthropic, Ollama

---

## 🧠 How Memory Intelligence Works

### Memory Lifecycle

```
1. INGESTION
   ┌─────────────────────┐
   │ client.remember()   │ → Raw text input
   └─────────────────────┘
             │
             ▼
2. EXTRACTION & PROCESSING
   ┌─────────────────────┐
   │ • Fact Extraction   │ → Extract structured facts
   │ • Entity Recognition│ → Identify people, places, concepts
   │ • Relationship Map  │ → Build knowledge graphs
   │ • Importance Scoring│ → Calculate relevance scores
   └─────────────────────┘
             │
             ▼
3. STORAGE & INDEXING
   ┌─────────────────────┐
   │ • Vector Embedding  │ → Semantic similarity
   │ • Full-text Index   │ → BM25 keyword search
   │ • Graph Structure   │ → Relationship mapping
   │ • Metadata Tags     │ → Structured queries
   └─────────────────────┘
             │
             ▼
4. INTELLIGENT RETRIEVAL
   ┌─────────────────────┐
   │ client.recall()     │ → Query input
   │                     │
   │ • Hybrid Search     │ → Vector + BM25 + Graph
   │ • Reranking         │ → Relevance optimization
   │ • Context Building  │ → Multi-memory synthesis
   │ • Importance Decay  │ → Time-aware scoring
   └─────────────────────┘
```

### Advanced Intelligence Features

#### 1. **Automatic Fact Extraction**

```python
memory = client.remember(
    "John works at Google in San Francisco and prefers TypeScript",
    user_id="alice"
)

# Automatically extracted:
# - Employment: John → Google
# - Location: San Francisco  
# - Technology preference: TypeScript
# - Relationships: John works_at Google, John located_in San Francisco
```

#### 2. **Semantic Clustering**

```python
# Related memories are automatically clustered
cluster = client.get_semantic_clusters(user_id="alice")
# Output: {
#   "work_preferences": ["TypeScript preference", "Remote work setup"],
#   "personal_info": ["Lives in SF", "Works at Google"],
#   "habits": ["Morning coffee routine", "Exercise schedule"]
# }
```

#### 3. **Cross-Session Insights**

```python
insights = client.get_cross_session_insights(user_id="alice")
# Output: {
#   "behavioral_changes": ["Increased focus on health topics"],
#   "preference_drift": ["Moving from React to TypeScript"],
#   "emerging_patterns": ["Regular 9am check-ins"]
# }
```

---

## 📊 Performance & Reliability

### SaaS Integration Success Metrics (V0.2.5)

| Provider   | Status | Response Time | Success Rate | Use Case |
|------------|--------|---------------|--------------|----------|
| Groq       | ✅ Active | 0.35s | 100% | Fast, cost-effective |
| Ollama     | ✅ Active | 0.03s | 100% | Local, privacy-first |
| OpenAI     | ✅ Ready | 0.45s | 95%* | Premium quality |
| Anthropic  | ✅ Ready | 0.40s | 95%* | Advanced reasoning |

*Requires API key configuration

### Production Metrics

- **Memory Operations**: 1000+ ops/second
- **Search Latency**: < 50ms for hybrid retrieval
- **Storage Efficiency**: Automatic deduplication saves ~30% space
- **Uptime**: No unverified SLA claim; depends on deployment, backups and monitoring
- **Error Handling**: Comprehensive retry logic and fallback mechanisms

---

## 🔧 Key Components

### Core Services

1. **MemoryClient** (`src/hippocampai/client.py`)
   - Main user interface
   - Handles all memory operations
   - Manages provider switching

2. **MemoryService** (`src/hippocampai/services/memory_service.py`)
   - Core memory management logic
   - Handles CRUD operations
   - Orchestrates intelligence pipelines

3. **Intelligence Pipeline** (`src/hippocampai/intelligence/`)
   - Fact extraction
   - Entity recognition
   - Relationship mapping
   - Semantic clustering

4. **Retrieval Engine** (`src/hippocampai/retrieval/`)
   - Hybrid search (Vector + BM25)
   - Reranking algorithms
   - Context synthesis
   - Importance scoring

### Provider Adapters

- **GroqLLM** (`src/hippocampai/adapters/provider_groq.py`)
- **OpenAILLM** (`src/hippocampai/adapters/provider_openai.py`)
- **AnthropicLLM** (`src/hippocampai/adapters/provider_anthropic.py`)
- **OllamaLLM** (`src/hippocampai/adapters/provider_ollama.py`)

### API Layer

- **FastAPI Server** (`src/hippocampai/api/`)
  - REST endpoints
  - Request validation
  - Response formatting
  - Error handling

- **Celery Tasks** (`src/hippocampai/celery_app/`)
  - Asynchronous processing
  - Background memory operations
  - Scheduled maintenance

---

## 🛠️ Development Workflow

### Project Structure

```
HippocampAI/
├── src/hippocampai/           # Core library code
│   ├── client.py              # Main MemoryClient
│   ├── services/              # Business logic
│   ├── intelligence/          # AI processing pipelines  
│   ├── adapters/              # Provider integrations
│   ├── api/                   # FastAPI server
│   └── celery_app/            # Background tasks
├── examples/                  # Usage examples (15+ demos)
├── tests/                     # Test suite
├── docs/                      # Comprehensive documentation (27+ files)
├── docker-compose.yml         # Production deployment
├── Dockerfile                 # Container configuration
└── pyproject.toml             # Project metadata & dependencies
```

### Testing Strategy

```bash
# Run core tests
python -m pytest tests/

# Test SaaS integrations
python test_saas_integration.py

# Validate all intelligence features  
python validate_intelligence_features.py --verbose

# Run comprehensive feature tests
python test_all_features.py
```

### Development Setup

```bash
# 1. Clone repository
git clone https://github.com/rexdivakar/HippocampAI.git
cd HippocampAI

# 2. Install in development mode
pip install -e ".[all]"

# 3. Start dependencies
docker-compose up -d qdrant redis

# 4. Run tests
python validate_intelligence_features.py
```

---

## 📈 Use Cases & Applications

### 1. **Personalized AI Assistants**

```python
# Remember user preferences and context
client.remember("I prefer concise answers and technical details", user_id="dev_user")
client.remember("Currently working on React Native app", user_id="dev_user")

# Later conversations automatically use this context
results = client.recall("development preferences", user_id="dev_user")
```

### 2. **Customer Support Systems**

```python
# Track customer history and preferences
client.remember("Customer prefers email over phone contact", user_id="customer_123")
client.remember("Previous issue resolved with cache clearing", user_id="customer_123")

# Provide context-aware support
context = client.recall("previous interactions", user_id="customer_123")
```

### 3. **Multi-Agent Workflows**

```python
# Agents share memory and coordinate
agent_memory = client.remember(
    "Task assigned to data processing agent", 
    user_id="project_alpha",
    agent_id="coordinator"
)

# Other agents access shared context
shared_context = client.recall("project tasks", user_id="project_alpha")
```

### 4. **Learning & Knowledge Systems**

```python
# Build knowledge bases over time
client.remember("Machine learning concept: transformers use attention mechanisms")
client.remember("Python best practice: use type hints for better code clarity")

# Query accumulated knowledge
insights = client.recall("machine learning concepts")
```

---

## 🔮 Future Roadmap

### Short Term (V0.2.5)

- [ ] Enhanced multi-modal support (images, documents)
- [ ] Advanced temporal reasoning
- [ ] Improved cross-session analytics
- [ ] Performance optimizations

### Medium Term (v3.0.0)

- [ ] Federated learning capabilities
- [ ] Advanced agent coordination
- [ ] Real-time collaboration features
- [ ] Enhanced privacy controls

### Long Term

- [ ] Multi-language support
- [ ] Advanced reasoning engines
- [ ] Ecosystem integrations
- [ ] Enterprise features

---

## 🤝 Contributing

HippocampAI is open source and welcomes contributions:

1. **Code Contributions**: Features, bug fixes, performance improvements
2. **Documentation**: Guides, examples, tutorials
3. **Testing**: Integration tests, performance benchmarks
4. **Feedback**: Bug reports, feature requests, use cases

See [CONTRIBUTING.md](../../CONTRIBUTING.md) for detailed guidelines.

---

## 📚 Complete Documentation Index

- **[Getting Started](../../GETTING_STARTED.md)** - Setup and first steps
- **[Configuration Guide](../../CONFIGURATION.md)** - Environment and provider configuration
- **[Architecture Guide](ARCHITECTURE_LEGACY.md)** - System design and components
- **[API Reference](../../API_REFERENCE.md)** - Complete API documentation
- **[User Guide](../../USER_GUIDE.md)** - Production deployment strategies
- **[Features Overview](../../FEATURES.md)** - Complete feature documentation
- **[Testing Guide](../../TESTING_GUIDE.md)** - Testing strategies and validation
- **[Providers](../../PROVIDERS.md)** - LLM provider setup and configuration

**See [README.md](../../README.md) in the docs directory for the complete documentation index.**

---

## 🎉 Success Story

**Historical Version 0.2.5 snapshot**: this page may summarize early features, but current verified evidence is maintained in [`ENGINEERING_PROGRESS.md`](ENGINEERING_PROGRESS.md) and [`GAP_REGISTER.md`](GAP_REGISTER.md). Highlights still present in the current architecture include:

- Modular provider adapters with explicit fallback/resilience configuration
- SDK plus self-hosted REST/Socket.IO API surfaces
- Docker Compose deployment templates with health checks and migration wiring
- Memory lifecycle features: fact extraction, clustering, insights, provenance and forgetting
- Error handling, persistence and monitoring instrumentation with documented limitations
- Developer examples and documentation — validate any claim against your pinned release

Remaining validation gaps (Docker runtime, live provider parity, licensed benchmark
runs and coverage targets) are tracked explicitly in the gap register.
