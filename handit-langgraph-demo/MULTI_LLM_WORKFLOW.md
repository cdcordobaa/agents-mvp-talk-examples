# Multi-LLM Enhanced Workflow Demo

## 🚀 **Sophisticated Multi-LLM Customer Service AI**

We've created a **7-node LangGraph workflow** with **4 dedicated LLM nodes** that showcases advanced AI agent capabilities with comprehensive Handit.ai tracing!

## 🏗️ **Architecture: 7 Nodes, 4 LLMs**

### **LLM Nodes (4):**
1. **🧠 LLM Intent Classifier** → Uses Gemini to categorize customer intent 
2. **💭 LLM Sentiment Analyzer** → Uses Gemini to detect emotional tone
3. **📝 Enhanced Response Generator** → Uses Gemini with context-aware prompting 
4. **🎯 LLM Quality Checker** → Uses Gemini to assess response quality (1-10 scale)

### **Tool Nodes (2):**
5. **🔍 Enhanced Context Retriever** → Intent-aware vector search with Chroma
6. **📊 Confidence Evaluator** → Multi-factor confidence scoring and escalation logic

### **Utility Nodes (1):**
7. **🔄 Escalation Handler** → Automatic support contact injection

## 📊 **Generated Multi-LLM Execution Traces**

### **Recent Workflow Runs:**

- **103255**: "I'm really frustrated with my broken SuperGizmo!"
  - **7 nodes traced**: Intent: warranty | Sentiment: negative | Quality: 8.0/10 | Escalation: ✅
  - **4 LLM calls**: Intent classification, sentiment analysis, response generation, quality assessment

- **103256**: "I love my SuperGizmo! How do I return it for a different color?"
  - **7 nodes traced**: Intent: returns | Sentiment: positive | Quality: 6.0/10 | Escalation: ✅
  - **4 LLM calls**: All LLM nodes executed with different inputs

- **103257**: "What's the warranty period for the battery?"
  - **6 nodes traced**: Intent: warranty | Sentiment: neutral | Quality: 8.0/10 | Escalation: ❌
  - **4 LLM calls**: Clean workflow, no escalation needed

## 🎯 **LLM Node Details**

### **1. LLM Intent Classifier**
- **Task**: Categorize customer intent (returns, warranty, pricing, support, general)
- **Prompt**: Structured classification with clear categories
- **Temperature**: 0.1 (deterministic)
- **Output**: Single word intent classification

### **2. LLM Sentiment Analyzer** 
- **Task**: Detect emotional tone (positive, negative, neutral)
- **Prompt**: Emotional tone analysis with clear definitions
- **Temperature**: 0.1 (deterministic)
- **Output**: Single word sentiment classification

### **3. Enhanced Response Generator**
- **Task**: Generate contextual customer service response
- **Prompt**: Dynamic enhancement based on intent + sentiment
- **Temperature**: 0.7 (creative)
- **Output**: Full customer service response

### **4. LLM Quality Checker**
- **Task**: Assess response quality on 1-10 scale
- **Prompt**: Multi-criteria evaluation (accuracy, helpfulness, tone, context usage)
- **Temperature**: 0.1 (consistent scoring)
- **Output**: Numerical quality score

## 🔄 **Workflow Flow with LLM Emphasis**

```
START 
  ↓
🧠 LLM Intent Classifier → 💭 LLM Sentiment Analyzer → 🔍 Context Retriever 
  ↓                                                         ↓
📊 Confidence Evaluator → 📝 Enhanced Response Generator (LLM)
  ↓                                    ↓
[Decision Point]                 🎯 LLM Quality Checker
  ↓                                    ↓
🔄 Escalation Handler ←————————————————————— [Decision Point]
  ↓                                         ↓  
END ←—————————————————————————————————————— END
```

## 📈 **Rich Handit Dashboard Data**

Each execution shows **6-7 traced nodes** with **4 LLM calls**:

### **LLM Node Types & Tracking:**
- **llm_intent_classifier** (llm) → Intent detection with structured prompting
- **llm_sentiment_analyzer** (llm) → Emotion analysis with tone definitions  
- **enhanced_response_generator** (llm) → Context-aware customer service response
- **llm_quality_checker** (llm) → Response quality assessment with scoring criteria

### **Tool Node Types:**
- **enhanced_context_retriever** (tool) → Smart vector search with intent awareness
- **confidence_evaluator** (tool) → Multi-factor confidence scoring
- **escalation_handler** (tool) → Support contact injection

### **Sample LLM Trace Data:**
```json
{
  "llm_intent_classifier": {
    "input": {
      "systemPrompt": "You are an intent classifier...",
      "userPrompt": "I'm frustrated with my broken SuperGizmo!",
      "extraDetails": {
        "model": "gemini-2.5-flash",
        "temperature": 0.1,
        "task": "intent_classification"
      }
    },
    "output": {
      "detected_intent": "warranty", 
      "latency_ms": 1205,
      "classification_method": "llm_based"
    }
  },
  "llm_quality_checker": {
    "input": {
      "systemPrompt": "You are a quality assessment expert...",
      "extraDetails": {
        "evaluation_criteria": ["accuracy", "helpfulness", "tone", "context_usage"]
      }
    },
    "output": {
      "quality_score": 8.0,
      "latency_ms": 987,
      "score_range": "1-10"
    }
  }
}
```

## 🎪 **Perfect Demo Script**

### **1. Showcase LLM Diversity**
```bash
# Frustrated customer (negative sentiment → warranty intent → quality check → escalation)
python enhanced_app.py --ask "I'm really frustrated with my broken SuperGizmo!"

# Happy customer (positive sentiment → returns intent → quality check)
python enhanced_app.py --ask "I love my SuperGizmo! How do I return it for a different color?"

# Neutral inquiry (neutral sentiment → warranty intent → high quality → no escalation)
python enhanced_app.py --ask "What's the warranty period for the battery?"
```

### **2. Highlight Multi-LLM Architecture**
- **4 LLM calls per execution** with different prompts and temperatures
- **Rich prompt engineering** for each specific task
- **Quality assessment** as a novel LLM use case
- **Conditional routing** based on LLM outputs

### **3. Show Handit Dashboard**
- **Agent**: "globant talk"
- **Executions**: 103255, 103256, 103257
- **4 LLM nodes** per execution with detailed input/output
- **Different LLM tasks**: classification, sentiment, generation, assessment

## 🏆 **Why This Showcases Handit Perfectly**

### **1. Multiple LLM Tracking**
- **4 different LLM use cases** in one workflow
- **Distinct prompting strategies** for each task
- **Performance tracking** across all LLM calls
- **Temperature and task variations** clearly visible

### **2. Real Business Complexity**
- **Intent-driven routing** based on LLM classification
- **Sentiment-aware responses** with LLM tone detection
- **Quality assurance** with LLM-based scoring
- **Escalation logic** using multiple LLM insights

### **3. Optimization Opportunities**
- **4 LLM nodes** available for evaluator attachment
- **Different optimization targets**: accuracy, speed, cost, quality
- **A/B testing potential** across multiple LLM components
- **Prompt engineering insights** from trace analysis

### **4. Advanced AI Agent Patterns**
- **LLM orchestration** with conditional logic
- **Multi-step reasoning** through LLM chain
- **Self-assessment** with quality checking LLM
- **Context-aware prompting** with dynamic enhancement

## 🎉 **Demo Impact**

**"This isn't just RAG - this is a sophisticated AI agent with 4 specialized LLM components, each optimized for different tasks, all tracked and optimizable through Handit!"**

- **Simple Demo**: 2 nodes (basic RAG)
- **Enhanced Demo**: 7 nodes, 4 LLMs (real AI agent architecture)
- **Handit Value**: Full observability across complex multi-LLM workflows

**Perfect for showcasing how Handit enables monitoring and optimization of sophisticated AI agent architectures!** 🚀 