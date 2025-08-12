"""
Test script to verify Handit.ai tracing is working correctly.
This mimics the exact structure from the documentation.
"""

from handit_service import tracker
import time

def test_basic_tracing():
    """Test basic tracing functionality following the documentation pattern."""
    print("🧪 Testing Handit.ai Tracing...")
    
    # Start tracing
    tracing_response = tracker.start_tracing(agent_name="globant talk")
    execution_id = tracing_response.get("executionId")
    print(f"✅ Started tracing with execution ID: {execution_id}")
    
    try:
        # Test vector retrieval node
        tracker.track_node(
            input={
                "toolName": "get_context_from_vector_db",
                "parameters": {
                    "query": "test query",
                    "top_k": 2,
                    "similarity_threshold": 0.8
                },
                "extraDetails": {
                    "vector_db": "chroma",
                    "collection": "company_knowledge",
                    "embedding_model": "text-embedding-ada-002"
                }
            },
            output={
                "query": "test query",
                "similar_documents": [
                    {
                        "content": "Test document content",
                        "similarity_score": 0.94,
                        "document_id": "test_001"
                    }
                ],
                "total_results": 1
            },
            node_name="vector_context_retriever",
            agent_name="globant talk",
            node_type="tool",
            execution_id=execution_id
        )
        print("✅ Vector retrieval node tracked")
        
        # Simulate some processing time
        time.sleep(0.5)
        
        # Test LLM response node
        tracker.track_node(
            input={
                "systemPrompt": "You are a helpful assistant",
                "userPrompt": "test query",
                "extraDetails": {
                    "model": "gpt-4",
                    "temperature": 0.7,
                    "context_included": True,
                    "context_documents": 1
                }
            },
            output="This is a test response from the assistant.",
            node_name="response_generator",
            agent_name="globant talk",
            node_type="llm",
            execution_id=execution_id
        )
        print("✅ Response generator node tracked")
        
    finally:
        # End tracing
        tracker.end_tracing(execution_id=execution_id, agent_name="globant talk")
        print("✅ Tracing ended successfully")
    
    print(f"🎉 Test completed! Check Handit dashboard for execution ID: {execution_id}")

if __name__ == "__main__":
    test_basic_tracing() 