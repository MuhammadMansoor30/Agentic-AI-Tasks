from langchain_core.messages import ToolMessage
from src.agents import build_search_agent, build_reader_agent, writer_chain, critic_chain

def research_pipeline(topic: str):
    state = {}

    # Search Agent
    print("Search Agent Started")

    search_agent = build_search_agent()
    search_result = search_agent.invoke({"messages": [("user", f"Find rcent and reliable information about the following topic: {topic}")]})

    state['search_results_summary'] = search_result['messages'][-1].content
    state['search_results'] = "\n".join(message.content for message in search_result['messages'] if isinstance(message, ToolMessage))

    print("Search Agent Completed")

    # Reader Agent
    print("Reader Agent Started")
    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({"messages": [("user", f"Based on the following results about the topic: {topic} pick a relevant URL and scrape it for more details and content. Search Results: {state['search_results'][:800]}")]})

    state['reader_results'] = reader_result['messages'][-1].content
    
    print("Reader Agent Completed")

    # Writer Chain
    print("Writer Chain Started")
    state['report'] = writer_chain.invoke({"topic": topic, "research": f"Search Results: {state['search_results']}\n Scraped Data: {state['reader_results']}"})

    print("Writer Completed")

    # Critic Chain
    print("Critic Chain Started")
    state['feedback'] = critic_chain.invoke({"report": state['report']})

    print("Critic Completed")

    return state
