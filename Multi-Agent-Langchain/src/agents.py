from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from src.tools import search_tool, web_search, scrape_url
import os

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", None)

llm_1 = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
llm_2 = ChatOpenAI(model="nvidia/nemotron-3.5-lightning:free", api_key=OPENROUTER_API_KEY, base_url="https://openrouter.ai/api/v1/", temperature=0)

# 1st Agent: Search Agent
def build_search_agent():
    return create_agent(model=llm_1, tools=[search_tool])

# 2nd Agent: Reader Agent
def build_reader_agent():
    return create_agent(model=llm_2, tools=[scrape_url])

# 3rd Agent: Writer Agent using chain
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear and structured reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),

])

writer_chain = writer_prompt | llm_1 | StrOutputParser()

# 4th Agent: Critic Agent using chain
critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_prompt | llm_2 | StrOutputParser()