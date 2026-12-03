import os, requests
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langchain.tools import tool
from langchain.agents import create_agent
from langsmith import Client
# from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()

MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", 'groq')
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", None)
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", None)

# model = "openrouter/free"
model = "nvidia/nemotron-3.5-lightning:free"

def get_llm():
    if MODEL_PROVIDER == "groq":
        return ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    elif MODEL_PROVIDER == "open_router":
        return ChatOpenAI(model=model, api_key=OPENROUTER_API_KEY, base_url="https://openrouter.ai/api/v1/", temperature=0)

@tool
def get_weather_info(city: str):
    """Fetch the weather data of the city provided"""  # It is a docstring
    try:
        url = f'https://api.openweathermap.org/data/2.5/weather?q={city}&appid={OPENWEATHER_API_KEY}&units=metric'
        res = requests.get(url)

        data = res.json()

        return f"City: {city}\nWeather: {data['main']['temp']}\nFeels Like: {data['main']['feels_like']}\nHumidity: {data['main']['humidity']}"

    except Exception as e:
        print(e)

search_tool = TavilySearch(max_results=1)

prompt = Client().pull_prompt(prompt_identifier="hwchase17/react", dangerously_pull_public_prompt=True)

tools = [search_tool, get_weather_info]
llm = get_llm()
agent = create_agent(model=llm, tools=tools)  # Use debug=True flag for additional info

print("*******WELCOME TO SINGLE AGENT TUTORIAL USING LANGCHAIN*******")
user_input = input("Whats on you mind? Ask a question and I will answer it....\n")

if user_input:
    response = agent.invoke({"messages": [("user", user_input)]})
    print(response['messages'][-1].content)

    # To stream the response of agent
    # for token, metadata in agent.stream({"messages": [("user", user_input)]}, stream_mode="messages"):
    #     if token.content:
    #         print(token.content, end="", flush=True)
else:
    print("No input provided")

