from src.pipeline import research_pipeline

topic = input("Enter a Topic to perform research on\n")

result = research_pipeline(topic)

print(result['search_results'])
print("----------------")
print(result['reader_results'])
print("----------------")
print(result['report'])
print("----------------")
print(result['feedback'])
print("----------------")