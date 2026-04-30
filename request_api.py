from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed"  # vLLM 默认不验证 key
)

response = client.chat.completions.create(
    model="xbing3",
    messages=[{"role": "user", "content": "你好，请介绍一下你自己。"}],
    max_tokens=128,
    temperature=0.7,
)

print(response.choices[0].message.content)