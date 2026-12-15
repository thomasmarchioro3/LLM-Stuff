import time

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter

# Read environment variables from .env
_ = load_dotenv()

# Find more on https://openrouter.ai/models?order=pricing-low-to-high
MODEL_NAME = "nvidia/nemotron-3-ultra-550b-a55b:free"

def main():

    llm = ChatOpenRouter(
        model=MODEL_NAME,
        temperature=0.0,
        max_retries=2,
    )

    tic = time.perf_counter()
    response = llm.invoke("What is a Nash equilibrium?")
    toc = time.perf_counter()

    print(f"Elapsed time: {toc - tic} seconds")
    print(response.content)

if __name__ == "__main__":
    main()
