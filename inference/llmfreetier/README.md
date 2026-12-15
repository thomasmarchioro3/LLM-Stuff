# Free-tier LLM inference

## Setup


### Requirements
- [uv](https://docs.astral.sh/uv/)


### Install dependences

```sh
uv sync
```

### Setup

- Create an account on [OpenRouter](https://openrouter.ai/) and get a free-tier API key (just create a regular API key and set the credit limit to 0)
- Create a `.env` based on the `example.env` and paste you API key

### Run the code

```
uv run main.py
```

NOTE: Free-tier inference is very slow on OpenRouter. The script can take more than 1 minute to execute.
