Project: NeuroRoute, an adaptive LLM routing system (hackathon project, solo beginner developer). Mac, Python 3.13.
- Always use venv/bin/python and venv/bin/python -m pip. Never use bare python or pip.
- Never hardcode API keys. Read them from .env with python-dotenv. Never print or log .env contents.
- All model calls go through call_model() in llm.py. No other file calls provider APIs directly (the retrieval module's embedding calls are the one allowed exception).
- Keep code simple and commented. The developer must be able to explain every line.
- Do not install new packages without asking. Never install litellm.
- Make small changes, one file at a time. Do not edit files I did not mention.
- Never commit, delete files, or run git reset --hard / git clean unless I explicitly ask.
- After writing code, show how to run and test it.