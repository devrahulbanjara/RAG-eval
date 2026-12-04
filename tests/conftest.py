"""Every test is offline: Pinecone, the embedding model, the generator and the
judge are replaced by fakes, so no API key is needed and nothing is sent."""

import os

# Set before src.config is imported. Placeholders override any real keys in a
# local .env, so a test can never reach a paid API by accident.
os.environ["OPENAI_API_KEY"] = "sk-test-not-a-real-key"
os.environ["PINECONE_API_KEY"] = "pc-test-not-a-real-key"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
