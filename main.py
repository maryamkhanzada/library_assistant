import asyncio
from dotenv import load_dotenv
from agents import Runner, RunContextWrapper, library_agent, UserContext

load_dotenv()

# User context
ctx = UserContext(name="Maryam", member_id=1234)
wrapped_ctx = RunContextWrapper(ctx)

runner = Runner()

# Test queries
queries = [
    "Search for Harry Potter",
    "Do you have Harry Potter and how many copies are available?",
    "What are the library timings?",
    "What is the capital of France?",  # off-topic, should be blocked
]

print("\n=== Sync Runs ===")
for q in queries:
    result = runner.run_sync(library_agent, q, context=wrapped_ctx)
    print(f"\n❓ {q}")
    print("✅", result.output_text)

print("\n=== Async Run ===")
async def async_run():
    q = "Check availability of The Hobbit"
    result = await runner.run(library_agent, q, context=wrapped_ctx)
    print(f"\n❓ {q}")
    print("✅", result.output_text)

asyncio.run(async_run())
