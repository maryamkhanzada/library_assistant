from pydantic import BaseModel
from typing import Optional
from books_db import books


from agents import (
    Agent,
    Runner,
    RunContextWrapper,
    function_tool,
    input_guardrail,
    dynamic_instruction,
    ModelSettings,
)


# User Context (BaseModel)

class UserContext(BaseModel):
    name: str
    member_id: int

class SearchResult(BaseModel):
    book: str
    exists: bool

class AvailabilityResult(BaseModel):
    book: str
    available_copies: int

class GuardrailOutput(BaseModel):
    is_library_related: bool
    reason: Optional[str] = None


# Guardrail Agent

guardrail_agent = Agent(
    name="Guardrail Agent",
    instructions=(
        "You classify if a query is library-related. "
        "Allow only: searching books, checking availability, or asking timings. "
        "Block everything else."
    ),
    model="google/gemini-2.0-flash-001",
    model_settings=ModelSettings(json_output=True),
)

@input_guardrail(guardrail_agent)
def guardrail_check(query: str) -> GuardrailOutput:
    q = (query or "").lower()
    keywords = ["book", "availability", "copies", "library", "timing", "hours", "open", "close"]
    related = any(w in q for w in keywords)
    return GuardrailOutput(is_library_related=related, reason="keyword match" if related else "off-topic")


# Member check for tool gating

def member_is_valid(ctx: UserContext) -> bool:
    return isinstance(ctx, UserContext) and ctx.member_id > 0


# Tools

@function_tool()
def search_book(book: str) -> SearchResult:
    """Search if a book exists in the library."""
    key = book.strip().lower()
    return SearchResult(book=book, exists=key in books)

@function_tool(is_enabled=member_is_valid)
def check_availability(ctx: UserContext, book: str) -> AvailabilityResult:
    """Check available copies (only for valid members)."""
    key = book.strip().lower()
    copies = books.get(key, 0)
    return AvailabilityResult(book=book, available_copies=copies)

@function_tool()
def library_timings() -> str:
    """Return library timings."""
    return "The library is open from 9 AM to 7 PM, Monday to Saturday."


# Main Library Agent

library_agent = Agent(
    name="Library Assistant",
    instructions=(
        "You are a helpful library assistant.\n"
        "- Use tools to search books and check availability.\n"
        "- Only allow availability for valid members.\n"
        "- Provide timings when asked.\n"
        "- Ignore non-library queries.\n"
        "- Handle multiple requests in one query."
    ),
    model="google/gemini-2.0-flash-001",
    model_settings=ModelSettings(json_output=True),
    tools=[search_book, check_availability, library_timings],
    input_guardrail=guardrail_check,
    dynamic_instruction=lambda ctx: f"Greet the user by name: {ctx.name}.",
)
