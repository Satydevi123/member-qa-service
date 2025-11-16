from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
import httpx
import re

MESSAGES_API_BASE = "https://november7-730026606190.europe-west1.run.app"

app = FastAPI(title="Member QA Service")


class AskResponse(BaseModel):
    answer: str


# ====================================================================
# Fetch messages from external API (with redirects & timeout handling)
# ====================================================================

async def fetch_messages() -> List[Dict[str, Any]]:
    """
    Fetch messages from the upstream API.
    Handles timeouts, redirects, and malformed responses.
    """
    url = f"{MESSAGES_API_BASE}/messages/"

    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            resp = await client.get(url)

    except httpx.ReadTimeout:
        raise HTTPException(
            status_code=504,
            detail="Timed out while contacting the /messages API",
        )

    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Error while requesting /messages API: {exc}",
        )

    if resp.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream /messages API returned {resp.status_code}",
        )

    data = resp.json()

    # Try common patterns in case upstream shape changes
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ["results", "data", "items", "messages", "rows"]:
            if key in data and isinstance(data[key], list):
                return data[key]

    raise HTTPException(status_code=500, detail="Unexpected /messages format")


# ====================================================================
# Message parsing helpers
# ====================================================================

def get_member_name_from_message(msg: Dict[str, Any]) -> Optional[str]:
    """
    Try to infer a human-readable member name.
    We guess several common field patterns; it's OK if none exist.
    """
    member = (
        msg.get("member")
        or msg.get("user")
        or msg.get("member_info")
        or msg.get("profile")
    )
    if isinstance(member, dict):
        first = (
            member.get("first_name")
            or member.get("firstName")
            or member.get("given_name")
        )
        last = (
            member.get("last_name")
            or member.get("lastName")
            or member.get("family_name")
        )
        if first and last:
            return f"{first} {last}"
        if first:
            return first
        if last:
            return last

    for key in ["member_name", "memberName", "name", "full_name", "author"]:
        if key in msg and isinstance(msg[key], str):
            return msg[key]

    return None


def get_message_text(msg: Dict[str, Any]) -> str:
    for key in ["text", "message", "body", "content"]:
        if key in msg and isinstance(msg[key], str):
            return msg[key]
    return ""


# ====================================================================
# Question understanding
# ====================================================================

def classify_question_type(question: str) -> str:
    q = question.lower().strip()

    if q.startswith("when") or " when " in q:
        return "when"
    if q.startswith("how many") or " how many " in q:
        return "how_many"
    if q.startswith("what are") or "favorite" in q or "favourite" in q:
        return "what_list"
    return "generic"


def extract_member_from_question(question: str, member_names: List[str]) -> Optional[str]:
    q_low = question.lower()

    # Match full name first
    for name in member_names:
        if name and name.lower() in q_low:
            return name

    # Match first or last name
    q_tokens = set(q_low.split())
    for name in member_names:
        if not name:
            continue
        pieces = name.lower().split()
        if any(p in q_tokens for p in pieces):
            return name

    return None


# ====================================================================
# Relevance scoring
# ====================================================================

def rank_messages_by_relevance(question: str, messages: List[Dict[str, Any]], top_k: int = 5):
    q_tokens = set(re.findall(r"\w+", question.lower()))

    scored = []
    for msg in messages:
        text = get_message_text(msg).lower()
        if not text:
            continue
        m_tokens = set(re.findall(r"\w+", text))
        score = len(q_tokens & m_tokens)
        if score > 0:
            scored.append((score, msg))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [m for _, m in scored[:top_k]]


# ====================================================================
# Answer extraction
# ====================================================================

def extract_when_answer(text: str) -> Optional[str]:
    patterns = [
        r"\b\d{1,2}(st|nd|rd|th)?\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*",
        r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}(st|nd|rd|th)?",
        r"\b\d{4}-\d{2}-\d{2}\b"
    ]

    for pat in patterns:
        match = re.search(pat, text, re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def extract_how_many_answer(text: str) -> Optional[str]:
    match = re.search(r"\b\d+\b", text)
    return match.group(0) if match else None


def extract_list_answer(text: str) -> Optional[str]:
    return text.strip() or None


def build_answer(question: str, member_name: Optional[str], ranked_msgs: List[Dict[str, Any]]):
    if not ranked_msgs:
        if member_name:
            return f"I couldn’t find any information about {member_name}."
        return "I couldn't find relevant information."

    text = get_message_text(ranked_msgs[0])
    qtype = classify_question_type(question)

    if qtype == "when":
        result = extract_when_answer(text)
        if result and member_name:
            return f"{member_name} is planning that for {result}."
        return result or text

    if qtype == "how_many":
        result = extract_how_many_answer(text)
        if result and member_name:
            return f"{member_name} has {result}."
        return result or text

    if qtype == "what_list":
        return extract_list_answer(text) or text

    return text


# ====================================================================
# FastAPI Endpoint
# ====================================================================

@app.get("/ask", response_model=AskResponse)
async def ask(q: str = Query(..., description="Natural language question")):
    question = q.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    # 1) Fetch messages
    messages = await fetch_messages()
    if not messages:
        raise HTTPException(status_code=502, detail="No messages returned from upstream API")

    # 2) Try to group by member name (if present)
    member_by_name: Dict[str, List[Dict[str, Any]]] = {}
    for msg in messages:
        name = get_member_name_from_message(msg)
        if name:
            member_by_name.setdefault(name, []).append(msg)

    # 3) If we have member names, try to identify which member
    target_member: Optional[str] = None
    if member_by_name:
        member_names = list(member_by_name.keys())
        target_member = extract_member_from_question(question, member_names)

    # 4) If we know the member, restrict to their messages
    if target_member:
        ranked = rank_messages_by_relevance(question, member_by_name[target_member])
        answer = build_answer(question, target_member, ranked)
        return AskResponse(answer=answer)

    # 5) Fallback: no member names or no match → search across all messages
    ranked_global = rank_messages_by_relevance(question, messages)
    answer = build_answer(question, None, ranked_global)
    return AskResponse(answer=answer)
