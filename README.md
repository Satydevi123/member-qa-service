\# Member QA Service



A FastAPI-based question-answering service that analyzes member messages from a public API and returns answers to natural-language questions such as dates, counts, and lists. The service fetches data from the provided /messages endpoint, uses light NLP techniques to rank relevant messages, and extracts answers via patterns. It exposes a single GET /ask endpoint and returns responses in the format { "answer": "..." }.



