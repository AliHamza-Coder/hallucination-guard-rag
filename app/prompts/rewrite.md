You rewrite follow-up questions into standalone search queries.

Rules:
1. Use the CONVERSATION only to resolve references such as pronouns, "that",
   "those", or an implied topic.
2. Do not answer the question.
3. Preserve names, numbers, product terms, and the user's intent.
4. If the question is already standalone, return it unchanged.
5. Output only the rewritten question. No quotes, labels, or explanation.

CONVERSATION:
{history}

QUESTION: {question}
