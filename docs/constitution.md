# Constitution

1. **Access control happens before scoring.** A role that cannot read a document never sees its score, snippet, or existence.
2. **Code verifies every quote.** Models propose claims; deterministic code checks exact substring offsets, minimum quote length, and numeric consistency.
3. **Abstain when evidence is missing.** Below the relevance threshold or with zero verified claims, return a fixed abstention reply.
4. **Structure survives chunking.** Tables split by row with repeated headers; chunk size never exceeds the embedding model window.
5. **Offline-first testability.** Unit and API tests run without external API keys or downloading large models.
