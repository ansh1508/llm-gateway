# Semantic cache: useful hits and wrong hits

60 hand-written triples (question, paraphrase, near miss) and 6,095 different benchmark questions, each looked up in a cache holding all the others. Prompts over 64 tokens are never looked up, and numbers must match.

| similarity needed | paraphrases answered % | near misses answered wrongly % | benchmark questions matched to a different one % |
|---|---|---|---|
| 0.85 | 98 | 33 | 6.4 |
| 0.90 | 85 | 13 | 2.7 |
| 0.92 | 68 | 10 | 2.1 |
| 0.94 | 50 | 8 | 1.5 |
| 0.95 | 38 | 5 | 1.3 |
| 0.96 | 27 | 5 | 0.9 |
| 0.97 | 10 | 5 | 0.6 |
| 0.98 | 8 | 3 | 0.3 |

The last column slightly overstates errors: a few benchmark questions are rewordings of each other.
