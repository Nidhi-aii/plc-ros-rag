# PLC/ROS Documentation Assistant (RAG + tool calling)

A small retrieval-augmented assistant that answers questions from PLC and ROS 2
documentation and cites the source file and page.

## Problem
Engineers lose time searching long manuals, and keyword search misses answers
when the wording differs from the document.

## How it works
- ingest.py: parse PDFs (pypdf), chunk by words with overlap, embed locally
  (all-MiniLM-L6-v2), store in ChromaDB.
- agent_openai.py: an LLM with two tools (search_docs, save_answer) decides when
  to search. Tool loop capped at 5 steps, tool errors returned to the model,
  every query logged by code (tools, latency, tokens). Run with Gemini
  (gemini-3.5-flash-lite) through the OpenAI Python SDK.
- eval.py: hit@k on 17 hand-written questions. A hit = a top-k chunk comes from
  the expected file AND contains an expected keyword.
- debug_misses.py: for each miss, shows whether the keyword exists in the index
  and what was retrieved instead.

Built with AI-assisted code generation. I ran, debugged and evaluated it, wrote
the test questions, and did the error analysis below. 

## Data
5 public PDFs indexed
The eval questions cover two: the ROS 2 Humble tutorial slides and the Siemens
S7-1200 System Manual V4.6. PDFs are not included in this repo.

## Results (n=17)
| Chunk / overlap | Chunks | hit@1 | hit@3 | hit@5 |
|---|---|---|---|---|
| 200 / 20 | 3,012 | 47% | 76% | 76% |
| 500 / 50 | 1,567 | 59% | 76% | 76% |
| 1000 / 100 | 1,536 | 59% | 76% | 76% |

## Findings
1. Bug found by error analysis: my chunk filter dropped chunks under 30 words,
   so short slides were never indexed. Lowering it to 10 raised hit@3 from 59%
   to 71% (chunk 500).
2. Eval artifact: pypdf extracted "ros-humble-desktop" as "ros - humble -
   desktop", so a correct retrieval was scored as a miss. I corrected that one
   keyword after seeing the results (hit@3 71% -> 76%).
3. Chunk size: no difference in hit@3. hit@1 was 2 questions lower at 200, which
   is within noise at n=17. Size 200 creates about twice as many chunks.
4. Four misses remain:
   - Communication modules (S7-1200): the answer is on p.30, retrieval returned
     p.29 and p.31. A near miss on neighboring pages.
   - Paraphrased question ("run my program on a different controller"): the
     answer page was not in the top 5. A semantic miss for the small embedding
     model.
   - Service vs topic, and launch file: the keyword sits on an overview slide
     (p.6) but retrieval returned more detailed slides. I have not yet checked
     whether those answer better, so the labels may be too narrow.

## Limitations
- Only 17 questions and 2 documents in the eval.
- Chunks are per page, so answers spanning pages are split.
- No hybrid (BM25) search, reranker or LLM-based answer grading.

## Run
pip install -r requirements.txt
python ingest.py --chunk 500 --overlap 50
python eval.py --chunk 500 --overlap 50
python agent_openai.py   (needs OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL)
