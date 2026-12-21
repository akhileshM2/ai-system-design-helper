# System Design Helper

A TypeScript command-line agent for system design questions. It combines internal document retrieval with live web search, then synthesizes the results into an answer.

## How it works

The agent is built with LangGraph and routes each request through these steps:

1. **Supervisor** chooses the next agent.
2. **Retrieval agent** embeds the query and searches the Supabase `design_documents` table.
3. **Search agent** looks for current information with Tavily.
4. **Synthesizer** combines the internal and web results into a final response.

OpenAI powers embeddings, routing, and answer generation. Langfuse tracing is instrumented through OpenTelemetry.

## Requirements

- Node.js 22 or later
- An OpenAI API key
- A Supabase project with the `design_documents` table and `match_design_documents` RPC configured
- A Tavily API key for web search
- Langfuse credentials if you want traces sent to Langfuse

## Setup

Install dependencies:

```bash
npm install
```

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=...
SUPABASE_URL=...
SUPABASE_API_KEY=...
TAVILY_API_KEY=...

# Optional
OPENAI_MODEL=gpt-4o-mini
OPENAI_URL=...
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_BASE_URL=...
```

`OPENAI_URL` is only needed when using an OpenAI-compatible endpoint. Langfuse variables are optional for local use, but are needed to send traces to your Langfuse project.

The retrieval code calls the Supabase RPC with `query_embedding`, `match_threshold`, and `match_count`. The function should return rows with a `content` field. The ingestion code stores document chunks with `content` and `embedding` fields in `design_documents`.

## Run the agent

Compile the TypeScript source and start the interactive CLI:

```bash
npx tsc
node dist/index.js
```

Enter a system design question at the prompt. Type `end`, `done`, or `exit` to stop.

## Evaluation

Golden cases are stored one JSON object per line in [`evals/goldens.jsonl`](evals/goldens.jsonl). Each item has an `input`, an `expected_output`, and optional `tags`.

Run the DeepEval/Vitest suite with:

```bash
npx deepeval test run evals/agent.test.ts
```

The current test evaluates answer relevancy and faithfulness with `gpt-4o-mini`, using a threshold of `0.7` for each metric. The `expected_output` values are included in test cases, but these two metrics do not score direct similarity to the expected answer.

Evaluation calls use an LLM judge and can take time or incur API costs. They also need the agent's OpenAI, Supabase, and Tavily credentials because each golden runs through the full agent.

## Document ingestion

`src/db.ts` contains the PDF/DOCX chunking and embedding ingestion flow. Before using it, update its hard-coded input folder path to point to your documents. It currently runs ingestion when the module is loaded, so do not import it from other application code.

## Project structure

```text
src/
  config.ts          OpenAI and Supabase clients
  db.ts              Document chunking and embedding ingestion
  docProcessor.ts    PDF and DOCX text extraction
  index.ts           LangGraph workflow and interactive CLI
  instrumentation.ts OpenTelemetry/Langfuse SDK setup
  observability.ts   Langfuse tracing helpers
evals/
  agent.test.ts      DeepEval metrics run through Vitest
  goldens.jsonl      Evaluation inputs and reference answers
```
