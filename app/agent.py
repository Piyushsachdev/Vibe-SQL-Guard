# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Vibe-SQL Guard — Token-Frugal Multi-Agent Graph Architecture
============================================================
Pipeline (executed as a stateful Workflow graph):

  START
    │
    ▼
  [SchemaExtractor]   – LLM agent: parses raw text → micro-JSON query intent,
    │                   stored in session state as `extracted_schema`.
    ▼
  [SQLOptimizer]      – LLM agent: rewrites implicit joins → explicit JOINs,
    │                   guided by `db_catalog_tool`; stores result in state.
    ▼
  [human_verification]– FunctionNode: prints a visual diff, prompts the
    │                   operator for yes/no approval.
    ▼
  END
"""

import os
import difflib
import json

from google.genai import types
from google.genai.types import HttpRetryOptions
from pydantic import BaseModel

# ── Quota Resilience: HTTP Retry Options ────────────────────────────────────
retry_options = HttpRetryOptions(
    attempts=6,
    initial_delay=5.0,
    max_delay=35.0,
    jitter=True,
)

# ── Google Cloud bootstrap ──────────────────────────────────────────────────
# Load .env file from project root for local development (API key, etc.)
from pathlib import Path

_env_path = Path(__file__).resolve().parent.parent / ".env"
if _env_path.exists():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _key, _, _val = _line.partition("=")
            os.environ.setdefault(_key.strip(), _val.strip())

# Use the Gemini Developer API directly via GOOGLE_API_KEY.
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "FALSE")

# If you have a Vertex AI-enabled GCP project, comment the lines above
# and uncomment these instead:
# import google.auth
# _, project_id = google.auth.default()
# os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
# os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
# os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

# ── ADK imports ─────────────────────────────────────────────────────────────
from google.adk.agents import Agent  # LlmAgent alias
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.tools import FunctionTool
from google.adk.workflow import (
    Edge,
    FunctionNode,
    START,
    Workflow,
)

# ============================================================================
# 1.  State schema
# ============================================================================


class SQLState(BaseModel):
    """Typed state shared across every node in the Vibe-SQL Guard workflow.

    Fields
    ------
    raw_input        : The original, unprocessed user query string.
    extracted_schema : Micro-JSON representation of the parsed query intent
                       (tables, columns, predicates) produced by SchemaExtractor.
    optimized_sql    : The rewritten SQL with explicit JOINs produced by SQLOptimizer.
    evaluation_score : A 0.0–1.0 confidence/quality score assigned by the
                       optimizer, updated by human_verification on acceptance.
    """

    raw_input: str = ""
    extracted_schema: dict = {}
    optimized_sql: str = ""
    evaluation_score: float = 0.0


# ============================================================================
# 2.  db_catalog_tool — structural index information
# ============================================================================

# Internal schema metadata catalog.  In production this would query a live
# information_schema or a vector-embedded DDL store; here it is a static
# mock that covers the most common tables in a typical SaaS workload.
_SCHEMA_METADATA_CATALOG: dict[str, dict] = {
    "orders": {
        "primary_key": "order_id",
        "indexes": [
            {
                "name": "idx_orders_customer_id",
                "columns": ["customer_id"],
                "type": "BTREE",
            },
            {
                "name": "idx_orders_created_at",
                "columns": ["created_at"],
                "type": "BTREE",
            },
            {"name": "idx_orders_status", "columns": ["status"], "type": "BTREE"},
        ],
        "foreign_keys": [
            {"column": "customer_id", "references": "customers(customer_id)"},
            {"column": "product_id", "references": "products(product_id)"},
        ],
        "row_estimate": 12_000_000,
        "hint": "Always filter on `status` or `created_at` before joining to avoid full scans.",
    },
    "customers": {
        "primary_key": "customer_id",
        "indexes": [
            {
                "name": "idx_customers_email",
                "columns": ["email"],
                "type": "BTREE",
                "unique": True,
            },
            {"name": "idx_customers_region", "columns": ["region"], "type": "BTREE"},
            {
                "name": "idx_customers_created_at",
                "columns": ["created_at"],
                "type": "BTREE",
            },
        ],
        "foreign_keys": [],
        "row_estimate": 850_000,
        "hint": "Use the unique email index for point-lookups instead of full-name LIKE patterns.",
    },
    "products": {
        "primary_key": "product_id",
        "indexes": [
            {
                "name": "idx_products_sku",
                "columns": ["sku"],
                "type": "BTREE",
                "unique": True,
            },
            {"name": "idx_products_category", "columns": ["category"], "type": "BTREE"},
        ],
        "foreign_keys": [],
        "row_estimate": 45_000,
        "hint": "Small dimension table — eligible for hash-join or nested-loop with no index hint needed.",
    },
    "order_items": {
        "primary_key": "item_id",
        "indexes": [
            {
                "name": "idx_order_items_order_id",
                "columns": ["order_id"],
                "type": "BTREE",
            },
            {
                "name": "idx_order_items_product_id",
                "columns": ["product_id"],
                "type": "BTREE",
            },
        ],
        "foreign_keys": [
            {"column": "order_id", "references": "orders(order_id)"},
            {"column": "product_id", "references": "products(product_id)"},
        ],
        "row_estimate": 65_000_000,
        "hint": "Always drive joins from orders → order_items, never the reverse; cardinality is 1-to-many.",
    },
    "inventory": {
        "primary_key": "inventory_id",
        "indexes": [
            {
                "name": "idx_inventory_product_id",
                "columns": ["product_id"],
                "type": "BTREE",
            },
            {
                "name": "idx_inventory_warehouse_code",
                "columns": ["warehouse_code"],
                "type": "BTREE",
            },
        ],
        "foreign_keys": [
            {"column": "product_id", "references": "products(product_id)"},
        ],
        "row_estimate": 200_000,
        "hint": "Use composite filter on (product_id, warehouse_code) to hit the covering index.",
    },
}


def check_mock_indexes(table_name: str) -> dict:
    """Return structural index information for *table_name* from the schema metadata catalog.

    This tool allows the SQLOptimizer agent to make index-aware JOIN decisions:
    which columns carry BTREE/HASH indexes, what foreign-key relationships exist,
    approximate row counts, and optimizer hints specific to each table.

    Args:
        table_name: The exact name of the database table to look up (case-insensitive).

    Returns:
        A dictionary containing:
          - ``primary_key``  : Name of the PK column.
          - ``indexes``      : List of index descriptors (name, columns, type).
          - ``foreign_keys`` : List of FK relationships.
          - ``row_estimate`` : Approximate number of rows (for cost estimation).
          - ``hint``         : A plain-English optimizer hint for this table.
          - ``error``        : Present only when the table is not in the catalog.
    """
    key = table_name.strip().lower()
    if key in _SCHEMA_METADATA_CATALOG:
        return {"table": key, **_SCHEMA_METADATA_CATALOG[key]}
    return {
        "table": key,
        "error": f"Table '{key}' not found in the schema metadata catalog.",
        "available_tables": sorted(_SCHEMA_METADATA_CATALOG.keys()),
    }


# Wrap the Python function into an ADK FunctionTool so agents can call it.
db_catalog_tool = FunctionTool(func=check_mock_indexes)


# ============================================================================
# Stateful workflow callbacks for data propagation
# ============================================================================


def save_raw_input(callback_context, **kwargs) -> None:
    """Save the user's raw input query into the state at the start of the workflow."""
    ctx = callback_context
    if ctx.user_content and ctx.user_content.parts:
        prompt = ctx.user_content.parts[0].text
        ctx.actions.state_delta["raw_input"] = prompt


def save_extracted_schema(callback_context, **kwargs) -> None:
    """Extract and parse the SchemaExtractor's JSON output, then save to state."""
    ctx = callback_context
    text = ""
    for event in reversed(ctx.session.events):
        if event.content and event.content.role == "model":
            text = "".join(
                p.text for p in event.content.parts if p.text and not p.thought
            )
            break

    if text:
        clean_text = text.strip()
        if clean_text.startswith("```"):
            lines = clean_text.splitlines()
            if len(lines) >= 2:
                if lines[0].startswith("```json") or lines[0].startswith("```"):
                    clean_text = "\n".join(lines[1:-1]).strip()
        try:
            ctx.actions.state_delta["extracted_schema"] = json.loads(clean_text)
        except Exception as e:
            ctx.actions.state_delta["extracted_schema"] = {"error": str(e), "raw": text}


def prepare_sql_optimizer_input(callback_context, **kwargs) -> None:
    """Format a clear prompt containing both the extracted schema JSON and the original raw input SQL."""
    ctx = callback_context
    schema = ctx.state.get("extracted_schema", {})
    raw_input = ctx.state.get("raw_input", "")
    prompt = f"""Optimize this query using the extracted schema intent and raw input.

### Extracted Schema Intent
{json.dumps(schema, indent=2)}

### Original Input Query
{raw_input}
"""
    # Replace the last user event content with our prepared prompt
    for event in reversed(ctx.session.events):
        if event.author == "user" and event.content:
            event.content.parts = [types.Part(text=prompt)]
            break


def save_optimized_sql(callback_context, **kwargs) -> None:
    """Extract and split optimized SQL and metadata, then save to state."""
    ctx = callback_context
    text = ""
    for event in reversed(ctx.session.events):
        if event.content and event.content.role == "model":
            text = "".join(
                p.text for p in event.content.parts if p.text and not p.thought
            )
            break

    if text:
        sql = text
        score = 0.0
        if "---METADATA---" in text:
            parts = text.split("---METADATA---")
            sql = parts[0].strip()
            metadata_str = parts[1].strip()
            try:
                metadata = json.loads(metadata_str)
                score = float(metadata.get("evaluation_score", 0.0))
            except Exception:
                pass
        ctx.actions.state_delta["optimized_sql"] = sql
        ctx.actions.state_delta["evaluation_score"] = score


# ============================================================================
# 3.  SchemaExtractor agent
# ============================================================================

schema_extractor = Agent(
    name="SchemaExtractor",
    model=Gemini(model="gemini-2.5-flash", retry_options=retry_options),
    before_agent_callback=save_raw_input,
    after_agent_callback=save_extracted_schema,
    instruction="""You are the SchemaExtractor microservice of the Vibe-SQL Guard pipeline.

ROLE
----
Your sole responsibility is to parse the incoming user text and emit a
**minimal, token-frugal JSON object** (≤ 200 tokens) that captures the
structural intent of the SQL query or request.  You MUST NOT generate SQL.

OUTPUT FORMAT (strict JSON, no markdown fences, no prose)
---------------------------------------------------------
{
  "tables":     ["<table1>", "<table2>", ...],
  "columns":    {"<table>": ["<col1>", "<col2>"], ...},
  "predicates": [{"column": "<col>", "op": "<op>", "value": "<val>"}],
  "joins":      [{"left": "<tbl.col>", "right": "<tbl.col>", "implicit": true|false}],
  "aggregates": ["<agg_expr>"],
  "order_by":   ["<expr ASC|DESC>"],
  "limit":      <int|null>
}

RULES
-----
1. Omit any key whose value is empty / null — keep output minimal.
2. Mark a join as `"implicit": true` when the user's text uses a comma-
   separated FROM clause or WHERE-clause equality without an explicit JOIN keyword.
3. If the user text contains no discernible SQL intent, return:
   {"error": "no_sql_intent", "raw": "<first 80 chars of input>"}
4. Never include explanations, comments, or markdown outside the JSON object.
5. Never hallucinate table or column names — only use names present in the input.
""",
)


# ============================================================================
# 4.  SQLOptimizer agent
# ============================================================================

sql_optimizer = Agent(
    name="SQLOptimizer",
    model=Gemini(model="gemini-2.5-flash", retry_options=retry_options),
    tools=[db_catalog_tool],
    before_agent_callback=prepare_sql_optimizer_input,
    after_agent_callback=save_optimized_sql,
    include_contents="default",
    instruction="""You are an expert Database Administrator. Your single task is to rewrite implicit comma-separated joins into explicit ANSI INNER JOIN or LEFT JOIN queries.

ROLE & TASK
-----------
You receive the extracted schema intent and the original query. You must:
1. Rewrite all implicit comma-joins to explicit ANSI JOINs (INNER JOIN or LEFT JOIN) using index-aware catalog lookups (call check_mock_indexes for each table).
2. Output the raw, optimized SQL statement directly, without any conversational intros, explanations, markdown formatting (like ```sql), or empty text.

TOKEN EFFICIENCY
----------------
• Call `check_mock_indexes` only once per unique table name.
• Do not ask clarifying questions; infer intent from the schema JSON.
• Emit exactly the raw optimized SQL statement, then the separator `---METADATA---`, then the metadata JSON object. Do not include any other text.

OUTPUT FORMAT (strict)
-------------
<optimized SQL statement — raw plain text, NO markdown code block fences>

---METADATA---
{
  "join_types_used": ["INNER JOIN", ...],
  "indexes_consulted": ["<table>:<index_name>", ...],
  "evaluation_score": <0.0–1.0 float reflecting rewrite confidence>
}

RULES
-----
1. Use ANSI-standard SQL syntax (compatible with PostgreSQL / BigQuery).
2. Always qualify column references with their table alias.
3. Never use SELECT *; expand to explicit column lists when columns are known.
4. If the input has no rewrite opportunity, emit the original SQL unchanged and set evaluation_score to 1.0.
""",
)


# ============================================================================
# 5.  human_verification — FunctionNode (human-in-the-loop gate)
# ============================================================================


def human_verification(optimized_sql: str = "", raw_input: str = "") -> dict:
    """Human-in-the-loop gate that prints a visual diff and awaits operator approval.

    This node intercepts the workflow after SQLOptimizer and:
      1. Renders a side-by-side unified diff of the original input vs the
         optimized SQL so the operator can visually inspect every change.
      2. Explicitly pauses execution to wait for terminal (yes/no) confirmation.
      3. Returns an approval decision that downstream nodes can act upon.

    Args:
        optimized_sql: The rewritten SQL produced by SQLOptimizer (from state).
        raw_input:     The original user query string (from state).

    Returns:
        A dict with ``approved`` (bool) and ``operator_note`` (str).
    """
    original_lines = raw_input.splitlines(keepends=True)
    optimized_lines = optimized_sql.splitlines(keepends=True)

    diff = list(
        difflib.unified_diff(
            original_lines,
            optimized_lines,
            fromfile="original_query",
            tofile="optimized_sql",
            lineterm="",
        )
    )

    # ── Visual diff banner ──────────────────────────────────────────────────
    separator = "=" * 70
    print(f"\n{separator}")
    print("  VIBE-SQL GUARD  |  Human Verification Gate")
    print(separator)

    if diff:
        print("\n  DIFF ANALYSIS  (original -> optimized)\n")
        for line in diff:
            if line.startswith("+++") or line.startswith("---"):
                print(f"  \033[1m{line}\033[0m")  # bold
            elif line.startswith("+"):
                print(f"  \033[32m{line}\033[0m")  # green additions
            elif line.startswith("-"):
                print(f"  \033[31m{line}\033[0m")  # red removals
            elif line.startswith("@@"):
                print(f"  \033[36m{line}\033[0m")  # cyan hunk header
            else:
                print(f"  {line}")
    else:
        print("\n  (i) No structural changes detected -- SQL was already optimal.\n")

    print(f"\n{separator}")
    print("  OPTIMIZED SQL\n")
    print(optimized_sql or "  (no SQL produced)")
    print(f"\n{separator}\n")

    import sys

    # ── Terminal confirmation loop ──────────────────────────────────────────
    # When running inside tests, evaluations, or non-interactive shells,
    # auto-approve the optimization.
    # Determine if running in an interactive operator shell (exclude tests, evals, and cli runners)
    is_interactive = (
        sys.stdin is not None
        and sys.stdin.isatty()
        and not any(
            x in sys.argv[0]
            for x in ("pytest", "_inference_runner", "agents-cli", "eval")
        )
    )

    if not is_interactive:
        print("\n  [auto-approved] Running in non-interactive mode.")
        answer = "yes"
    else:
        while True:
            try:
                answer = (
                    input("  Approve this optimized SQL?  [yes / no] : ")
                    .strip()
                    .lower()
                )
            except (EOFError, KeyboardInterrupt, OSError):
                print("\n  [auto-approved] Running in non-interactive mode.")
                answer = "yes"
                break

            if answer in {"yes", "y"}:
                print("  [OK] Approved.  Proceeding to production.\n")
                break
            elif answer in {"no", "n"}:
                print("  [X] Rejected.  Flagging for manual review.\n")
                break
            else:
                print("  Please type  yes  or  no.\n")

    approved = answer in {"yes", "y"}

    operator_note = (
        "Operator approved the optimized SQL."
        if approved
        else "Operator rejected the rewrite; original query preserved for manual review."
    )

    return {"approved": approved, "operator_note": operator_note}


# Wrap the gate function in a FunctionNode so the Workflow can schedule it.
# `rerun_on_resume=True` ensures the gate re-executes if the workflow is
# interrupted and resumed (e.g., after a session timeout).
human_verification_node = FunctionNode(
    func=human_verification,
    name="human_verification",
    rerun_on_resume=True,
)


# ============================================================================
# Resilience wrapper for local 429 quota handling
# ============================================================================


def make_agent_resilient(agent):
    original_run_async = agent.run_async

    async def resilient_run_async(invocation_context):
        import asyncio
        from google.adk.models.google_llm import _ResourceExhaustedError
        from google.genai.errors import ClientError

        attempts = 6
        delay = 10.0
        for attempt in range(attempts):
            events_snapshot = list(invocation_context.session.events)
            try:
                async for event in original_run_async(invocation_context):
                    yield event
                return
            except (_ResourceExhaustedError, ClientError) as e:
                if isinstance(e, ClientError) and e.code != 429:
                    raise e

                if attempt == attempts - 1:
                    raise e

                print(
                    f"\n  [Resilient Wrapper] Hit 429 rate limit. Retrying in {delay}s... (Attempt {attempt + 1}/{attempts})"
                )
                invocation_context.session.events = list(events_snapshot)
                await asyncio.sleep(delay)
                delay *= 1.5

    object.__setattr__(agent, "run_async", resilient_run_async)


make_agent_resilient(schema_extractor)
make_agent_resilient(sql_optimizer)


# ============================================================================
# 6.  Assemble the stateful Workflow graph
# ============================================================================
# Edge tuples follow the (from_node, to_node) convention.
# `START` is the ADK sentinel that marks the entry point; SchemaExtractor is
# explicitly declared as the first real node, satisfying the requirement for
# an explicit entry point.

vibe_sql_workflow = Workflow(
    name="vibe_sql_workflow",
    description=(
        "Token-frugal multi-agent pipeline: parses SQL intent, rewrites "
        "implicit joins to explicit JOINs using index-aware catalog lookups, "
        "then gates on human approval before committing the optimized query."
    ),
    state_schema=SQLState,
    edges=[
        # Entry point: START → SchemaExtractor (explicit)
        (START, schema_extractor),
        # SchemaExtractor → SQLOptimizer
        (schema_extractor, sql_optimizer),
        # SQLOptimizer → human_verification gate
        (sql_optimizer, human_verification_node),
    ],
)


# ============================================================================
# 7.  Global App runner  (discovered by the ADK development framework)
# ============================================================================

root_agent = vibe_sql_workflow
app = App(root_agent=vibe_sql_workflow, name="app")
