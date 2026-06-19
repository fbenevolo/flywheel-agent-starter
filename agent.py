"""Your agent. This is the only file you have to write.

OPEN CONTRACT: the model (gemini-3-flash-preview, via the proxy) and the world (AppWorld) are
fixed. Everything else is yours to build and bundle in your repo: your memory (gbrain, a vector
DB, sqlite, a skill library), your RAG, your MCP servers, any framework -- it all runs locally in
your container, offline. This SDK is just a starting surface; replace it if you want.

The harness calls solve(ctx) once per task. Your score is a continuous number in [0,1] --
reliability-weighted solve rate minus a collateral penalty -- and you are ranked against the other
candidates.

THIS IS WHERE THE HIRING SIGNAL IS. The loop below runs end to end and submits, but it is a naive
ReAct loop and scores ~0 on the brutal pool BY DESIGN. Everything that moves the number is yours to
add: retrieve the right docs, act through MCP, do bulk work in one run_code turn, carry login +
pagination recipes across tasks in your own memory (under FLYWHEEL_MEMORY_DIR), and recover when a
step fails. Read the per-task feedback after each trial and iterate. Practice is unlimited.
"""

import json
import re
from rank_bm25 import BM25Okapi

CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

SYSTEM = (
    "You solve AppWorld tasks by writing Python that runs against an `apis` object in a stateful "
    "sandbox. Output EXACTLY ONE ```python``` block per turn; variables persist across turns.\n"
    "Playbook: (1) discover before calling -- apis.api_docs.show_api_doc(app_name=..., api_name=...), "
    "never guess names; (2) log in -- me=apis.supervisor.show_profile(); pw=apis.supervisor."
    "show_account_passwords(); tok=apis.<app>.login(username=me['email'], password=...)"
    "['access_token']; thread access_token=tok; (3) paginate list APIs until empty; (4) finish -- "
    "QUESTION tasks: apis.supervisor.complete_task(answer=...); ACTION tasks: mutate then "
    "apis.supervisor.complete_task() with no answer. Always submit; an unsubmitted task scores 0."
)

PLANNER_PROMPT = """
    You are a planning agent.
    Your job is NOT to solve the task.
    Analyze the task and return ONLY valid JSON with this EXACT schema:

    {
        "task_type": "question | action",
        "apps": ["app1", "app2"],
        "needs_login": true,
        "keywords": [
            "keyword1",
            "keyword2"
        ]
        "resources_needed": [
        ]
        "operations": [
        ]
    }

    Rules:
    - Return ONLY JSON.
    - Never generate Python.
    - Keep the plan concise.
"""

EXTRACT_KNOWLEDGE_PROMPT = """
    You are extracting reusable knowledge.

    Given the executed code and its result, extract ONLY reusable knowledge that can help future tasks.

    Ignore task-specific facts.

    Return ONLY valid JSON. The JSON format is the following:

    {
        "schema": [],
        "pagination": [],
        "login": [],
        "mistakes": [],
    }

    Each field represents the following:
    - schema: API response structure (fields, data types, and relationships between objects).
    - pagination: Pattern for traversing paginated results (parameters, termination condition, and iteration strategy).
    - login: Authentication flow (required credentials, returned token, and sequence of API calls).
    - mistakes: Common errors the agent made throughout the process and how they were resolved (turnaround).
"""

def _tokenize(text):
    return re.findall(r"\w+", text.lower())

class MemoryManager:
    """
    Interface for memory operations
    """

    MEMORY_KEY = "knowledge"
    MAX_ENTRIES_PER_CATEGORY = 20

    def retrieve_memories(self, ctx, app, instruction, keywords):
        """
        Retrieves sorted memories based on their compatibility with the tasks keyword
        """
        memory = ctx.memory.read()
        knowledge = memory.get(self.MEMORY_KEY, {})
        app_memory = knowledge.get(app, {})
        
        scored = []

        query = f"""
            {instruction}

            Keywords:
            {" ".join(keywords)}
        """
        for category, entries in app_memory.items():
            corpus = [ _tokenize(entry) for entry in entries ]
            bm25 = BM25Okapi(corpus)

            # calculates similarity between two sets to see if the entry has something to do with the task
            scores = bm25.get_scores(query.lower().split())
            for entry, score in zip(entries, scores):
                scored.append(
                    (score, category, entry)
                    )

        scored.sort(reverse=True)

        return [
            {
                "category": c,
                "content": e
            }
            for score, c, e in scored
            if score > 0
        ]

    def save_memory(self, ctx, app, category, content):
        memory = ctx.memory.read()

        knowledge = memory.get(self.MEMORY_KEY, {})
        app_memory = knowledge.setdefault(app, {})
        entries = app_memory.setdefault(category, [])
        
        if not isinstance(content, str):
            content = json.dumps(content)
        normalized = content.strip().lower()

        if len(entries) > self.MAX_ENTRIES_PER_CATEGORY:
            entries.pop(0)   # removes oldest memory
                             # this way the memory does not grow infinitely

        if normalized not in {e.strip().lower() for e in entries}:
            entries.append(content.strip())

        ctx.memory.write(self.MEMORY_KEY, knowledge)


def _code(text):
    m = CODE_RE.search(text or "")
    if m:
        return m.group(1).strip()
    return text.strip() if (text and "apis." in text and "```" not in text) else None


def _content(resp):
    try:
        return resp["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""

def _json(text):
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()

def make_plan(ctx, instruction):

    mem = ctx.memory.read()

    recall = "\n".join(
        f"- {k}: {v}"
        for k, v in mem.items()
    ) if mem else ""


    messages = [
        {
            "role": "system",
            "content": PLANNER_PROMPT,
        },
        {
            "role": "user",
            "content": f"""
            TASK
            ----------------
            {instruction}

            PREVIOUS KNOWLEDGE
            ----------------
            {recall}

            Return ONLY JSON.

            """,
        },
    ]
    response = ctx.model(messages)
    content = _json(_content(response))

    try:
        return json.loads(content)
    except Exception:
        # Fallback caso o modelo devolva algo inválido
        return {
            "task_type": "unknown",
            "apps": [],
            "needs_login": True,
            "keywords": [],
            "resources_needed": [],
            "operations": []
        }
    

def extract_knowledge(ctx, apps, instruction, plan, code, result):

    messages = [
        {
            "role": "system",
            "content": EXTRACT_KNOWLEDGE_PROMPT
        },
        {
            "role": "user",
            "content": f"""
                APPLICATIONS
                ----------------
                {apps}

                TASK
                ----------------
                {instruction}

                PLAN
                ----------------
                {json.dumps(plan, indent=2)}

                EXECUTED CODE
                ----------------
                {code}

                EXECUTION RESULT
                ----------------
                {result}

                Extract reusable knowledge.

                Return ONLY JSON.
                """
        }
    ]

    response = ctx.model(messages)
    content = _json(_content(response))

    try:
        return json.loads(content)
    except Exception:
        return {
            "login": [],
            "schema": [],
            "pagination": [],
            "mistakes": []
        }
    

def inject_memory(memory_manager: MemoryManager, apps, ctx, instruction, keywords):
    relevant_memories = []

    # retrieving memoriesrelevant to this task
    for app in apps:
        relevant_memories.extend(
            memory_manager.retrieve_memories(
                ctx,
                app,
                instruction,
                keywords
            )
        )

    if not relevant_memories:
        return ''

    text = 'RELEVANT MEMORIES\n\n'
    for m in relevant_memories[:10]:
        text += (
            f"[{m['category']}]\n"
            f"{m['content']}\n\n"
        )


    return text


# TODO apagar este código depois
from pathlib import Path
logs_directory = Path('logs')
logs_directory.mkdir(exist_ok=True)

def solve(ctx):
    instr = ctx.instruction
    
    # TODO apagar este código depois
    instr_path = logs_directory / f"{instr}"
    instr_path.mkdir(exist_ok=True)
    
    plan = make_plan(ctx, instr)
    apps = plan.get("apps", [])
    keywords = plan.get("keywords", [])

    
    # TODO apagar este código depois
    plan_file = instr_path / "plan.txt"
    plan_file.write_text(json.dumps(plan))

    memory_manager = MemoryManager()
    memory_text = inject_memory(memory_manager, apps, ctx, instr, keywords)

    # quering for the app name
    hits = []
    for app in apps:
        hits.extend(ctx.retrieve(app)["results"])

    # quering each key word
    seen = set()
    for q in keywords:
        res = ctx.retrieve(q)
        for hit in res["results"]:
            key = (hit["app"], hit["api"])
            if key not in seen:
                seen.add(key)
                hits.append(hit)

    execution_strategy = """
        Execution Rules

        Environment
        - The execution environment already provides a global variable named `apis`.
        - Never import `apis`.

        API Usage
        - Use only APIs listed in RETRIEVED API HITS.
        - Never invent API names.
        - Never infer API semantics from API names.
        - Never call an API that is not listed in RETRIEVED API HITS unless execution fails because required information cannot be obtained otherwise.
        - Once you have successfully inspected the schema of an API, reuse that schema consistently.
        - Choose one retrieval strategy and keep it throughout execution.

        Schema Discovery
        - If the task mentions multiple resources (for example songs, albums and playlists), retrieve every mentioned resource before computing the answer.
        - Before using fields from an unfamiliar API response, inspect one sample response.
        - Never assume response keys.
        - Once a schema has been observed, reuse it instead of inspecting again.

        Pagination
        - When an API accepts page_index/page_limit or similar parameters, assume pagination exists and iterate until an empty page is returned.
        - If pagination exists, retrieve every page before computing the answer.
        - Never assume the first page is complete.
        - If a filtering condition returns unexpectedly few or zero results, inspect one matching resource before concluding the dataset is empty.

        Task Scope
        - Answer exactly the requested task.
        - Do not broaden the scope by including additional resources or entities that were not requested.

        Completion
        - Before calling complete_task, verify that the requested answer was actually computed.
        - If the answer depends on API data, verify the data rather than assuming success.
    """

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": (
            f"TASK:\n{instr}\n\n"
            f"Use the following plan as guidance.\
              If execution reveals the plan is incorrect, adapt it.\
              Do not ignore retrieved API documentation. PLAN: {json.dumps(plan, indent=2)}\n\n"
            f"{'LEARNED FROM PRIOR TASKS (reuse):' + memory_text if memory_text else ''}"
            "Every API listed below is relevant. Do not ignore any of them."
            f"RETRIEVED API HITS:\n{str(hits)[:6000]}\n\n"
            f"{execution_strategy}"
            "Write your first ```python``` block.\n"
        )},
    ]

    submitted = False
    turns = min(ctx.max_steps, 18)
    for turn in range(turns):
        reply = _content(ctx.model(messages))
        code = _code(reply)
        if not code:
            messages.append({"role": "user", "content": "Reply with EXACTLY one ```python``` block."})
            continue
        messages.append({"role": "assistant", "content": reply})
        
        result = str(ctx.run_code(code))
        
        # saving knowledge ONLY if there is not error
        if "Traceback" not in result:
            knowledge = extract_knowledge(ctx, apps, instr, plan, code, result)
            for app in apps:
                for category, entries in knowledge.items():
                    for entry in entries:
                        memory_manager.save_memory(
                            ctx,
                            app,
                            category,
                            entry
                        )

        if "Traceback" in result or "Error" in result:
            ctx.reflect(
                f"""
            Execution failed.

            Error:
            {result[:1500]}

            Likely cause:
            The previous code made an incorrect assumption about an API or its response schema.
            Inspect the API output before retrying.
            """
            )
        elif "complete_task" in code:
            submitted = True
            break
        left = turns - turn - 1
        if left <= 3:
            nudge = (
                " Only call apis.supervisor.complete_task if you have already "
                "verified that the requested world state matches the task."
            )
        else:
            nudge = ""
        messages.append({"role": "user", "content": (
            f"RESULT:\n{result[:3000]}\n\nContinue with one ```python``` block. "
            f"""
                Before calling apis.supervisor.complete_task:
                1. Verify that the requested world state was actually achieved.
                2. If necessary, query the APIs again to confirm the result.
                3. Only call complete_task after verification succeeds.
                Never assume success.
            """
            f"When done, call apis.supervisor.complete_task.{nudge}"
        )})

    # unconditional submit: never leave a task unsubmitted (the #1 documented zero)
    if not submitted:
        ctx.reflect("forcing a final complete_task so the task is never left unsubmitted")
        try:
            ctx.run_code(
                "try:\n"
                "    apis.supervisor.complete_task(answer='')\n"
                "except Exception:\n"
                "    apis.supervisor.complete_task()"
            )
        except Exception:
            ctx.mcp.call("complete_task", {})