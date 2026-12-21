# Brave Search Resources Server

## Table of Contents
- [Brave Search Resources Server](#brave-search-resources-server)
  - [Table of Contents](#table-of-contents)
  - [Description](#description)
    - [Overview](#overview)
    - [Dataset Description](#dataset-description)
    - [Environment Tools](#environment-tools)
    - [Verifier](#verifier)
  - [Requirements](#requirements)
    - [Outbound internet access](#outbound-internet-access)
  - [Environment Inheritance](#environment-inheritance)
  - [Usage Commands](#usage-commands)
    - [Running the Server](#running-the-server)

## Description

### Overview
Same intent as `resources_servers/google_search`, backed by the official
[Brave Search MCP server](https://github.com/brave/brave-search-mcp-server) instead of Google's
Programmable Search Engine API.

### Dataset Description
Uses the same dataset as `google_search`:
https://huggingface.co/datasets/nvidia/Nemotron-RL-knowledge-web_search-mcqa

Multiple Choice Question Answering (MCQA) tasks in the STEM domain, filtered for difficulty
with Qwen3-32B so samples are not easily answerable without external search assistance.

### Environment Tools
- **search**: Calls the Brave MCP server's `brave_web_search` tool. Besides `query`, the
  parameters of that tool that the model sets are forwarded (`count`, `country`,
  `search_lang`, `ui_lang`, `offset`, `safesearch`, `freshness`, `text_decorations`,
  `spellcheck`, `result_filter`, `goggles`, `units`, `extra_snippets`, `summary`); unknown ones
  are ignored. The MCP server validates the values, and an invalid one comes back to the model
  as an `Error: ...` result. Without `count`, `max_results` (default 10) results are returned;
  `count` is capped at `max_count` (default 20, Brave's own limit), and `web` is added to a
  `result_filter` without it (the MCP server answers "No web results found" otherwise). A
  `result_filter` that is not a list (`web`, `news, web`, `{"web": true}`, as the tool parser
  leaves it when the text is not a JSON array) is turned into one; an unusable value is dropped
  and the server's default filter applies. `extra_snippets` needs a
  Brave plan that includes it, and `summary` only adds a summarizer key, with no tool here to
  use it.
- **browse**: Fetches a URL (with `browse_user_agent`, retried once with
  `browse_fallback_user_agent` on a `browse_fallback_statuses` answer; through the proxy when
  enabled) and extracts its text: `trafilatura` for HTML, `pypdf` for PDFs (first
  `browse_max_pdf_pages` pages), plain-text responses as they are. Extraction runs in a pool of
  `browse_extract_workers` processes, with a `browse_extract_timeout_sec` limit; after a timeout
  the pool is replaced and its workers are killed once no request waits on them. Non-2xx answers
  come back as `Error: HTTP <status>`. URLs whose host is not a public internet address
  (localhost, private and link-local ranges), including redirect targets, are refused. With a
  forward proxy in the environment (`http_proxy` and `https_proxy`), the proxy must refuse such
  destinations itself (squidward's `DENY_NON_PUBLIC_DST=true`: a `403` with `X-Squid-Error:
  ERR_ACCESS_DENIED` for `http://127.0.0.1/`). The server checks this at startup and does not start
  if the proxy answers without refusing, is set for only one of the two schemes, or stays
  unreachable after `browse_proxy_probe_attempts` attempts `browse_proxy_probe_retry_sec` apart.
  Every request then goes through the proxy, `NO_PROXY` included, and hostnames are left to it,
  which also covers DNS rebinding and does not depend on DNS on the node. Without a proxy, hosts
  are resolved and checked locally, which does not cover DNS rebinding. Brave's MCP server has no
  page-fetch tool of its own. Pages over 10,000 words keep their first and last 5,000 words,
  as the tool description says, and each kept end is capped at 30,000 characters
  (`_BROWSE_MAX_CHARS`), so text with few spaces (CJK, minified code, base64) is bounded too.
  A truncated page is at most about 60k characters (~15k tokens) and `simple_agent` does not
  cap tool output, so a few long pages can fill the context. To lower the limit, change
  `_BROWSE_MAX_WORDS` in `app.py` and the tool description in finer-flows together.

### Verifier
Extracts the MCQ option from the last balanced `\boxed{...}` of the last assistant message,
strips LaTeX wrappers (`\text{C}`, `{\rm C}`, extra braces), and checks it against
`expected_answer`.

Rows with `verifier_type: equivalence_llm_judge` (wikidata free-text answers) are graded by the
resources server in `verifiers` instead. In `configs/wikidata_judge.yaml` that judge is
`policy_model`, the model being trained, so the reward depends on the policy's own judgement:
on the all-staged-v3.1 audit, precision ~95% and recall ~97% (auditor estimate). An external
judge served alongside the training job is planned.

## Requirements

You will need a `brave_api_key` (from the [Brave Search API](https://brave.com/search/api/)).
This repo's secrets all flow through one gitignored `.env` at the domyn-rl repo root (see
`.env.example`), sourced by `launch.sh` and exported into the job's environment:
```bash
# .env
BRAVE_API_KEY=<your_api_key>
```
The resources server config (`configs/brave_search.yaml`) reads it via
`${oc.env:BRAVE_API_KEY}` -- no separate `env.yaml` needed for this secret specifically
(a deliberate departure from Gym's usual `env.yaml`-interpolation convention, matching
`ns_tools`'s own `oc.env` precedent elsewhere in this fork).

By default, this server spawns the Brave MCP server itself as a local subprocess
(`npx -y @brave/brave-search-mcp-server@2.2.0 --transport http`) and connects to it over
streamable-HTTP. The version is pinned because the `result_filter` and error handling were
checked on 2.2.0; warm the npm cache with the same version. `npx` and network access to fetch the package are required wherever the
resources server process runs.

### Outbound internet access

`boost_usr_prod` compute nodes have no outbound internet access, so the default local-spawn
mode will not be able to reach Brave's API when this server runs there -- the same gap that
also affects `google_search` and `tavily_search`. The repo now has a working fix for this:
`nemo_rl/utils/proxy.py` (opt-in via the experiment YAML's `proxy:` block) keeps a squidward
forward-proxy alive for the whole training run and exports `HTTP_PROXY`/`HTTPS_PROXY` into
every Ray worker's environment (see `RL/CLAUDE.md`-adjacent docs / the proxy module's own
docstring for how). `requests`-based servers (`google_search`) and `httpx`-based clients pick
this up automatically; Tavily's aiohttp-based client now does too (`trust_env=True`).
**Brave's local-spawn mode is not yet confirmed to benefit from this**: the internet-reaching
leg is the spawned Node.js `npx` subprocess, and Node's fetch/undici does not automatically
honor `HTTP_PROXY` the way Python's HTTP stacks do -- untested, needs a real `BRAVE_API_KEY`
to verify. `brave_mcp_base_url` (config field, or the `BRAVE_MCP_BASE_URL` env var) remains
the fallback: point this server at an already-running Brave MCP server elsewhere (e.g. one
started on a network-enabled node) instead of local-spawn.

### Rate limiting

Enabled by default (`rate_limiter_enabled: true` in `configs/brave_search.yaml`, currently
set to Brave's own 30 requests/second limit). Backed by a distributed Redis-based limiter
(`RateLimiter`, loaded directly from `nemo_rl/utils/rate_limiter.py` -- see `app.py`'s
`_load_rate_limiter_class`) so the limit is enforced across every worker/node, not just
locally. Requires:
1. A `redis:` block with `enabled: true` in the training experiment YAML (see
   `nemo_rl/utils/redis_job.py`'s docstring) -- this submits the shared Redis SLURM job
   (`images/redis/submit.sh`) with walltime matched to the training run and exports its host
   as `NEMO_RL_REDIS_HOST`.
2. `REDIS_PASSWORD` set in your `.env` (see `.env.example`) -- the static, shared password
   from `images/redis/redis.conf`, not a per-run secret.

Without both of these, `redis_host` stays null and every request fails fast at startup --
set `rate_limiter_enabled: false` in `configs/brave_search.yaml` to disable if not using the
shared Redis job. Tune `rate_limit_window_sec`/`rate_limit_count`/`rate_limit_max_wait_sec`
if Brave's rate limit changes.

## Environment Inheritance
This environment can be inherited to integrate search functionality into your own custom
environment. The following tool definitions are available for inheritance:
```python
tools = [
    {
        "type": "function",
        "name": "search",
        "description": "Search the web via Brave Search and return up to 10 results.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The term to search for",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "browse",
        "description": "Returns the cleaned content of a webpage. If the page is too long, it will be truncated to 10,000 words.",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string", "description": "The url of the page to get the content of"}},
            "required": ["url"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]
```

## Usage Commands

### Running the Server
```bash
config_paths="responses_api_models/openai_model/configs/openai_model.yaml,\
resources_servers/brave_search/configs/brave_search.yaml"
ng_run "+config_paths=[$config_paths]"

ng_collect_rollouts +agent_name=simple_agent \
    +input_jsonl_fpath=resources_servers/brave_search/data/example.jsonl \
    +output_jsonl_fpath=results/example_rollouts.jsonl \
    +limit=1
```

## Licensing Information

Dependencies
- nemo_gym: Apache 2.0
- trafilatura: [Apache 2.0 license](https://trafilatura.readthedocs.io/en/latest/#license)
- mcp (official MCP Python SDK): MIT license
