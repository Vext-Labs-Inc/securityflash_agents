# Kubernetes Job Environment Variables

## Required Variables

### Run Configuration
- `RUN_ID` (required) - UUID of the run to execute
- `PROGRAM_ID` (required) - UUID of the program/project (used for namespace isolation)

### Control Plane Connection
- `CONTROL_PLANE_INTERNAL_URL` (required) - Internal URL of control plane API
  - Example: `http://securityflash-api:8000`
- `INTERNAL_SERVICE_TOKEN` (required) - Token for internal service authentication

### LLM Provider (One Required)
- `SF_LLM_PROVIDER` (required) - LLM provider type: `openai`, `anthropic`, `gemini`, `perplexity`, or `ollama`

#### OpenAI Configuration
- `OPENAI_API_KEY` (required if `SF_LLM_PROVIDER=openai`)
- `OPENAI_MODEL` (optional, default: `gpt-4o-mini`)
- `OPENAI_BASE_URL` (optional, for custom endpoints)

#### Anthropic Configuration
- `ANTHROPIC_API_KEY` (required if `SF_LLM_PROVIDER=anthropic`)
- `ANTHROPIC_MODEL` (optional, default: `claude-opus-4-6`)

#### Gemini Configuration
- `GEMINI_API_KEY` (required if `SF_LLM_PROVIDER=gemini`)
- `GEMINI_MODEL` (optional, default: `gemini-1.5-pro`)

#### Perplexity Configuration
- `PERPLEXITY_API_KEY` (required if `SF_LLM_PROVIDER=perplexity`)
- `PERPLEXITY_MODEL` (optional, default: `pplx-70b-online`)

#### Ollama Configuration
- `SF_OLLAMA_URL` (required if `SF_LLM_PROVIDER=ollama`)
  - Example: `http://ollama:11434`
- `SF_LOCAL_LLM_MODEL` (optional, default: `llama3.1:8b-instruct`)

## Optional Configuration

### Timeouts
- `JOB_TIMEOUT_SECONDS` (optional, default: `3600`) - Maximum job execution time in seconds
- `TASK_TIMEOUT_SECONDS` (optional, default: `300`) - Maximum task execution time in seconds
- `TOOL_TIMEOUT_SECONDS` (optional, default: `120`) - Maximum tool execution time in seconds

### Concurrency
- `MAX_CONCURRENT_TASKS` (optional, default: `1`) - Maximum concurrent tasks
- `MAX_CONCURRENT_TOOLS` (optional, default: `1`) - Maximum concurrent tool executions

### LLM Rate Limiting
- `SF_MAX_LLM_CALLS_PER_MINUTE` (optional, default: `60`) - Maximum LLM API calls per minute

### Logging
- `LOG_LEVEL` (optional, default: `INFO`) - Logging level: `DEBUG`, `INFO`, `WARNING`, `ERROR`

## Example Environment Variable Set

```bash
# Run Configuration
RUN_ID=123e4567-e89b-12d3-a456-426614174000
PROGRAM_ID=550e8400-e29b-41d4-a716-446655440000

# Control Plane
CONTROL_PLANE_INTERNAL_URL=http://securityflash-api:8000
INTERNAL_SERVICE_TOKEN=your-internal-token

# LLM Provider
SF_LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

# Timeouts
JOB_TIMEOUT_SECONDS=3600
TASK_TIMEOUT_SECONDS=300
TOOL_TIMEOUT_SECONDS=120

# Concurrency
MAX_CONCURRENT_TASKS=1
MAX_CONCURRENT_TOOLS=1

# Logging
LOG_LEVEL=INFO
```

## Validation

The entrypoint validates:
1. `RUN_ID` is set
2. `PROGRAM_ID` is set
3. `CONTROL_PLANE_INTERNAL_URL` is set
4. `INTERNAL_SERVICE_TOKEN` is set
5. LLM provider is configured correctly:
   - If `SF_LLM_PROVIDER=openai`, `OPENAI_API_KEY` must be set
   - If `SF_LLM_PROVIDER=anthropic`, `ANTHROPIC_API_KEY` must be set
   - If `SF_LLM_PROVIDER=gemini`, `GEMINI_API_KEY` must be set
   - If `SF_LLM_PROVIDER=perplexity`, `PERPLEXITY_API_KEY` must be set
   - If `SF_LLM_PROVIDER=ollama`, `SF_OLLAMA_URL` must be set

If any required variable is missing, the job exits with code 1 immediately.
