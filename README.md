# SecurityFlash Agents Service

> **Archived code from an earlier Vext Labs security product (SecurityFlash).** Model weights, training code and the original program lists are not included.
>
> **Authorised use only.** Use this software only on systems you own or have written permission to test. It has no built-in authorisation attestation: it does not check that you are allowed to test a target, it only enforces the scope you configure. It can drive real scanners and exploitation tools. Known gaps in scope enforcement, stated plainly:
> - `ScopeEnforcer` (`apps/unified_agent/scope_enforcer.py`) is not wired into the main agent loop. The loop uses a separate check, `_is_target_in_scope`, which treats a target string with no host as in scope.
> - The runner-level scope check (`apps/workers/runners/base.py`, `_validate_target_in_scope`) is never called; scope is enforced only by the orchestrator and agent layers above the runners.
> - `exploit_developer` needs a configured scope and refuses to run without one (fail closed).
> - Nothing verifies domain ownership.
> Removed before publication: origin-IP discovery (finding a server behind a CDN or WAF and pointing tools at it), and any use of breached or pasted passwords in login attempts. The breach lookup that remains lists breach names, dates, counts and data classes only; it never fetches passwords or hashes.
> Optional modules are off by default (HackerOne auto-submit, CAPTCHA solving, CTF modes).

This is the **4th Railway service** for SecurityFlash, dedicated to running the full agent workforce:
- **Agents** - LLM-powered planning and task execution
- **Workers** - Tool execution and subprocess management
- **Virtual Environments** - Isolated environments for each run (future)

## Architecture

This service:
- Connects to the **same PostgreSQL database** as the control plane
- Communicates with the **Control Plane API** via HTTP
- Runs **swarm agent workers** that discover and process runs
- Executes **tools** in isolated subprocesses
- Manages **virtual environments** per run (future)

## Quick Start

### Local Development

```bash
# Install dependencies
poetry install

# Set environment variables
export DATABASE_URL="postgresql://..."
export CONTROL_PLANE_API_URL="http://localhost:8000/api/v1"
export INTERNAL_SERVICE_TOKEN="your-token"

# Run agent worker
python entrypoint.py
```

### Railway Deployment

See [RAILWAY_DEPLOYMENT.md](./RAILWAY_DEPLOYMENT.md) for full deployment instructions.

**Required Environment Variables:**
- `DATABASE_URL` - PostgreSQL connection (shared with control plane)
- `CONTROL_PLANE_API_URL` - Control plane API URL
- `INTERNAL_SERVICE_TOKEN` - Token for authenticating with control plane
- `SF_SWARM_SIZE` - Number of agents per run (default: 10)

## Service Roles

This service runs in **agent mode** only:
- Discovers `QUEUED` and `RUNNING` runs from the database
- Creates and manages swarm agents for each run
- Processes tasks and proposes ActionSpecs
- Executes approved actions via workers

## Repository Structure

```
securityflash_agents/
├── apps/
│   ├── agents/          # Agent worker code
│   │   ├── swarm/       # Swarm agent worker
│   │   ├── llm/         # LLM providers
│   │   └── clients/     # Control plane client
│   ├── workers/         # Worker execution code
│   └── api/             # Shared DB models and services
│       ├── models/      # Database models
│       ├── db/          # Database session
│       └── services/    # Shared services
├── entrypoint.py        # Main entrypoint
├── Dockerfile           # Docker build
├── pyproject.toml       # Python dependencies
└── README.md           # This file
```

## Related Repositories

- **Control Plane**: https://github.com/Vext-Labs-Inc/sucrityflash (main repo)
- **Frontend**: https://github.com/Vext-Labs-Inc/securityflash_frontend
- **Agents**: This repository

## Setup Instructions

1. **Clone this repository:**
   ```bash
   git clone https://github.com/Vext-Labs-Inc/securityflash_agents.git
   cd securityflash_agents
   ```

2. **Install dependencies:**
   ```bash
   poetry install
   ```

3. **Set environment variables** (see Railway deployment guide)

4. **Run:**
   ```bash
   python entrypoint.py
   ```

## Next Steps

1. Push this repository to GitHub: `Vext-Labs-Inc/securityflash_agents`
2. Deploy to Railway as a new service
3. Configure environment variables
4. Monitor agent worker logs
