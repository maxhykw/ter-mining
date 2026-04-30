# Docker Packaging

This project is packaged as two containers:

- `backend`: FastAPI + generator code + Java runtime for SPMF.
- `frontend`: built React app served by nginx, with `/api` proxied to the backend.

## Build and Run

```bash
docker compose build
docker compose up
```

Open the platform at:

```text
http://localhost:8080
```

The backend API is also exposed directly at:

```text
http://localhost:8000/api/health
```

Generated datasets are written to `./datasets/jobs/` on the host through the
compose volume mount. Inside the backend container this is mounted at
`/app/backend/datasets`, matching the current job manager output path.

## LLM API Keys

`configs/api_keys.yaml` is excluded from Docker builds so local secrets are not
baked into images.

For demos, enable `Skip LLM calls (mock)` in the UI. For real LLM calls, either
enter the custom API key in the UI request fields or mount your local key file:

```yaml
services:
  backend:
    volumes:
      - ./datasets:/app/backend/datasets
      - ./configs/api_keys.yaml:/app/configs/api_keys.yaml:ro
```

Put that override in `docker-compose.override.yml` if you do not want to edit
the main compose file.
