from __future__ import annotations

import asyncio
import hmac
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, SecretStr, ValidationError

from docode.config import load_config
from docode.dobox.client import DoBoxClient
from docode.storage.models import CodingJob, JobStatus
from docode.storage.repository import terminal_status
from docode.storage.sqlite import SQLiteJobRepository
from docode.worker.attached import ERRORS, AttachedSandbox
from docode.worker.runner import JobRunnerService


logger = logging.getLogger(__name__)
TASK_ID = r"^[a-f0-9]{32}$"
ATTACHED = "workspaces"


class TaskRequest(BaseModel):
    id: str = Field(pattern=TASK_ID)
    chat_id: str | None = Field(default=None, pattern=TASK_ID)
    owner: str = Field(min_length=1, max_length=128)
    workspace_id: str = Field(pattern=TASK_ID)
    instruction: str = Field(min_length=1, max_length=8000)
    model: str = Field(min_length=1, max_length=256)
    grant: SecretStr
    max_runtime_seconds: int = Field(ge=1, le=86400)


class CancelRequest(BaseModel):
    reason: str = "cancelled"


def create_app(*, runner_type=JobRunnerService) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        token = os.getenv("DOCODE_SERVICE_TOKEN", "")
        controller = os.getenv("DOCODE_CONTROLLER_URL", "").rstrip("/")
        limit = int(os.getenv("DOCODE_WORKSPACES_MAX_ACTIVE", "3"))
        if not token or not controller.startswith(("http://", "https://")) or limit < 1:
            raise RuntimeError("Configure DOCODE_SERVICE_TOKEN, DOCODE_CONTROLLER_URL and a positive task limit.")
        config = load_config()
        Path(config.artifact_dir).mkdir(parents=True, exist_ok=True)
        repo = SQLiteJobRepository(config.database_path)
        app.state.token = token
        app.state.repo = repo
        app.state.tasks = {}
        app.state.lock = asyncio.Lock()
        app.state.limit = limit
        app.state.controller = controller
        app.state.config = config
        for job in await repo.list_jobs({JobStatus.QUEUED, JobStatus.PREPARING, JobStatus.RUNNING, JobStatus.VERIFYING}):
            if job.artifact_mode == ATTACHED:
                await repo.update_job(job.id, status=JobStatus.FAILED, failure_reason="service_restarted")
        try:
            yield
        finally:
            tasks = list(app.state.tasks.values())
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            repo.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        from fastapi.responses import JSONResponse

        expected = getattr(app.state, "token", "")
        if request.url.path != "/healthz" and (
            not expected or not hmac.compare_digest(
                request.headers.get("Authorization", "").encode(), f"Bearer {expected}".encode()
            )
        ):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        return await call_next(request)

    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    async def run(job: CodingJob, grant: str):
        controller = app.state.controller
        sandbox = AttachedSandbox(DoBoxClient(controller, grant), controller, grant)
        try:
            runner = runner_type(config=app.state.config, repository=app.state.repo, attached=sandbox)
            await runner.run_job(job.id)
        except Exception as exc:
            logger.error("Workspace task %s failed (%s): %s", job.id, type(exc).__name__, sandbox.clean(str(exc)))
            await app.state.repo.update_job(job.id, status=JobStatus.FAILED, failure_reason="failed")
        finally:
            current = await app.state.repo.get_job(job.id)
            try:
                if current is not None and terminal_status(current.status):
                    async with httpx.AsyncClient(timeout=4, trust_env=False) as client:
                        await client.post(f"{controller}/internal/task/finished", headers={"Authorization": f"Bearer {grant}"})
            except httpx.HTTPError:
                logger.info("Workspace task %s completion notification failed", job.id)
            finally:
                app.state.tasks.pop(job.id, None)

    async def owned(job_id: str, owner: str, workspace_id: str) -> CodingJob:
        job = await app.state.repo.get_job(job_id)
        if job is None or not matches(job, owner, workspace_id):
            raise HTTPException(404, "Task not found.")
        return job

    @app.post("/tasks", status_code=202)
    async def create(request: Request):
        try:
            body = TaskRequest.model_validate(await request.json())
        except (ValidationError, ValueError):
            raise HTTPException(422, "Invalid task request.") from None
        grant = body.grant.get_secret_value()
        if not grant or not body.instruction.strip():
            raise HTTPException(422, "Invalid task request.")
        async with app.state.lock:
            repo = app.state.repo
            existing = await repo.get_job(body.id)
            if existing is not None:
                if not matches(existing, body.owner, body.workspace_id):
                    raise HTTPException(404, "Task not found.")
                return await view(repo, existing, include_detail=True)
            if body.chat_id not in {None, body.id}:
                first = await repo.get_job(body.chat_id)
                if first is None or not matches(first, body.owner, body.workspace_id) or first.chat_id not in {None, first.id}:
                    raise HTTPException(404, "Chat not found.")
            for task_id in tuple(app.state.tasks):
                active = await repo.get_job(task_id)
                if active is None or terminal_status(active.status):
                    continue
                if active.dobox_project_id == body.workspace_id:
                    raise HTTPException(409, "A task is already running in this workspace.")
                if active.user_id == body.owner:
                    raise HTTPException(429, "This user already has a running AI task.")
            if len(app.state.tasks) >= app.state.limit:
                raise HTTPException(429, "The AI task limit has been reached.")
            job = CodingJob(
                id=body.id, chat_id=body.chat_id or body.id, user_id=body.owner, dobox_project_id=body.workspace_id,
                instruction=body.instruction.replace(grant, "[redacted]"), provider="openai",
                model=body.model.replace(grant, "[redacted]"),
                max_runtime_seconds=body.max_runtime_seconds, artifact_mode=ATTACHED, sandbox_network_mode="offline",
                max_iterations=app.state.config.max_iterations, max_tool_calls=app.state.config.max_tool_calls,
            )
            await repo.create_job(job)
            task = asyncio.create_task(run(job, grant))
            app.state.tasks[job.id] = task
            return await view(repo, job, include_detail=True)

    @app.get("/tasks")
    async def list_tasks(owner: str, workspace_id: str, chat_id: str | None = None):
        repo = app.state.repo
        jobs = await repo.list_workspace_jobs(owner, workspace_id, ATTACHED, chat_id)
        return [await view(repo, job, include_detail=False) for job in jobs]

    @app.get("/chats")
    async def list_chats(owner: str, workspace_id: str):
        chats = await app.state.repo.list_workspace_chats(owner, workspace_id, ATTACHED)
        return [{**chat, "title": " ".join(chat["title"].split())[:200], "status": public_status(JobStatus(chat["status"]))} for chat in chats]

    @app.get("/tasks/{job_id}")
    async def get_task(job_id: str, owner: str, workspace_id: str, after: int = -1):
        job = await owned(job_id, owner, workspace_id)
        return await detail(app.state.repo, job, after)

    @app.post("/tasks/{job_id}/cancel")
    async def cancel_task(job_id: str, owner: str, workspace_id: str, body: CancelRequest | None = None):
        async with app.state.lock:
            job = await owned(job_id, owner, workspace_id)
            if not terminal_status(job.status):
                reason = "workspace_stopped" if body and body.reason == "workspace_stopped" else "cancelled"
                task = app.state.tasks.get(job.id)
                if task is not None:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    app.state.tasks.pop(job.id, None)
                # The task records its changed files while it unwinds. Report it as
                # stopped only then, so a poll never sees a stopped task without them.
                job = await app.state.repo.get_job(job.id)
                if not terminal_status(job.status):
                    job = await app.state.repo.update_job(job.id, status=JobStatus.STOPPED, failure_reason=reason)
        return await detail(app.state.repo, job, -1)

    return app


def matches(job: CodingJob, owner: str, workspace_id: str) -> bool:
    return job.artifact_mode == ATTACHED and job.user_id == owner and job.dobox_project_id == workspace_id


def public_status(status: JobStatus) -> str:
    return status.value if status == JobStatus.QUEUED or terminal_status(status) else "running"


async def view(repo, job: CodingJob, *, include_detail: bool) -> dict:
    result = await repo.latest_step_content(job.id, "workspace_result") if terminal_status(job.status) else {}
    payload = {
        "id": job.id, "chat_id": job.chat_id or job.id, "instruction": job.instruction, "model": job.model,
        "status": public_status(job.status),
        "summary": job.result_summary, "error": ERRORS.get(job.failure_reason, ERRORS["failed"]) if job.failure_reason else None,
        "created_at": job.created_at, "completed_at": job.completed_at,
        "changed_files": result.get("changed_files", []), "diff_truncated": result.get("diff_truncated", False),
        "verified": result.get("verified", False),
    }
    if include_detail:
        payload.update(diff=result.get("diff", ""), checks=result.get("checks", []))
    return payload


async def detail(repo, job: CodingJob, after: int) -> dict:
    events = [
        {
            "index": step.step_index, "type": step.content["type"], "title": step.content["title"],
            "detail": step.content.get("detail", ""), "exit_code": step.content.get("exit_code"),
            "at": step.created_at,
        }
        for step in await repo.list_steps_after(job.id, after) if step.kind == "workspace_event"
    ]
    if job.failure_reason:
        index = await repo.workspace_error_index(job.id)
        if index > after:
            events.append({
                "index": index, "type": "error", "title": ERRORS.get(job.failure_reason, ERRORS["failed"]),
                "detail": "", "exit_code": None, "at": job.completed_at,
            })
    return {"task": await view(repo, job, include_detail=True), "events": events}


app = create_app()
