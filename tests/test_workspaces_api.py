import asyncio
import itertools
import sqlite3
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from docode.config import DocodeConfig
from docode.dobox.types import CommandResult, FileResult
from docode.llm.decision import AgentDecision, parse_decision
from docode.storage.models import CodingJob, JobStatus
from docode.storage.repository import InMemoryJobRepository
from docode.worker.attached import CHAT_CHARACTERS, AttachedSandbox, conversation, failure_code
from docode.worker.runner import JobRunnerService
from docode.workspaces_api import create_app


WORKSPACE = "a" * 32
JOB = "b" * 32
GRANT = "a-distinct-secret-grant"
HEADERS = {"Authorization": "Bearer test-service"}
SCOPE = {"owner": "owner", "workspace_id": WORKSPACE}


class FakeWorkspace:
    def __init__(self):
        self.files = {"reader.py": "old"}
        self.commands = []

    async def workspace_changes(self, project_id):
        assert project_id == WORKSPACE
        changed = self.files["reader.py"] != "old"
        return {
            "tree": self.files["reader.py"],
            "files": [{"path": "reader.py", "status": "M"}] if changed else [],
            "diff": "+new\n" if changed else "",
            "truncated": False,
        }

    async def read_file(self, project_id, path, **kwargs):
        return FileResult(content=self.files[path])

    async def write_file(self, project_id, path, content, **kwargs):
        self.files[path] = content

    async def run_command(self, project_id, command, **kwargs):
        self.commands.append(command)
        assert ".docode_probe" not in str(command)
        assert "git status" not in str(command)
        assert "git init" not in str(command)
        return CommandResult(output="check output", exit_code=int("false" in command[-1]))


def tool(name, **args):
    return AgentDecision(type="tool_call", tool_name=name, args=args)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("actions", "verified"),
    [
        ([], False),
        ([tool("write_file", path="reader.py", content="new"), tool("run_check", command="pytest")], True),
        ([tool("run_check", command="pytest"), tool("write_file", path="reader.py", content="new")], False),
        ([tool("run_check", command="false"), tool("run_check", command="pytest")], False),
        ([tool("run_check", command="false"), tool("run_check", command="false")], False),
    ],
)
async def test_attached_job(actions, verified):
    workspace = FakeWorkspace()
    repo = InMemoryJobRepository()
    await repo.create_job(CodingJob(
        id=JOB, user_id="owner", instruction="Explain the project", dobox_project_id=WORKSPACE,
        sandbox_network_mode="offline", model="selected",
    ))
    final = AgentDecision(type="final_candidate", summary="The project reads input.")
    decisions = itertools.chain([tool("read_file", path="reader.py"), *actions], itertools.repeat(final))

    class Model:
        async def decide(self, *, system, tools, **kwargs):
            assert "Do not install dependencies" in system
            assert {"git_commit", "preview", "logs", "web_search"}.isdisjoint(item.name for item in tools)
            return next(decisions)

    async def model(_):
        return Model()

    runner = JobRunnerService(
        config=DocodeConfig(sandbox_retention="delete_always"), repository=repo,
        attached=AttachedSandbox(workspace, "http://controller.test", GRANT), llm_factory=model,
    )
    await runner.run_job(JOB)
    result = await repo.get_job(JOB)
    assert result.status == JobStatus.SUCCEEDED
    assert result.result_summary == "The project reads input."
    steps = await repo.list_steps(JOB)
    assert steps[-1].content["verified"] is verified
    if not actions:
        assert steps[-1].content["changed_files"] == []
        assert not workspace.commands
    assert GRANT not in str(steps)


@pytest.mark.asyncio
async def test_notes_reach_the_user_and_the_next_decision():
    repo = InMemoryJobRepository()
    await repo.create_job(CodingJob(
        id=JOB, user_id="owner", instruction="Explain", dobox_project_id=WORKSPACE,
        sandbox_network_mode="offline", model="selected",
    ))
    answers = iter([
        '{"type":"tool_call","tool_name":"read_file","args":{"path":"reader.py"},"note":" I will read\\n%s first. "}' % GRANT,
        '{"type":"read_file","path":"reader.py","note":""}',
        '{"type":"final_candidate","summary":"Done.","note":"ignored"}',
    ])
    contexts = []

    class LLM:
        async def decide(self, *, context, **kwargs):
            contexts.append(context)
            return parse_decision(next(answers))

    async def factory(job):
        return LLM()

    runner = JobRunnerService(
        config=DocodeConfig(sandbox_retention="delete_always"), repository=repo,
        attached=AttachedSandbox(FakeWorkspace(), "http://controller.test", GRANT), llm_factory=factory,
    )
    await runner.run_job(JOB)
    events = [step.content for step in await repo.list_steps(JOB) if step.kind == "workspace_event"]
    assert [(event["type"], event["title"]) for event in events] == [
        ("message", "I will read [redacted] first."), ("read", "reader.py"), ("read", "reader.py"),
    ]
    assert "You told the user: I will read [redacted] first.\nread_file reader.py" in contexts[1]
    assert contexts[2].count("You told the user") == 1
    assert ["add a note" in context for context in contexts] == [True, False, False]


@pytest.mark.asyncio
async def test_final_answer_after_an_unchecked_edit_asks_for_a_check():
    workspace = FakeWorkspace()
    repo = InMemoryJobRepository()
    await repo.create_job(CodingJob(
        id=JOB, user_id="owner", instruction="Fix it", dobox_project_id=WORKSPACE,
        sandbox_network_mode="offline", model="selected",
    ))
    contexts = []

    class Model:
        async def decide(self, *, context, **kwargs):
            contexts.append(context)
            if "after the last check" in context and "pytest" not in str(workspace.commands[1:]):
                return tool("run_check", command="pytest")
            return next(decisions)

    final = AgentDecision(type="final_candidate", summary="Fixed.")
    decisions = iter([
        tool("run_check", command="pytest"), tool("write_file", path="reader.py", content="new"), final, final,
    ])

    async def model(_):
        return Model()

    runner = JobRunnerService(
        config=DocodeConfig(sandbox_retention="delete_always"), repository=repo,
        attached=AttachedSandbox(workspace, "http://controller.test", GRANT), llm_factory=model,
    )
    await runner.run_job(JOB)
    steps = await repo.list_steps(JOB)
    assert steps[-1].content["verified"] is True
    assert len(workspace.commands) == 2
    assert sum("after the last check" in context for context in contexts) == 2


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [(402, "insufficient", "payment_required"), (503, "no_upstream_capacity", "no_upstream_capacity"),
     (404, "not found", "model_unavailable"), (409, "The workspace was stopped", "workspace_stopped")],
)
def test_error_translation(status, body, expected):
    request = httpx.Request("POST", "http://controller.test/internal/model/v1/chat/completions")
    response = httpx.Response(status, text=body, request=request)
    with pytest.raises(httpx.HTTPStatusError) as exc:
        response.raise_for_status()
    assert failure_code(exc.value) == expected
    assert failure_code(TimeoutError()) == "timeout"


def configure(monkeypatch, tmp_path):
    db = tmp_path / "tasks.sqlite"
    monkeypatch.setenv("DOCODE_SERVICE_TOKEN", "test-service")
    monkeypatch.setenv("DOCODE_CONTROLLER_URL", "http://controller.test")
    monkeypatch.setenv("DOCODE_DATABASE_PATH", str(db))
    monkeypatch.setenv("DOCODE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    return db


def test_task_service_cancel_restart_and_secrets(monkeypatch, tmp_path):
    db = configure(monkeypatch, tmp_path)
    async_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(204))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: async_client(transport=transport, **kwargs))
    active = set()
    cancelled = set()

    class Runner:
        def __init__(self, *, repository, **kwargs):
            self.repo = repository

        async def run_job(self, job):
            await self.repo.update_job(job, status=JobStatus.RUNNING)
            active.add(job)
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.add(job)

    def submit(client, id=JOB, scope=SCOPE):
        return client.post("/tasks", headers=HEADERS, json={
            "id": id, **scope, "instruction": "Explain the project", "model": "selected",
            "grant": GRANT, "max_runtime_seconds": 1200,
        })

    second_id = "c" * 32
    second_scope = {"owner": "another-owner", "workspace_id": "d" * 32}
    with TestClient(create_app(runner_type=Runner)) as client:
        assert client.get("/healthz").is_success
        assert client.get("/tasks", params=SCOPE).status_code == 401
        assert client.get("/openapi.json", headers=HEADERS).status_code == 404
        assert submit(client).status_code == 202
        assert submit(client).status_code == 202
        assert client.get(f"/tasks/{JOB}", headers=HEADERS, params={**SCOPE, "owner": "stranger"}).status_code == 404
        assert client.get(f"/tasks/{JOB}", headers=HEADERS, params={**SCOPE, "workspace_id": "d" * 32}).status_code == 404
        assert submit(client, second_id).status_code == 409
        assert submit(client, second_id, second_scope).status_code == 202
        assert active == {JOB, second_id}
        result = client.post(f"/tasks/{JOB}/cancel", headers=HEADERS, params=SCOPE)
        assert result.json()["task"]["status"] == "stopped"
        assert result.json()["task"]["error"] == "The task was cancelled."
        assert JOB in cancelled
        assert GRANT not in result.text
    with TestClient(create_app(runner_type=Runner)) as client:
        result = client.get(f"/tasks/{second_id}", headers=HEADERS, params=second_scope)
        assert result.json()["task"]["status"] == "failed"
        assert result.json()["task"]["error"] == "The AI service restarted while the task was running."
        assert result.json()["events"][0]["type"] == "error"
        index = result.json()["events"][0]["index"]
        assert client.get(f"/tasks/{second_id}", headers=HEADERS, params={**second_scope, "after": index}).json()["events"] == []
        rows = client.get("/tasks", params=SCOPE, headers=HEADERS).json()
        assert [row["id"] for row in rows] == [JOB]
        assert "diff" not in rows[0] and "checks" not in rows[0]
    with sqlite3.connect(db) as connection:
        dump = "\n".join(connection.iterdump())
        assert GRANT not in dump


def test_chats_keep_their_turns_together(monkeypatch, tmp_path):
    db = configure(monkeypatch, tmp_path)
    async_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(204))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: async_client(transport=transport, **kwargs))
    contexts = []

    class Runner(JobRunnerService):
        def __init__(self, *, config, repository, attached):
            async def model(job):
                class Model:
                    async def decide(self, *, context, **kwargs):
                        if "without using a tool" not in context:
                            contexts.append(context)
                        return AgentDecision(type="final_candidate", summary=f"Answer to {job.instruction}")
                return Model()

            attached = AttachedSandbox(FakeWorkspace(), "http://controller.test", GRANT)
            super().__init__(config=config, repository=repository, attached=attached, llm_factory=model)

    def ask(client, id, text, chat=None, scope=SCOPE):
        result = client.post("/tasks", headers=HEADERS, json={
            "id": id, **scope, "instruction": text, "model": "selected", "grant": GRANT,
            "max_runtime_seconds": 1200, **({"chat_id": chat} if chat else {}),
        })
        for _ in range(200):
            if result.status_code != 202:
                break
            row = client.get(f"/tasks/{id}", headers=HEADERS, params=scope).json()["task"]
            if row["status"] == "succeeded" and id not in client.app.state.tasks:
                break
            time.sleep(0.01)
        return result.status_code

    first, second, other, late = "1" * 32, "2" * 32, "3" * 32, "4" * 32
    with TestClient(create_app(runner_type=Runner)) as client:
        assert ask(client, first, "First\n question") == 202
        assert ask(client, other, "Another topic") == 202
        assert ask(client, second, "Second question", first) == 202
        assert ask(client, late, "Nothing", second) == 404
        assert ask(client, late, "Nothing", first, {**SCOPE, "owner": "stranger"}) == 404
        assert ask(client, late, "Nothing", first, {**SCOPE, "workspace_id": "d" * 32}) == 404
        chats = client.get("/chats", headers=HEADERS, params=SCOPE).json()
        assert [(chat["id"], chat["title"], chat["turns"], chat["status"]) for chat in chats] == [
            (first, "First question", 2, "succeeded"), (other, "Another topic", 1, "succeeded"),
        ]
        assert client.get("/chats", headers=HEADERS, params={**SCOPE, "owner": "stranger"}).json() == []
        rows = client.get("/tasks", headers=HEADERS, params={**SCOPE, "chat_id": first}).json()
        assert [(row["id"], row["chat_id"]) for row in rows] == [(second, first), (first, first)]
        assert "Earlier in this conversation" not in contexts[0] + contexts[1]
        assert "User: First\n question\nYou: Answer to First" in contexts[2]
        assert "Another topic" not in contexts[2]
        assert contexts[2].index("You: Answer") < contexts[2].index("User request:\nSecond question")
    # A task from before chats existed is a chat of its own that can be continued.
    with sqlite3.connect(db) as connection:
        connection.execute("UPDATE docode_jobs SET chat_id = NULL WHERE id = ?", (other,))
    connection.close()
    with TestClient(create_app(runner_type=Runner)) as client:
        assert ask(client, late, "Go on", other) == 202
        assert "User: Another topic" in contexts[3]
        assert client.get("/chats", headers=HEADERS, params=SCOPE).json()[0]["turns"] == 2


@pytest.mark.asyncio
async def test_a_plan_is_not_accepted_as_the_result():
    workspace = FakeWorkspace()
    repo = InMemoryJobRepository()
    await repo.create_job(CodingJob(
        id=JOB, user_id="owner", instruction="Edit it", dobox_project_id=WORKSPACE,
        sandbox_network_mode="offline", model="selected",
    ))
    decisions = iter([
        AgentDecision(type="final_candidate", summary="I will edit it first."),
        tool("write_file", path="reader.py", content="new"), tool("run_check", command="pytest"),
        AgentDecision(type="final_candidate", summary="Edited."),
    ])
    contexts = []

    class Model:
        async def decide(self, *, context, **kwargs):
            contexts.append(context)
            return next(decisions)

    async def model(_):
        return Model()

    runner = JobRunnerService(
        config=DocodeConfig(sandbox_retention="delete_always"), repository=repo,
        attached=AttachedSandbox(workspace, "http://controller.test", GRANT), llm_factory=model,
    )
    await runner.run_job(JOB)
    assert (await repo.get_job(JOB)).result_summary == "Edited."
    assert workspace.files["reader.py"] == "new"
    assert "without using a tool" in contexts[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(("bad", "status"), [(2, "succeeded"), (3, "failed")])
async def test_an_unreadable_reply_is_asked_for_again(bad, status):
    workspace = FakeWorkspace()
    repo = InMemoryJobRepository()
    await repo.create_job(CodingJob(
        id=JOB, user_id="owner", instruction="Edit it", dobox_project_id=WORKSPACE,
        sandbox_network_mode="offline", model="selected",
    ))
    replies = iter(["I will edit the file now."] * bad + [
        '{"type":"tool_call","tool_name":"write_file","args":{"path":"reader.py","content":"new"}}',
        '{"type":"tool_call","tool_name":"run_check","args":{"command":"true"}}',
        '{"type":"final_candidate","summary":"Edited."}',
    ])
    contexts = []

    async def model(job):
        class Model:
            async def decide(self, *, context, **kwargs):
                contexts.append(context)
                return parse_decision(next(replies))
        return Model()

    await JobRunnerService(
        config=DocodeConfig(sandbox_retention="delete_always"), repository=repo,
        attached=AttachedSandbox(workspace, "http://controller.test", GRANT), llm_factory=model,
    ).run_job(JOB)
    assert "could not be read" in contexts[1]
    assert (await repo.get_job(JOB)).status.value == status
    assert workspace.files["reader.py"] == ("new" if status == "succeeded" else "old")


@pytest.mark.asyncio
async def test_long_chats_keep_the_newest_turns():
    repo = InMemoryJobRepository()
    for number in range(20):
        await repo.create_job(CodingJob(
            id=f"job-{number}", chat_id="job-0", user_id="owner", instruction=f"Question {number}. " + "x" * 2500,
            dobox_project_id=WORKSPACE, status=JobStatus.QUEUED if number == 19 else JobStatus.STOPPED, failure_reason="cancelled",
        ))
    text = await conversation(repo, await repo.get_job("job-19"))
    assert "Question 18." in text and "Question 5." not in text
    assert "The task was cancelled." in text
    assert len(text) < CHAT_CHARACTERS + 500


@pytest.mark.asyncio
async def test_cancel_records_changes_of_the_running_command():
    workspace = FakeWorkspace()
    repo = InMemoryJobRepository()
    await repo.create_job(CodingJob(
        id=JOB, user_id="owner", instruction="Edit it", dobox_project_id=WORKSPACE,
        sandbox_network_mode="offline", model="selected",
    ))
    started = asyncio.Event()

    async def run_command(project_id, command, **kwargs):
        workspace.files["reader.py"] = "half done"
        started.set()
        await asyncio.Event().wait()

    workspace.run_command = run_command

    class Model:
        async def decide(self, **kwargs):
            return tool("run_command", command="sleep 100")

    async def model(_):
        return Model()

    runner = JobRunnerService(
        config=DocodeConfig(sandbox_retention="delete_always"), repository=repo,
        attached=AttachedSandbox(workspace, "http://controller.test", GRANT), llm_factory=model,
    )
    task = asyncio.create_task(runner.run_job(JOB))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    result = (await repo.list_steps(JOB))[-1]
    assert result.kind == "workspace_result"
    assert result.content["changed_files"] == [{"path": "reader.py", "status": "M"}]
    assert result.content["verified"] is False


def test_service_requires_secret(monkeypatch):
    monkeypatch.delenv("DOCODE_SERVICE_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="DOCODE_SERVICE_TOKEN"):
        with TestClient(create_app()):
            pass


@pytest.mark.asyncio
async def test_patch_in_non_git_directory(tmp_path):
    import shutil

    from docode.dobox.tools import DoBoxTools

    if not shutil.which("git") or not shutil.which("bash"):
        pytest.skip("git and bash are required")
    (tmp_path / "reader.py").write_text("old\n")

    class NonGitWorkspace:
        async def run_command(self, project, command, **kwargs):
            proc = await asyncio.create_subprocess_exec(
                *command, cwd=tmp_path, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )
            output, _ = await proc.communicate()
            return CommandResult(output=output.decode(), exit_code=proc.returncode)

        async def git_diff(self, project, **kwargs):
            return "shadow diff"

    tools = DoBoxTools(NonGitWorkspace(), WORKSPACE, attached=True)
    result = await tools.apply_patch("--- a/reader.py\n+++ b/reader.py\n@@ -1 +1 @@\n-old\n+new\n")
    assert result.exit_code == 0
    assert result.output == "shadow diff"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["reader.py"]
    assert (tmp_path / "reader.py").read_text() == "new\n"

    # Wrong line counts and a missing last newline are common in model output.
    result = await tools.apply_patch("--- a/reader.py\n+++ b/reader.py\n@@ -1,4 +1,9 @@\n-new\n+newer\n+line")
    assert result.exit_code == 0
    assert (tmp_path / "reader.py").read_text() == "newer\nline\n"

    for wrong in ("*** Begin Patch\n*** Update File: reader.py\n@@\n-newer\n+x\n*** End Patch\n", "not a patch"):
        result = await tools.apply_patch(wrong)
        assert result.exit_code != 0
        assert "unified diff" in result.output and "replace_in_file" in result.output
