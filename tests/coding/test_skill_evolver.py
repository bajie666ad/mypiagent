"""SkillGitEvolver、Agent 内置 skill_evolve 自更新工具、CLI 与 RPC 闭环单测集。"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from my_agent_core.session import Session
from my_agent_llm.models import Response, StreamChunk, ToolCall
from my_coding_agent import (
    AgentPaths,
    CodingAgent,
    DirtyWorkingTreeError,
    ProtectedBranchError,
    SkillEvolveError,
    SkillGitEvolver,
    SkillValidationError,
)
from my_coding_agent.rpc_server import RpcServer
from my_coding_agent.skill_evolver import DEFAULT_GITIGNORE_LINES, main as cli_main

SAMPLE_SKILL_V1 = """---
name: api-debug
description: Standardized REST & RPC debugging checklist
---

## Steps
1. Check status codes and payload schema.
"""

SAMPLE_SKILL_V2 = """---
name: api-debug
description: Standardized REST, GraphQL & RPC debugging checklist v2
---

## Steps
1. Check status codes and payload schema.
2. Inspect trace logs and latency percentiles.
"""


def test_init_repo_and_idempotency(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    evolver = SkillGitEvolver(skills_dir=skills_dir)

    assert evolver.is_initialized() is False

    res1 = evolver.init_repo()
    assert res1.already_initialized is False
    assert res1.branch == "main"
    assert len(res1.commit) >= 7
    assert evolver.is_initialized() is True
    assert evolver.is_dirty() is False

    gitignore_text = (skills_dir / ".gitignore").read_text(encoding="utf-8")
    for pattern in DEFAULT_GITIGNORE_LINES:
        assert pattern in gitignore_text

    # 幂等重入不报错、不产生多余空提交
    res2 = evolver.init_repo()
    assert res2.already_initialized is True
    assert res2.commit == res1.commit


def test_standard_propose_diff_merge_and_reload_closed_loop(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    reload_calls: list[int] = []

    def fake_reload() -> dict[str, str]:
        reload_calls.append(1)
        return {"summary": "Reloaded 1 skill"}

    evolver = SkillGitEvolver(skills_dir=skills_dir, reload_callback=fake_reload)
    evolver.init_repo()

    # 步骤 A + B：切出 evolve/skill-* 临时分支并提交
    staged = evolver.propose_update("api-debug", SAMPLE_SKILL_V1, timestamp="20261203-190000")
    assert staged.branch == "evolve/skill-20261203-190000"
    assert evolver.current_branch() == "evolve/skill-20261203-190000"

    # 查看相对 main 的差异
    diff_text = evolver.diff_main()
    assert "api-debug/SKILL.md" in diff_text
    assert "+description: Standardized REST & RPC debugging checklist" in diff_text

    # 合并前尚未触发 reload
    assert len(reload_calls) == 0

    # 步骤 C（验证通过）：--no-ff 合并回 main、删除临时分支并触发 reload
    merged = evolver.merge_update()
    assert merged.action == "merged"
    assert merged.active_branch == "main"
    assert merged.reloaded is True
    assert merged.reload_summary == "Reloaded 1 skill"
    assert len(reload_calls) == 1
    assert evolver.list_evolve_branches() == []
    assert (skills_dir / "api-debug" / "SKILL.md").is_file()

    commits = evolver.recent_commits(limit=3)
    assert commits[0].subject == "merge: verified update"
    assert commits[0].is_merge is True


def test_verification_failure_discards_branch_cleanly(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    reload_calls: list[int] = []
    evolver = SkillGitEvolver(skills_dir=skills_dir, reload_callback=lambda: reload_calls.append(1))
    evolver.init_repo()

    # 使用失败的验证命令触发自动丢弃回滚
    fail_cmd = [sys.executable, "-c", "import sys; print('eval failed'); sys.exit(1)"]
    res = evolver.evolve_skill("api-debug", SAMPLE_SKILL_V1, verifier=fail_cmd)

    assert res.action == "discarded"
    assert res.active_branch == "main"
    assert res.reloaded is False
    assert "eval failed" in (res.verification_output or "")
    assert len(reload_calls) == 0
    assert evolver.list_evolve_branches() == []
    assert not (skills_dir / "api-debug").exists()


def test_redline_forbids_direct_write_to_main_and_discarding_main(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    evolver = SkillGitEvolver(skills_dir=skills_dir)
    evolver.init_repo()

    assert evolver.current_branch() == "main"

    # 红线 1：严禁在 main 分支直接调用 stage_skill_update
    with pytest.raises(ProtectedBranchError):
        evolver.stage_skill_update("api-debug", SAMPLE_SKILL_V1)
    assert not (skills_dir / "api-debug").exists()

    # 严禁将 main 当作临时分支丢弃或合并
    with pytest.raises(ProtectedBranchError):
        evolver.discard_update("main")
    with pytest.raises(ProtectedBranchError):
        evolver.merge_update("main")


def test_redline_aborts_immediately_on_dirty_working_tree(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    evolver = SkillGitEvolver(skills_dir=skills_dir)
    evolver.init_repo()

    # 模拟用户在 skills 目录下留有未提交的手动修改
    manual_skill = skills_dir / "manual-draft"
    manual_skill.mkdir()
    manual_file = manual_skill / "SKILL.md"
    manual_file.write_text("---\ndescription: manual WIP\n---\nWIP content", encoding="utf-8")

    # 红线 2：遇脏即停，且绝不覆盖用户手动内容
    with pytest.raises(DirtyWorkingTreeError):
        evolver.propose_update("api-debug", SAMPLE_SKILL_V1)

    assert evolver.current_branch() == "main"
    assert evolver.list_evolve_branches() == []
    assert "WIP content" in manual_file.read_text(encoding="utf-8")


def test_validation_rejects_invalid_skill_dir_or_missing_description(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    evolver = SkillGitEvolver(skills_dir=skills_dir)
    evolver.init_repo()

    # 缺少 frontmatter description -> 拒绝并自动清理刚切出的空临时分支
    with pytest.raises(SkillValidationError):
        evolver.propose_update("bad-skill", "# No YAML frontmatter here")
    assert evolver.current_branch() == "main"
    assert evolver.list_evolve_branches() == []

    # 非法路径穿越目录名 -> 拒绝
    with pytest.raises(SkillValidationError):
        evolver.propose_update("../escape", SAMPLE_SKILL_V1)
    assert evolver.current_branch() == "main"
    assert evolver.list_evolve_branches() == []


def test_emergency_revert_merge_and_reload_closed_loop(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    reload_count = 0

    def on_reload() -> str:
        nonlocal reload_count
        reload_count += 1
        return f"reload #{reload_count}"

    evolver = SkillGitEvolver(skills_dir=skills_dir, reload_callback=on_reload)
    evolver.init_repo()

    # V1 上线 -> V2 上线
    m1 = evolver.evolve_skill("api-debug", SAMPLE_SKILL_V1, passed=True)
    m2 = evolver.evolve_skill("api-debug", SAMPLE_SKILL_V2, passed=True)
    assert m1.merge_commit is not None
    assert m2.merge_commit is not None
    assert "v2" in (skills_dir / "api-debug" / "SKILL.md").read_text(encoding="utf-8")
    assert reload_count == 2

    # 合并后发现 V2 异常：执行 git revert -m 1 <m2.merge_commit>
    rev = evolver.revert_merge(m2.merge_commit)
    assert rev.reverted_commit == m2.merge_commit
    assert rev.reloaded is True
    assert reload_count == 3

    # 磁盘已安全回退至 V1
    current_text = (skills_dir / "api-debug" / "SKILL.md").read_text(encoding="utf-8")
    assert "Standardized REST & RPC debugging checklist\n" in current_text
    assert "v2" not in current_text

    # 非合并提交（如 baseline）不允许执行 revert -m 1
    commits = evolver.recent_commits(limit=10)
    baseline = commits[-1]
    assert baseline.is_merge is False
    with pytest.raises(SkillEvolveError):
        evolver.revert_merge(baseline.hash)


@pytest.mark.anyio
async def test_coding_agent_builtin_skill_evolve_tool_self_updates_live_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 CodingAgent 通过内置 skill_evolve 工具完成 Skill 自更新后，当前会话立即热生效，回滚后立即移除。"""
    custom_home = tmp_path / "home"
    monkeypatch.setenv("MY_AGENT_HOME", str(custom_home))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    paths = AgentPaths(home=custom_home)
    paths.ensure_directories()

    class ScriptedSelfEvolveLLM:
        def __init__(self) -> None:
            self.turn = 0
            self.seen_system_prompts: list[str] = []

        def _next_payload(self, messages):
            self.seen_system_prompts.append(messages[0].content)
            self.turn += 1
            if self.turn == 1:
                return (
                    "",
                    [
                        ToolCall(
                            id="tc-evolve-1",
                            name="skill_evolve",
                            args={
                                "action": "evolve",
                                "skill_dir": "api-debug",
                                "content": SAMPLE_SKILL_V1,
                                "auto_init": True,
                            },
                        )
                    ],
                )
            return ("Skill self-updated and active!", None)

        async def achat(self, messages, tools=None, **kwargs):
            content, tcs = self._next_payload(messages)
            return Response(content=content, model="fake", tool_calls=tcs)

        async def achat_stream(self, messages, tools=None, **kwargs):
            content, tcs = self._next_payload(messages)
            yield StreamChunk(content=content, tool_calls=tcs)

    llm = ScriptedSelfEvolveLLM()
    session = Session(path=tmp_path / "session.jsonl", cwd=str(workspace))
    agent = CodingAgent(workspace=workspace, llm=llm, session=session, paths=paths, auto_load_mcp=False)

    assert "skill_evolve" in agent.registry._tools
    assert "api-debug" not in agent.skill_manager

    reply = await agent.run("Please evolve the api-debug skill from our trace.")
    assert reply == "Skill self-updated and active!"

    # 第 1 轮调用前还没有 api-debug，工具执行合并触发 reload_skills 后，第 2 轮 System Prompt 已注入新 Skill！
    assert "api-debug" not in llm.seen_system_prompts[0]
    assert "<name>api-debug</name>" in llm.seen_system_prompts[1]
    assert "api-debug" in agent.skill_manager

    # 再验证通过工具执行紧急回滚后，技能从活跃上下文立即撤销
    tool_obj = agent.registry._tools["skill_evolve"]
    log_res = await tool_obj.execute({"action": "log", "limit": 3})
    assert log_res.ok is True
    merge_hash = json.loads(log_res.data)["commits"][0]["hash"]

    rev_res = await tool_obj.execute({"action": "revert", "commit_hash": merge_hash})
    assert rev_res.ok is True
    assert "api-debug" not in agent.skill_manager
    assert "<name>api-debug</name>" not in agent.messages[0].content


@pytest.mark.anyio
async def test_rpc_skill_evolve_lifecycle_and_dirty_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_home = tmp_path / "home"
    monkeypatch.setenv("MY_AGENT_HOME", str(custom_home))
    workspace = tmp_path / "work"
    workspace.mkdir()

    class DummyLLM:
        model = "fake-model"

    paths = AgentPaths(home=custom_home)
    server = RpcServer(llm=DummyLLM(), paths=paths)
    await server.handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"workspace": str(workspace)}}
    )
    assert server.agent is not None

    # 1. RPC init
    r_init = await server.handle_request(
        {"jsonrpc": "2.0", "id": 2, "method": "skill_evolve", "params": {"action": "init"}}
    )
    assert r_init["result"]["status"] == "ok"
    assert r_init["result"]["branch"] == "main"

    # 2. RPC propose + diff + merge (验证合并后自动热重载并返回最新 resources.skills)
    r_prop = await server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "skill_evolve",
            "params": {"action": "propose", "skill_dir": "api-debug", "content": SAMPLE_SKILL_V1},
        }
    )
    branch = r_prop["result"]["branch"]
    assert branch.startswith("evolve/skill-")

    r_diff = await server.handle_request(
        {"jsonrpc": "2.0", "id": 4, "method": "skill_evolve", "params": {"action": "diff", "branch": branch}}
    )
    assert "api-debug/SKILL.md" in r_diff["result"]["diff"]

    r_merge = await server.handle_request(
        {"jsonrpc": "2.0", "id": 5, "method": "skill_evolve", "params": {"action": "merge", "branch": branch}}
    )
    assert r_merge["result"]["action"] == "merged"
    assert r_merge["result"]["reloaded"] is True
    assert "api-debug" in r_merge["result"]["resources"]["skills"]
    assert "<name>api-debug</name>" in server.agent.messages[0].content

    # 3. 制造脏文件，验证 RPC 返回 -32010 DirtyWorkingTreeError
    (paths.skills_dir / "dirty.txt").write_text("uncommitted", encoding="utf-8")
    r_dirty = await server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "skill_evolve",
            "params": {"action": "propose", "skill_dir": "api-debug", "content": SAMPLE_SKILL_V2},
        }
    )
    assert "error" in r_dirty
    assert r_dirty["error"]["code"] == -32010
    assert r_dirty["error"]["data"]["error_type"] == "DirtyWorkingTreeError"


def test_cli_entrypoint_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    skills_dir = tmp_path / "cli_skills"

    assert cli_main(["--skills-dir", str(skills_dir), "init"]) == 0
    capsys.readouterr()

    assert (
        cli_main(
            [
                "--skills-dir",
                str(skills_dir),
                "evolve",
                "api-debug",
                "--content",
                SAMPLE_SKILL_V1,
                "--approve",
            ]
        )
        == 0
    )
    evolve_out = json.loads(capsys.readouterr().out)
    assert evolve_out["action"] == "merged"
    merge_commit = evolve_out["merge_commit"]

    assert cli_main(["--skills-dir", str(skills_dir), "--json", "log", "-n", "3"]) == 0
    log_out = json.loads(capsys.readouterr().out)
    assert log_out["commits"][0]["hash"] == merge_commit

    assert cli_main(["--skills-dir", str(skills_dir), "revert", merge_commit]) == 0
    rev_out = json.loads(capsys.readouterr().out)
    assert rev_out["reverted_commit"] == merge_commit
    assert not (skills_dir / "api-debug" / "SKILL.md").exists()
