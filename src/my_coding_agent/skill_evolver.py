"""SkillGitEvolver: Pi Agent Skill 自动更新 Git 版本控制与安全演进引擎。

严格落实《Pi Agent Skill 自动更新 Git 执行手册》标准流程与三大红线：
1. 严禁直写 main：所有自动修改必须在 ``evolve/*`` 临时分支完成；
2. 遇脏即停：检测到未提交的手动修改（``git status --porcelain`` 非空）时立即中止；
3. 生效闭环：每次合并上线或紧急回滚后，自动触发 ``reload_callback``（对接 ``/reload``）刷新上下文。

默认管理 ``AgentPaths().skills_dir``（即 ``~/.my-pi-agent/skills`` 或 ``$MY_AGENT_HOME/skills``），
同时支持显式指定任意项目级或自定义 skills 仓库目录。
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Literal

from my_agent_core.skills import parse_frontmatter
from my_agent_core.tools import Tool
from my_coding_agent.paths import AgentPaths

__all__ = [
    "DEFAULT_GITIGNORE_LINES",
    "EVOLVE_BRANCH_PREFIX",
    "MAIN_BRANCH",
    "SkillEvolveError",
    "DirtyWorkingTreeError",
    "ProtectedBranchError",
    "RepoNotInitializedError",
    "SkillValidationError",
    "GitExecutionError",
    "CommitInfo",
    "InitResult",
    "StageResult",
    "FinalizeResult",
    "RevertResult",
    "SkillGitEvolver",
    "make_skill_evolve_tool",
]

MAIN_BRANCH = "main"
EVOLVE_BRANCH_PREFIX = "evolve/"
DEFAULT_GITIGNORE_LINES: tuple[str, ...] = (
    ".DS_Store",
    "*.log",
    "*.tmp",
    "__pycache__/",
    "node_modules/",
    ".eval-cache/",
)


class SkillEvolveError(RuntimeError):
    """Skill 自动演进基础异常。"""


class DirtyWorkingTreeError(SkillEvolveError):
    """红线违例：工作区存在未提交的手动修改（遇脏即停）。"""


class ProtectedBranchError(SkillEvolveError):
    """红线违例：企图直接写入受保护分支（严禁直写 main）或非法分支操作。"""


class RepoNotInitializedError(SkillEvolveError):
    """目标 skills 目录尚未执行 Git 初始化。"""


class SkillValidationError(SkillEvolveError):
    """目标技能目录名非法或 SKILL.md 缺失合法的 YAML Frontmatter (description)。"""


class GitExecutionError(SkillEvolveError):
    """底层 Git 命令执行失败。"""

    def __init__(self, cmd: Sequence[str], returncode: int, stderr: str, stdout: str = ""):
        self.cmd = list(cmd)
        self.returncode = returncode
        self.stderr = stderr.strip()
        self.stdout = stdout.strip()
        detail = self.stderr or self.stdout or f"exit code {returncode}"
        super().__init__(f"Git command failed ({' '.join(cmd)}): {detail}")


@dataclass(frozen=True, slots=True)
class CommitInfo:
    """单条 Git 提交摘要。"""

    hash: str
    subject: str
    is_merge: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class InitResult:
    """首次初始化结果。"""

    skills_dir: str
    branch: str
    commit: str
    already_initialized: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StageResult:
    """临时分支写入与提交结果（步骤 A + B）。"""

    skills_dir: str
    skill_dir: str
    branch: str
    commit: str
    file_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FinalizeResult:
    """验证收尾结果（步骤 C：合并上线或丢弃回滚）。"""

    action: Literal["merged", "discarded"]
    skills_dir: str
    branch: str
    active_branch: str
    merge_commit: str | None = None
    reloaded: bool = False
    reload_summary: str | None = None
    verification_output: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RevertResult:
    """紧急回滚结果（手册第 3 节）。"""

    skills_dir: str
    reverted_commit: str
    revert_commit: str
    branch: str
    reloaded: bool = False
    reload_summary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SkillGitEvolver:
    """管理 Skills 仓库的分支隔离更新、验证合并、丢弃回滚、紧急撤销与热重载闭环。"""

    def __init__(
        self,
        skills_dir: Path | str | None = None,
        *,
        paths: AgentPaths | None = None,
        reload_callback: Callable[[], Any] | None = None,
        committer_name: str = "my-pi-agent-evolver",
        committer_email: str = "evolver@my-pi-agent.local",
    ):
        effective_paths = paths or AgentPaths()
        self.skills_dir: Path = Path(skills_dir).resolve() if skills_dir is not None else effective_paths.skills_dir
        self.reload_callback = reload_callback
        self.committer_name = committer_name
        self.committer_email = committer_email

    # ── 底层 Git 辅助方法 ─────────────────────────────────────────

    def _run_git(
        self,
        *args: str,
        check: bool = True,
        disable_gpgsign: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        cmd = ["git"]
        if disable_gpgsign:
            cmd.extend(["-c", "commit.gpgsign=false"])
        cmd.extend(args)
        git_env = {
            **os.environ,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_EDITOR": "true",
            "GIT_SEQUENCE_EDITOR": "true",
        }
        proc = subprocess.run(
            cmd,
            cwd=str(self.skills_dir),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=git_env,
        )
        if check and proc.returncode != 0:
            raise GitExecutionError(cmd, proc.returncode, proc.stderr, proc.stdout)
        return proc

    def _ensure_committer_identity(self) -> None:
        """若宿主环境未配置全局 Git 用户名/邮箱，则在当前 skills 仓库写入本地兜底配置。"""
        name_proc = self._run_git("config", "--get", "user.name", check=False)
        if not name_proc.stdout.strip():
            self._run_git("config", "user.name", self.committer_name)

        email_proc = self._run_git("config", "--get", "user.email", check=False)
        if not email_proc.stdout.strip():
            self._run_git("config", "user.email", self.committer_email)

    def is_initialized(self) -> bool:
        """检查目标 skills 目录是否本身就是一个独立的 Git 仓库（避免误操作上层父目录仓库）。"""
        if not (self.skills_dir / ".git").exists():
            return False
        proc = self._run_git("rev-parse", "--verify", "HEAD", check=False)
        return proc.returncode == 0

    def _require_initialized(self) -> None:
        if not self.is_initialized():
            raise RepoNotInitializedError(
                f"Skills directory '{self.skills_dir}' is not initialized as a Git repository. "
                "Run init_repo() first."
            )

    def status_porcelain(self) -> str:
        """返回 ``git status --porcelain`` 原始输出（已去除首尾空白换行）。"""
        self._require_initialized()
        proc = self._run_git("status", "--porcelain")
        return proc.stdout.strip()

    def is_dirty(self) -> bool:
        """检查工作区是否存在未提交的改动或未忽略的新文件。"""
        return bool(self.status_porcelain())

    def assert_clean(self) -> None:
        """红线校验：遇脏即停。工作区有未提交改动时立即抛出 DirtyWorkingTreeError。"""
        dirty = self.status_porcelain()
        if dirty:
            raise DirtyWorkingTreeError(
                f"Working tree at '{self.skills_dir}' has uncommitted changes; aborting automatic skill evolution:\n{dirty}"
            )

    def current_branch(self) -> str:
        """获取当前检出分支名（若处于 detached HEAD 则返回空字符串）。"""
        self._require_initialized()
        proc = self._run_git("branch", "--show-current")
        return proc.stdout.strip()

    def head_commit(self, short: bool = True) -> str:
        """获取当前 HEAD 提交哈希。"""
        self._require_initialized()
        args = ("rev-parse", "--short", "HEAD") if short else ("rev-parse", "HEAD")
        return self._run_git(*args).stdout.strip()

    def list_evolve_branches(self) -> list[str]:
        """列出当前所有未清理的 ``evolve/*`` 临时分支。"""
        self._require_initialized()
        proc = self._run_git("for-each-ref", "--format=%(refname:short)", f"refs/heads/{EVOLVE_BRANCH_PREFIX}*")
        return [line.strip() for line in proc.stdout.splitlines() if line.strip()]

    def status_summary(self) -> dict[str, Any]:
        """导出当前 skills 仓库健康看板摘要。"""
        if not self.is_initialized():
            return {
                "initialized": False,
                "skills_dir": str(self.skills_dir),
                "branch": None,
                "dirty": False,
                "dirty_files": [],
                "evolve_branches": [],
            }
        porcelain = self.status_porcelain()
        return {
            "initialized": True,
            "skills_dir": str(self.skills_dir),
            "branch": self.current_branch(),
            "head": self.head_commit(short=True),
            "dirty": bool(porcelain),
            "dirty_files": [line for line in porcelain.splitlines() if line.strip()],
            "evolve_branches": self.list_evolve_branches(),
        }

    def _trigger_reload(self) -> tuple[bool, str | None]:
        """执行生效闭环回调（如 RPC 层的 ``resource_reload``）。"""
        if self.reload_callback is None:
            return False, None
        res = self.reload_callback()
        summary: str | None = None
        if isinstance(res, dict):
            summary = res.get("summary") or res.get("result", {}).get("summary")
        elif isinstance(res, str):
            summary = res
        return True, summary

    # ── 1. 首次初始化（仅执行一次，幂等安全） ─────────────────────

    def init_repo(self) -> InitResult:
        """初始化 skills 目录为以 ``main`` 为默认分支的 Git 仓库并建立初始基线。"""
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        if self.is_initialized():
            return InitResult(
                skills_dir=str(self.skills_dir),
                branch=self.current_branch() or MAIN_BRANCH,
                commit=self.head_commit(short=True),
                already_initialized=True,
            )

        if not (self.skills_dir / ".git").exists():
            init_proc = self._run_git("init", "-b", MAIN_BRANCH, check=False)
            if init_proc.returncode != 0:
                self._run_git("init")
                self._run_git("symbolic-ref", "HEAD", f"refs/heads/{MAIN_BRANCH}")
        else:
            self._run_git("symbolic-ref", "HEAD", f"refs/heads/{MAIN_BRANCH}")

        self._ensure_committer_identity()
        self._ensure_gitignore()

        self._run_git("add", ".")
        self._run_git("commit", "--allow-empty", "-m", "chore: initial baseline", disable_gpgsign=True)

        return InitResult(
            skills_dir=str(self.skills_dir),
            branch=self.current_branch() or MAIN_BRANCH,
            commit=self.head_commit(short=True),
            already_initialized=False,
        )

    def _ensure_gitignore(self) -> None:
        gitignore_path = self.skills_dir / ".gitignore"
        existing_lines: list[str] = []
        if gitignore_path.is_file():
            existing_lines = gitignore_path.read_text(encoding="utf-8").splitlines()
        existing_set = {line.strip() for line in existing_lines if line.strip()}
        merged = list(existing_lines)
        for item in DEFAULT_GITIGNORE_LINES:
            if item not in existing_set:
                merged.append(item)
        gitignore_path.write_text("\n".join(merged).rstrip("\n") + "\n", encoding="utf-8")

    # ── 2. 自动更新标准流程（步骤 A / B / C） ────────────────────

    @staticmethod
    def validate_skill_payload(skill_dir: str, content: str) -> None:
        """校验目标技能目录名安全性与 SKILL.md 的 YAML Frontmatter 完整性。"""
        cleaned = skill_dir.strip()
        if (
            not cleaned
            or cleaned in {".", ".."}
            or "/" in cleaned
            or "\\" in cleaned
            or cleaned.startswith(".")
        ):
            raise SkillValidationError(
                f"Invalid skill directory name '{skill_dir}': must be a single non-hidden directory segment."
            )

        meta, _ = parse_frontmatter(content)
        description = (meta.get("description") or "").strip()
        if not description:
            raise SkillValidationError(
                f"Invalid SKILL.md content for '{skill_dir}': YAML frontmatter with a non-empty 'description' is required."
            )

    def _allocate_evolve_branch_name(self, timestamp: str | None = None) -> str:
        ts = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
        base = f"{EVOLVE_BRANCH_PREFIX}skill-{ts}"
        existing = set(self.list_evolve_branches())
        if base not in existing:
            return base
        idx = 2
        while f"{base}-{idx}" in existing:
            idx += 1
        return f"{base}-{idx}"

    def start_evolution(self, *, timestamp: str | None = None) -> str:
        """步骤 A：环境检查与切分支。

        - 若工作区有未提交的手动修改，立即抛出 ``DirtyWorkingTreeError``（遇脏即停）；
        - 若当前不在 ``main`` 分支，先安全切回 ``main`` 基线；
        - 创建并切入 ``evolve/skill-YYYYMMDD-HHMMSS`` 临时分支。
        """
        self._require_initialized()
        self.assert_clean()

        cur = self.current_branch()
        if cur != MAIN_BRANCH:
            self._run_git("checkout", MAIN_BRANCH)

        branch = self._allocate_evolve_branch_name(timestamp=timestamp)
        self._run_git("checkout", "-b", branch)
        return branch

    def stage_skill_update(
        self,
        skill_dir: str,
        content: str,
        *,
        commit_message: str | None = None,
        allow_empty: bool = False,
    ) -> StageResult:
        """步骤 B：在 ``evolve/*`` 分支写入目标 ``<skill-dir>/SKILL.md`` 并提交。

        严格拦截任何在 ``main`` 或非 ``evolve/*`` 分支上的自动写入请求（严禁直写 main）。
        """
        self._require_initialized()
        branch = self.current_branch()
        if not branch.startswith(EVOLVE_BRANCH_PREFIX):
            raise ProtectedBranchError(
                f"Direct skill auto-update on branch '{branch or '(detached)'}' is forbidden! "
                f"Must run on an '{EVOLVE_BRANCH_PREFIX}*' temporary branch."
            )

        self.validate_skill_payload(skill_dir, content)
        self._ensure_committer_identity()

        skill_name = skill_dir.strip()
        target_dir = self.skills_dir / skill_name
        target_dir.mkdir(parents=True, exist_ok=True)
        skill_file = target_dir / "SKILL.md"

        normalized = content.replace("\r\n", "\n")
        if not normalized.endswith("\n"):
            normalized += "\n"
        skill_file.write_text(normalized, encoding="utf-8")

        rel_skill_file = f"{skill_name}/SKILL.md"
        self._run_git("add", "--", rel_skill_file)

        staged_diff = self._run_git("diff", "--cached", "--quiet", check=False)
        if staged_diff.returncode == 0 and not allow_empty:
            raise SkillEvolveError(f"No changes detected in '{rel_skill_file}' compared to current branch.")

        msg = commit_message or f"evolve({skill_name}): auto-update from trace"
        commit_args = ["commit", "-m", msg]
        if allow_empty:
            commit_args.insert(1, "--allow-empty")
        self._run_git(*commit_args, disable_gpgsign=True)

        return StageResult(
            skills_dir=str(self.skills_dir),
            skill_dir=skill_name,
            branch=branch,
            commit=self.head_commit(short=True),
            file_path=str(skill_file),
        )

    def propose_update(
        self,
        skill_dir: str,
        content: str,
        *,
        timestamp: str | None = None,
        commit_message: str | None = None,
    ) -> StageResult:
        """组合执行步骤 A + 步骤 B：切出 ``evolve/*`` 临时分支并提交新 ``SKILL.md``。

        若步骤 B 校验失败或无变更，自动切回 ``main`` 并清理刚建的空临时分支，保持仓库零残留。
        """
        branch = self.start_evolution(timestamp=timestamp)
        try:
            return self.stage_skill_update(skill_dir, content, commit_message=commit_message)
        except Exception:
            self._run_git("reset", "--hard", check=False)
            self._run_git("clean", "-fd", check=False)
            self._run_git("checkout", MAIN_BRANCH, check=False)
            self._run_git("branch", "-D", branch, check=False)
            raise

    def diff_main(self, branch: str | None = None) -> str:
        """返回候选 ``evolve/*`` 分支相对于 ``main`` 的完整 ``git diff``。"""
        self._require_initialized()
        target = branch or self.current_branch()
        if not target or target == MAIN_BRANCH:
            return self._run_git("diff", MAIN_BRANCH).stdout
        return self._run_git("diff", f"{MAIN_BRANCH}...{target}").stdout

    def merge_update(
        self,
        branch: str | None = None,
        *,
        verification_output: str | None = None,
    ) -> FinalizeResult:
        """步骤 C（验证通过）：``checkout main`` -> ``merge --no-ff`` -> ``branch -d`` -> 触发 ``/reload``。"""
        self._require_initialized()
        target = (branch or self.current_branch()).strip()
        if not target.startswith(EVOLVE_BRANCH_PREFIX):
            raise ProtectedBranchError(
                f"Cannot merge branch '{target}': expected an '{EVOLVE_BRANCH_PREFIX}*' branch."
            )

        self.assert_clean()
        self._ensure_committer_identity()

        if self.current_branch() != MAIN_BRANCH:
            self._run_git("checkout", MAIN_BRANCH)

        self._run_git("merge", "--no-ff", target, "-m", "merge: verified update", disable_gpgsign=True)
        merge_sha = self.head_commit(short=True)
        self._run_git("branch", "-d", target)

        reloaded, reload_summary = self._trigger_reload()
        return FinalizeResult(
            action="merged",
            skills_dir=str(self.skills_dir),
            branch=target,
            active_branch=self.current_branch(),
            merge_commit=merge_sha,
            reloaded=reloaded,
            reload_summary=reload_summary,
            verification_output=verification_output,
        )

    def discard_update(
        self,
        branch: str | None = None,
        *,
        verification_output: str | None = None,
    ) -> FinalizeResult:
        """步骤 C（验证失败）：切回 ``main`` 并强制删除 ``evolve/*`` 临时分支（丢弃回滚）。"""
        self._require_initialized()
        target = (branch or self.current_branch()).strip()
        if not target.startswith(EVOLVE_BRANCH_PREFIX):
            raise ProtectedBranchError(
                f"Refusing to discard non-evolve branch '{target}'! Only '{EVOLVE_BRANCH_PREFIX}*' branches may be discarded."
            )

        if self.current_branch() == target:
            # 清理临时分支上可能由失败 Eval 产生的未暂存改动，确保能干净切回 main
            self._run_git("reset", "--hard", check=False)
            self._run_git("clean", "-fd", check=False)
            self._run_git("checkout", MAIN_BRANCH)
        else:
            # 若用户在 main 上有未提交的手动修改，绝不覆盖，遵循遇脏即停
            self.assert_clean()
            if self.current_branch() != MAIN_BRANCH:
                self._run_git("checkout", MAIN_BRANCH)

        self._run_git("branch", "-D", target)
        return FinalizeResult(
            action="discarded",
            skills_dir=str(self.skills_dir),
            branch=target,
            active_branch=self.current_branch(),
            merge_commit=None,
            reloaded=False,
            reload_summary=None,
            verification_output=verification_output,
        )

    def verify_and_finalize(
        self,
        branch: str | None = None,
        *,
        passed: bool | None = None,
        verifier: Callable[[Path], bool] | Sequence[str] | str | None = None,
        verifier_timeout: float = 300.0,
    ) -> FinalizeResult:
        """运行 Eval 验证器（或接收人工确认结果），自动二选一执行合并上线或丢弃回滚。"""
        self._require_initialized()
        target = (branch or self.current_branch()).strip()
        if not target.startswith(EVOLVE_BRANCH_PREFIX):
            raise ProtectedBranchError(
                f"Cannot finalize branch '{target}': expected an '{EVOLVE_BRANCH_PREFIX}*' branch."
            )

        if passed is None and verifier is None:
            raise ValueError("Either 'passed' (bool) or 'verifier' (callable / command) must be provided.")

        verification_output: str | None = None
        is_verified = bool(passed)

        if verifier is not None:
            if self.current_branch() != target:
                self.assert_clean()
                self._run_git("checkout", target)

            if callable(verifier):
                is_verified = bool(verifier(self.skills_dir))
            else:
                use_shell = isinstance(verifier, str)
                proc = subprocess.run(
                    verifier,
                    cwd=str(self.skills_dir),
                    shell=use_shell,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=verifier_timeout,
                )
                combined = "\n".join(p for p in (proc.stdout.strip(), proc.stderr.strip()) if p)
                verification_output = combined or f"exit_code={proc.returncode}"
                is_verified = proc.returncode == 0

        if is_verified:
            return self.merge_update(target, verification_output=verification_output)
        return self.discard_update(target, verification_output=verification_output)

    def evolve_skill(
        self,
        skill_dir: str,
        content: str,
        *,
        passed: bool | None = None,
        verifier: Callable[[Path], bool] | Sequence[str] | str | None = None,
        verifier_timeout: float = 300.0,
        auto_init: bool = False,
        commit_message: str | None = None,
    ) -> FinalizeResult:
        """端到端一站式事务（步骤 A -> 步骤 B -> 步骤 C 验证合并/丢弃 -> ``/reload`` 生效闭环）。"""
        if auto_init and not self.is_initialized():
            self.init_repo()

        staged = self.propose_update(skill_dir, content, commit_message=commit_message)
        try:
            return self.verify_and_finalize(
                staged.branch,
                passed=passed,
                verifier=verifier,
                verifier_timeout=verifier_timeout,
            )
        except Exception:
            if staged.branch in self.list_evolve_branches():
                self._run_git("reset", "--hard", check=False)
                self._run_git("clean", "-fd", check=False)
                self._run_git("checkout", MAIN_BRANCH, check=False)
                self._run_git("branch", "-D", staged.branch, check=False)
            raise

    # ── 3. 合并后发现异常：紧急回滚 ──────────────────────────────

    def recent_commits(self, limit: int = 5) -> list[CommitInfo]:
        """对应 ``git log --oneline -n <limit>``，标记其中可回滚的合并提交。"""
        self._require_initialized()
        n = max(1, int(limit))
        proc = self._run_git("log", f"-n{n}", "--format=%h%x09%P%x09%s")
        commits: list[CommitInfo] = []
        for raw_line in proc.stdout.splitlines():
            if not raw_line.strip():
                continue
            parts = raw_line.split("\t", 2)
            if len(parts) < 3:
                continue
            short_hash, parents_str, subject = parts
            parents = [p for p in parents_str.split(" ") if p]
            commits.append(
                CommitInfo(
                    hash=short_hash.strip(),
                    subject=subject.strip(),
                    is_merge=len(parents) >= 2,
                )
            )
        return commits

    def revert_merge(self, commit_hash: str) -> RevertResult:
        """紧急回滚指定合并提交：``git revert -m 1 <commit-hash>`` 并在成功后触发 ``/reload``。"""
        self._require_initialized()
        target_hash = commit_hash.strip()
        if not target_hash:
            raise ValueError("commit_hash is required for revert_merge().")

        self.assert_clean()
        if self.current_branch() != MAIN_BRANCH:
            raise ProtectedBranchError(
                f"Emergency revert must be executed on '{MAIN_BRANCH}' (current branch: '{self.current_branch()}')."
            )

        self._ensure_committer_identity()

        parents_proc = self._run_git("rev-list", "--parents", "-n", "1", target_hash)
        tokens = parents_proc.stdout.strip().split()
        if len(tokens) < 3:
            raise SkillEvolveError(
                f"Commit '{target_hash}' is not a merge commit; 'git revert -m 1' only applies to verified merge commits."
            )

        revert_proc = self._run_git("revert", "--no-edit", "-m", "1", target_hash, check=False, disable_gpgsign=True)
        if revert_proc.returncode != 0:
            self._run_git("revert", "--abort", check=False)
            raise GitExecutionError(
                ["git", "revert", "--no-edit", "-m", "1", target_hash],
                revert_proc.returncode,
                revert_proc.stderr,
                revert_proc.stdout,
            )

        revert_sha = self.head_commit(short=True)
        reloaded, reload_summary = self._trigger_reload()
        return RevertResult(
            skills_dir=str(self.skills_dir),
            reverted_commit=target_hash,
            revert_commit=revert_sha,
            branch=self.current_branch(),
            reloaded=reloaded,
            reload_summary=reload_summary,
        )


# ── Agent 内置自更新工具工厂 (make_skill_evolve_tool) ─────────────────


def make_skill_evolve_tool(
    skills_dir: Path | str | None = None,
    *,
    workspace: Path | str | None = None,
    paths: AgentPaths | None = None,
    reload_callback: Callable[[], Any] | None = None,
) -> Tool:
    """创建供 Agent 自主安全演进 Skill 的内置受控工具 ``skill_evolve``。

    强制收口所有 Skill 变更经过 Git 临时分支隔离（``evolve/*``）、遇脏即停校验、
    YAML frontmatter 守门校验、``--no-ff`` 合并或 ``-D`` 丢弃，以及合并/回滚后的自动热重载闭环。
    """

    async def skill_evolve(
        action: Literal["init", "status", "propose", "diff", "merge", "discard", "evolve", "log", "revert"],
        skill_dir: str | None = None,
        content: str | None = None,
        branch: str | None = None,
        commit_hash: str | None = None,
        verify_cmd: str | None = None,
        passed: bool | None = None,
        auto_init: bool = True,
        scope: Literal["global", "project"] = "global",
        limit: int = 5,
    ) -> str:
        """Safely self-update, verify, merge, or rollback Agent skills via Git branch isolation.

        Actions:
        - 'init': Initialize the skills directory Git baseline (main + .gitignore + initial commit).
        - 'status': Check skills repo cleanliness (git status --porcelain) and pending evolve/* branches.
        - 'propose': Step A + B — abort if dirty, create an evolve/skill-<timestamp> branch, validate & commit <skill_dir>/SKILL.md.
        - 'diff': Inspect git diff against main for a pending evolve/* branch.
        - 'merge': Step C (pass) — checkout main, merge --no-ff, delete evolve/* branch, and hot-reload skills into system prompt.
        - 'discard': Step C (fail) — checkout main and force-delete (-D) the evolve/* branch.
        - 'evolve': End-to-end pipeline (propose -> optional verify_cmd or passed flag -> merge or discard -> auto-reload).
        - 'log': List recent commits on main to locate merge commit hashes.
        - 'revert': Emergency rollback via 'git revert -m 1 <commit_hash>' on main and hot-reload skills.
        """
        effective_paths = paths or AgentPaths()
        if skills_dir is not None:
            target_dir = Path(skills_dir).resolve()
        elif scope == "project" and workspace is not None:
            target_dir = effective_paths.project_skills_dir(Path(workspace).resolve())
        else:
            target_dir = effective_paths.skills_dir

        evolver = SkillGitEvolver(
            skills_dir=target_dir,
            paths=effective_paths,
            reload_callback=reload_callback,
        )

        def _exec_sync() -> dict[str, Any]:
            if action == "init":
                return evolver.init_repo().to_dict()
            if action == "status":
                return evolver.status_summary()
            if action == "propose":
                if not skill_dir or content is None:
                    raise ValueError("Both 'skill_dir' and 'content' are required when action='propose'.")
                if auto_init and not evolver.is_initialized():
                    evolver.init_repo()
                return evolver.propose_update(skill_dir, content).to_dict()
            if action == "diff":
                return {
                    "skills_dir": str(target_dir),
                    "branch": branch or evolver.current_branch(),
                    "diff": evolver.diff_main(branch),
                }
            if action == "merge":
                return evolver.merge_update(branch).to_dict()
            if action == "discard":
                return evolver.discard_update(branch).to_dict()
            if action == "evolve":
                if not skill_dir or content is None:
                    raise ValueError("Both 'skill_dir' and 'content' are required when action='evolve'.")
                effective_passed = passed if passed is not None else (True if verify_cmd is None else None)
                return evolver.evolve_skill(
                    skill_dir,
                    content,
                    passed=effective_passed,
                    verifier=verify_cmd,
                    auto_init=auto_init,
                ).to_dict()
            if action == "log":
                return {
                    "skills_dir": str(target_dir),
                    "commits": [c.to_dict() for c in evolver.recent_commits(limit=limit)],
                }
            if action == "revert":
                if not commit_hash:
                    raise ValueError("'commit_hash' is required when action='revert'.")
                return evolver.revert_merge(commit_hash).to_dict()
            raise ValueError(f"Unsupported action '{action}'.")

        payload = await asyncio.to_thread(_exec_sync)
        return json.dumps(payload, ensure_ascii=False, indent=2)

    return Tool(
        skill_evolve,
        name="skill_evolve",
        prompt_snippet="Self-update, verify, merge, or rollback Agent skills via isolated Git branches",
        prompt_guidelines=[
            "Never modify SKILL.md directly on main via write/edit/bash; always use skill_evolve so updates run on evolve/* branches, stop on dirty trees, and auto-reload active skills."
        ],
        is_parallel_safe=False,
    )


# ── CLI 命令行工具入口 (python -m my_coding_agent.skill_evolver) ──────


def _read_skill_content(args: argparse.Namespace) -> str:
    if getattr(args, "file", None):
        return Path(args.file).read_text(encoding="utf-8")
    if getattr(args, "content", None) is not None:
        return str(args.content)
    if getattr(args, "stdin", False):
        return sys.stdin.read()
    raise ValueError("Must provide one of --file, --content, or --stdin for SKILL.md content.")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m my_coding_agent.skill_evolver",
        description="Pi Agent Skill 自动更新 Git 执行器（分支隔离 / 遇脏即停 / 合并与紧急回滚）",
    )
    parser.add_argument(
        "--skills-dir",
        default=None,
        help="目标 skills 仓库目录（默认使用 AgentPaths().skills_dir，即 ~/.my-pi-agent/skills）",
    )
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出执行结果")

    sub = parser.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("init", help="1. 首次初始化 skills Git 仓库（main 分支 + .gitignore + baseline 提交）")
    sub.add_parser("status", help="查看当前 skills 仓库分支、脏状态与待决 evolve/* 分支")

    p_propose = sub.add_parser("propose", help="2A+2B. 检查干净环境、切出 evolve/* 分支并写入提交 SKILL.md")
    p_propose.add_argument("skill_dir", help="目标技能子目录名（如 code-review）")
    src_group = p_propose.add_mutually_exclusive_group(required=True)
    src_group.add_argument("-f", "--file", help="从指定文件读取新 SKILL.md 内容")
    src_group.add_argument("-c", "--content", help="直接传入新 SKILL.md 字符串内容")
    src_group.add_argument("--stdin", action="store_true", help="从标准输入读取新 SKILL.md 内容")
    p_propose.add_argument("-m", "--message", default=None, help="自定义提交说明")

    p_diff = sub.add_parser("diff", help="2C. 查看候选分支相对 main 的 git diff")
    p_diff.add_argument("branch", nargs="?", default=None, help="候选 evolve/* 分支名（默认当前分支）")

    p_merge = sub.add_parser("merge", help="2C(通过). 合并候选 evolve/* 分支回 main（--no-ff）并删除临时分支")
    p_merge.add_argument("branch", nargs="?", default=None, help="候选 evolve/* 分支名（默认当前分支）")

    p_discard = sub.add_parser("discard", help="2C(失败). 切回 main 并强制丢弃候选 evolve/* 分支")
    p_discard.add_argument("branch", nargs="?", default=None, help="候选 evolve/* 分支名（默认当前分支）")

    p_evolve = sub.add_parser("evolve", help="一站式执行 2A -> 2B -> Eval 验证 -> 2C 合并或回滚")
    p_evolve.add_argument("skill_dir", help="目标技能子目录名")
    e_src = p_evolve.add_mutually_exclusive_group(required=True)
    e_src.add_argument("-f", "--file", help="从指定文件读取新 SKILL.md 内容")
    e_src.add_argument("-c", "--content", help="直接传入新 SKILL.md 字符串内容")
    e_src.add_argument("--stdin", action="store_true", help="从标准输入读取新 SKILL.md 内容")
    e_ver = p_evolve.add_mutually_exclusive_group(required=True)
    e_ver.add_argument("--verify-cmd", help="在候选分支执行的 Eval 验证命令（退出码 0 合并，非 0 丢弃）")
    e_ver.add_argument("--approve", action="store_true", help="人工已确认通过，直接走标准分支合并流水线")
    p_evolve.add_argument("--auto-init", action="store_true", help="若仓库尚未初始化则先自动执行首次初始化")
    p_evolve.add_argument("-m", "--message", default=None, help="自定义提交说明")

    p_log = sub.add_parser("log", help="3. 查看最近提交记录（定位问题合并提交 Hash）")
    p_log.add_argument("-n", "--limit", type=int, default=5, help="展示条数（默认 5）")

    p_revert = sub.add_parser("revert", help="3. 紧急回滚指定合并提交（git revert -m 1 <commit-hash>）")
    p_revert.add_argument("commit_hash", help="目标合并提交 Hash")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    evolver = SkillGitEvolver(skills_dir=args.skills_dir)

    try:
        if args.subcommand == "init":
            res = evolver.init_repo().to_dict()
        elif args.subcommand == "status":
            res = evolver.status_summary()
        elif args.subcommand == "propose":
            content = _read_skill_content(args)
            res = evolver.propose_update(args.skill_dir, content, commit_message=args.message).to_dict()
        elif args.subcommand == "diff":
            diff_text = evolver.diff_main(args.branch)
            if args.json:
                print(json.dumps({"diff": diff_text}, ensure_ascii=False, indent=2))
            else:
                sys.stdout.write(diff_text)
            return 0
        elif args.subcommand == "merge":
            res = evolver.merge_update(args.branch).to_dict()
            res["next_step"] = "Run /reload in Pi Agent to activate updated skills."
        elif args.subcommand == "discard":
            res = evolver.discard_update(args.branch).to_dict()
        elif args.subcommand == "evolve":
            content = _read_skill_content(args)
            fin = evolver.evolve_skill(
                args.skill_dir,
                content,
                passed=True if args.approve else None,
                verifier=args.verify_cmd,
                auto_init=args.auto_init,
                commit_message=args.message,
            )
            res = fin.to_dict()
            if fin.action == "merged":
                res["next_step"] = "Run /reload in Pi Agent to activate updated skills."
        elif args.subcommand == "log":
            commits = [c.to_dict() for c in evolver.recent_commits(limit=args.limit)]
            if args.json:
                print(json.dumps({"commits": commits}, ensure_ascii=False, indent=2))
            else:
                for c in commits:
                    tag = " [merge]" if c["is_merge"] else ""
                    print(f"{c['hash']} {c['subject']}{tag}")
            return 0
        elif args.subcommand == "revert":
            res = evolver.revert_merge(args.commit_hash).to_dict()
            res["next_step"] = "Run /reload in Pi Agent to refresh skill context after rollback."
        else:
            parser.error(f"Unknown subcommand: {args.subcommand}")
            return 2

        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except SkillEvolveError as exc:
        if args.json:
            print(json.dumps({"error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        else:
            print(f"[skill-evolver] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
