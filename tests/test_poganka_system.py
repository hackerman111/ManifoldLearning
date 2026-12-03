"""Automated verification suite for the Poganka Antigravity skills & hooks system."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENTS_DIR = REPO_ROOT / ".agents"
HOOKS_DIR = AGENTS_DIR / "hooks"
CLI_PATH = AGENTS_DIR / "scripts" / "poganka_cli.py"


def _run_hook(script_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, str(HOOKS_DIR / script_name)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
        cwd=str(AGENTS_DIR),
    )
    assert proc.stderr == "", f"Unexpected stderr from {script_name}: {proc.stderr}"
    return json.loads(proc.stdout.strip())


def _run_cli(
    workspace: Path, *cli_args: str, check: bool = True
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CLI_PATH), "--workspace", str(workspace), *cli_args],
        text=True,
        capture_output=True,
        check=check,
    )


def _init_run(
    workspace: Path, max_calls: int = 10, max_prompt_chars: int = 200
) -> Path:
    problem_file = workspace / "problem_input.md"
    problem_file.write_text("# Problem\nProve that X <= Y.\n", encoding="utf-8")
    res = _run_cli(
        workspace,
        "init",
        "--problem-file",
        str(problem_file),
        "--run-id",
        "test-run",
        "--max-calls",
        str(max_calls),
        "--consolidate-reserve",
        "3",
        "--max-rounds",
        "4",
        "--max-prompt-chars",
        str(max_prompt_chars),
    )
    data = json.loads(res.stdout)
    return Path(data["run_dir"])


def test_hooks_json_schema_and_scripts_exist() -> None:
    hooks_json = json.loads((AGENTS_DIR / "hooks.json").read_text(encoding="utf-8"))
    assert "poganka-lifecycle" in hooks_json
    spec = hooks_json["poganka-lifecycle"]
    assert spec["enabled"] is True

    # Flat events
    for event in ("SessionStart", "PreInvocation", "Stop"):
        assert isinstance(spec[event], list) and len(spec[event]) == 1
        cmd = spec[event][0]["command"]
        script_rel = cmd.split()[-1]
        assert (AGENTS_DIR / script_rel).is_file(), f"Missing hook script: {script_rel}"

    # Grouped events
    for event in ("PreToolUse", "PostToolUse"):
        assert isinstance(spec[event], list) and len(spec[event]) == 1
        group = spec[event][0]
        assert "matcher" in group and isinstance(group["hooks"], list)
        cmd = group["hooks"][0]["command"]
        script_rel = cmd.split()[-1]
        assert (AGENTS_DIR / script_rel).is_file(), f"Missing hook script: {script_rel}"


@pytest.mark.parametrize(
    "skill_name",
    [
        "poganka",
        "poganka-prover",
        "poganka-verifier",
        "poganka-curator",
        "poganka-consolidator",
    ],
)
def test_skill_frontmatter_valid(skill_name: str) -> None:
    skill_md = AGENTS_DIR / "skills" / skill_name / "SKILL.md"
    assert skill_md.is_file()
    content = skill_md.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n", content, re.DOTALL)
    assert m is not None, f"Missing YAML frontmatter in {skill_md}"
    fm = m.group(1)
    assert f"name: {skill_name}" in fm
    assert "description:" in fm
    assert len(fm) <= 1024


def test_all_hooks_inert_without_active_run(tmp_path: Path) -> None:
    base = {"workspacePaths": [str(tmp_path)], "conversationId": "conv-1"}
    assert _run_hook("session_start.py", base) == {}
    assert _run_hook("pre_invocation.py", {**base, "invocationNum": 1}) == {}
    assert _run_hook(
        "pre_tool_use.py",
        {
            **base,
            "toolCall": {
                "name": "invoke_subagent",
                "args": {"Role": "Prover", "Prompt": "x" * 10000},
            },
        },
    ) == {"decision": "allow"}
    assert (
        _run_hook(
            "post_tool_use.py",
            {
                **base,
                "toolCall": {"name": "invoke_subagent", "args": {"Role": "Prover"}},
            },
        )
        == {}
    )
    assert _run_hook(
        "stop_gate.py",
        {**base, "terminationReason": "NO_TOOL_CALL", "executionNum": 1},
    ) == {"decision": "allow"}


def test_pre_tool_use_gates_and_post_tool_use_metrics(tmp_path: Path) -> None:
    run_dir = _init_run(tmp_path, max_calls=2, max_prompt_chars=200)
    _run_cli(tmp_path, "start-round", "--provers", "2")
    base = {"workspacePaths": [str(tmp_path)], "conversationId": "conv-2"}

    # 1. Oversized prompt denied
    out = _run_hook(
        "pre_tool_use.py",
        {
            **base,
            "toolCall": {
                "name": "invoke_subagent",
                "args": {"Role": "Summarizer p1", "Prompt": "A" * 250},
            },
        },
    )
    assert out["decision"] == "deny"
    assert "token-guard" in out["reason"]

    # 2. Prover without existing briefing denied
    out = _run_hook(
        "pre_tool_use.py",
        {
            **base,
            "toolCall": {
                "name": "invoke_subagent",
                "args": {
                    "Role": "Prover p1",
                    "Prompt": "Prove theorem from problem.md",
                },
            },
        },
    )
    assert out["decision"] == "deny"
    assert "prover-guard" in out["reason"]

    # 3. Prover WITH existing briefing allowed
    briefing = run_dir / "rounds" / "r01" / "briefing_p1.md"
    briefing.write_text("# Briefing p1\n", encoding="utf-8")
    out = _run_hook(
        "pre_tool_use.py",
        {
            **base,
            "toolCall": {
                "name": "invoke_subagent",
                "args": {
                    "Role": "Prover p1",
                    "Prompt": f"Read {briefing} and draft proof.",
                },
            },
        },
    )
    assert out["decision"] == "allow"

    # 4. Direct edit to ledger.md denied; draft write allowed
    out = _run_hook(
        "pre_tool_use.py",
        {
            **base,
            "toolCall": {
                "name": "write_file",
                "args": {"Path": str(run_dir / "ledger.md")},
            },
        },
    )
    assert out["decision"] == "deny"
    assert "ledger-guard" in out["reason"]

    out = _run_hook(
        "pre_tool_use.py",
        {
            **base,
            "toolCall": {
                "name": "write_file",
                "args": {"Path": str(run_dir / "rounds" / "r01" / "draft_p1.md")},
            },
        },
    )
    assert out["decision"] == "allow"

    # 5. PostToolUse increments budget on success, not on error, and logs metrics
    _run_hook(
        "post_tool_use.py",
        {
            **base,
            "stepIdx": 1,
            "toolCall": {
                "name": "invoke_subagent",
                "args": {"Role": "Prover p1", "Model": "inherit", "Prompt": "abc"},
            },
        },
    )
    _run_hook(
        "post_tool_use.py",
        {
            **base,
            "stepIdx": 2,
            "error": "transient failure",
            "toolCall": {
                "name": "invoke_subagent",
                "args": {"Role": "Prover p2", "Model": "inherit", "Prompt": "def"},
            },
        },
    )
    _run_hook(
        "post_tool_use.py",
        {
            **base,
            "stepIdx": 3,
            "toolCall": {
                "name": "invoke_subagent",
                "args": {"Role": "Summarizer p2", "Model": "flash", "Prompt": "ghi"},
            },
        },
    )
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert state["budget"]["used_calls"] == 2
    metrics = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(metrics) == 3
    assert metrics[1]["error"] == "transient failure"

    # 6. Budget exhausted denied outside consolidating, allowed in reserve
    out = _run_hook(
        "pre_tool_use.py",
        {
            **base,
            "toolCall": {
                "name": "invoke_subagent",
                "args": {"Role": "Summarizer p3", "Prompt": "short"},
            },
        },
    )
    assert out["decision"] == "deny"
    assert "budget-guard" in out["reason"]

    _run_cli(tmp_path, "set-phase", "consolidating")
    out = _run_hook(
        "pre_tool_use.py",
        {
            **base,
            "toolCall": {
                "name": "invoke_subagent",
                "args": {"Role": "Consolidator", "Prompt": "short"},
            },
        },
    )
    assert out["decision"] == "allow"


def test_session_start_and_pre_invocation_cadence(tmp_path: Path) -> None:
    _init_run(tmp_path)
    base = {"workspacePaths": [str(tmp_path)], "conversationId": "conv-3"}

    ss = _run_hook("session_start.py", base)
    assert len(ss["injectSteps"]) == 1
    assert "test-run" in ss["injectSteps"][0]["systemMessage"]["systemMessage"]

    # Invocations 1 and 5 inject; 2, 3, 4 are silent
    assert "injectSteps" in _run_hook("pre_invocation.py", {**base, "invocationNum": 1})
    assert _run_hook("pre_invocation.py", {**base, "invocationNum": 2}) == {}
    assert _run_hook("pre_invocation.py", {**base, "invocationNum": 4}) == {}
    assert "injectSteps" in _run_hook("pre_invocation.py", {**base, "invocationNum": 5})


def test_end_to_end_cli_ledger_and_stop_gate(tmp_path: Path) -> None:
    run_dir = _init_run(tmp_path, max_calls=10)
    _run_cli(tmp_path, "start-round", "--provers", "2")
    base = {"workspacePaths": [str(tmp_path)], "conversationId": "conv-4"}

    # Stop blocked before dual consensus
    out = _run_hook(
        "stop_gate.py", {**base, "terminationReason": "NO_TOOL_CALL", "executionNum": 1}
    )
    assert out["decision"] == "continue"
    assert "Dual Verification consensus" in out["reason"]

    # Safe stop on USER_CANCELED and executionNum > 2
    assert _run_hook(
        "stop_gate.py",
        {**base, "terminationReason": "USER_CANCELED", "executionNum": 1},
    ) == {"decision": "allow"}
    assert _run_hook(
        "stop_gate.py", {**base, "terminationReason": "NO_TOOL_CALL", "executionNum": 3}
    ) == {"decision": "allow"}

    # Lemma promotion requires PASS in verification file
    stmt = run_dir / "rounds" / "r01" / "lemma_cand_1.md"
    stmt.write_text("For all x > 0, x + 1/x >= 2.\n", encoding="utf-8")
    verif_fail = run_dir / "rounds" / "r01" / "lemma_verif_fail.md"
    verif_fail.write_text("VERDICT: FAIL\nMissing edge case.\n", encoding="utf-8")
    res_fail = _run_cli(
        tmp_path,
        "promote-lemma",
        "--id",
        "L1",
        "--title",
        "AM-GM",
        "--statement-file",
        str(stmt),
        "--verification-file",
        str(verif_fail),
        check=False,
    )
    assert res_fail.returncode != 0

    verif_pass = run_dir / "rounds" / "r01" / "lemma_verif_pass.md"
    verif_pass.write_text("VERDICT: PASS\nChecked.\n", encoding="utf-8")
    _run_cli(
        tmp_path,
        "promote-lemma",
        "--id",
        "L1",
        "--title",
        "AM-GM",
        "--statement-file",
        str(stmt),
        "--verification-file",
        str(verif_pass),
    )
    assert "### L1: AM-GM" in (run_dir / "ledger.md").read_text(encoding="utf-8")

    # Dead end recording
    ev = run_dir / "rounds" / "r01" / "counterexample.py"
    ev.write_text("assert 1 < 2\n", encoding="utf-8")
    _run_cli(
        tmp_path,
        "record-dead-end",
        "--id",
        "D1",
        "--title",
        "Constant < 2 impossible",
        "--summary",
        "Disproved at x=1",
        "--evidence-file",
        str(ev),
    )
    assert "### D1: Constant < 2 impossible" in (run_dir / "ledger.md").read_text(
        encoding="utf-8"
    )

    # Record attempt + individual PASS (still no dual consensus)
    _run_cli(
        tmp_path,
        "record-attempt",
        "--round",
        "1",
        "--prover",
        "p1",
        "--direction",
        "Upper bound",
        "--method",
        "Cauchy-Schwarz",
        "--status",
        "DRAFT",
        "--draft-path",
        "rounds/r01/draft_p1.md",
    )
    _run_cli(
        tmp_path,
        "record-verdict",
        "--round",
        "1",
        "--kind",
        "individual",
        "--prover",
        "p1",
        "--verdict",
        "PASS",
        "--summary",
        "All steps valid",
        "--file",
        "rounds/r01/verdict_ind_p1.json",
    )
    out = _run_hook(
        "stop_gate.py", {**base, "terminationReason": "NO_TOOL_CALL", "executionNum": 1}
    )
    assert out["decision"] == "continue"
    assert "Dual Verification consensus" in out["reason"]

    # Record cross PASS -> now Stop gate asks for Final Audit
    _run_cli(
        tmp_path,
        "record-verdict",
        "--round",
        "1",
        "--kind",
        "cross",
        "--prover",
        "p1",
        "--verdict",
        "PASS",
        "--summary",
        "No shared blind spots",
        "--file",
        "rounds/r01/verdict_cross.json",
    )
    out = _run_hook(
        "stop_gate.py", {**base, "terminationReason": "NO_TOOL_CALL", "executionNum": 1}
    )
    assert out["decision"] == "continue"
    assert "Final Manuscript Audit" in out["reason"]

    # Close rejected before final audit
    res_early_close = _run_cli(tmp_path, "close", "--status", "done", check=False)
    assert res_early_close.returncode != 0

    # Record final audit PASS -> Stop gate reminds to close -> close deactivates hooks
    _run_cli(
        tmp_path,
        "record-audit",
        "--verdict",
        "PASS",
        "--manuscript",
        "final/manuscript.md",
        "--audit-file",
        "final/audit.json",
    )
    out = _run_hook(
        "stop_gate.py", {**base, "terminationReason": "NO_TOOL_CALL", "executionNum": 1}
    )
    assert out["decision"] == "continue"
    assert "close --status done" in out["reason"]

    _run_cli(tmp_path, "close", "--status", "done")
    assert _run_hook(
        "stop_gate.py", {**base, "terminationReason": "NO_TOOL_CALL", "executionNum": 1}
    ) == {"decision": "allow"}


def test_codex_and_claude_adapters_and_schemas() -> None:
    codex_hooks = json.loads(
        (REPO_ROOT / ".codex" / "hooks.json").read_text(encoding="utf-8")
    )
    assert "hooks" in codex_hooks
    for ev in (
        "SessionStart",
        "UserPromptSubmit",
        "PreToolUse",
        "PostToolUse",
        "Stop",
    ):
        assert ev in codex_hooks["hooks"]

    claude_settings = json.loads(
        (REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8")
    )
    assert "hooks" in claude_settings
    for ev in (
        "SessionStart",
        "UserPromptSubmit",
        "PreToolUse",
        "PostToolUse",
        "Stop",
    ):
        assert ev in claude_settings["hooks"]

    roles = (
        "poganka-prover",
        "poganka-verifier",
        "poganka-curator",
        "poganka-consolidator",
    )
    for role in roles:
        assert (REPO_ROOT / ".codex" / "agents" / role / "config.toml").is_file()
        assert (REPO_ROOT / ".codex" / "agents" / role / "AGENTS.md").is_file()
        assert (REPO_ROOT / ".claude" / "agents" / f"{role}.md").is_file()
        assert (REPO_ROOT / ".claude" / "skills" / role / "SKILL.md").is_file()
    assert (REPO_ROOT / ".claude" / "skills" / "poganka" / "SKILL.md").is_file()


@pytest.mark.parametrize("runtime", ["codex", "claude"])
def test_standard_hook_runtime_contracts(tmp_path: Path, runtime: str) -> None:
    def run_rt(script_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        proc = subprocess.run(
            [sys.executable, str(HOOKS_DIR / script_name), "--runtime", runtime],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=True,
            cwd=str(REPO_ROOT),
        )
        assert proc.stderr == ""
        return json.loads(proc.stdout.strip())

    base = {"cwd": str(tmp_path), "session_id": f"sess-{runtime}"}

    # Inert mode returns empty JSON {} for all hooks
    assert run_rt("session_start.py", {**base, "hook_event_name": "SessionStart"}) == {}
    assert (
        run_rt("pre_invocation.py", {**base, "hook_event_name": "UserPromptSubmit"})
        == {}
    )
    assert (
        run_rt(
            "pre_tool_use.py",
            {
                **base,
                "hook_event_name": "PreToolUse",
                "tool_name": "Agent",
                "tool_input": {
                    "subagent_type": "poganka-prover",
                    "prompt": "x" * 5000,
                },
            },
        )
        == {}
    )
    assert run_rt("stop_gate.py", {**base, "hook_event_name": "Stop"}) == {}

    # Active run checks
    run_dir = _init_run(tmp_path, max_calls=2, max_prompt_chars=180)
    _run_cli(tmp_path, "start-round", "--provers", "2")

    ss = run_rt("session_start.py", {**base, "hook_event_name": "SessionStart"})
    assert "test-run" in ss["hookSpecificOutput"]["additionalContext"]

    ups = run_rt("pre_invocation.py", {**base, "hook_event_name": "UserPromptSubmit"})
    assert ups["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"

    # Oversized prompt denied via hookSpecificOutput.permissionDecision
    denied = run_rt(
        "pre_tool_use.py",
        {
            **base,
            "hook_event_name": "PreToolUse",
            "tool_name": "Agent",
            "tool_input": {"subagent_type": "poganka-curator", "prompt": "A" * 220},
        },
    )
    assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert "token-guard" in denied["hookSpecificOutput"]["permissionDecisionReason"]

    # apply_patch ledger-guard (Codex) & Write ledger-guard (Claude)
    patch_denied = run_rt(
        "pre_tool_use.py",
        {
            **base,
            "hook_event_name": "PreToolUse",
            "tool_name": "apply_patch",
            "tool_input": {
                "patch": (
                    f"*** Begin Patch\n"
                    f"*** Update File: poganka_runs/{run_dir.name}/ledger.md\n"
                )
            },
        },
    )
    assert patch_denied["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert (
        "ledger-guard" in patch_denied["hookSpecificOutput"]["permissionDecisionReason"]
    )

    write_denied = run_rt(
        "pre_tool_use.py",
        {
            **base,
            "hook_event_name": "PreToolUse",
            "tool_name": "Write",
            "tool_input": {"file_path": str(run_dir / "ledger.md")},
        },
    )
    assert write_denied["hookSpecificOutput"]["permissionDecision"] == "deny"

    # PostToolUse tracks Agent calls
    assert (
        run_rt(
            "post_tool_use.py",
            {
                **base,
                "hook_event_name": "PostToolUse",
                "tool_name": "Agent",
                "tool_input": {"subagent_type": "poganka-curator", "prompt": "brief"},
            },
        )
        == {}
    )
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert state["budget"]["used_calls"] == 1

    # Stop gate blocks with top-level {"decision": "block", "reason": ...}
    stop_blk = run_rt(
        "stop_gate.py",
        {**base, "hook_event_name": "Stop", "stop_hook_active": False},
    )
    assert stop_blk["decision"] == "block"
    assert "Dual Verification consensus" in stop_blk["reason"]

    # stop_hook_active=True allows clean exit (loop protection)
    assert (
        run_rt(
            "stop_gate.py",
            {**base, "hook_event_name": "Stop", "stop_hook_active": True},
        )
        == {}
    )


def test_concurrent_multi_runtime_isolation(tmp_path: Path) -> None:
    """Codex and Antigravity can run concurrently in the same workspace."""
    problem_file = tmp_path / "problem_input.md"
    problem_file.write_text("# Problem\nConcurrent test.\n", encoding="utf-8")

    # Start a Codex run (legacy .active_run + metrics runtime=codex)
    _run_cli(
        tmp_path,
        "init",
        "--problem-file",
        str(problem_file),
        "--run-id",
        "codex-run",
    )
    subprocess.run(
        [sys.executable, str(HOOKS_DIR / "post_tool_use.py"), "--runtime", "codex"],
        input=json.dumps(
            {
                "cwd": str(tmp_path),
                "hook_event_name": "PostToolUse",
                "tool_name": "Agent",
                "tool_input": {"subagent_type": "poganka-curator", "prompt": "hi"},
            }
        ),
        text=True,
        capture_output=True,
        check=True,
    )

    # Antigravity hooks should NOT see Codex's run
    agy_base = {"workspacePaths": [str(tmp_path)], "conversationId": "agy-1"}
    assert _run_hook("session_start.py", agy_base) == {}
    assert _run_hook(
        "stop_gate.py",
        {**agy_base, "terminationReason": "NO_TOOL_CALL", "executionNum": 1},
    ) == {"decision": "allow"}

    # Start a concurrent Antigravity run using --runtime antigravity
    _run_cli(
        tmp_path,
        "--runtime",
        "antigravity",
        "init",
        "--problem-file",
        str(problem_file),
        "--run-id",
        "agy-run",
    )

    # Antigravity sees agy-run; Codex still sees codex-run
    ss_agy = _run_hook("session_start.py", agy_base)
    assert "agy-run" in ss_agy["injectSteps"][0]["systemMessage"]["systemMessage"]

    proc_codex = subprocess.run(
        [sys.executable, str(HOOKS_DIR / "session_start.py"), "--runtime", "codex"],
        input=json.dumps({"cwd": str(tmp_path), "hook_event_name": "SessionStart"}),
        text=True,
        capture_output=True,
        check=True,
    )
    ss_codex = json.loads(proc_codex.stdout.strip())
    assert "codex-run" in ss_codex["hookSpecificOutput"]["additionalContext"]

    # Closing agy-run leaves codex-run active
    _run_cli(tmp_path, "--runtime", "antigravity", "close", "--status", "aborted")
    assert _run_hook("session_start.py", agy_base) == {}
    proc_codex2 = subprocess.run(
        [sys.executable, str(HOOKS_DIR / "session_start.py"), "--runtime", "codex"],
        input=json.dumps({"cwd": str(tmp_path), "hook_event_name": "SessionStart"}),
        text=True,
        capture_output=True,
        check=True,
    )
    assert (
        "codex-run"
        in json.loads(proc_codex2.stdout.strip())["hookSpecificOutput"][
            "additionalContext"
        ]
    )


def test_lean_translate_mode_and_gates(tmp_path: Path) -> None:
    proof_file = tmp_path / "informal_proof.md"
    proof_file.write_text(
        "# Theorem\nFor all n : Nat, n + 0 = n.\n## Proof\nBy definition of addition.\n",
        encoding="utf-8",
    )

    res = _run_cli(
        tmp_path,
        "init",
        "--mode",
        "lean_translate",
        "--proof-file",
        str(proof_file),
        "--run-id",
        "translate-run",
    )
    info = json.loads(res.stdout)
    run_dir = Path(info["run_dir"])
    assert info["mode"] == "lean_translate"
    assert (run_dir / "source_proof.md").is_file()
    assert (run_dir / "problem.md").is_file()
    assert "GAP_FOUND_IN_SOURCE" in (run_dir / "problem.md").read_text(encoding="utf-8")

    _run_cli(tmp_path, "start-round", "--provers", "1")

    # PASS verdict without --lean-report MUST fail in lean_translate mode
    bad_v = _run_cli(
        tmp_path,
        "record-verdict",
        "--round",
        "1",
        "--kind",
        "individual",
        "--prover",
        "p1",
        "--verdict",
        "PASS",
        "--summary",
        "Looks ok",
        "--file",
        str(run_dir / "rounds/r01/verdict_ind_p1.json"),
        check=False,
    )
    assert bad_v.returncode != 0

    # Valid Lean report unlocks verdict & audit
    lean_report = run_dir / "rounds/r01/lean_p1.json"
    lean_report.write_text(
        json.dumps({"verdict": "PASS", "sorry_count": 0, "static_violations": []}),
        encoding="utf-8",
    )
    _run_cli(
        tmp_path,
        "record-verdict",
        "--round",
        "1",
        "--kind",
        "individual",
        "--prover",
        "p1",
        "--verdict",
        "PASS",
        "--summary",
        "Clean Lean translation",
        "--file",
        str(run_dir / "rounds/r01/verdict_ind_p1.json"),
        "--lean-report",
        str(lean_report),
    )
    _run_cli(
        tmp_path,
        "record-verdict",
        "--round",
        "1",
        "--kind",
        "cross",
        "--prover",
        "p1",
        "--verdict",
        "PASS",
        "--summary",
        "Cross verified",
        "--file",
        str(run_dir / "rounds/r01/verdict_cross.json"),
        "--lean-report",
        str(lean_report),
    )

    # Final audit PASS without --lean-report MUST fail
    bad_aud = _run_cli(
        tmp_path,
        "record-audit",
        "--verdict",
        "PASS",
        "--manuscript",
        str(run_dir / "final/fidelity_report.md"),
        "--audit-file",
        str(run_dir / "final/audit.json"),
        check=False,
    )
    assert bad_aud.returncode != 0

    _run_cli(
        tmp_path,
        "record-audit",
        "--verdict",
        "PASS",
        "--manuscript",
        str(run_dir / "final/fidelity_report.md"),
        "--audit-file",
        str(run_dir / "final/audit.json"),
        "--lean-file",
        str(run_dir / "final/Proof.lean"),
        "--lean-report",
        str(lean_report),
    )
    _run_cli(tmp_path, "close", "--status", "done")


def test_explore_mode_hypotheses_and_close(tmp_path: Path) -> None:
    res = _run_cli(
        tmp_path,
        "init",
        "--mode",
        "explore",
        "--topic",
        "Investigate conditioning of anisotropic WLS operator under small bandwidth",
        "--run-id",
        "explore-run",
    )
    info = json.loads(res.stdout)
    run_dir = Path(info["run_dir"])
    assert info["mode"] == "explore"
    assert (run_dir / "exploration_brief.md").is_file()
    assert (run_dir / "hypotheses.md").is_file()
    assert (run_dir / "problem.md").is_file()

    # Record & promote a hypothesis
    _run_cli(
        tmp_path,
        "record-hypothesis",
        "--id",
        "H1",
        "--statement",
        "Condition number scales as O(h^{-2}) when weights concentrate on 2 points.",
        "--status",
        "SHARPENED",
        "--evidence",
        "rounds/r01/scripts/probe_p1.py",
        "--notes",
        "Verified numerically for d in {2,5,10}; ready for formal bound.",
    )
    hyp_md = (run_dir / "hypotheses.md").read_text(encoding="utf-8")
    assert "H1 [SHARPENED]" in hyp_md

    promoted_path = tmp_path / "promoted_h1_problem.md"
    _run_cli(
        tmp_path,
        "promote-hypothesis",
        "--id",
        "H1",
        "--out",
        str(promoted_path),
    )
    assert promoted_path.is_file()
    assert "Condition number scales as O(h^{-2})" in promoted_path.read_text(
        encoding="utf-8"
    )
    assert "H1 [PROMOTED]" in (run_dir / "hypotheses.md").read_text(encoding="utf-8")

    # Stop gate blocks before final audit
    stop_payload = {
        "workspacePaths": [str(tmp_path)],
        "terminationReason": "NORMAL",
        "executionNum": 1,
    }
    res_stop1 = _run_hook("stop_gate.py", stop_payload)
    assert res_stop1["decision"] == "continue"
    assert "explore" in res_stop1["reason"]

    # Recording final audit allows closing as done WITHOUT dual_consensus
    _run_cli(
        tmp_path,
        "record-audit",
        "--verdict",
        "PASS",
        "--manuscript",
        str(run_dir / "final/research_report.md"),
        "--audit-file",
        str(run_dir / "final/audit.json"),
    )
    _run_cli(tmp_path, "close", "--status", "done")


def test_universal_skills_and_always_on_rules_exist() -> None:
    expected_skills = (
        "poganka",
        "poganka-prover",
        "poganka-verifier",
        "poganka-curator",
        "poganka-consolidator",
        "agent-rigor",
        "workspace-hygiene",
    )
    for root in (REPO_ROOT / ".agents" / "skills", REPO_ROOT / ".claude" / "skills"):
        for skill in expected_skills:
            skill_md = root / skill / "SKILL.md"
            assert skill_md.is_file(), f"Missing skill: {skill_md}"
            text = skill_md.read_text(encoding="utf-8")
            assert f"name: {skill}" in text
            assert "description:" in text

    for rule_file in (
        REPO_ROOT / "AGENTS.md",
        REPO_ROOT / "CLAUDE.md",
        REPO_ROOT / ".agents" / "rules" / "poganka-core.md",
    ):
        assert rule_file.is_file(), f"Missing rule file: {rule_file}"
        text = rule_file.read_text(encoding="utf-8")
        assert "No Claim Inflation" in text
        assert "experiments/" in text
        assert "Git History Hygiene" in text
