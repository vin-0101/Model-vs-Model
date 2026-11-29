"""Plain-assert tests. Run: python tests.py"""
import os
import tempfile
from pathlib import Path

import debate
import ui

T = [  # a tiny hand-made transcript: PRO r1, CON r1, PRO r2, then a judge entry
    {"speaker": "PRO", "round": 1, "stage": "Opening", "text": "p1"},
    {"speaker": "CON", "round": 1, "stage": "Opening", "text": "c1"},
    {"speaker": "PRO", "round": 2, "stage": "Closing", "text": "p2"},
    {"speaker": "JUDGE", "round": 2, "stage": "Verdict", "text": "j"},
]


def test_render_roles():
    pro = debate.render(T, "PRO")
    con = debate.render(T, "CON")
    assert [m["role"] for m in pro] == ["assistant", "user", "assistant"], pro
    assert [m["role"] for m in con] == ["user", "assistant", "user"], con
    assert pro[0]["content"] == "p1" and "c1" in pro[1]["content"]  # own words verbatim, opponent's labeled
    assert con[1]["content"] == "c1" and "p1" in con[0]["content"]
    assert all("j" != m["content"] for m in pro + con)  # judge never leaks into debater prompts


def test_turn_count_and_order():
    calls = []

    def fake_ask(system, messages, max_tokens, model=None):
        calls.append((system, model))
        return f"reply {len(calls)}"

    models = {"PRO": "model-a", "CON": "model-b", "JUDGE": "model-j"}
    t = debate.debate("Topic?", "A", "B", 3, ask=fake_ask, show=lambda *_: None, models=models)
    assert len(calls) == 3 * 2 + 1, len(calls)
    assert [x["speaker"] for x in t] == ["PRO", "CON"] * 3 + ["JUDGE"]
    assert [x["stage"] for x in t[::2]] == ["Opening", "Rebuttal", "Closing", "Verdict"]
    assert calls[-1][0].startswith("You are the JUDGE")
    assert [m for _, m in calls] == ["model-a", "model-b"] * 3 + ["model-j"]  # each agent got its own model


def test_transcript_file_written():
    with tempfile.TemporaryDirectory() as d:
        path = debate.save("Topic?", "A", "B", T, out_dir=d)
        assert path.exists() and path.parent == Path(d)
        body = path.read_text(encoding="utf-8")
        assert "# Debate: Topic?" in body and "## Judge verdict" in body and "p2" in body


def test_mock_pipeline_end_to_end():
    debate.MOCK = True
    try:
        t = debate.debate("Topic?", "A", "B", 2, show=lambda *_: None)  # uses the real llm() in mock mode
    finally:
        debate.MOCK = False
    assert len(t) == 5 and t[-1]["text"].startswith("[MOCK JUDGE]")
    assert 'Responding to: "Opponent (PRO' in t[1]["text"]  # CON actually saw PRO's opening


def test_missing_env_raises_clean_error():
    saved = {k: os.environ.pop(k, None) for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")}
    try:
        debate.llm("sys", [{"role": "user", "content": "hi"}], 10)
        assert False, "expected LLMError"
    except debate.LLMError as e:
        assert "missing env vars" in str(e)
    finally:
        os.environ.update({k: v for k, v in saved.items() if v})


def test_ui_verdict_parsing():
    assert debate.parse_winner("Winner: CON (dog)") == "CON"
    assert debate.parse_winner("**Winner:** PRO") == "PRO"
    assert debate.parse_winner("I declare that the PRO wins this debate.") == "PRO"
    assert debate.parse_winner("Winner: <PRO or CON>") is None  # judge echoed the template
    assert debate.parse_winner("Both sides were good.") is None
    good = "PRO: evidence <4>, logic <4>, rebuttal <4>\nCON: evidence <3>, logic 3.5, rebuttal 3/5"
    assert debate.parse_scores(good) == {"PRO": [4, 4, 4], "CON": [3, 3.5, 3]}
    for fake in ("X", "10", "5.5"):
        assert debate.parse_scores(good.replace("<4>", fake)) is None, fake
    assert debate.parse_scores("PRO: evidence 4, logic 4, rebuttal 4") is None  # CON missing


def test_ui_events_and_config():
    base = {"topic": "T?", "pro": "A", "con": "B", "rounds": 2, "demo": True}
    events = []
    ui.run(ui.read_config(base), events.append)
    assert [e["type"] for e in events] == ["thinking", "turn"] * 5 + ["done"]
    assert [e["speaker"] for e in events if e["type"] == "turn"] == ["PRO", "CON"] * 2 + ["JUDGE"]
    assert events[-1]["winner"] == "PRO" and events[-1]["file"] is None  # demo saves nothing
    for bad in ({"rounds": 99}, {"rounds": True}, {"topic": " "}, {"demo": False}):
        try:
            ui.read_config({**base, **bad})
        except ValueError:
            continue
        assert False, f"accepted {bad}"


def verdict(pro, con, winner):
    row = "{}: evidence {}, logic {}, rebuttal {}"
    return f"{row.format('PRO', *pro)}\n{row.format('CON', *con)}\nWinner: {winner}"


def test_score_note():
    real = verdict(("<4>", "<3>", "<4>"), ("<4>", "<4>", "<4>"), "PRO")  # from the 2026-11-29 debate
    assert debate.score_note(real) == "The judge's scores favour the other side (CON 12, PRO 11)."
    assert "PRO 12" in debate.score_note(verdict((4, 4, 4), (3, 3, 3), "CON"))
    assert debate.score_note(verdict((4, 4, 4), (3, 3, 3), "PRO")) is None  # agrees
    assert debate.score_note(verdict((3, 3, 3), (3, 3, 3), "PRO")) is None  # a tie contradicts nothing
    assert debate.score_note("Winner: PRO") is None  # no readable scores


def test_chinese_retry():
    original = debate.call_model

    def run(replies, system="sys"):
        calls, left = [], list(replies)

        def fake(system, messages, max_tokens, model=None):
            calls.append((messages, model))
            return left.pop(0)
        debate.call_model = fake
        try:
            return debate.llm(system, [{"role": "user", "content": "go"}], 10, "m"), calls
        finally:
            debate.call_model = original

    zh = "cats 狗"
    assert run(["fine, café — ok"])[0].startswith("fine")  # accents and dashes don't trigger it
    text, calls = run([zh, "clean"])
    assert text == "clean" and len(calls) == 2
    assert calls[1][1] == "m" and "English" in calls[1][0][-1]["content"]  # same model, with a reminder
    text, calls = run([zh, zh])
    assert text == zh and len(calls) == 2 and debate.language_note(text)  # gives up after one, flagged
    assert len(run([zh], system="topic 猫")[1]) == 1  # Chinese question: leave it alone


def side_check_run(answers):
    """One debater turn plus a scripted checker. Returns (text, notes, number of drafts)."""
    drafts, left = [], list(answers)

    def ask(system, messages, max_tokens, model=None):
        if system == debate.CHECK_SYSTEM:
            assert model == "chk"
            reply = left.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return f"Because.\nANSWER: {reply}"
        drafts.append(messages)
        return f"draft {len(drafts)}"
    text, notes = debate.take_turn(ask, "sys", [], "T?", "Men", "Women", {"CHECK": "chk"}, "PRO", lambda kind: None)
    assert not left, "unused checker answers"
    return text, notes, len(drafts)


def test_wrong_side_check():
    assert side_check_run(["Men"]) == ("draft 1", [], 1)  # right side: one check is enough
    assert side_check_run(["Women", "Men"]) == ("draft 1", [], 1)  # answers disagree: doubt passes the turn
    text, notes, n = side_check_run(["Women", "Women", "Men"])
    assert (text, n) == ("draft 2", 2) and notes[0].startswith("Retried")
    text, notes, n = side_check_run(["Women"] * 4)
    assert (text, n) == ("draft 2", 2) and notes[0].startswith("Wrong side")  # kept after one retry, but flagged
    assert side_check_run(["?"])[1] == []  # unreadable answer is doubt, not guilt
    text, notes, n = side_check_run([debate.LLMError("boom")])
    assert text == "draft 1" and notes == ["Side not fully checked: boom"]
    for reply, want in (("ANSWER: Men", "Men"), ("ANSWER:\n**women**.", "Women"), ("Women", None), ("ANSWER: both Men and Women", None)):
        assert debate.parse_side(reply, "Men", "Women") == want, reply
    assert debate.parse_side("ANSWER: Illegal", "Legal", "Illegal") == "Illegal"
    assert debate.parse_side("ANSWER: do not ban", "ban", "do not ban") == "do not ban"
    assert debate.parse_side("ANSWER: ban, or do not ban", "ban", "do not ban") is None
    assert debate.parse_side("ANSWER: C++", "C++", "C") == "C++"


def test_rejected_draft_is_never_seen():
    seen, checks = [], iter(["B1", "B1", "A1", "B1", "A1", "B1"])

    def ask(system, messages, max_tokens, model=None):
        if system == debate.CHECK_SYSTEM:
            return f"ANSWER: {next(checks)}"
        seen.append(str(messages))
        return f"speech-{len(seen)}."
    t = debate.debate("T?", "A1", "B1", 2, ask=ask, show=lambda *_: None, models={"CHECK": "chk"})
    assert [x["speaker"] for x in t] == ["PRO", "CON"] * 2 + ["JUDGE"]  # turn order unchanged by the retry
    assert t[0]["text"] == "speech-2." and not any("speech-1." in s for s in seen)
    assert not any("Retried" in s for s in seen)  # notes never reach a model either


def test_notes_reach_transcript_and_ui():
    bad = verdict((4, 3, 4), (4, 4, 4), "PRO")
    original, events = debate.mock_reply, []
    debate.mock_reply = lambda system, messages: bad if "JUDGE" in system else "猫"
    try:
        ui.run(ui.read_config({"topic": "T?", "pro": "A", "con": "B", "rounds": 1, "demo": True}), events.append)
    finally:
        debate.mock_reply = original
    assert "Language slip" in events[1]["notes"][0] and "favour" in events[-1]["note"]
    with tempfile.TemporaryDirectory() as d:
        body = debate.save("T?", "A", "B", [e for e in events if e["type"] == "turn"], out_dir=d).read_text(encoding="utf-8")
    assert "Language slip" in body and "favour the other side" in body


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print(f"PASS {f.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
