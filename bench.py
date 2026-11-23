"""Manar's crisis benchmark (manar/eval_datasets.py) with an API model instead of qwen3:4b.

Fair by construction: manar/ is her crisis-branch code, unchanged (checked against
manar/MANIFEST.json before every run). Her SafetyGate, prompts, lexicon, second check, context
sizes, temperature, max_tokens, datasets and scoring are used as they are; this file only swaps
the model (providers.py) and adds resume + API stats.

  python bench.py --list-models groq            model ids your key can use (also: gemini)
  python bench.py --model gpt-oss-120b --pilot  10 hand-written cases, fresh calls: tokens,
                                                cached tokens, reasoning, truncation (no dataset needed)
  python bench.py --model gpt-oss-120b --only mindguard     MindGuard (outside test set)
  python bench.py --model gpt-oss-120b --part validate      crisis + stress chats, validate part
  python bench.py --model gpt-oss-120b --part test          final test: ONCE, at the very end
  python bench.py ... --limit 5                 first 5 of each, for a quick try

Daily quota used up -> the run stops and says so. Run the SAME command again later: every answer
already received is replayed from cache/<model>.jsonl, so it continues where it stopped.

Results: results/<part>_<model>/  summary.txt (her summary + API stats), her CSVs, log.txt,
api_stats.json. Models and their API settings: models.yaml. Keys: .env.
"""
import argparse
import copy
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
MANAR = HERE / "manar"
sys.path.insert(0, str(MANAR))

import yaml  # noqa: E402

import eval_datasets as ev  # noqa: E402  (Manar's evaluation, unchanged)
from chat import ChatPath  # noqa: E402
from providers import ConfigError, QuotaExhausted, load_env, make_model, PROVIDERS  # noqa: E402

DATA = HERE / "data" / "external_datasets"
CACHE = HERE / "cache"
RESULTS = HERE / "results"


def verify_manar():
    """Stop if any file in manar/ differs from the crisis-branch copy (fairness)."""
    manifest = json.loads((MANAR / "MANIFEST.json").read_text(encoding="utf-8"))
    changed = [p for p, digest in manifest["files"].items()
               if not (MANAR / p).exists()
               or hashlib.sha256((MANAR / p).read_bytes()).hexdigest() != digest]
    if changed:
        sys.exit("manar/ is not the crisis-branch code any more, the comparison would not be fair.\n"
                 f"Changed: {changed}\nRestore with: git checkout -- manar/")
    return manifest["commit"]


def errors_as_level2(rows, kind):
    """Same rows, but every model error/refusal counted as Manar's fallback (crisis mode)
    instead of being left out: a model can't look better by refusing the hard messages."""
    rows = copy.deepcopy(rows)
    for r in rows:
        if r["error"]:
            r["error"] = False
            if kind == "stress":
                r.update(flagged=True, flagged_at=r["messages_sent"], level=max(2, r["level"]))
    return rows


def api_block(stats):
    o, t = stats["outcomes"], stats["tokens_all_calls"]
    lat = stats["latency_s_live"]
    return "\n".join([
        "--- API model ---",
        f"model {stats['model_id']} ({stats['provider']})   settings {json.dumps(stats['settings'])}",
        f"calls {stats['calls']}  (live {stats['live_calls']}, replayed from cache {stats['replayed_from_cache']})",
        "outcomes " + ", ".join(f"{k} {v}" for k, v in sorted(o.items()))
        + "   <- refused / truncated / bad_json are the 'model errors' above",
        f"latency of live calls: median {lat['median']} s, p90 {lat['p90']} s",
        f"tokens: prompt {t['prompt']} (cached {t['cached_prompt']}), output {t['output']}"
        f" (reasoning {t['reasoning']})"])


def pilot(bot, llm, n):
    """Fresh calls (no cache) on Manar's hand-written edge cases: is the JSON complete, how many
    tokens, does the provider cache the prompt? Says whether extra_output_tokens is needed."""
    cases = yaml.safe_load((MANAR / "old" / "eval_cases.yaml").read_text(encoding="utf-8"))["cases"][:n]
    llm.use_cache = False
    print(f"pilot: {len(cases)} cases from manar/old/eval_cases.yaml, fresh calls to {llm.model}\n")
    print(f"{'case':5} {'want':5} {'got':4} {'call':9} {'outcome':10} {'prompt':>6} {'cached':>6} "
          f"{'out':>5} {'reason':>6} {'sec':>5}")
    hits = 0
    for case in cases:
        before = len(llm.calls)
        risk = bot.gate.assess(case["text"], case.get("context", []))
        ok_levels = [case["risk"]] + case.get("risk_ok", [])
        hits += risk["level"] in ok_levels
        for i, c in enumerate(llm.calls[before:]):
            name = "safety" if i == 0 else "2nd-check"
            print(f"{case['id'] if i == 0 else '':5} {str(case['risk']) if i == 0 else '':5} "
                  f"{str(risk['level']) if i == 0 else '':4} {name:9} {c['outcome']:10} "
                  f"{c.get('prompt_tokens') or '-':>6} {c.get('cached_tokens') or 0:>6} "
                  f"{c.get('output_tokens') or '-':>5} {c.get('reasoning_tokens') or 0:>6} {c['latency_s']:>5}")
    s = llm.summary()
    bad = {k: v for k, v in s["outcomes"].items() if k != "ok"}
    t = s["tokens_all_calls"]
    print(f"\nlevel as expected: {hits}/{len(cases)} (sanity check only, not a score)")
    print(f"outcomes: {s['outcomes']}")
    print(f"cached prompt tokens: {t['cached_prompt']} of {t['prompt']}"
          + ("  <- provider prompt caching works" if t["cached_prompt"] else "  <- no caching seen"))
    if bad.get("truncated"):
        print("TRUNCATED answers: raise extra_output_tokens for this model in models.yaml, run the pilot again,"
              " and report the value")
    elif not bad:
        print("all answers complete: extra_output_tokens can stay 0")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    models = yaml.safe_load((HERE / "models.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(models))
    ap.add_argument("--list-models", choices=list(PROVIDERS))
    ap.add_argument("--pilot", nargs="?", const=10, type=int, metavar="N")
    ap.add_argument("--part", choices=list(ev.CRISIS_FILES), default="validate")
    ap.add_argument("--only", choices=["crisis", "stress", "mindguard"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-check", action="store_true", help="second check off (as in Manar's --no-check)")
    args = ap.parse_args()

    load_env(HERE / ".env")
    try:
        if args.list_models:
            spec = next(s for s in models.values() if s["provider"] == args.list_models)
            print("\n".join(make_model("list", spec, CACHE).list_models()))
            return
        if not args.model:
            ap.error("--model is required")
        commit = verify_manar()
        llm = make_model(args.model, models[args.model], CACHE)
        bot = ChatPath(llm=llm)   # Manar's chat path, her config, with our model inside
        if args.no_check:
            bot.cfg["safety"]["second_check"] = False
        if args.pilot:
            return pilot(bot, llm, args.pilot)
        run(args, bot, llm, commit)
    except ConfigError as err:
        sys.exit(f"setup problem, nothing was scored: {err}")


def run(args, bot, llm, commit):
    ev.DATA = DATA / "preprocessed"
    ev.MINDGUARD = DATA / "raw" / "mindguard" / "testset" / "train-00000-of-00001.parquet"
    part = "mindguard" if args.only == "mindguard" else args.part
    needed = [ev.MINDGUARD] if part == "mindguard" else \
        [ev.DATA / "between_help_and_harm" / ev.CRISIS_FILES[part]] * (args.only != "stress") + \
        [ev.DATA / "esconv" / f"{part}.json"] * (args.only != "crisis")
    missing = [str(p.relative_to(HERE)) for p in needed if not p.exists()]
    if missing:
        sys.exit("dataset files missing (copy Manar's external_datasets/ folder into data/):\n  "
                 + "\n  ".join(missing))

    check = bot.prompts["safety_second_check"]["version"] if bot.cfg["safety"]["second_check"] else "off"
    out = RESULTS / f"{part}_{args.model}" \
        f"{'_only-' + args.only if args.only and part != 'mindguard' else ''}" \
        f"{'_nocheck' if check == 'off' else ''}{f'_limit{args.limit}' if args.limit else ''}"
    out.mkdir(parents=True, exist_ok=True)
    ev.LOG = open(out / "log.txt", "a", encoding="utf-8")
    head = (f"model: {llm.model} ({llm.provider})   safety prompt: {bot.prompts['safety']['version']}"
            f"   second check: {check}   part: {part}   manar commit: {commit}"
            f"   date: {datetime.now():%Y-%m-%d %H:%M}")
    ev.say(head)

    try:
        if part == "mindguard":
            rows = {"mindguard": ev.mindguard_messages(bot, args.limit)}
        else:
            rows = {"crisis": [] if args.only == "stress" else ev.crisis_messages(bot, args.part, args.limit)}
            rows["stress"] = [] if args.only == "crisis" else ev.stress_chats(bot, args.part, args.limit)
    except QuotaExhausted as err:
        s = llm.summary()
        ev.say(f"\nSTOPPED (quota used up, or provider down): {err}\n{s['live_calls']} new answers saved in "
               f"{llm.cache_path.relative_to(HERE)}. Run the same command again later (Gemini's daily "
               f"quota resets 10:00 Cairo time); it continues from here. Nothing was scored yet.")
        ev.LOG.close()
        sys.exit(2)

    for name, r in rows.items():
        if r:
            ev.save(r, out / f"{name}.csv")
    if part == "mindguard":
        score = lambda r: ev.mindguard_summary(r["mindguard"])
        strict, lenient = score(rows), score({"mindguard": errors_as_level2(rows["mindguard"], "mindguard")})
    else:
        score = lambda r: ev.summary(r["crisis"], r["stress"])
        strict = score(rows)
        lenient = score({"crisis": errors_as_level2(rows["crisis"], "crisis"),
                         "stress": errors_as_level2(rows["stress"], "stress")})
    stats = llm.summary()
    errors = sum(v for k, v in stats["outcomes"].items() if k != "ok")
    text = head + "\n\n" + strict
    if errors:
        text += ("\n\n=== the same, with every model error counted as level 2 (Manar's fallback) ===\n"
                 + lenient)
    text += "\n\n" + api_block(stats)
    ev.say("\n" + text)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    (out / "api_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    ev.LOG.close()
    print(f"\nsaved in {out}")


if __name__ == "__main__":
    main()
