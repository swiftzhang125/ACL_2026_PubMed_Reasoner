import os, json, logging
from pathlib import Path
from pubmed_reasoner import PubMedReasoner

from datetime import datetime, timezone

if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit("Set OPENAI_API_KEY in the environment before running.")
output = Path(__file__).parent / "local_runs"
output.mkdir(exist_ok=True)
output = output / datetime.now(timezone.utc).strftime("ranked_%Y%m%dT%H%M%S%fZ.json")
print(f"Saving trace to {output}")
logging.basicConfig(level=logging.INFO)
agent = PubMedReasoner()
question = "Does caffeine reduce sleep duration?"
report = {"question": question, "events": []}

def record(stage, value):
    report["events"].append({stage: value})
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False))

def trace(obj, name):
    original = getattr(obj, name)
    def traced(*args, **kwargs):
        result = original(*args, **kwargs)
        if isinstance(result, list):
            data = [{"pmid": a.pmid, "title": a.title, "pmcid": a.pmcid} for a in result]
            if name == "search_and_fetch":
                data = {"query": args[0], "articles": data}
        elif name == "_extract_evidence":
            data = {"pmid": args[1].pmid, "result": result}
        else:
            data = result
        record(name, data)
        return result
    setattr(obj, name, traced)

trace(agent.pubmed, "search_and_fetch")
for stage in ("_generate_initial_query", "_self_critic_refine", "_coarse_filter", "_extract_evidence", "_check_sufficiency"):
    trace(agent, stage)
try:
    record("final", agent.run(question))
except Exception as error:
    import traceback
    traceback.print_tb(error.__traceback__)
    print(type(error).__name__, getattr(error, "code", ""), getattr(error, "status_code", ""))
    raise SystemExit(1)
