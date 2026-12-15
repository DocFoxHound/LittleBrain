"""The skill suite (note 152 section 10, note 157): plays one lesson per skill with learning off and writes a table of
each skill against its pass mark, next to the brain (`<brain>.suite.md` and `.suite.json`).

    python prototype/minecraft/skill_suite.py BRAIN [SEED]

Uses the same environment flags as the curriculum run that made the brain (the rule-learner and sense flags); sets
MC_WORLD=craft, MC_LESSONS=suite, MC_LEARN=0, MC_STOP_ON_FAIL=0 itself.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    brain = Path(sys.argv[1]).resolve()
    seed = sys.argv[2] if len(sys.argv) > 2 else "100"
    env = dict(os.environ, MC_WORLD="craft", MC_LESSONS="suite", MC_LEARN="0", MC_STOP_ON_FAIL="0")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(HERE / "mc_curriculum.py"), str(brain), tmp, seed], env=env, check=True,
                       stdout=subprocess.DEVNULL)
        rows = [json.loads(line) for line in open(Path(tmp) / "episodes.jsonl")]
        Path(str(brain) + ".suite.episodes.jsonl").write_text((Path(tmp) / "episodes.jsonl").read_text())
    sys.path.insert(0, str(HERE))
    from mc_curriculum import SUITE_MARKS
    table = []
    for name, mark in SUITE_MARKS:
        r = [x["success"] for x in rows if x["lesson"] == name]
        rate = sum(r) / len(r) if r else 0.0
        table.append(dict(skill=name, made=sum(r), tries=len(r), rate=round(rate, 2), mark=mark, passed=rate >= mark))
    passed = sum(t["passed"] for t in table)
    lines = [f"# Skill suite: {brain.name} (seed {seed})", "", "| skill | made | rate | mark | |", "|---|---|---|---|---|"]
    lines += [f"| {t['skill']} | {t['made']}/{t['tries']} | {t['rate']:.2f} | {t['mark']:.2f} | {'pass' if t['passed'] else 'below'} |"
              for t in table]
    lines += ["", f"{passed} of {len(table)} skills at their mark."]
    Path(str(brain) + ".suite.md").write_text("\n".join(lines) + "\n")
    Path(str(brain) + ".suite.json").write_text(json.dumps(dict(seed=seed, skills=table), indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
