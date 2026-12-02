"""Writes a small score file for one finished run (no task content)."""
import glob, json, sys
out, task = sys.argv[1], sys.argv[2]
r = {"task": task, "score": None}
for p in glob.glob(f"{out}/**/grade.json", recursive=True):
  g = json.load(open(p))
  r["score"] = g.get("score")
  r["failed"] = [[x.get("index"), x.get("weight")] for x in g.get("grades", []) if not x.get("passed")]
for p in glob.glob(f"{out}/**/trajectory.json", recursive=True):
  m = json.load(open(p)).get("final_metrics", {})
  r.update(prompt_tokens=m.get("total_prompt_tokens"), completion_tokens=m.get("total_completion_tokens"), steps=m.get("total_steps"))
  break
json.dump(r, open(f"{task}.json", "w"), indent=1)
print(json.dumps(r))
