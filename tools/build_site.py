"""Build the GilaBola site: index.html from the template, data.json from the model's predictions.json."""
import json, sys
pred = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/preview/predictions.json"
t = open("tools/template.html").read().replace("{{CSS}}", open("tools/base.css").read()).replace("{{TEAM}}", open("tools/team.js").read())
open("index.html", "w").write(t)
d = json.load(open(pred))
built = next((m["value"] for m in d.get("meta", []) if m.get("label") == "Built"), None)
json.dump({"built": built, "rows": d["rows"]}, open("data.json", "w"), ensure_ascii=False, separators=(",", ":"))
print("index.html", len(t), "bytes; data.json", len(d["rows"]), "matches; built", built)
