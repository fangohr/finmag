"""Split fmmgen's operators.cpp into one file per order, keeping only the
trace-free operators the engine calls (plus P2P for the sign check)."""
import os
import re
import sys

d = sys.argv[1]
src = open(os.path.join(d, "operators.cpp")).read()
start = re.search(r"^void \w+\(", src, re.M).start()
head, body = src[:start], src[start:]
funcs = re.split(r"(?m)^(?=void \w+\()", body)
keep = {}
for f in filter(None, funcs):
    name = re.match(r"void (\w+)\(", f).group(1)
    m = re.fullmatch(r"(S2Mc|M2Mc|M2Lc|L2Lc|L2Pc)(?:_(\d+))?", name)
    if m or name == "P2P":
        keep.setdefault(m.group(2) if m and m.group(2) else "main", []).append(f)
for key, fs in keep.items():
    with open(os.path.join(d, "part_%s.cpp" % key), "w") as out:
        out.write(head + "".join(fs))
print(sorted((k, len(v)) for k, v in keep.items()))
