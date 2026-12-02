# %% [markdown]
# # A coarser label when unsure
#
# A city's service desk sorts incoming requests into 24 request types that belong
# to six departments. A wrong request type costs a crew a wasted trip; a request
# left unsorted waits in a shared inbox. Between the two there is a third answer:
# when the request type is uncertain but the department is not, send it to the
# department and let them sort it.
#
# Ego returns a probability for every option, so the department's probability is
# simply the sum over its request types. This cookbook asks one 24-option Choice
# for each of 48 hand-labelled requests and compares three ways of using the
# answer: always take the top type; take it or hand the request to a person; take
# it, or else the department, or else a person.
#
# **Level** Beginner. **To replay** nothing. **To record** `EGO_URL`, `EGO_API_KEY`.

# %%
import json
import sys
from pathlib import Path

RECIPE = "coarser_when_unsure"
PUBLIC_BASE = "https://raw.githubusercontent.com/alexlulo/ego-cookbooks/main"
HERE = Path(globals().get("__file__", Path.cwd() / f"{RECIPE}.py")).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
try:
    import egocook
except ImportError:  # a fresh Colab runtime: fetch the helper first
    import urllib.request
    urllib.request.urlretrieve(f"{PUBLIC_BASE}/egocook.py", HERE / "egocook.py")
    import egocook

egocook.fetch(PUBLIC_BASE, HERE, ["data/taxonomy.json", "data/requests.jsonl"],
              recipe=RECIPE)
session = egocook.Session(RECIPE, HERE, base=PUBLIC_BASE)
print(f"mode: {session.mode}; recorded: {session.meta.get('recorded_at', 'not yet')}")

ready = session.readyz()
print(f"model {ready.get('model_version')}, serving {ready.get('serving_config')}")

# %% [markdown]
# ## 1. The taxonomy and the question
#
# The question lists the 24 request types; the departments are not in it. They
# live in your code, as a map from type to department, which is what lets the same
# answer be read at either level.

# %%
TAXONOMY = json.loads((HERE / "data" / "taxonomy.json").read_text(encoding="utf-8"))
DEPARTMENT = {kind: dept for dept, kinds in TAXONOMY.items() for kind in kinds}
REQUESTS = [json.loads(line) for line in
            (HERE / "data" / "requests.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]

QUESTION = {
    "type": "choice",
    "instructions": "Which kind of problem is this resident reporting?",
    "criteria": {kind: text for kinds in TAXONOMY.values() for kind, text in kinds.items()},
}
print(f"{len(QUESTION['criteria'])} request types in {len(TAXONOMY)} departments; "
      f"{len(REQUESTS)} requests")

# %% [markdown]
# ## 2. Ask once per request

# %%
results = []
for request in REQUESTS:
    answer = session.decide(request["text"], {"kind": QUESTION})["answers"]["kind"]
    probs = answer["probabilities"]
    mass = {}
    for kind, p in probs.items():
        mass[DEPARTMENT[kind]] = mass.get(DEPARTMENT[kind], 0.0) + p
    top_dept = max(mass, key=mass.get)
    results.append({**request, "kind": answer["choice"], "p_kind": probs[answer["choice"]],
                    "dept": top_dept, "p_dept": mass[top_dept],
                    "gold_dept": DEPARTMENT[request["label"]]})

print(egocook.table(
    [[r["id"], r["label"], r["kind"], r["p_kind"], r["dept"], r["p_dept"],
      "" if r["kind"] == r["label"] else ("dept ok" if r["dept"] == r["gold_dept"]
                                          else "wrong")]
     for r in results],
    ["id", "label", "top type", "p(type)", "top department", "p(department)", ""]))

kind_right = sum(r["kind"] == r["label"] for r in results)
dept_right = sum(r["dept"] == r["gold_dept"] for r in results)
print(f"\ntype right {kind_right} of {len(results)}; department right {dept_right} of "
      f"{len(results)}")

# %% [markdown]
# The department by summed probability is not always the department of the top
# type. When three water types share most of the probability and a parks type
# edges ahead of each of them on its own, the sum says water. Count how often that
# happened here:

# %%
differ = [r for r in results if DEPARTMENT[r["kind"]] != r["dept"]]
print(f"top type's department differs from the summed department: {len(differ)} requests")
for r in differ:
    print(f"  {r['id']}: top type {r['kind']} ({DEPARTMENT[r['kind']]}), "
          f"summed {r['dept']} {r['p_dept']:.2f}, label {r['label']} ({r['gold_dept']})")

# %% [markdown]
# ## 3. Three ways to use the same answers
#
# At threshold `t`:
#
# - **type only**: always send the top type.
# - **type or person**: send the type if `p(type) >= t`, otherwise a person sorts it.
# - **type, department or person**: as above, but below `t` send the department if
#   `p(department) >= t`, and only then fall back to a person.
#
# A department answer is counted right when it is the labelled request type's
# department. It is less useful than a right type, and more useful than an inbox.


# %%
def run(policy, t):
    out = {"type": 0, "type_right": 0, "dept": 0, "dept_right": 0, "person": 0}
    for r in results:
        if policy == "type only" or r["p_kind"] >= t:
            out["type"] += 1
            out["type_right"] += r["kind"] == r["label"]
        elif policy == "type, department or person" and r["p_dept"] >= t:
            out["dept"] += 1
            out["dept_right"] += r["dept"] == r["gold_dept"]
        else:
            out["person"] += 1
    out["wrong"] = out["type"] - out["type_right"] + out["dept"] - out["dept_right"]
    return out


POLICIES = ("type only", "type or person", "type, department or person")
rows = []
for t in (0.5, 0.6, 0.7, 0.8):
    for policy in POLICIES:
        o = run(policy, t)
        rows.append([f"{t:.1f}" if policy == POLICIES[0] else "", policy,
                     f"{o['type_right']}/{o['type']}", f"{o['dept_right']}/{o['dept']}",
                     o["person"], o["wrong"]])
print(egocook.table(rows, ["t", "policy", "type right", "department right", "to a person",
                           "wrong sends"]))

# %% [markdown]
# Read across a threshold: the department policy should leave fewer requests for a
# person than *type or person* at no more wrong sends, because it only adds answers
# where a whole department is probable. If it adds wrong sends, the departments in
# your taxonomy overlap (a fallen tree on a road is parks or streets) and the map
# needs work before the threshold does.
#
# ## Using this in your system
#
# Keep the hierarchy in your code and ask for the leaves. Summing probabilities is
# only valid because the options are exclusive and the probabilities add up to
# one, which a Choice guarantees; asking a separate department question would cost
# a second answer that can disagree with the first.
#
# ```python
# probs = client.decide(text, kind=QUESTION)["kind"]["probabilities"]
# kind = max(probs, key=probs.get)
# if probs[kind] >= t:
#     send(kind)
# else:
#     mass = {}
#     for k, p in probs.items():
#         mass[DEPARTMENT[k]] = mass.get(DEPARTMENT[k], 0) + p
#     dept = max(mass, key=mass.get)
#     send(dept) if mass[dept] >= t else send("triage")
# ```
#
# ## What's next
#
# - *Thresholds from your own traffic*: choose `t` from labelled requests.
# - *A gate in front of an agent's tool calls*: the same idea with three outcomes
#   where one of them is "stop".
