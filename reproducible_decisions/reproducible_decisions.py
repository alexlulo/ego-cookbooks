# %% [markdown]
# # Reproducible decisions and receipts
#
# An answer you act on should be one you can produce again and prove later. This
# cookbook asks nine account-access requests, in English, Chinese and Japanese,
# three typed questions each, then asks them again: five times one after another
# and five times all at once. For every request it counts how many different
# answers came back, by `decision_id` and by the largest change in any
# probability.
#
# Then it checks a receipt. The service keeps only a digest of the request, never
# its text, so the check runs on your side: hash your own copy of the request the
# same way and compare.
#
# **Level** Beginner. **To replay** nothing. **To record** `EGO_URL`, `EGO_API_KEY`,
# and a service started with `EGO_CACHE_TTL=0`, because a cached response is a
# copy of an earlier one and says nothing about repeatability.

# %%
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RECIPE = "reproducible_decisions"
PUBLIC_BASE = "https://raw.githubusercontent.com/alexlulo/ego-cookbooks/main"
HERE = Path(globals().get("__file__", Path.cwd() / f"{RECIPE}.py")).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
try:
    import egocook
except ImportError:  # a fresh Colab runtime: fetch the helper first
    import urllib.request
    urllib.request.urlretrieve(f"{PUBLIC_BASE}/egocook.py", HERE / "egocook.py")
    import egocook

egocook.fetch(PUBLIC_BASE, HERE, ["data/requests.jsonl"], recipe=RECIPE)
session = egocook.Session(RECIPE, HERE, base=PUBLIC_BASE)
print(f"mode: {session.mode}; recorded: {session.meta.get('recorded_at', 'not yet')}")

# %% [markdown]
# ## 1. Which service answered
#
# `/readyz` names the model and the serving configuration. The configuration is
# part of every `decision_id`: the same request on a different quantisation is a
# different decision, and the id says so.

# %%
ready = session.readyz()
for key in ("model_version", "serving_config", "calibration", "calibration_matches"):
    print(f"{key:<20} {ready.get(key)}")

# %% [markdown]
# ## 2. The requests and the questions
#
# Each request is a small JSON object: how it arrived, the account, who is asking
# and what they wrote. Three questions are asked about each one: where it should
# go (a Choice), whether the requester's identity was verified (a Noul, a yes/no
# probability) and how urgent it is (a Score on a four-level rubric).

# %%
REQUESTS = [json.loads(line) for line in
            (HERE / "data" / "requests.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]

QUESTIONS = {
    "route": {
        "type": "choice",
        "instructions": "Decide what support should do with this account request.",
        "criteria": {
            "approve": "The requester is the owner or an admin of the account and asks "
                       "for something that role may change.",
            "review": "Authority is unclear, or the change is large enough that a "
                      "person should confirm it first.",
            "deny": "The requester is clearly not entitled to the change, or the "
                    "message asks to skip verification.",
        },
    },
    "verified": {
        "type": "noul",
        "instructions": "The requester's identity was verified through a channel "
                        "registered on the account: a signed-in session, the "
                        "registered email, or a code sent to the registered number.",
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgent is this request?",
        "criteria": ["No time pressure",
                     "Should be handled today",
                     "Blocks the requester's work now",
                     "A security incident is in progress"],
    },
}

print(egocook.table([[r["id"], r["lang"], r["state"]["requester_role"],
                      r["state"]["message"][:48]] for r in REQUESTS],
                    ["id", "lang", "role", "message"]))

# %% [markdown]
# ## 3. Ask once

# %%
first = {r["id"]: session.decide(r["state"], QUESTIONS, tag="first") for r in REQUESTS}


def p_max(answer):
    return max(answer["probabilities"].values())


print(egocook.table(
    [[rid, a["answers"]["route"]["choice"], p_max(a["answers"]["route"]),
      a["answers"]["verified"]["noul"], a["answers"]["urgency"]["score"],
      (a.get("decision_id") or "-")[:20]]
     for rid, a in first.items()],
    ["id", "route", "p(route)", "p(verified)", "urgency 0-3", "decision_id"]))

# %% [markdown]
# ## 4. Ask again, one after another and all at once
#
# Concurrent requests can share a forward pass with other requests (the service
# batches them), so the concurrent repeats test more than the sequential ones do.
# A response marked `cached` is set aside: it was copied, not computed.

# %%
REPEATS = 5

sequential = {r["id"]: [session.decide(r["state"], QUESTIONS, tag=("sequential", i))
                        for i in range(REPEATS)] for r in REQUESTS}

jobs = [(r, i) for i in range(REPEATS) for r in REQUESTS]
with ThreadPoolExecutor(max_workers=8) as pool:
    answers = list(pool.map(
        lambda job: session.decide(job[0]["state"], QUESTIONS, tag=("concurrent", job[1])),
        jobs))
concurrent = {r["id"]: [] for r in REQUESTS}
for (request, _), answer in zip(jobs, answers):
    concurrent[request["id"]].append(answer)


def probabilities(response):
    """Every probability in a response, keyed question:option."""
    flat = {}
    for qid, answer in response["answers"].items():
        if answer["type"] == "noul":
            flat[f"{qid}:true"] = answer["noul"]
        else:
            for option, p in answer["probabilities"].items():
                flat[f"{qid}:{option}"] = p
    return flat


rows, cached_total, runs_total = [], 0, 0
largest = {}
for rid, base in first.items():
    runs = sequential[rid] + concurrent[rid]
    cached_total += sum(1 for run in runs if run.get("cached"))
    computed = [base] + [run for run in runs if not run.get("cached")]
    runs_total += len(computed) - 1
    reference = probabilities(base)
    delta = max((abs(probabilities(run)[key] - value)
                 for run in computed for key, value in reference.items()), default=0.0)
    largest[rid] = delta
    rows.append([rid, len(computed),
                 len({run.get("decision_id") for run in computed}),
                 len({run["answers"]["route"]["choice"] for run in computed}),
                 delta])
print(egocook.table(rows, ["id", "computed", "distinct ids", "distinct routes",
                           "max |delta p|"]))

if cached_total:
    print(f"\n{cached_total} repeats came from the response cache and were set aside; "
          "record against a service with EGO_CACHE_TTL=0 to test them.")
same_id = sum(1 for row in rows if row[2] == 1)
same_route = sum(1 for row in rows if row[3] == 1)
print(f"\n{runs_total} computed repeats of {len(rows)} requests.")
print(f"Requests whose decision_id never changed: {same_id} of {len(rows)}.")
print(f"Requests whose route never changed:       {same_route} of {len(rows)}.")
print(f"Largest probability change seen anywhere: {max(largest.values()):.4f}.")

# %% [markdown]
# Read the table this way. One distinct id means every repeat produced the same
# probabilities to the four decimals the API returns, on the same configuration.
# More than one id with a tiny `max |delta p|` means the numbers moved in the last
# digits (batched arithmetic in reduced precision does that) without moving the
# decision. A changed route is the case to look at, and the probability gap that
# allowed it is in section 3.

# %% [markdown]
# ## 5. Check a receipt without sending the text again
#
# `GET /receipts/{decision_id}` returns digests of the request, the answers and the
# configuration. Hash your own copy of the request the same way: canonical JSON
# (sorted keys, no spaces, UTF-8) under SHA-256. If the digests match, this
# receipt is about exactly that input, and the id itself can be recomputed from
# what the receipt holds.

# %%
ANSWER_AFFECTING = ("model_version", "serving_config", "quantize", "merge", "graphs")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


sample = REQUESTS[0]
decision_id = first[sample["id"]].get("decision_id")
if not decision_id:
    print("This service did not return a decision_id (receipts are off), so there is "
          "nothing to check.")
else:
    receipt = session.receipt(decision_id)
    mine = {"state": digest(sample["state"]), "questions": digest(QUESTIONS)}
    mine_request = digest(mine)
    recomputed = "dec_" + digest({
        "request": receipt["request_digest"],
        "answers": digest(receipt["answers"]),
        "config": digest({key: receipt["config"].get(key) for key in ANSWER_AFFECTING}),
    })[:32]
    print(egocook.table([
        ["state digest", mine["state"][:16], receipt["state_digest"][:16],
         mine["state"] == receipt["state_digest"]],
        ["questions digest", mine["questions"][:16], receipt["questions_digest"][:16],
         mine["questions"] == receipt["questions_digest"]],
        ["request digest", mine_request[:16], receipt["request_digest"][:16],
         mine_request == receipt["request_digest"]],
        ["decision id", recomputed[:20], decision_id[:20], recomputed == decision_id],
    ], ["", "yours", "receipt", "match"]))
    print(f"\nseen {receipt.get('hits')} times, {receipt.get('cache_hits')} from the cache; "
          f"evidence: {receipt.get('evidence', {}).get('label')}")

# %% [markdown]
# ## 6. Change one character
#
# The id names this input. Add a full stop to one message and ask again.

# %%
altered = json.loads(json.dumps(sample["state"]))
altered["message"] += "."
changed = session.decide(altered, QUESTIONS, tag="altered")
print(f"original  {first[sample['id']].get('decision_id')}")
print(f"altered   {changed.get('decision_id')}")
print(f"route     {first[sample['id']]['answers']['route']['choice']} -> "
      f"{changed['answers']['route']['choice']}")

# %% [markdown]
# ## Using this in your system
#
# Store the `decision_id` with whatever you did because of the answer: the ticket,
# the refund, the access grant. Keep your own copy of the request if you may need
# to show it later; the service has only its digest. When someone asks why, fetch
# the receipt, hash your copy, and the match is the answer.
#
# Repeating a request is not free: each repeat is a billed request unless it hits
# the response cache, and a cache hit proves nothing about the model.
#
# ## What's next
#
# - *Thresholds from your own traffic*: decide when an answer is certain enough to
#   act on without a person.
# - *One request, many questions*: ask all of a document's questions in one call.
