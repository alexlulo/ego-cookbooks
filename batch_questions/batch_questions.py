# %% [markdown]
# # One request, many questions
#
# A request to Ego carries one state and up to sixteen typed questions. This
# cookbook takes a seven-thousand-character travel policy and asks ten questions
# about it: six yes/no checks (Noul), two Choices and two Scores. It asks them two
# ways, all ten in one request and one question per request, three times each,
# and compares what changes: the answers, the requests billed, the quota used and
# the time.
#
# Every question has an answer written down from the policy text, so the
# comparison is about correctness as well as agreement.
#
# **Level** Beginner. **To replay** nothing. **To record** `EGO_URL`, `EGO_API_KEY`,
# and a service started with `EGO_CACHE_TTL=0`; with the cache on, the repeats are
# copies and the timing compares a computation with a lookup.

# %%
import re
import sys
from pathlib import Path

RECIPE = "batch_questions"
PUBLIC_BASE = "https://raw.githubusercontent.com/alexlulo/ego-cookbooks/main"
HERE = Path(globals().get("__file__", Path.cwd() / f"{RECIPE}.py")).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
try:
    import egocook
except ImportError:  # a fresh Colab runtime: fetch the helper first
    import urllib.request
    urllib.request.urlretrieve(f"{PUBLIC_BASE}/egocook.py", HERE / "egocook.py")
    import egocook

egocook.fetch(PUBLIC_BASE, HERE, ["data/travel_policy.md"], recipe=RECIPE)
session = egocook.Session(RECIPE, HERE, base=PUBLIC_BASE)
print(f"mode: {session.mode}; recorded: {session.meta.get('recorded_at', 'not yet')}")

ready = session.readyz()
print(f"model {ready.get('model_version')}, serving {ready.get('serving_config')}")

# %% [markdown]
# ## 1. The document and the questions
#
# `expected` is what the policy says, read by a person. For a Score it is the index
# of the level that fits.

# %%
POLICY = (HERE / "data" / "travel_policy.md").read_text(encoding="utf-8")

QUESTIONS = {
    "intl_approval": {
        "type": "noul",
        "instructions": "International trips need written approval from a director "
                        "before anything is booked."},
    "business_class": {
        "type": "noul",
        "instructions": "Business class is reimbursed on flights longer than nine hours."},
    "small_receipts": {
        "type": "noul",
        "instructions": "An expense below 25 EUR can be claimed without a receipt."},
    "client_alcohol": {
        "type": "noul",
        "instructions": "Alcohol can be reimbursed when it is part of a dinner with a "
                        "customer."},
    "private_car": {
        "type": "noul",
        "instructions": "Using a private car for business is reimbursed per kilometre."},
    "late_claims": {
        "type": "noul",
        "instructions": "A claim submitted 75 days after the trip is reimbursed without "
                        "any further approval."},
    "booking_channel": {
        "type": "choice",
        "instructions": "How must an employee normally book a flight?",
        "criteria": {"travel_desk": "Through the company's travel desk or travel tool",
                     "any_site": "On any website, as long as the fare is the cheapest",
                     "own_card": "Personally, then claim the cost back"}},
    "large_report": {
        "type": "choice",
        "instructions": "Who must approve an employee's expense report of 3,400 EUR, "
                        "in addition to the line manager?",
        "criteria": {"nobody": "No one else; the line manager is enough",
                     "finance_director": "The finance director",
                     "cfo": "The CFO"}},
    "hotel_limits": {
        "type": "score",
        "instructions": "How specific is the policy about hotel spending limits?",
        "criteria": ["Not mentioned",
                     "Mentioned without amounts",
                     "One amount for everywhere",
                     "Amounts that depend on the city"]},
    "allowance_clarity": {
        "type": "score",
        "instructions": "How clearly does the policy say what the daily meal allowance "
                        "covers and how much it is?",
        "criteria": ["Not mentioned",
                     "Mentioned, vague",
                     "Clear amount, unclear coverage",
                     "Clear amount and clear coverage"]},
}
EXPECTED = {"intl_approval": True, "business_class": False, "small_receipts": True,
            "client_alcohol": True, "private_car": True, "late_claims": False,
            "booking_channel": "travel_desk", "large_report": "finance_director",
            "hotel_limits": 3, "allowance_clarity": 3}

CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def quota_tokens(text):
    """The service's quota estimate for a state: a CJK character counts as a
    token, four other characters count as one."""
    cjk = len(CJK.findall(text))
    return max(1, cjk + (len(text) - cjk) // 4)


print(f"policy: {len(POLICY):,} characters, {quota_tokens(POLICY):,} quota tokens; "
      f"{len(QUESTIONS)} questions")

# %% [markdown]
# ## 2. Ask both ways, three times each

# %%
REPEATS = 3
batched = [session.decide(POLICY, QUESTIONS, tag=("batched", i)) for i in range(REPEATS)]
single = [{qid: session.decide(POLICY, {qid: question}, tag=("single", qid, i))
           for qid, question in QUESTIONS.items()} for i in range(REPEATS)]

cached = sum(r.get("cached", False) for r in batched) + \
    sum(r.get("cached", False) for run in single for r in run.values())
if cached:
    print(f"{cached} responses came from the response cache: the timing below compares "
          "a computation with a lookup. Record with EGO_CACHE_TTL=0.")


def read(answer):
    """The answer as the policy states it, and every probability behind it."""
    if answer["type"] == "noul":
        return answer["noul"] >= 0.5, {"true": answer["noul"]}
    if answer["type"] == "choice":
        return answer["choice"], answer["probabilities"]
    return round(answer["score"]), answer["probabilities"]


# %% [markdown]
# ## 3. Do the answers agree?
#
# `max |delta p|` is the largest difference in any probability between any batched
# run and any single run of that question. Asking several questions at once lets
# each one read the document with the others in the same request, so some movement
# is possible; the column shows how much there was.

# %%
rows, agree, right_b, right_s = [], 0, 0, 0
for qid in QUESTIONS:
    b_runs = [read(r["answers"][qid]) for r in batched]
    s_runs = [read(run[qid]["answers"][qid]) for run in single]
    delta = max(abs(b[1][key] - s[1][key]) for b in b_runs for s in s_runs for key in b[1])
    b_answer, s_answer = b_runs[0][0], s_runs[0][0]
    agree += b_answer == s_answer
    right_b += b_answer == EXPECTED[qid]
    right_s += s_answer == EXPECTED[qid]
    rows.append([qid, QUESTIONS[qid]["type"], str(EXPECTED[qid]), str(b_answer),
                 str(s_answer), delta])
print(egocook.table(rows, ["question", "type", "expected", "batched", "single",
                           "max |delta p|"]))
print(f"\nsame answer both ways: {agree} of {len(QUESTIONS)}; "
      f"matches the policy: batched {right_b}, single {right_s}")

# %% [markdown]
# ## 4. What each way costs
#
# The service bills per request and counts the state against the token quota once
# per request, however many questions ride on it. `server ms` is the service's own
# `latency_ms`; `wall ms` adds the network and the client, measured where the
# recording ran. Single requests here are sent one after another, which is the
# simple way to write it and the slow way to run it.

# %%
def per_briefing(runs):
    return sum(r["latency_ms"] for r in runs) / REPEATS, sum(r["wall_ms"] for r in runs) / REPEATS


b_server, b_wall = per_briefing(batched)
s_server, s_wall = per_briefing([r for run in single for r in run.values()])
print(egocook.table([
    ["one request", 1, quota_tokens(POLICY), b_server, b_wall],
    ["one per question", len(QUESTIONS), len(QUESTIONS) * quota_tokens(POLICY),
     s_server, s_wall],
], ["way", "requests billed", "quota tokens", "server ms", "wall ms"]))

# %% [markdown]
# ## Using this in your system
#
# Collect every question you will ask about the same input and send them together,
# up to the limit of sixteen questions (and 512 options in total) per request.
# Split only when the questions need different inputs, or when one answer decides
# whether the others are worth asking: there, a cheap first request that can stop
# the work early beats one large request every time.
#
# ## What's next
#
# - *Reproducible decisions and receipts*: one request means one `decision_id`
#   for the whole set of answers.
# - *Check a cheap extraction, escalate only what fails*: five checks on one
#   extraction, in one request.
