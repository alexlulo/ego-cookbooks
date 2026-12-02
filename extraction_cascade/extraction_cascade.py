# %% [markdown]
# # Check a cheap extraction, escalate only what fails
#
# A small language model reads shipping notices and fills five fields: order
# number, ship date, carrier, quantity and destination city. It is cheap and
# usually right. The notices that fool it are the ones with a purchase-order number
# next to the order number, "tomorrow" instead of a date, a carrier that changed,
# boxes instead of items, or a cancelled order where nothing ships at all.
#
# Re-running everything on a larger model fixes those and multiplies the bill.
# This cookbook asks Ego five yes/no checks about each extraction, one per field,
# in one request, and sends a notice to the larger model only when a check fires.
# 40 notices in English, Chinese and Japanese, each with the right answer written
# down, measure how many notices escalate, how many end up right, and what it
# costs, at several thresholds.
#
# **Level** Intermediate. **To replay** nothing. **To record** `EGO_URL`,
# `EGO_API_KEY`, and an OpenAI-compatible endpoint: `CASCADE_BASE_URL`,
# `CASCADE_API_KEY`, `CASCADE_CHEAP_MODEL`, `CASCADE_STRONG_MODEL`. To see money
# instead of tokens, set `CASCADE_PRICE_CHEAP` and `CASCADE_PRICE_STRONG` to
# "input,output" prices per million tokens before running the replay.

# %%
import json
import os
import re
import sys
from pathlib import Path

RECIPE = "extraction_cascade"
PUBLIC_BASE = "https://raw.githubusercontent.com/alexlulo/ego-cookbooks/main"
HERE = Path(globals().get("__file__", Path.cwd() / f"{RECIPE}.py")).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
try:
    import egocook
except ImportError:  # a fresh Colab runtime: fetch the helper first
    import urllib.request
    urllib.request.urlretrieve(f"{PUBLIC_BASE}/egocook.py", HERE / "egocook.py")
    import egocook

egocook.fetch(PUBLIC_BASE, HERE, ["data/notices.jsonl"], recipe=RECIPE)
session = egocook.Session(RECIPE, HERE, base=PUBLIC_BASE)
print(f"mode: {session.mode}; recorded: {session.meta.get('recorded_at', 'not yet')}")

# The model names are part of every saved response, so a replay reads them from
# the recording; only the endpoint and key stay out of it.
if session.mode == "replay":
    CHEAP_MODEL = session.meta.get("cheap_model", "(not recorded)")
    STRONG_MODEL = session.meta.get("strong_model", "(not recorded)")
else:
    CHEAP_MODEL = session.meta["cheap_model"] = os.environ["CASCADE_CHEAP_MODEL"]
    STRONG_MODEL = session.meta["strong_model"] = os.environ["CASCADE_STRONG_MODEL"]

ready = session.readyz()
print(f"ego {ready.get('model_version')} ({ready.get('serving_config')}); "
      f"cheap {CHEAP_MODEL}; strong {STRONG_MODEL}")

# %% [markdown]
# ## 1. The notices

# %%
NOTICES = [json.loads(line) for line in
           (HERE / "data" / "notices.jsonl").read_text(encoding="utf-8").splitlines()
           if line.strip()]
FIELDS = ("order_id", "ship_date", "carrier", "quantity", "destination_city")
CARRIERS = ("DHL", "FedEx", "UPS", "SF Express", "Yamato", "Other")

print(egocook.table([[n["id"], n["lang"], n.get("trap", ""), n["text"][:56]]
                     for n in NOTICES[:12]], ["id", "lang", "trap", "notice"]))
print(f"... {len(NOTICES)} notices, {sum(1 for n in NOTICES if n.get('trap'))} with a trap")

# %% [markdown]
# ## 2. Extract with a model
#
# Both models get the same prompt. Every reply is saved with its token counts, so
# the replay shows exactly what each model wrote.

# %%
PROMPT = (
    "Extract the shipment in this notice. Reply with one JSON object and nothing else, "
    "with these keys: order_id (the order this shipment belongs to), ship_date "
    "(YYYY-MM-DD, the day the goods leave), carrier (one of: " + ", ".join(CARRIERS) +
    "), quantity (integer number of individual items in this shipment), "
    "destination_city. Use null for every field except order_id when nothing ships.")


def extract(model, notice):
    messages = [{"role": "system", "content": PROMPT},
                {"role": "user", "content": f"Notice sent on {notice['sent']}:\n{notice['text']}"}]
    reply = session.call("chat", {"model": model, "messages": messages},
                         lambda: egocook.chat(model, messages))["result"]
    match = re.search(r"\{.*\}", reply["content"], re.S)
    try:
        fields = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        fields = {}
    return {key: fields.get(key) for key in FIELDS}, reply.get("usage", {})


cheap = {n["id"]: extract(CHEAP_MODEL, n) for n in NOTICES}
strong = {n["id"]: extract(STRONG_MODEL, n) for n in NOTICES}

# %% [markdown]
# ## 3. Grade a field
#
# Order numbers and dates must match exactly; carriers and cities ignore case, and
# a city may be written in its own script or in English ("Austin, TX" counts as
# Austin). A field the notice does not have is right only when it is null.


# %%
def right(field, value, gold):
    if gold is None:
        return value in (None, "", "null")
    if value is None:
        return False
    if field == "quantity":
        try:
            return int(value) == gold
        except (TypeError, ValueError):
            return False
    if field == "destination_city":
        city = str(value).split(",")[0].strip().lower()
        return city in {g.lower() for g in (gold if isinstance(gold, list) else [gold])}
    if field == "carrier":
        return str(value).strip().lower() == gold.lower()
    return str(value).strip() == gold


def grade(fields, notice):
    return {f: right(f, fields[f], notice["gold"][f]) for f in FIELDS}


for name, run in (("cheap", cheap), ("strong", strong)):
    graded = [grade(run[n["id"]][0], n) for n in NOTICES]
    whole = sum(all(g.values()) for g in graded)
    per_field = "  ".join(f"{f} {sum(g[f] for g in graded)}" for f in FIELDS)
    print(f"{name:<7} all five right: {whole}/{len(NOTICES)}   {per_field}")

# %% [markdown]
# ## 4. Five checks in one request
#
# Ego sees the notice, the day it was sent and the cheap extraction, and gives a
# probability that each field is right. The checks describe what "right" means in
# the same words the grading uses.

# %%
CHECKS = {
    "order_ok": "`extracted.order_id` is the order number this shipment belongs to, as "
                "written in the notice; not a purchase-order, invoice or tracking number, "
                "and not an earlier order it replaces.",
    "date_ok": "`extracted.ship_date` is the day the goods leave, as YYYY-MM-DD, worked "
               "out from `sent` when the notice says today, tomorrow or yesterday; it is "
               "null only if nothing ships.",
    "carrier_ok": "`extracted.carrier` is the company carrying this shipment now, as one "
                  "of DHL, FedEx, UPS, SF Express, Yamato, or Other for any other "
                  "company; it is null only if nothing ships.",
    "quantity_ok": "`extracted.quantity` counts the individual items in this shipment, "
                   "not boxes or cartons and not items still to come; it is null only "
                   "if nothing ships.",
    "city_ok": "`extracted.destination_city` is the city the goods are going to, not "
               "the one they leave from; it is null only if nothing ships.",
}
QUESTIONS = {qid: {"type": "noul", "instructions": text} for qid, text in CHECKS.items()}
FIELD_OF = dict(zip(CHECKS, FIELDS))

checks = {}
for notice in NOTICES:
    state = {"sent": notice["sent"], "notice": notice["text"],
             "extracted": cheap[notice["id"]][0]}
    answers = session.decide(state, QUESTIONS)["answers"]
    checks[notice["id"]] = {FIELD_OF[qid]: answers[qid]["noul"] for qid in QUESTIONS}

# %% [markdown]
# How well do the checks separate right fields from wrong ones? For each field,
# the average probability on cheap extractions that were right and on those that
# were wrong; the further apart, the better a threshold can cut.

# %%
rows = []
for field in FIELDS:
    ok = [checks[n["id"]][field] for n in NOTICES if grade(cheap[n["id"]][0], n)[field]]
    bad = [checks[n["id"]][field] for n in NOTICES if not grade(cheap[n["id"]][0], n)[field]]
    rows.append([field, len(ok), sum(ok) / len(ok) if ok else "-",
                 len(bad), sum(bad) / len(bad) if bad else "-"])
print(egocook.table(rows, ["field", "right", "mean p(ok)", "wrong", "mean p(ok)"]))

# %% [markdown]
# ## 5. The cascade at several thresholds
#
# A notice escalates when any of its five checks is below the threshold; then the
# strong model's extraction replaces the cheap one. `cheap only` and `strong only`
# are the two ends.


# %%
def price(role):
    raw = os.environ.get(f"CASCADE_PRICE_{role.upper()}", "")
    try:
        inp, out = (float(x) for x in raw.split(","))
        return inp, out
    except ValueError:
        return None


def tokens(usage):
    return usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)


def outcome(escalate, *, cheap_first=True):
    whole, inp, out, cost, priced = 0, [0, 0], [0, 0], 0.0, True
    for notice in NOTICES:
        nid = notice["id"]
        final = strong[nid] if escalate(nid) else cheap[nid]
        whole += all(grade(final[0], notice).values())
        runs = ([("cheap", cheap[nid])] if cheap_first else []) + \
            ([("strong", strong[nid])] if escalate(nid) else [])
        for role, (_fields, usage) in runs:
            i, o = tokens(usage)
            index = 0 if role == "cheap" else 1
            inp[index] += i
            out[index] += o
            rate = price(role)
            if rate is None:
                priced = False
            else:
                cost += (i * rate[0] + o * rate[1]) / 1e6
    return whole, inp, out, (cost if priced else None)


policies = [("cheap only", lambda nid: False, True)]
for t in (0.5, 0.7, 0.8, 0.9):
    policies.append((f"cascade, t = {t}", lambda nid, t=t: min(checks[nid].values()) < t, True))
policies.append(("strong only", lambda nid: True, False))

rows = []
for name, escalate, cheap_first in policies:
    uses_ego = name.startswith("cascade")
    whole, inp, out, cost = outcome(escalate, cheap_first=cheap_first)
    rows.append([name, f"{whole}/{len(NOTICES)}", sum(escalate(n["id"]) for n in NOTICES),
                 len(NOTICES) if uses_ego else 0,
                 f"{inp[0] + out[0]:,}", f"{inp[1] + out[1]:,}",
                 "-" if cost is None else f"{cost:.4f}"])
print(egocook.table(rows, ["policy", "all five right", "strong calls", "ego requests",
                           "cheap tokens", "strong tokens", "cost"]))

# %% [markdown]
# A threshold earns its place when it closes most of the gap between *cheap only*
# and *strong only* in the first column while keeping *strong calls* well below
# 40. Ego requests are billed per request, one per notice whatever the threshold.
#
# The notices that stayed wrong at the threshold you would pick are the ones to
# read next: a check that passed a wrong field means its wording needs work, and
# a field the strong model also misses means the notice is genuinely unclear.

# %%
t = 0.8
for notice in NOTICES:
    nid = notice["id"]
    escalated = min(checks[nid].values()) < t
    final = (strong if escalated else cheap)[nid][0]
    wrong = [f for f, ok in grade(final, notice).items() if not ok]
    if wrong:
        print(f"{nid} {'escalated' if escalated else 'kept':<9} wrong: "
              + ", ".join(f"{f}={final[f]!r} (p {checks[nid][f]:.2f})" for f in wrong))

# %% [markdown]
# ## Using this in your system
#
# Ask all five checks in one request; they read the same notice. Keep the field
# definitions in one place and use them in the extraction prompt, the checks and
# your tests, so all three agree on what a right answer is. Store the
# `decision_id` of the checks with each record that was kept without escalation:
# it is the evidence that someone looked.
#
# ## What's next
#
# - *One request, many questions*: what batching the five checks saves.
# - *Thresholds from your own traffic*: pick `t` from labelled notices of your own.
