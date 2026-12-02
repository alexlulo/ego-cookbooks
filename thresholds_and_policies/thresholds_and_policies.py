# %% [markdown]
# # Thresholds from your own traffic
#
# A Choice answer comes with a probability for every option. The question every
# integration has to answer is: above what probability do you act without a
# person? This cookbook answers it the only way that holds up, with labelled
# examples from the traffic you will actually send.
#
# 48 support tickets for a home-goods shop, in English, Chinese and Japanese, go
# to one of four queues. Each ticket was labelled by hand against the same
# definitions the question uses; the ones marked `hard` are tickets where a
# reasonable person could argue for a second queue. The cookbook asks once per ticket, checks
# how the top probability lines up with accuracy, sweeps the threshold, and lets
# two products pick different thresholds from the same answers.
#
# **Level** Beginner. **To replay** nothing. **To record** `EGO_URL`, `EGO_API_KEY`.

# %%
import json
import math
import sys
from pathlib import Path

RECIPE = "thresholds_and_policies"
PUBLIC_BASE = "https://raw.githubusercontent.com/alexlulo/ego-cookbooks/main"
HERE = Path(globals().get("__file__", Path.cwd() / f"{RECIPE}.py")).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
try:
    import egocook
except ImportError:  # a fresh Colab runtime: fetch the helper first
    import urllib.request
    urllib.request.urlretrieve(f"{PUBLIC_BASE}/egocook.py", HERE / "egocook.py")
    import egocook

egocook.fetch(PUBLIC_BASE, HERE, ["data/tickets.jsonl"], recipe=RECIPE)
session = egocook.Session(RECIPE, HERE, base=PUBLIC_BASE)
print(f"mode: {session.mode}; recorded: {session.meta.get('recorded_at', 'not yet')}")

# %% [markdown]
# ## 1. Which service answered, and what its calibration covers
#
# `/readyz` names the serving configuration and the configuration the
# calibration evidence was measured on. When they differ, the published
# calibration says nothing about the answers you are getting, and your own
# check below is the only one that applies.

# %%
ready = session.readyz()
for key in ("model_version", "serving_config", "calibration", "calibration_matches"):
    print(f"{key:<20} {ready.get(key)}")

# %% [markdown]
# ## 2. The tickets and the question

# %%
TICKETS = [json.loads(line) for line in
           (HERE / "data" / "tickets.jsonl").read_text(encoding="utf-8").splitlines()
           if line.strip()]

QUEUE = {
    "type": "choice",
    "instructions": "Route this customer message to the team that should handle it.",
    "criteria": {
        "billing": "Charges, invoices, receipts, payment methods, discounts, and a refund "
                   "that was issued for the wrong amount.",
        "delivery": "Orders not yet delivered or delivered badly: tracking, delays, address "
                    "or date changes, missing or damaged parcels, and delivery fees on a "
                    "late delivery.",
        "returns": "Sending an item back or exchanging it: return labels, return windows, "
                   "faulty or wrong items, and a refund still waiting on a returned item.",
        "account": "Signing in, passwords, two-factor codes, contact details, saved "
                   "addresses, marketing emails, account deletion, and account activity "
                   "the customer did not make.",
    },
}

counts = {}
for ticket in TICKETS:
    counts.setdefault(ticket["label"], [0, 0])
    counts[ticket["label"]][0] += 1
    counts[ticket["label"]][1] += bool(ticket.get("hard"))
print(egocook.table([[queue, n, hard] for queue, (n, hard) in counts.items()],
                    ["queue", "tickets", "hard"]))

# %% [markdown]
# ## 3. Ask once per ticket
#
# Gate on the top probability, `p_max`. The answer's `confidence` field is the same
# number rescaled so that a uniform guess is 0 and certainty is 1
# (`(p_max - 1/k) / (1 - 1/k)` for `k` options); it orders answers the same way,
# but a threshold set on one is not a threshold on the other.

# %%
results = []
for ticket in TICKETS:
    answer = session.decide(ticket["text"], {"queue": QUEUE})["answers"]["queue"]
    results.append({**ticket, "choice": answer["choice"],
                    "p_max": max(answer["probabilities"].values()),
                    "confidence": answer["confidence"]})

for row in results:
    row["correct"] = row["choice"] == row["label"]

print(egocook.table(
    [[r["id"], r["lang"], r["label"], r["choice"], r["p_max"], r["confidence"],
      "" if r["correct"] else "wrong"] for r in results],
    ["id", "lang", "label", "answer", "p_max", "confidence", ""]))


def accuracy(rows):
    return sum(r["correct"] for r in rows) / len(rows) if rows else float("nan")


easy = [r for r in results if not r.get("hard")]
hard = [r for r in results if r.get("hard")]
print(f"\nall {len(results)}: {accuracy(results):.1%}   "
      f"clear {len(easy)}: {accuracy(easy):.1%}   hard {len(hard)}: {accuracy(hard):.1%}")

# %% [markdown]
# ## 4. Does the probability mean what it says on this traffic?
#
# Group the answers by `p_max` and compare the average probability with the share
# that was right. With 48 tickets each band holds a handful, so read it as a
# sanity check, not a calibration measurement: a band whose accuracy sits far
# below its probability is the signal to label more of your own traffic.

# %%
BANDS = [(0.25, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.95), (0.95, 1.0001)]
rows = []
for low, high in BANDS:
    band = [r for r in results if low <= r["p_max"] < high]
    if band:
        rows.append([f"{low:.2f}-{min(high, 1):.2f}", len(band),
                     sum(r["p_max"] for r in band) / len(band), accuracy(band)])
    else:
        rows.append([f"{low:.2f}-{min(high, 1):.2f}", 0, "-", "-"])
print(egocook.table(rows, ["p_max band", "tickets", "mean p_max", "accuracy"]))

# %% [markdown]
# ## 5. Sweep the threshold
#
# Above the threshold the answer is acted on; below it the ticket waits for a
# person. Every row is the same 48 answers, cut differently. `lower 95%` is the
# Wilson lower bound on the accuracy of the acted-on tickets: with this few
# tickets, the point estimate alone flatters a high threshold.


# %%
def wilson_lower(correct, n, z=1.96):
    if n == 0:
        return float("nan")
    p = correct / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / (1 + z * z / n)


def cut(threshold):
    acted = [r for r in results if r["p_max"] >= threshold]
    right = sum(r["correct"] for r in acted)
    return {"threshold": threshold, "acted": len(acted), "right": right,
            "wrong": len(acted) - right, "to_people": len(results) - len(acted),
            "accuracy": right / len(acted) if acted else float("nan"),
            "lower": wilson_lower(right, len(acted))}


sweep = [cut(t) for t in (0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)]
print(egocook.table(
    [[f"{s['threshold']:.2f}", s["acted"], f"{s['acted'] / len(results):.0%}",
      s["accuracy"], s["lower"], s["wrong"], s["to_people"]] for s in sweep],
    ["threshold", "acted on", "share", "accuracy", "lower 95%", "wrong", "to people"]))

# %% [markdown]
# ## 6. Two products, one set of answers
#
# The threshold is a product decision, not a property of the model. A live chat
# that sends a customer to the wrong team makes them wait twice, so it wants the
# acted-on tickets right almost every time. An overnight e-mail backlog is read by
# a person the next morning anyway, so it trades some accuracy for fewer tickets
# left in the queue. Each policy takes the lowest threshold whose acted-on accuracy
# meets its target on these tickets.

# %%
POLICIES = {
    "live_chat": {"target": 0.95, "why": "a wrong queue makes a customer wait twice"},
    "email_backlog": {"target": 0.85, "why": "a person reads the queue the next morning"},
}

grid = [cut(t / 100) for t in range(25, 100)]
rows = []
for name, policy in POLICIES.items():
    meets = [s for s in grid if s["acted"] and s["accuracy"] >= policy["target"]]
    if not meets:
        rows.append([name, f"{policy['target']:.0%}", "none", "-", "-", "-", "-"])
        continue
    chosen = meets[0]
    policy["threshold"] = chosen["threshold"]
    rows.append([name, f"{policy['target']:.0%}", f"{chosen['threshold']:.2f}",
                 f"{chosen['acted'] / len(results):.0%}", chosen["accuracy"],
                 chosen["lower"], chosen["to_people"]])
print(egocook.table(rows, ["policy", "target", "threshold", "acted on", "accuracy",
                           "lower 95%", "to people"]))

# %% [markdown]
# ## Using this in your system
#
# Keep the threshold next to the product that owns it, not next to the model, and
# write down the tickets it was set on. The routing code is one comparison:
#
# ```python
# answer = client.decide(text, queue=QUEUE)["queue"]
# if max(answer["probabilities"].values()) >= POLICIES["live_chat"]["threshold"]:
#     send_to(answer["choice"])
# else:
#     send_to("triage")
# ```
#
# Set it again when the traffic changes (a new product line, a new language), when
# the serving configuration changes, and whenever the band table above stops
# lining up. Forty-eight tickets tell you whether the idea works; a few hundred of
# your own tell you where to put the line.
#
# ## What's next
#
# - *A coarser label when unsure*: instead of handing an uncertain ticket to a
#   person, answer at a level you are sure of.
# - *Reproducible decisions and receipts*: keep the evidence for each routed ticket.
