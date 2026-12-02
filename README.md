# Ego cookbooks

Worked examples of the Ego decision API. Recorded answers are not in this tree yet, so a run needs `EGO_URL`, `EGO_API_KEY` and `EGO_COOKBOOK_MODE=live`. After a recording lands, the same notebooks replay offline.

| Cookbook | What it does | Level | Open |
| --- | --- | --- | --- |
| [Reproducible decisions and receipts](reproducible_decisions/reproducible_decisions.py) | Send the same requests again, sequentially and concurrently, and check whether the decision id moves; then verify a receipt against your own copy of the input without the service ever storing it. | Beginner | [Colab](https://colab.research.google.com/github/alexlulo/ego-cookbooks/blob/main/reproducible_decisions/reproducible_decisions.ipynb) |
| [Thresholds from your own traffic](thresholds_and_policies/thresholds_and_policies.py) | Route 48 labelled support tickets with one Choice, check how the probabilities line up with accuracy on this traffic, and let two products pick different thresholds from the same answers. | Beginner | [Colab](https://colab.research.google.com/github/alexlulo/ego-cookbooks/blob/main/thresholds_and_policies/thresholds_and_policies.ipynb) |
| [One request, many questions](batch_questions/batch_questions.py) | Ask ten questions about one policy document in a single request and one per request, three times each, and compare the answers, the billed requests and the time. | Beginner | [Colab](https://colab.research.google.com/github/alexlulo/ego-cookbooks/blob/main/batch_questions/batch_questions.ipynb) |
| [A coarser label when unsure](coarser_when_unsure/coarser_when_unsure.py) | Sort 48 city service requests into 24 request types, and when the top type is not probable enough, report the department that holds the most probability instead. | Beginner | [Colab](https://colab.research.google.com/github/alexlulo/ego-cookbooks/blob/main/coarser_when_unsure/coarser_when_unsure.ipynb) |
| [A gate in front of an agent's tool calls](tool_call_gate/tool_call_gate.py) | Before an operations agent runs a tool, ask whether to run it, wait for a person, or refuse; grade the gate and two rule-based gates on 30 labelled tool calls. | Intermediate | [Colab](https://colab.research.google.com/github/alexlulo/ego-cookbooks/blob/main/tool_call_gate/tool_call_gate.ipynb) |
| [Check a cheap extraction, escalate only what fails](extraction_cascade/extraction_cascade.py) | Extract five fields from 40 shipping notices with a small model, check each field with Ego, and send a notice to a larger model only when a check fires. | Intermediate | [Colab](https://colab.research.google.com/github/alexlulo/ego-cookbooks/blob/main/extraction_cascade/extraction_cascade.ipynb) |

To ask the service yourself, set `EGO_URL` and `EGO_API_KEY` and run with `EGO_COOKBOOK_MODE=live`.
