---
name: decision-inference
description: "Score typed questions using the decision model selected for this Agent Zero project or chat."
metadata:
  tool:
    name: model_decide
    parameters:
      type: object
      properties:
        state:
          description: "Information available at decision time as text or JSON."
        job:
          type: string
          enum: [verification, tool_selection, retrieval, custom]
          description: "The job assigned by the user in Model Training."
      required: [job, state]
---

# Use the selected decision model

Call `model_decide` only for its assigned job. The user binds the questions and confidence threshold when applying the model. For verification provide `goal`, `evidence` and `allowed_checks`. For tool selection supply `request` and the actual permitted `allowed_tools`. For retrieval supply `request` and the user's authorized `allowed_sources`. Custom scoring takes the state defined by the user. Return to ordinary reasoning if the tool abstains. Check the acting agent's actual permissions before using a recommendation.

Use the probability for the relevant option. A decision tool provides evidence for the acting agent. User instructions, tool access, required approvals and project boundaries still govern the next action. Ask for clarification or use normal reasoning when inputs are ambiguous or the configured model is unavailable. A delegated agent can score a request without access to notebook Python or training controls. Inputs go to the decision runtime chosen by the user, either the notebook or an Unsloth Decision API. Using the tool does not create feedback examples.

## Practical questions

For a model trained on verification, supply the requested result and receipts already observed. Ask a choice question with options such as inspect the manifest, reload the adapter, score a real request, report completion, or gather more information. Follow the selected option only when it is supported by current tool access and the acceptance criterion. For tool routing, pass the names of available, policy-allowed tools. If the model selects an unavailable option or no match, the caller receives an abstention. For retrieval, distinguish project memory, project files, current context and clarification. Use a model evaluated for the selected task. Evaluate a proposed use on held-out local examples before automating it.
