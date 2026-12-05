---
name: training-observer
description: "Monitor existing training runs, metrics, checkpoints and worker logs without notebook execution authority."
metadata:
  tool:
    name: training_observe
    parameters:
      type: object
      properties:
        action:
          type: string
          enum: [summary, observe]
        params:
          type: object
          additionalProperties: true
      required: [action]
---

# Monitor training

Call `{"action":"summary"}` to resolve the assigned run. Call `{"action":"observe","params":{"run":"<id>"}}` for its timestamped events, checkpoint manifests, log tail and lifecycle state. Use optimizer steps for comparisons. Report gaps and any loss of kernel connectivity. For changes, return findings to the delegating agent.
