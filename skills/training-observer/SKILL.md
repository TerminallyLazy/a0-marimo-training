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
          enum: [summary, observe, history, artifact_manifest]
        params:
          type: object
          additionalProperties: true
      required: [action]
---

# Monitor training

Call `{"action":"summary"}` to resolve the assigned run. Call `{"action":"observe","params":{"run":"<id>"}}` for its timestamped events, checkpoint manifests, log tail and lifecycle state. Use optimizer steps for comparisons. Report gaps and any loss of kernel connectivity. For changes, return findings to the delegating agent.

Use `history` with `run` and `stream` set to `events` or `log` to read from the beginning. Read `text`, then pass the returned `cursor` while `has_more` is true. Keep that cursor to follow new output later. Event text is JSON Lines. Concatenate page text before parsing a line split across pages. Each observer has an independent cursor.

Use `artifact_manifest` with `run` and the `artifact` name from `observe` for recorded filenames, byte sizes and SHA-256 checksums. Pass the returned `cursor` and `digest` on subsequent pages. These reads require the original runtime to be reachable.
