---
name: marimo-pair
description: "Work with a live marimo or molab kernel from the Model Training canvas. Edit cells, inspect state and update widgets."
metadata:
  tool:
    name: marimo_pair
    parameters:
      type: object
      properties:
        action:
          type: string
          enum: [browse, widget, widgets, summary, cells, probe, help, execute, cell, run_cell, delete_cell, save, preview]
        params:
          type: object
          additionalProperties: true
      required: [action]
---

# Pair on a notebook

Call `marimo_pair` with `{"action":"summary"}` and select the notebook ID from this project. The user connects a local or hosted kernel from the canvas. **Allow agent and subagent execution** is on by default and honors the saved choice. Never request a Pair token in chat. Preserve the selected ID across tasks and refresh the listing after reconnect.

Use `{"action":"help","params":{"notebook":"<id>"}}` once for each kernel. Inspect cells with `cells`. To change a cell, send `cell` with `notebook`, `cell`, its exact `revision` and new `code`. Omit the cell ID to create one. A revision conflict requires a fresh read. `run_cell` and `delete_cell` also take the current revision. Use `save` after a hosted edit when supported.

Use `execute` with `notebook` and `code` for live Python, Code Mode, package management and widget updates. For example, after inspecting a slider named `length`, use `import marimo._code_mode as cm\nasync with cm.get_context() as ctx:\n    ctx.set_ui_value(length, 64)`. Variables that must persist belong in cells. Do not edit an open notebook file on disk. Check package results in a separate call before using imports. Read [upstream examples](reference/upstream.md) for reactive dependency rules and package APIs. The plugin handles the transport and credentials.

A read-only delegated monitor loads **training-observer**. A trainer loads **unsloth-training**. Pass the precise notebook and run IDs to each subagent.
