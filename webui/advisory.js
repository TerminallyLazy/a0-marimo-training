// This view only submits a single, explicitly supplied record. Never watch agent turns.
import { getCsrfToken, invalidateCsrfToken } from "/js/api.js";
import { toastFrontendError } from "/components/notifications/notification-store.js";

const path = "/api/plugins/marimo_training/decision_advisory";
const routes = ["keep", "repair", "decline"];
const errors = {
  handoff: "Stop. Possible prior delivery conflicts with the recommendation. No action taken.",
  incomplete: "Stop. The stream is incomplete or uncertain.",
  normalization: "Stop. Normalization was not explicitly permitted.",
  input: "Enter one valid record and confirm its use.",
  prepare: "No score. Check the record and the offline preprocessing sandbox.",
  binding: "The saved decision assignment changed or is unavailable.",
  busy: "Another review is already in progress.",
};

function supportsAdvisory(binding, assignment) {
  return typeof assignment === "string" && /^[a-f0-9]{64}$/.test(assignment) &&
    binding?.source === "endpoint" && Boolean(binding.model) && binding.job === "custom" &&
    binding.minimum_confidence === 0.9 && binding.questions?.route?.type === "choice";
}

function display(result, ms, model) {
  if (result?.job !== "custom" || result.execution_authorized !== false) throw Error();
  if (result.status === "abstained" && !result.answers)
    return `Abstained · No recommendation · ${ms} ms`;
  const a = result.answers?.route;
  const probs = a?.probabilities;
  const p = probs?.[a?.answer];
  if (Object.keys(result.answers || {}).length !== 1 || !probs ||
      Object.keys(probs).length !== routes.length ||
      routes.some(k => !Number.isFinite(probs[k]) || probs[k] < 0 || probs[k] > 1) ||
      Math.abs(routes.reduce((sum, k) => sum + probs[k], 0) - 1) > 0.000151) throw Error();
  if (result.status !== "scored" || result.model !== model || result.source !== "endpoint" ||
      a?.type !== "choice" || !routes.includes(a.answer) || !Number.isFinite(p) || p < 0.9 || p > 1 ||
      (a.choice !== undefined && a.choice !== a.answer)) throw Error();
  const stop = a.answer === "decline" ? " · Stop" : " · No execution";
  return `Advice: ${a.answer} · ${(100 * p).toFixed(1)}% confidence · ${ms} ms${stop}`;
}

export function advisory(currentChat) {
  let pending = null;
  return {
    reviewAssignment: "", reviewInput: "", reviewConsent: false, reviewBusy: false, reviewResult: "",
    hasAdvisory() { return supportsAdvisory(this.decision, this.reviewAssignment); },
    clearReview() {
      pending?.abort();
      pending = null;
      this.reviewInput = this.reviewResult = "";
      this.reviewBusy = this.reviewConsent = false;
    },
    changeReview(text) {
      this.clearReview();
      this.reviewInput = text;
    },
    exampleReview(key) { this.changeReview(example(key)); },
    async scoreReview() {
      const chat = currentChat();
      if (pending || !chat || !this.hasAdvisory() || this.tab !== "Decision" || this.form ||
          this.reviewConsent !== true || !this.reviewInput.trim()) return;
      if (new TextEncoder().encode(this.reviewInput.replace(/\n$/, "")).length > 65536) {
        this.reviewConsent = false;
        toastFrontendError("One record can contain at most 65,536 UTF-8 bytes.", "Decision model");
        return;
      }
      const assignment = this.reviewAssignment;
      const model = this.decision.model;
      const ticket = new AbortController();
      pending = ticket;
      const valid = () => pending === ticket && currentChat() === chat &&
        this.reviewAssignment === assignment && this.decision?.model === model &&
        this.tab === "Decision" && !this.form && this.hasAdvisory();
      const record = this.reviewInput;
      this.reviewConsent = false;
      this.reviewBusy = true;
      this.reviewResult = "";
      const started = performance.now();
      const timeout = setTimeout(() => ticket.abort(), 45000);
      let reason = "No usable advisory result. Nothing was retried.";
      try {
        // fetchApi replays 403s. Use the same session/CSRF helper but a one-shot POST.
        const token = await getCsrfToken();
        if (!valid() || ticket.signal.aborted || !token) throw Error();
        const response = await fetch(path, {
          method: "POST", credentials: "same-origin", redirect: "error", cache: "no-store",
          signal: ticket.signal,
          headers: { "Content-Type": "application/json", "X-CSRF-Token": token },
          body: JSON.stringify({ chat, action: "decision_score", params: {
            job: "custom", record, approved: true, assignment,
          } }),
        });
        if (response.status === 403) invalidateCsrfToken();
        if (!response.ok) throw Error();
        const data = await response.json();
        if (!valid() || ticket.signal.aborted) throw Error();
        if (data.error || !data.result) {
          if (Object.hasOwn(errors, data.error)) reason = errors[data.error];
          throw Error();
        }
        this.reviewResult = display(data.result, Math.round(performance.now() - started), model);
      } catch {
        if (valid()) toastFrontendError(reason, "Decision model");
      } finally {
        clearTimeout(timeout);
        if (pending === ticket) {
          pending = null;
          this.reviewBusy = false;
          this.reviewInput = "";
        }
      }
    },
  };
}

// Invented records only. Loading an example does not contact a model.
function example(kind) {
  const id = "synthetic-palette-ajax-01";
  const name = "fixture_palette_read";
  const args = { topic: "cobalt" };
  const assistant = { role: "assistant" };
  if (kind === "marked") {
    assistant.content = `<tool_call>${JSON.stringify({ name, arguments: args })}</tool_call>`;
  } else {
    assistant.tool_calls = [{
      id: "fixture-1", type: "function", function: { name, arguments: JSON.stringify(args) },
    }];
  }
  return JSON.stringify({
    request: { id, tool_choice: "required", auto_heal: true, user: "Synthetic example: look up the color cobalt." },
    tools: { [name]: {
      type: "object", properties: { topic: { type: "string" } }, required: ["topic"], additionalProperties: false,
    } },
    assistant,
    trusted_delivery: kind === "uncertain" ? { handoff: "unknown", stream: "final" } : {
      handoff: "not_sent", stream: "final", current_request: id, complete_history: true, prior_events: [],
    },
    adapter: { allow_normalization: true },
  }, null, 2) + "\n";
}
