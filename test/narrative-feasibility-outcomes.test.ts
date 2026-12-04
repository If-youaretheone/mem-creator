import assert from "node:assert/strict";
import test from "node:test";
import { NarrativeContractError } from "../src/protocol/narrative-model-contract.js";
import { feasibilityFailure, requireFeasibilityAcceptance, summarizeFeasibility, type FeasibilityStatus } from "./narrative-feasibility-outcomes.js";

const required = [{ id: "map", stage: "conversion" }, { id: "facts", stage: "facts" }, { id: "facts", stage: "readiness" }];
const allPassed = () => required.map((r) => ({ ...r, status: "passed" as const }));

test("outcome classification respects model, host binding and core boundaries", () => {
  const error = new NarrativeContractError("binding", "Mismatched exact IDs");
  assert.equal(feasibilityFailure(error, "model_output").status, "model_output_failure");
  assert.equal(feasibilityFailure(error, "test_binding").status, "test_binding_failure");
  assert.equal(feasibilityFailure(error, "core").status, "core_failure");
  const failure = feasibilityFailure(new Error("secret transport/config string"), "core");
  assert.equal(failure.status, "core_failure");
  assert.equal(failure.reason, "Error");
});

for (const status of ["model_output_failure", "transport_failure", "test_binding_failure", "core_failure", "blocked", "not_run"] as FeasibilityStatus[]) {
  test(`acceptance retains ${status} and does not report passed`, () => {
    const outcomes = allPassed().map((o, i) => i === 0 ? { ...o, status } : o);
    const summary = summarizeFeasibility(outcomes, required);
    assert.equal(summary.status, ["blocked", "not_run"].includes(status) ? "incomplete" : "failed");
    assert.equal(summary.counts[status], 1);
    assert.throws(() => requireFeasibilityAcceptance(summary));
    requireFeasibilityAcceptance(summary, true);
    assert.notEqual(summary.status, "passed");
  });
}

test("missing checks remain not_run; passed extraction cannot hide blocked readiness", () => {
  const summary = summarizeFeasibility([allPassed()[0]!], required);
  assert.equal(summary.status, "incomplete");
  assert.equal(summary.counts.not_run, 2);
  assert.equal(summary.missing.length, 2);
  const blocked = summarizeFeasibility(allPassed().map((o) => o.stage === "readiness" ? { ...o, status: "blocked" as const } : o), required);
  assert.equal(blocked.counts.passed, 2);
  assert.equal(blocked.counts.blocked, 1);
  assert.equal(blocked.counts.model_output_failure, 0);
});

test("only a complete passing acceptance matrix passes; duplicate/empty/foreign matrices fail closed", () => {
  const summary = summarizeFeasibility(allPassed(), required);
  assert.equal(summary.status, "passed");
  requireFeasibilityAcceptance(summary);
  assert.throws(() => summarizeFeasibility([], []));
  assert.throws(() => summarizeFeasibility([], [required[0]!, required[0]!]));
  assert.throws(() => summarizeFeasibility([allPassed()[0]!, allPassed()[0]!], required));
  assert.throws(() => summarizeFeasibility([{ id: "other", stage: "facts", status: "passed" }], required));
  assert.equal(summarizeFeasibility([], required).status, "incomplete");
});
