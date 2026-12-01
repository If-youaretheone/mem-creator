import test from "node:test";
import assert from "node:assert/strict";
import { evaluateSpecExpression, type EvaluationFact } from "../src/protocol/narrative-spec-evaluator.js";
import type { SpecExpression, SpecRef } from "../src/protocol/narrative-spec-types.js";

const source: SpecRef = { kind: "fact", id: "f1", revision: 1, hash: `sha256:${"b".repeat(64)}` };
const eq = (variableId: string, value: boolean): SpecExpression => ({ op: "eq", variableId, value });
const fact = (value: boolean): EvaluationFact => ({ presence: { status: "known", value }, refs: [source] });

test("finite expressions preserve unknown, conflict and not-applicable", () => {
  const unknown = { presence: { status: "unknown", reason: "not established", refs: [source] }, refs: [] } as const;
  const conflict = { presence: { status: "conflict", reason: "conflicting evidence", refs: [source] }, refs: [] } as const;
  const na = { presence: { status: "not_applicable", reason: "confirmed excluded", refs: [source] }, refs: [] } as const;
  assert.equal(evaluateSpecExpression(eq("x", true), {}).outcome, "unknown");
  assert.equal(evaluateSpecExpression({ op: "not", term: eq("x", true) }, { x: unknown }).outcome, "unknown");
  assert.equal(evaluateSpecExpression(eq("x", true), { x: conflict }).outcome, "conflict");
  assert.equal(evaluateSpecExpression(eq("x", true), { x: na }).outcome, "not_applicable");
  assert.deepEqual(evaluateSpecExpression(eq("x", true), { x: unknown }).refs, [source]);
});

test("all and any use decisive facts without treating missing data as false", () => {
  const facts = { a: fact(false), b: fact(true) };
  assert.equal(evaluateSpecExpression({ op: "all", terms: [eq("a", true), eq("missing", true)] }, facts).outcome, "false");
  assert.equal(evaluateSpecExpression({ op: "any", terms: [eq("b", true), eq("missing", true)] }, facts).outcome, "true");
  assert.equal(evaluateSpecExpression({ op: "all", terms: [eq("b", true), eq("missing", true)] }, facts).outcome, "unknown");
  assert.equal(evaluateSpecExpression({ op: "any", terms: [eq("a", true), eq("missing", true)] }, facts).outcome, "unknown");
  assert.equal(evaluateSpecExpression({ op: "in", variableId: "b", values: [true] }, facts).outcome, "true");
});
