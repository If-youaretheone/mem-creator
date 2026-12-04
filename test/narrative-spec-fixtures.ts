import assert from "node:assert/strict";
import { confirmSpecCandidate, convertSpecCandidate, type ConvertSpecInput } from "../src/protocol/narrative-spec-conversion.js";
import { compileConfirmedSpec, type ConfirmedSpec } from "../src/protocol/narrative-spec-runtime.js";
import { hashSpecBytes, hashSpecJson } from "../src/protocol/narrative-spec-hash.js";
import type { EvaluationFact, EvaluationOptions } from "../src/protocol/narrative-spec-evaluator.js";
import type { SpecAction, SpecComponent, SpecExpression, SpecIdentity, SpecRef, SpecRule, SpecValue } from "../src/protocol/narrative-spec-types.js";

export const identity: SpecIdentity = { entityId: "e", spaceId: "s", taskId: "t" };
export const ref = (id: string, revision = 1): SpecRef => ({ kind: "fact", id, revision, hash: hashSpecJson([id, revision]) });
export const known = (value: SpecValue, id = "observation"): EvaluationFact => ({ identity, presence: { status: "known", value }, refs: [ref(id)] });
export const unknown = (id = "missing"): EvaluationFact => ({ identity, presence: { status: "unknown", reason: "Evidence not established", refs: [ref(id)] }, refs: [] });
export const eq = (variableId: string, value: SpecValue): SpecExpression => ({ op: "eq", variableId, value });
export const action = (id: string, extra: Partial<SpecAction> = {}): SpecComponent => ({ id, kind: "action", content: { object: "production evidence", nature: "verify", preconditions: [], authorization: [], changeConditions: ["goal changes", "evidence changes"], ...extra } });
export const rule = (id: string, when: SpecExpression, actionIds: string[], extra: Partial<SpecRule> = {}): SpecComponent => ({ id, kind: "rule", content: { phaseId: "p", when, actionIds, derive: {}, ...extra } });
export const variable = (id: string, domain: SpecValue[] = [true, false]): SpecComponent => ({ id, kind: "variable", content: { domain } });
export const phase = (id = "p", order = 0): SpecComponent => ({ id, kind: "phase", content: { order } });
export function inputFor(components: SpecComponent[], split = false): ConvertSpecInput {
  const scope = { id: "fictional-task", description: "Only this authored finite scenario" };
  const texts = split ? ["守则：优先保护可恢复性。", "补充：按明示的阶段和比较条件行动。"] : ["必须有生产证据才能建议生产验收；证据不足先探明，不能拿样例替代。"];
  const sources = texts.map((text, i) => ({ id: `s${i}`, logicalId: `s${i}`, revision: 1, hash: hashSpecBytes(text), text, scope, kind: i === 0 ? "protocol" as const : "supplement" as const, createdAt: 1 }));
  return { identity, scope, sources, candidate: { protocolId: split ? "recoverability" : "production-evidence", protocolVersion: "1", scope, components },
    mappings: sources.map((s, i) => ({ id: `map${i}`, status: "mapped" as const, rationale: "Trusted fixture author confirms fidelity within this finite scenario", componentIds: components.map((c) => c.id), span: { id: s.id, revision: s.revision, hash: s.hash, start: 0, end: Buffer.byteLength(s.text), fragmentHash: s.hash } })) };
}
export async function approved(input: ConvertSpecInput): Promise<ConvertSpecInput> {
  const report = convertSpecCandidate(input);
  assert.ok(report.candidateHash);
  const receipt = await confirmSpecCandidate({ candidateHash: report.candidateHash, sourceHashes: report.sourceHashes, scope: input.scope, decision: "approved", credential: "fixture-author", createdAt: 1, authenticate: async (c) => c === "fixture-author" ? { reviewerId: "fixture-author" } : undefined });
  assert.equal(receipt.status, "confirmed");
  if (receipt.status !== "confirmed") throw new Error("unreachable");
  return { ...input, confirmations: [receipt.confirmation], verifyConfirmation: (c) => c === receipt.confirmation };
}
export async function compile(components: SpecComponent[], split = false): Promise<ConfirmedSpec> {
  const result = compileConfirmedSpec(await approved(inputFor(components, split)));
  assert.equal(result.status, "ready", JSON.stringify(result.report));
  if (result.status !== "ready") throw new Error("unreachable");
  return result.executable;
}
export const baseComponents = (): SpecComponent[] => [variable("ready"), phase(), action("accept"), rule("accept-rule", eq("ready", true), ["accept"])];
export function options(spec: ConfirmedSpec, facts: Record<string, EvaluationFact> = { ready: known(true) }): EvaluationOptions {
  return { snapshot: { identity, specHash: spec.spec.hash, sourceHashes: spec.sourceHashes, taskRevision: "b1", permissionVersion: "p1", ruleIndexVersion: "i1", ruleIndexStatus: "complete" }, facts,
    authorization: { version: "p1", canEvaluate: true, grants: [] }, budget: { maxStates: 40, maxEdges: 80, maxRules: 1000, maxBytes: 1000000, maxElapsedMs: 10000 }, now: () => 0 };
}
