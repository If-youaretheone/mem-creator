import assert from "node:assert/strict";
import test from "node:test";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { materializeBeforeTurnDecision, parseTurnUnderstanding } from "../src/protocol/semantic-decision.js";
import { clarificationEntries, normalizeTurnOperations, normalizedAnswers, normalizedEntry,
  normalizedOperations } from "../src/protocol/operation-normalization.js";
import { operationOutcome } from "../src/protocol/operation-outcomes.js";
import { validateOperationContinuation } from "../src/prompt-flow/operation-continuation.js";
import { formationEffects } from "../src/prompt-flow/protocol-effects.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeObservation, makeUnit, understandCurrentSignal } from "./helpers.js";

const text = "日期用中文年月日，责任人为小李";
const hint = { needed: true, mode: "new" as const, sourceIndexes: [0], reason: "Explicit lasting rule", confidence: 1 };
const lifecycle = { action: "delete" as const, itemId: "rule", revision: 1, sourceIndexes: [0], evidenceQuotes: [text], confidence: 1 };
const candidate = { action: "confirm" as const, targets: [], targetReference: "that draft", sourceIndexes: [0], evidenceQuotes: [text], confidence: 1 };
const role = { action: "new" as const, statement: "日期用中文年月日", facet: "long_term_preference" as const,
  scope: "entity" as const, authority: "explicit" as const,
  basis: "explicit_statement" as const, roleReason: "Reporting preference", exclusions: [],
  sourceIndexes: [0], evidenceQuotes: [text], confidence: 1, eventIndexes: [], governingAxes: [] };
const pending = [
  { entryId: "date", question: "日期怎么写？", target: { kind: "formation", operation: "integrate_memory" } },
  { entryId: "owner", question: "责任人是谁？", target: { kind: "formation", operation: "integrate_memory" } },
  { entryId: "scope", question: "用于哪些报告？", target: { kind: "operation" } },
];
function input(entries: unknown[] = []) {
  const observation = makeObservation({ content: text,
    ...(entries.length === 0 ? {} : { metadata: { clarificationOrigin: { target: { kind: "operations", entries } } } }) });
  return { document: createEmptyMemoryDocument("user-1", observation.timestamp), observation };
}
const parse = (extra: object = {}) => parseTurnUnderstanding({ ...noOpUnderstanding(), ...extra });
const resolution = (entryId = "date", operationPaths = ["operations[0]"], outcome: "resolved" | "cancelled" | "unclear" = "resolved") =>
  ({ entryId, outcome, operationPaths, evidenceQuotes: [text] });

test("mixed legacy and array requests retain their own paths before formation and through enrichment", () => {
  const turn = input();
  const normalized = normalizeTurnOperations(parse({ formationHint: hint, lifecycle,
    operations: [{ kind: "candidate_decision", proposal: candidate }] }), turn);
  assert.deepEqual(normalizedOperations(normalized).map(({ entry }) => entry.originPaths),
    [["operations[0]"], ["formationHint"], ["lifecycle"]]);
  for (const key of ["formationHint", "lifecycle", "candidateDecision", "operationClarification"])
    assert.equal(Object.hasOwn(normalized, key), false, key);
  const ids = normalizedOperations(normalized).map(({ entry }) => entry.entryId);
  const enriched = normalizeTurnOperations({ ...normalized, promptNotes: ["more evidence"] }, turn);
  assert.deepEqual(normalizedOperations(enriched).map(({ entry }) => entry.entryId), ids);
  const decision = materializeBeforeTurnDecision(enriched, turn, []);
  for (const id of ids) assert.ok(decision.operationOutcomes?.some((entry) => entry.entryId === id));
  assert.throws(() => normalizeTurnOperations(enriched, { ...turn, observation: { ...turn.observation, id: "other" } }), /another turn/);
  assert.throws(() => normalizedOperations(JSON.parse(JSON.stringify(normalized))), /Normalize requests/);
});

test("same JSON is not proof of shared request identity; independent mixed entries remain independent", () => {
  assert.throws(() => normalizeTurnOperations(parse({ formationHint: hint,
    operations: [{ kind: "formation", hint }] }), input()), /Ambiguous duplicate/);
  const normalized = normalizeTurnOperations(parse({ formationHint: hint,
    operations: [{ kind: "formation", hint: { ...hint, reason: "Independent rule" } }] }), input());
  assert.equal(new Set(normalizedOperations(normalized).map(({ entry }) => entry.entryId)).size, 2);
});

test("enrichment cannot rewrite registered requests, answers or their authenticated origin", () => {
  const turn = input([pending[0]]);
  const make = () => normalizeTurnOperations(parse({ operations: [{ kind: "formation", hint }],
    clarificationResolutions: [resolution()] }), turn);
  const changed = make();
  changed.operations[0]!.kind === "formation" && (changed.operations[0]!.hint.reason = "Changed after registration");
  assert.throws(() => normalizeTurnOperations(changed, turn), /registered request changed/);
  const answer = make();
  answer.clarificationResolutions![0]!.evidenceQuotes.push("forged evidence");
  assert.deepEqual(normalizedAnswers(answer).resolutions.get("date")!.evidenceQuotes, [text]);
  assert.deepEqual(normalizedOperations(answer)[0]!.entry.answer!.evidenceQuotes, [text]);
  assert.throws(() => normalizeTurnOperations(answer, turn), /checked answers/);
  assert.throws(() => normalizeTurnOperations({ ...make(), formationHint: hint }, turn), /checked answers/);
  assert.throws(() => normalizeTurnOperations(make(), input([pending[1]])), /checked answers/);
  const normalized = make();
  const requestEntryId = normalizedOperations(normalized)[0]!.entry.entryId;
  const enriched = normalizeTurnOperations({ ...normalized, roleProposals: [{ ...role, requestEntryId }] }, turn);
  assert.throws(() => normalizeTurnOperations({ ...enriched, roleProposals: [] }, turn), /removed/);
  enriched.roleProposals[0]!.statement = "Changed after registration";
  assert.throws(() => normalizeTurnOperations(enriched, turn), /registered role proposal changed/);
});

test("one request may own clear children and a separate unanswered proposition without cancelling the clear effects", () => {
  const turn = input();
  turn.document.units.push(makeUnit({ id: "parent-raw", level: "raw", content: text, sourceIds: [turn.observation.id] }));
  const normalized = normalizeTurnOperations(parse({ operations: [{ kind: "formation", hint }] }), turn);
  const requestEntryId = normalizedOperations(normalized)[0]!.entry.entryId;
  const decision = materializeBeforeTurnDecision({ ...normalized, roleProposals: [{ ...role, requestEntryId }] }, turn,
    [], undefined, undefined, { formationClarifications: [{ requestEntryId, kind: "scope", question: "责任人适用于哪些报告？" }] });
  const parent = decision.operationOutcomes!.find((entry) => entry.entryId === requestEntryId)!;
  const clear = decision.operationOutcomes!.find((entry) => entry.originPaths.includes("roleProposals[0]"))!;
  assert.equal(parent.status, "needs_clarification");
  assert.equal(clear.parentEntryId, parent.entryId);
  assert.equal(clear.status, "prepared");
  assert.ok(clear.effectKeys.length > 0);
  assert.ok(formationEffects(decision).some((patch) => patch.op === "upsert_narrative" && patch.item.statement === role.statement));
  assert.deepEqual(decision.pendingClarifications?.map((entry) => entry.entryId), [parent.entryId]);
});

test("all external compiler slots receive identities, including later comparison and Probe enrichment", () => {
  const turn = input();
  const external = parse({ retrieval: { needed: true, queries: [{ text, includeRaw: false, reason: "Find rule", confidence: 1 }] },
    memoryActions: [{ kind: "remember", authority: "explicit", content: text, facet: "long_term_preference", scope: "entity", confidence: 1 }],
    events: [{ relation: "create", kind: "fact", summary: text, sourceIndexes: [0], confidence: 1 }],
    linkedTask: { action: "read", sourceTaskIds: [], confidence: 1 },
    review: { intent: "memory_lookup", query: text, confidence: 1 },
    protocolObservation: { status: "observed", confidence: 1 },
    probe: { question: "Which?", reason: "Missing target", confidence: 1 },
    comparison: { status: "not_relevant", reason: "Independent", confidence: 1 },
    probeResolutions: [{ probeId: "p", outcome: "dismiss", decision: text, sourceIndexes: [0], confidence: 1 }],
    profileRead: { status: "resolved", candidateItemIds: [], reason: "No profile needed", confidence: 1 } });
  const normalized = normalizeTurnOperations(external, turn);
  for (const path of ["task", "memoryActions[0]", "events[0]", "linkedTask", "review", "protocolObservation",
    "retrieval.queries[0]", "probe", "comparison", "probeResolutions[0]", "profileRead"])
    assert.ok(normalizedEntry(normalized, path), path);
  const id = normalizedEntry(normalized, "comparison")!.entryId;
  const enriched = normalizeTurnOperations({ ...normalized,
    comparison: { ...normalized.comparison!, reason: "Grounded evidence" },
    probeResolutions: [...normalized.probeResolutions!, { probeId: "p2", outcome: "dismiss", decision: text, sourceIndexes: [0], confidence: 1 }] }, turn);
  assert.equal(normalizedEntry(enriched, "comparison")!.entryId, id);
  assert.ok(normalizedEntry(enriched, "probeResolutions[1]"));
});

test("legacy answer fields convert once; equal dual representation settles one mapping", () => {
  const raw = parse({ operations: [{ kind: "lifecycle", continuationId: "scope", proposal: lifecycle }],
    clarificationResolutions: [resolution("scope")] });
  assert.equal("continuationId" in raw.operations![0]!, false);
  const normalized = normalizeTurnOperations(raw, input(pending));
  assert.equal(normalizedAnswers(normalized).resolutions.size, 1);
  assert.equal(normalizedOperations(normalized)[0]!.entry.answer?.entryId, "scope");
  assert.throws(() => parse({ operations: [{ kind: "lifecycle", continuationId: "scope", proposal: lifecycle }],
    clarificationResolutions: [resolution("date")] }), /Conflicting legacy/);
  assert.throws(() => parse({ operations: [{ kind: "formation", continuationId: "date", hint }] }), /no current answer evidence/);
});

for (const [name, mapping, entries] of [
  ["unknown owner", [resolution("forged")], pending],
  ["missing path", [resolution("date", ["operations[9]"])], pending],
  ["empty resolved", [resolution("date", [])], pending],
  ["cancel with effects", [resolution("date", ["operations[0]"], "cancelled")], pending],
  ["unclear with effects", [resolution("date", ["operations[0]"], "unclear")], pending],
  ["two owners of one output", [resolution("date"), resolution("owner")], pending],
  ["duplicate mapping", [resolution(), resolution()], pending],
  ["duplicate pending", [resolution()], [pending[0], pending[0]]],
  ["historical evidence", [{ ...resolution(), evidenceQuotes: ["not in this answer"] }], pending],
] as const) {
  test(`answer normalization rejects ${name}`, () => {
    assert.throws(() => normalizeTurnOperations(parse({ operations: [{ kind: "formation", hint }],
      clarificationResolutions: mapping }), input([...entries])));
  });
}

test("partial answer, cancellation and omission preserve separate pending ownership", () => {
  const turn = input(pending);
  turn.document.units.push(makeUnit({ id: "answer-raw", level: "raw", content: text, sourceIds: [turn.observation.id] }));
  const normalized = normalizeTurnOperations(parse({ operations: [{ kind: "formation", hint }],
    clarificationResolutions: [resolution(), resolution("owner", [], "cancelled")] }), turn);
  const requestId = normalizedOperations(normalized)[0]!.entry.entryId;
  const enriched = normalizeTurnOperations({ ...normalized, roleProposals: [{ ...role, requestEntryId: requestId }] }, turn);
  assert.equal(normalizedEntry(enriched, "roleProposals[0]")?.answer?.entryId, "date");
  const decision = materializeBeforeTurnDecision(enriched, turn, []);
  assert.ok(decision.operationOutcomes?.some((entry) => entry.originPaths.includes("continuation:date") && entry.reasonCode === "clarification_resolved"));
  assert.ok(decision.operationOutcomes?.some((entry) => entry.originPaths.includes("continuation:owner") && entry.reasonCode === "clarification_cancelled"));
  assert.deepEqual(decision.pendingClarifications?.map((entry) => entry.target), [pending[2]!.target]);
});

test("resolved declaration without a real compiled effect remains pending", () => {
  const turn = input([pending[0]]);
  const decision = materializeBeforeTurnDecision(parse({ operations: [{ kind: "formation", hint }],
    clarificationResolutions: [resolution()] }), turn, []);
  assert.ok(decision.operationOutcomes?.some((entry) => entry.reasonCode === "clarification_unanswered"));
  assert.equal(decision.pendingClarifications?.length, 1);
});

test("unclear and omitted answers never manufacture formation or authorization", () => {
  for (const mappings of [[], [resolution("date", [], "unclear")]]) {
    const turn = input([pending[0]]);
    const decision = materializeBeforeTurnDecision(parse({ clarificationResolutions: mappings }), turn, []);
    assert.equal(decision.operationOutcomes?.filter((entry) => entry.kind === "role").length, 0);
    assert.equal(decision.pendingClarifications?.length, 1);
    assert.equal(decision.stagedPatches?.filter((patch) => patch.op === "upsert_narrative").length ?? 0, 0);
  }
});

test("child cannot replace the checked request's answer owner", () => {
  const turn = input(pending);
  const requestId = operationOutcome(`${turn.observation.id}\0${turn.observation.context.turnId}`,
    "operations[0]", { kind: "role", action: "form" }).entryId;
  assert.throws(() => normalizeTurnOperations(parse({ operations: [{ kind: "formation", hint }],
    roleProposals: [{ ...role, requestEntryId: requestId }],
    clarificationResolutions: [resolution(), resolution("owner", ["roleProposals[0]"])] }), turn), /Child answer owner conflicts/);
});

test("frozen lifecycle answer rejects a different operation kind before compilation", () => {
  assert.throws(() => normalizeTurnOperations(parse({ operations: [{ kind: "formation", hint }],
    clarificationResolutions: [resolution()] }), input([{ ...pending[0], target: { kind: "formation",
      lifecycle: { action: "delete", targets: [] } } }])), /kind conflicts/);
});

test("old singleton origin exposes only its explicit compatibility alias", () => {
  const turn = input();
  turn.observation.metadata = { clarificationOrigin: { question: "Which?", target: { kind: "formation", mode: "new" } } };
  assert.deepEqual(clarificationEntries(turn).map((entry) => entry.entryId), ["formation"]);
  const normalized = normalizeTurnOperations(parse({ formationHint: hint,
    clarificationResolutions: [resolution("formation", ["formationHint"])] }), turn);
  assert.equal(normalizedEntry(normalized, "formationHint")!.answer?.entryId, "formation");
  assert.equal(normalizedEntry(normalized, "operations[0]"), undefined, "internal index is not a legacy path alias");
});

for (const resultKind of ["proposal", "question"] as const) for (const id of [undefined, "forged", "valid"] as const) {
  test(`formation ${resultKind} requires a disclosed request ID (${id ?? "missing"}) even for a singleton`, async () => {
    const client = new FakeLlmClient();
    client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6, operations: [{ kind: "formation", hint }] });
    const payload = { schemaVersion: 2, depth: "direct", ambiguities: [],
      proposals: resultKind === "proposal" ? [{ ...role, ...(id === undefined ? {} : { requestEntryId: id }) }] : [],
      blockingClarifications: resultKind === "question" ? [{ kind: "content", question: "Which date?",
        ...(id === undefined ? {} : { requestEntryId: id }) }] : [] };
    if (id === "valid") {
      for (const entry of [...payload.proposals, ...payload.blockingClarifications]) delete entry.requestEntryId;
      client.enqueueFormation("operations[0]", payload);
    } else client.enqueue(payload);
    const decision = await understandCurrentSignal(createLlmMemoryProtocol({ client,
      policies: { defaultModel: "fake", default: { maxOutputTokens: "auto" } } }), input());
    assert.equal(client.requests().filter((request) => request.purpose === "role_formation").length, 1);
    assert.equal(decision.diagnostics?.status, id === "valid" ? "ok" : "failed");
    if (id !== "valid") assert.equal(decision.stagedPatches?.length ?? 0, 0);
  });
}

test("continuation child shares its pending parent; orphan request is rejected and support grants no answer ID", () => {
  const parent = operationOutcome("turn", "parent", { kind: "role", action: "form" }, { status: "needs_clarification" });
  const child = operationOutcome("turn", "child", { kind: "role", action: "new" }, { status: "needs_clarification", parentEntryId: parent.entryId });
  const capsule = { sourceIds: [], stagedPatches: [], deferredRoutingPatches: [], operationOutcomes: [parent, child],
    pendingClarifications: [{ kind: "content", entryId: parent.entryId, question: "Which?" }] };
  assert.doesNotThrow(() => validateOperationContinuation(capsule));
  assert.throws(() => validateOperationContinuation({ ...capsule, operationOutcomes: [parent, { ...child, parentEntryId: undefined }] }), /not pending/);
  const support = operationOutcome("turn", "comparison", { kind: "comparison", action: "compare" }, { purpose: "support", status: "needs_clarification" });
  const validated = validateOperationContinuation({ ...capsule, operationOutcomes: [parent, child, support] });
  assert.deepEqual(validated.pendingClarifications?.map((entry) => entry.entryId), [parent.entryId]);
});
