import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { formationEffects } from "../src/prompt-flow/protocol-effects.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { materializeBeforeTurnDecision, parseTurnUnderstanding } from "../src/protocol/semantic-decision.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { normalizeTurnOperations, normalizedOperations } from "../src/protocol/operation-normalization.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation, makeUnit, understandCurrentSignal } from "./helpers.js";

const policies = { defaultModel: "fake", default: { maxOutputTokens: "auto" as const } };

test("candidate formation exposes an independent ready plan and empty proposals are not_formed", () => {
  const ready = materializeCandidate({
    proposals: [candidateProposal()],
  });
  assert.equal(ready.candidateFormation?.status, "ready");
  assert.equal(ready.candidateFormation?.reasonCode, "candidate_ready");
  assert.deepEqual(ready.candidateFormation?.trace?.map((entry) => [entry.stage, entry.status]), [
    ["signal_understanding", "completed"],
    ["role_formation", "completed"],
  ]);
  assert.equal(formationEffects(ready).some((patch) =>
    patch.op === "upsert_narrative" && patch.item.status === "candidate",
  ), true);

  const empty = materializeCandidate({ proposals: [] });
  assert.equal(empty.candidateFormation?.status, "not_formed");
  assert.equal(empty.candidateFormation?.reasonCode, "empty_proposal");
  assert.equal(empty.candidateFormation?.trace?.at(-1)?.stage, "role_formation");
  assert.equal(empty.candidateFormation?.trace?.at(-1)?.status, "blocked");
  assert.equal(empty.candidateFormation?.patches, undefined);
});

test("non-blocking formation ambiguity does not prevent a candidate draft", () => {
  const decision = materializeCandidate({
    proposals: [candidateProposal()],
    ambiguities: ["It is unclear whether this should persist beyond the current task."],
  });
  assert.equal(decision.candidateFormation?.status, "ready");
  assert.ok(formationEffects(decision).length > 0);
  assert.deepEqual(decision.candidateFormation?.ambiguities, [
    "It is unclear whether this should persist beyond the current task.",
  ]);
});

test("an unresolved candidate scope produces a question and no proposal for that item", () => {
  const decision = materializeCandidate({
    // The formation contract omits the unresolved item's proposal. Sharing a
    // request ID alone must not suppress independently clear proposals.
    proposals: [],
    clarifications: [{
      kind: "scope",
      question: "Should this apply to the whole account or only the current task?",
    }],
  });
  assert.equal(decision.candidateFormation?.status, "needs_clarification");
  assert.equal(decision.candidateFormation?.reasonCode, "blocking_clarification");
  assert.equal(decision.candidateFormation?.trace?.at(-1)?.stage, "role_formation");
  assert.equal(decision.candidateFormation?.trace?.at(-1)?.status, "blocked");
  assert.equal(decision.candidateFormation?.clarifications?.length, 1);
  assert.equal(decision.candidateFormation?.clarifications?.[0]?.kind, "scope");
  assert.equal(decision.candidateFormation?.clarifications?.[0]?.question,
    "Should this apply to the whole account or only the current task?");
  assert.ok(decision.candidateFormation?.clarifications?.[0]?.entryId);
  assert.deepEqual(decision.candidateFormation?.clarifications?.[0]?.target,
    { kind: "formation", operation: "create_candidate" });
  assert.equal(decision.candidateFormation?.patches, undefined);
  assert.equal((decision.stagedPatches ?? []).some((patch) => patch.op === "upsert_narrative"), false);
});

test("an explicit opposite draft is stored as a candidate without OOC side effects", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    schemaVersion: 4,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    formationHint: {
      needed: true,
      mode: "candidate",
      sourceIndexes: [0],
      reason: "The user explicitly asks to keep this as a discussion draft.",
      confidence: 0.99,
    },
    comparison: {
      status: "resolved_ooc",
      reason: "The draft reverses the currently published reporting order.",
      confidence: 0.99,
      relatedRefIds: ["published-report-order"],
      witnesses: [{
        relation: "violates_constraint",
        dimension: "constraint",
        leftRefIds: ["published-report-order"],
        rightRefIds: [],
        explanation: "The draft asks for evidence before the conclusion.",
        confidence: 0.99,
      }],
      expressionType: "assertion",
      requestedScope: "entity",
      temporalRelation: "same_state",
      exemption: "none",
    },
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
  });
  client.enqueueFormation("formationHint", {
    schemaVersion: 2,
    depth: "direct",
    proposals: [{
      action: "supersede",
      targetItemId: "published-report-order",
      statement: "验收报告先给出必要证据，再说明结论",
      facet: "long_term_preference",
      roleReason: "This is an explicitly requested discussion draft.",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      exclusions: [],
      sourceIndexes: [0],
      evidenceQuotes: ["以后验收报告先给证据，再给结论；现在只保存为待讨论草稿。"],
      confidence: 0.99,
    }],
    ambiguities: [],
    blockingClarifications: [],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({
    id: "opposite-candidate-observation",
    content: "以后验收报告先给证据，再给结论；现在只保存为待讨论草稿。",
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({
    id: "opposite-candidate-raw",
    level: "raw",
    content: observation.content,
    sourceIds: [observation.id],
  }));
  document.narrative.items.push({
    id: "published-report-order",
    revision: 1,
    facet: "long_term_preference",
    statement: "验收报告先说明结论，再给出必要证据",
    confidence: 1,
    authority: "explicit",
    sourceIds: ["published-rule-raw"],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 1,
    updatedAt: observation.timestamp - 1,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });

  assert.deepEqual(client.requests().map((request) => request.purpose), [
    "signal_understanding",
    "role_formation",
  ]);
  assert.equal(decision.candidateFormation?.status, "ready");
  assert.equal(decision.probes?.length ?? 0, 0);
  assert.equal(decision.projectionDirectives?.length ?? 0, 0);
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  const candidatePatch = formationEffects(decision).find((patch) =>
    patch.op === "upsert_narrative" && patch.item.status === "candidate",
  );
  assert.equal(candidatePatch?.op, "upsert_narrative");
  if (candidatePatch?.op === "upsert_narrative") {
    assert.equal(candidatePatch.item.statement, "验收报告先给出必要证据，再说明结论");
  }
  assert.equal(document.narrative.items.find((item) => item.id === "published-report-order")?.status, "published");
});

test("operation result is rendered as authoritative persistence evidence", () => {
  const composer = new PromptComposer();
  const frames = composer.buildPromptFrameCandidates(
    { narrative: [], evidence: [], constraints: [], probes: [], withheldCount: 0 },
    {
      memoryOperationResult: {
        operation: "create_candidate",
        status: "failed",
        requestId: "request-1",
        entityId: "user-1",
        spaceId: "plain",
        protocolId: "plain",
        protocolVersion: "1",
        reason: "Candidate persistence failed.",
      },
    },
  );
  const frame = frames.find((candidate) => candidate.content.includes("Memory operation result (authoritative persistence outcome"));
  assert.ok(frame !== undefined);
  assert.match(frame.content, /authoritative persistence outcome/u);
  assert.match(frame.content, /Candidate persistence failed\./u);
  assert.match(frame.content, /This request made no change/u);
});

test("ready candidate is only prepared before reply and commits once after restart and host success", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "candidate-operation-result-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  client.enqueue({
    schemaVersion: 3,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    formationHint: {
      needed: true,
      mode: "candidate",
      sourceIndexes: [0],
      reason: "The message may define a durable preference, but the scope needs review.",
      confidence: 0.8,
    },
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
  });
  client.enqueueFormation("formationHint", {
    schemaVersion: 2,
    depth: "deliberative",
    proposals: [candidateProposal()],
    ambiguities: [],
  });
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 1_700_000_000_000 });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const runtime = new SessionRuntime(new PromptFlowController({
    engine,
    protocol,
    composer: new PromptComposer({ stableInstructions: [protocol.stableInstruction ?? ""] }),
    now: () => 1_700_000_000_000,
  }));
  const input = turnInput("candidate-operation-1", "以后每次验收都先给出最小可执行示例。", "session-candidate");

  const prepared = await runtime.prepare(input);
  assert.equal(prepared.decision.memoryOperationResult?.status, "prepared");
  assert.deepEqual(prepared.decision.memoryOperationResult?.trace?.map((entry) => [entry.stage, entry.status]), [
    ["signal_understanding", "completed"],
    ["role_formation", "completed"],
  ]);
  assert.ok(prepared.decision.memoryOperationResult?.itemId !== undefined);
  assert.equal(prepared.stagedPatches.some((patch) =>
    patch.op === "upsert_narrative" && patch.item.status === "candidate",
  ), true, "working effects preview the candidate without committing it");
  assert.ok(prepared.frames.some((frame) => frame.content.includes("Memory operation preparation (pending host success")));

  let document = await engine.open(input.context);
  const candidates = document.narrative.items.filter((item) => item.status === "candidate");
  assert.equal(candidates.length, 0);
  const preparation = document.sessions[0]?.preparations?.[0];
  assert.ok(preparation?.operationResult !== undefined);
  assert.ok(preparation?.operationTrace !== undefined);

  const restartedClient = new FakeLlmClient();
  const restartedEngine = new MemoryEngine(new JsonFileStore(root), { now: () => 1_700_000_000_000 });
  const restartedProtocol = createLlmMemoryProtocol({ client: restartedClient, policies });
  const restartedRuntime = new SessionRuntime(new PromptFlowController({
    engine: restartedEngine,
    protocol: restartedProtocol,
    composer: new PromptComposer({ stableInstructions: [restartedProtocol.stableInstruction ?? ""] }),
    now: () => 1_700_000_000_000,
  }));
  const restored = await restartedRuntime.prepare(input);
  assert.equal(restartedClient.requests().length, 0);
  assert.equal(restored.decision.memoryOperationResult?.status, "prepared");
  assert.equal(restored.decision.memoryOperationResult?.itemId, prepared.decision.memoryOperationResult?.itemId);
  document = await restartedEngine.open(input.context);
  assert.equal(document.narrative.items.filter((item) => item.status === "candidate").length, 0);
  const completed = await restartedRuntime.finish(restored, { finishReason: "complete", observations: [] });
  assert.equal(completed.operationResult?.status, "applied");
  assert.equal((await restartedRuntime.finish(restored, { finishReason: "complete", observations: [] })).operationResult?.itemId, completed.operationResult?.itemId);
  document = await restartedEngine.open(input.context);
  assert.equal(document.narrative.items.filter((item) => item.status === "candidate").length, 1);
});

test("formation failure reports failed and leaves no finish-gated candidate", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "candidate-operation-failure-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  client.enqueue({
    schemaVersion: 3,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    formationHint: {
      needed: true,
      mode: "candidate",
      sourceIndexes: [0],
      reason: "The message may define a durable preference.",
      confidence: 0.8,
    },
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
  });
  client.enqueueError(new Error("role formation transport failed"));
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 1_700_000_000_000 });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const runtime = new SessionRuntime(new PromptFlowController({
    engine,
    protocol,
    composer: new PromptComposer({ stableInstructions: [protocol.stableInstruction ?? ""] }),
    now: () => 1_700_000_000_000,
  }));
  const input = turnInput("candidate-operation-failed", "以后验收先给最小示例。", "session-failed");
  await assert.rejects(runtime.prepare(input));
  const document = await engine.open(input.context);
  assert.equal(document.narrative.tasks.length, 0, "required formation failure cannot create a Task");
  assert.equal(document.narrative.items.some((item) => item.status === "candidate"), false);
  assert.ok(document.units.some((unit) => unit.level === "raw" && unit.sourceIds.includes(input.userObservation.id)));
});

function materializeCandidate(options: {
  proposals: unknown[];
  ambiguities?: string[];
  clarifications?: Array<{ kind: "content" | "scope" | "target" | "authority"; question: string }>;
}) {
  const context = makeContext({ turnId: "candidate-semantic", sessionId: "candidate-semantic-session" });
  const observation = makeObservation({
    id: "candidate-semantic-observation",
    content: "以后每次验收都先给出最小可执行示例。",
    context,
  });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.units.push(makeUnit({
    id: "candidate-semantic-raw",
    level: "raw",
    content: observation.content,
    sourceIds: [observation.id],
  }));
  const understanding = parseTurnUnderstanding({
    schemaVersion: 2,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    formationHint: { needed: true, mode: "candidate", sourceIndexes: [0], confidence: 1 },
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
    events: [],
  });
  const input = { document, observation };
  const normalized = normalizeTurnOperations(understanding, input);
  const requestEntryId = normalizedOperations(normalized)[0]!.entry.entryId;
  const roles = parseTurnUnderstanding({ ...noOpUnderstanding(), roleProposals: options.proposals }).roleProposals;
  return materializeBeforeTurnDecision(
    { ...normalized, roleProposals: roles.map(({ continuationId: _retired, ...role }) => ({ ...role, requestEntryId })) },
    input,
    [],
    undefined,
    undefined,
    {
      formationMode: "candidate",
      ...(options.ambiguities === undefined ? {} : { formationAmbiguities: options.ambiguities }),
      ...(options.clarifications === undefined ? {} : { formationClarifications: options.clarifications.map((q) => ({ ...q, requestEntryId })) }),
    },
  );
}

function candidateProposal() {
  return {
    action: "new" as const,
    statement: "验收时先给出最小可执行示例",
    facet: "long_term_preference" as const,
    roleReason: "This is a possible durable response preference.",
    authority: "inferred" as const,
    basis: "observed_pattern" as const,
    scope: "entity" as const,
    exclusions: [],
    governingAxes: ["response_structure"],
    sourceIndexes: [0],
    evidenceQuotes: ["以后每次验收都先给出最小可执行示例。"],
    confidence: 0.82,
  };
}

function turnInput(id: string, content: string, sessionId: string) {
  const context = makeContext({ turnId: id, sessionId, now: 1_700_000_000_000 });
  const observation = makeObservation({ id, content, context, timestamp: context.now });
  return {
    context,
    userObservation: observation,
    transcript: {
      messages: [{ messageId: id, role: "user" as const, text: content, sourceIds: [id] }],
      visibleSourceIds: [id],
    },
  };
}
