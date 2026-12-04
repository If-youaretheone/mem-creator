import assert from "node:assert/strict";
import test from "node:test";

import { getNarrativeState, createNarrativeSpace } from "../src/core/narrative-spaces.js";
import type { NarrativeItem, SegmentRecord, TaskState } from "../src/core/types.js";
import { createEntrustProtocol } from "../src/protocol/EntrustProtocol.js";
import { DDP_PROTOCOL_DRIVER } from "../src/protocol/DdpProtocol.js";
import {
  NarrativeProtocolRegistry,
  type NarrativeProtocolDriver,
} from "../src/protocol/NarrativeProtocolDriver.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { FakeLlmClient, noOpSegmentUnderstanding, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation, makeUnit, understandCurrentSignal } from "./helpers.js";

test("Entrust uses the exact space protocol and discloses only that protocol's narrative", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    comparison: {
      status: "not_relevant",
      reason: "The shared observation does not compare against the existing DDP role.",
      confidence: 0.99,
      relatedRefIds: [],
      witnesses: [],
    },
    roleProposals: [{
      action: "new",
      statement: "DDP local conclusion",
      facet: "long_term_preference",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      exclusions: [],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  });
  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [driver("ddp", "7", "DDP")],
  });
  const context = makeContext({ narrativeSpaceId: "ddp", taskId: "ddp-task" });
  const observation = makeObservation({ id: "current-ddp", content: "shared observation", context });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "7",
    now: context.now,
  }));
  document.units.push(makeUnit({
    id: "raw-current-ddp",
    level: "raw",
    content: observation.content,
    sourceIds: [observation.id],
  }));
  document.narrative.tasks.push(task("plain-task", "Plain private task"));
  document.narrative.items.push(item("plain-role", "Plain private role", "raw-current-ddp"));
  getNarrativeState(document, "ddp").tasks.push(task("ddp-task", "DDP visible task"));
  getNarrativeState(document, "ddp").items.push(item("ddp-role", "DDP visible role", "raw-current-ddp"));

  const decision = await understandCurrentSignal(protocol, { document, observation });

  assert.equal(client.requests().length, 1);
  const prompt = client.requests()[0]?.messages.map((message) => message.content).join("\n") ?? "";
  assert.match(prompt, /DDP current signal guidance/u);
  assert.match(prompt, /DDP comparison guidance/u);
  assert.match(prompt, /NARRATIVE_PROTOCOL_V1\n\{"id":"ddp","version":"7"\}/u);
  assert.match(prompt, /DDP visible task/u);
  assert.match(prompt, /DDP visible role/u);
  assert.doesNotMatch(prompt, /Plain private task/u);
  assert.doesNotMatch(prompt, /Plain private role/u);
  assert.equal(decision.patches?.some((patch) =>
    patch.op === "upsert_narrative" && patch.spaceId === "ddp" && patch.item.statement === "DDP local conclusion"
  ), true);
});

test("DDP guidance matches the current single-source grounding contract", () => {
  assert.match(DDP_PROTOCOL_DRIVER.currentSignalGuidance, /only CURRENT_MESSAGE_V1 sourceIndexes \[0\]/u);
  assert.match(DDP_PROTOCOL_DRIVER.currentSignalGuidance, /numbered multi-source ledger/u);
  assert.doesNotMatch(DDP_PROTOCOL_DRIVER.currentSignalGuidance, /or another disclosed source index/u);
});

test("protocol guidance drives formation and closed-segment cognition through the same LLM path", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 3,
    formationHint: { needed: true, sourceIndexes: [0], reason: "durable evidence", confidence: 0.9 },
  });
  client.enqueueFormation("formationHint", { schemaVersion: 1, depth: "direct", proposals: [], ambiguities: [] });
  client.enqueue(noOpSegmentUnderstanding());
  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [driver("ddp", "1", "DDP")],
  });
  const context = makeContext({ narrativeSpaceId: "ddp", taskId: "ddp-task" });
  const observation = makeObservation({ id: "ddp-message", content: "protocol evidence", context });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    now: context.now,
  }));
  document.units.push(makeUnit({ id: "raw-ddp", level: "raw", sourceIds: [observation.id] }));
  getNarrativeState(document, "ddp").tasks.push(task("ddp-task", "DDP task"));

  await understandCurrentSignal(protocol, { document, observation });
  await protocol.understand({
    kind: "closed_segment",
    document,
    context,
    segment: segment("ddp-segment", "ddp-task", context.sessionId, "raw-ddp", context.now),
    observations: [observation],
    closeStatus: "suspended",
  });

  const [signal, formation, closed] = client.requests();
  assert.match(signal?.messages[1]?.content ?? "", /DDP current signal guidance/u);
  assert.match(signal?.messages[1]?.content ?? "", /"schemaVersion": 6/u);
  assert.match(signal?.messages[1]?.content ?? "", /"task": \{"relation"/u);
  assert.match(signal?.messages[2]?.content ?? "", /DDP formation routing guidance/u);
  assert.match(signal?.messages[2]?.content ?? "", /"kind":"formation"/u);
  assert.match(signal?.messages[3]?.content ?? "", /DDP comparison guidance/u);
  assert.match(signal?.messages[3]?.content ?? "", /resolved_ooc/u);
  assert.match(formation?.messages[1]?.content ?? "", /DDP role formation guidance/u);
  assert.match(formation?.messages[1]?.content ?? "", /"schemaVersion": 2/u);
  assert.match(formation?.messages[1]?.content ?? "", /"proposals":/u);
  assert.match(closed?.messages[1]?.content ?? "", /DDP closed segment guidance/u);
  assert.match(closed?.messages[1]?.content ?? "", /"schemaVersion": 4/u);
  assert.match(closed?.messages[1]?.content ?? "", /"checkpoint":/u);
  for (const request of [signal, formation, closed]) {
    assert.match(
      request?.messages.find((message) => message.content.startsWith("NARRATIVE_PROTOCOL_V1"))?.content ?? "",
      /"id":"ddp","version":"1"/u,
    );
  }
});

test("B1-C2-A returns a grounded DDP observation without memory side effects", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    protocolObservation: {
      status: "observed",
      coordinates: [
        { axis: "action_stage", value: "implementation before verification", sourceIndexes: [0], confidence: 0.91 },
        { axis: "cognitive_depth", value: "application", sourceIndexes: [0], confidence: 0.84 },
      ],
      evidence: [{
        dimension: "problem_definition",
        statement: "A bottleneck was noticed, but no causal measurement was supplied.",
        sourceIndexes: [0],
        confidence: 0.88,
      }],
      breakpoints: [{
        axis: "thought_action",
        statement: "The proposal moved to implementation before root-cause verification.",
        sourceIndexes: [0],
        confidence: 0.8,
      }],
      unknowns: ["segment latency distribution"],
      suggestions: ["Measure latency by workflow stage before committing to the queue design."],
      confidence: 0.86,
    },
  });
  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [DDP_PROTOCOL_DRIVER],
  });
  const context = makeContext({ narrativeSpaceId: "ddp", taskId: "ddp-task" });
  const observation = makeObservation({
    id: "ddp-observed-turn",
    content: "审批模块响应很慢，我已经开始接入消息队列，但还没有测量各环节延迟。",
    context,
  });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    now: context.now,
  }));
  document.units.push(makeUnit({ id: "ddp-observed-raw", level: "raw", sourceIds: [observation.id] }));

  const result = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(result.protocolObservation?.protocolId, "ddp");
  assert.equal(result.protocolObservation?.status, "observed");
  assert.equal(result.protocolObservation?.breakpoints[0]?.axis, "thought_action");
  assert.deepEqual(result.protocolObservation?.evidence[0]?.sourceIndexes, [0]);
  assert.deepEqual(result.patches, []);
  assert.deepEqual(result.probes, []);
  assert.match(client.requests()[0]?.messages[1]?.content ?? "", /four interacting lenses/u);
});

test("B1-C2-A downgrades undisclosed DDP evidence to unresolved instead of leaking it", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    protocolObservation: {
      status: "observed",
      coordinates: [{ axis: "maturity", value: "verified", sourceIndexes: [3], confidence: 0.99 }],
      evidence: [],
      breakpoints: [],
      unknowns: [],
      suggestions: [],
      confidence: 0.99,
    },
  });
  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [driver("ddp", "1", "DDP")],
  });
  const context = makeContext({ narrativeSpaceId: "ddp" });
  const observation = makeObservation({ id: "ddp-undisclosed-turn", context });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    now: context.now,
  }));

  const result = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(result.protocolObservation?.status, "unresolved");
  assert.deepEqual(result.protocolObservation?.coordinates, []);
  assert.match(result.warnings?.join(" ") ?? "", /undisclosed source indexes/u);
});

test("B1-C2-B projects a grounded DDP observation into the turn prompt without changing the epoch", () => {
  const composer = new PromptComposer({ stableInstructions: ["Stable memory protocol"] });
  const view = {
    narrative: [],
    evidence: [],
    constraints: [],
    probes: [],
    withheldCount: 0,
  };
  const decision = {
    protocolObservation: {
      protocolId: "ddp",
      sourceIds: ["raw-current-ddp"],
      status: "observed" as const,
      coordinates: [{
        axis: "action_stage",
        value: "implementation before verification",
        sourceIndexes: [0],
        confidence: 0.9,
      }],
      evidence: [{
        dimension: "verification",
        statement: "No repeatable customer-facing evidence was supplied.",
        sourceIndexes: [0],
        confidence: 0.9,
      }],
      breakpoints: [{
        axis: "thought_action",
        statement: "The implementation claim is ahead of the verification evidence.",
        sourceIndexes: [0],
        confidence: 0.85,
      }],
      unknowns: ["failure recovery evidence"],
      suggestions: ["Run one repeatable failure-and-retry check."],
      confidence: 0.88,
    },
  };
  const baseline = composer.buildPromptFrames(view, {});
  const frames = composer.buildPromptFrames(view, decision);
  const observationFrame = frames.find((frame) => frame.content.includes("DDP current observation"));
  assert.ok(observationFrame !== undefined);
  assert.equal(observationFrame?.stability, "turn");
  assert.equal(observationFrame?.kind, "evidence");
  assert.match(observationFrame?.content ?? "", /implementation before verification/u);
  assert.match(observationFrame?.content ?? "", /failure-and-retry/u);
  assert.deepEqual(observationFrame?.sourceIds, ["raw-current-ddp"]);
  assert.equal(composer.hashStablePrefix(frames), composer.hashStablePrefix(baseline));
});

test("B1-C2-B keeps an unresolved DDP observation visible without turning it into a memory rule", () => {
  const composer = new PromptComposer();
  const frame = composer.buildPromptFrames({
    narrative: [],
    evidence: [],
    constraints: [],
    probes: [],
    withheldCount: 0,
  }, {
    protocolObservation: {
      protocolId: "ddp",
      sourceIds: ["raw-current-ddp"],
      status: "unresolved",
      coordinates: [],
      evidence: [],
      breakpoints: [],
      unknowns: ["whether the proposed verification has run"],
      suggestions: [],
      confidence: 0.2,
    },
  }).find((candidate) => candidate.content.includes("DDP current observation"));
  assert.ok(frame !== undefined);
  assert.equal(frame?.stability, "turn");
  assert.match(frame?.content ?? "", /Status: unresolved/u);
  assert.match(frame?.content ?? "", /Do not treat unresolved coordinates as established facts/u);
  assert.equal(frame?.content.includes("Published"), false);
});

test("B1-C2-C records a grounded DDP observation as a space-local story event", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    protocolObservation: {
      status: "observed",
      coordinates: [{ axis: "action_stage", value: "verify", sourceIndexes: [0], confidence: 0.9 }],
      evidence: [{
        dimension: "verification",
        statement: "A repeatable export check was run.",
        sourceIndexes: [0],
        confidence: 0.9,
      }],
      breakpoints: [],
      unknowns: [],
      suggestions: ["Record the result for the next release decision."],
      confidence: 0.9,
    },
  });
  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [DDP_PROTOCOL_DRIVER],
  });
  const context = makeContext({ narrativeSpaceId: "ddp", taskId: "ddp-task" });
  const observation = makeObservation({ id: "ddp-story-turn", content: "导出功能已经完成一次可重复验证。", context });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    now: context.now,
  }));
  getNarrativeState(document, "ddp").tasks.push(task("ddp-task", "导出功能"));
  document.units.push(makeUnit({ id: "ddp-story-raw", level: "raw", content: observation.content, sourceIds: [observation.id] }));

  const result = await understandCurrentSignal(protocol, { document, observation });
  const eventPatch = result.stagedPatches?.find((patch) => patch.op === "upsert_event");
  assert.ok(eventPatch !== undefined);
  if (eventPatch?.op === "upsert_event") {
    assert.equal(eventPatch.event.taskId, "ddp-task");
    assert.match(eventPatch.event.summary, /action_stage=verify/u);
    assert.deepEqual(eventPatch.event.sourceIds, ["ddp-story-raw"]);
  }
  assert.equal(result.patches?.some((patch) => patch.op === "upsert_event"), false);
});

test("B1-C2-C discloses only the current protocol story index on the next turn", async () => {
  const client = new FakeLlmClient();
  client.enqueue(noOpUnderstanding());
  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [DDP_PROTOCOL_DRIVER],
  });
  const context = makeContext({ narrativeSpaceId: "ddp", taskId: "ddp-task" });
  const observation = makeObservation({ id: "ddp-reflect-turn", content: "继续评估导出功能。", context });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    now: context.now,
  }));
  const state = getNarrativeState(document, "ddp");
  state.tasks.push(task("ddp-task", "导出功能"));
  state.events.push({
    id: "ddp-prior-event",
    taskId: "ddp-task",
    kind: "blocked",
    summary: "[ddp observation] unresolved | unknown: 权限边界尚未验证",
    reportedAt: context.now - 1000,
    publishedAt: context.now - 1000,
    timezone: "UTC",
    anchors: [],
    sourceIds: ["ddp-prior-raw"],
    confidence: 0.7,
    status: "active",
  });
  document.units.push(makeUnit({ id: "ddp-prior-raw", level: "raw", content: "prior", sourceIds: ["prior-source"] }));

  await understandCurrentSignal(protocol, { document, observation });
  const prompt = client.requests()[0]?.messages.find((message) => message.content.startsWith("MEMORY_STATE_V1"))?.content ?? "";
  assert.match(prompt, /protocolStoryContext/u);
  assert.match(prompt, /权限边界尚未验证/u);
  assert.doesNotMatch(prompt, /plain/u);
});

test("B2-B protocol cognition does not widen an ambiguous Task story lookup", async () => {
  const client = new FakeLlmClient();
  client.enqueue(noOpUnderstanding());
  client.enqueue(noOpUnderstanding());
  client.enqueue(noOpUnderstanding());
  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [DDP_PROTOCOL_DRIVER],
  });
  const context = makeContext({ narrativeSpaceId: "ddp" });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "ddp", protocolId: "ddp", protocolVersion: "1", now: context.now,
  }));
  const state = getNarrativeState(document, "ddp");
  state.tasks.push(task("ddp-task-a", "Export A"), task("ddp-task-b", "Export B"));
  for (const suffix of ["a", "b"]) {
    state.events.push({
      id: `ddp-event-${suffix}`, taskId: `ddp-task-${suffix}`,
      kind: "progressed", summary: `private story ${suffix}`,
      reportedAt: context.now - 1, publishedAt: context.now - 1,
      timezone: "UTC", anchors: [], sourceIds: [`raw-${suffix}`],
      confidence: 1, status: "active",
    });
    document.units.push(makeUnit({ id: `raw-${suffix}`, level: "raw", content: `source ${suffix}` }));
  }
  const run = async (taskId?: string) => {
    const turnContext = { ...context, ...(taskId === undefined ? {} : { taskId }) };
    await understandCurrentSignal(protocol, {
      document,
      observation: makeObservation({ id: `turn-${client.requests().length}`, content: "继续导出功能。", context: turnContext }),
    });
    return client.requests().at(-1)?.messages.map((message) => message.content).join("\n") ?? "";
  };
  const ambiguous = await run();
  assert.doesNotMatch(ambiguous, /private story a|private story b/);
  const taskA = await run("ddp-task-a");
  assert.match(taskA, /private story a/);
  assert.doesNotMatch(taskA, /private story b/);
  state.tasks[1]!.status = "paused";
  const uniqueActive = await run();
  assert.match(uniqueActive, /private story a/);
  assert.doesNotMatch(uniqueActive, /private story b/);
});

test("B1-C2-C closes only disclosed active DDP events when later evidence resolves a breakpoint", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    protocolObservation: {
      status: "observed",
      coordinates: [{ axis: "action_stage", value: "verify", sourceIndexes: [0], confidence: 0.9 }],
      evidence: [{ dimension: "verification", statement: "The retry test passed.", sourceIndexes: [0], confidence: 0.9 }],
      breakpoints: [],
      resolvedEventIds: ["ddp-unresolved-event", "plain-event-that-is-not-disclosed"],
      unknowns: [],
      suggestions: [],
      confidence: 0.9,
    },
  });
  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [DDP_PROTOCOL_DRIVER],
  });
  const context = makeContext({ narrativeSpaceId: "ddp", taskId: "ddp-task" });
  const observation = makeObservation({ id: "ddp-resolution-turn", content: "重试验证已经通过。", context });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "ddp", protocolId: "ddp", protocolVersion: "1", now: context.now,
  }));
  const state = getNarrativeState(document, "ddp");
  state.tasks.push(task("ddp-task", "导出功能"));
  state.events.push({
    id: "ddp-unresolved-event", taskId: "ddp-task", kind: "blocked",
    summary: "[ddp observation] unresolved | unknown: retry evidence",
    reportedAt: context.now - 1000, publishedAt: context.now - 1000, timezone: "UTC",
    anchors: [], sourceIds: ["ddp-old-raw"], confidence: 0.7, status: "active",
  });
  document.units.push(makeUnit({ id: "ddp-old-raw", level: "raw", content: "old", sourceIds: ["old-source"] }));
  const result = await understandCurrentSignal(protocol, { document, observation });
  const patches = result.stagedPatches?.filter((patch) => patch.op === "upsert_event") ?? [];
  const oldPatch = patches.find((patch) => patch.op === "upsert_event" && patch.event.id === "ddp-unresolved-event");
  const newPatch = patches.find((patch) => patch.op === "upsert_event" && patch.event.id !== "ddp-unresolved-event");
  assert.equal(oldPatch?.op, "upsert_event");
  if (oldPatch?.op === "upsert_event") assert.equal(oldPatch.event.status, "stale");
  assert.equal(newPatch?.op, "upsert_event");
  assert.deepEqual(result.protocolObservation?.resolvedEventIds, ["ddp-unresolved-event"]);
  assert.match(result.warnings?.join(" ") ?? "", /undisclosed source indexes/u);
});

test("an unavailable protocol fails open without borrowing Plain cognition", async () => {
  const client = new FakeLlmClient();
  const protocol = createEntrustProtocol({ client, policies: { defaultModel: "fake" } });
  const context = makeContext({ narrativeSpaceId: "ddp" });
  const observation = makeObservation({ id: "missing-driver-message", context });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "missing",
    now: context.now,
  }));
  document.units.push(makeUnit({ id: "raw-missing-driver", level: "raw", sourceIds: [observation.id] }));

  const decision = await understandCurrentSignal(protocol, { document, observation });

  assert.equal(client.requests().length, 0);
  assert.equal(decision.diagnostics?.status, "skipped");
  assert.deepEqual(decision.diagnostics?.details, {
    reason: "narrative_protocol_driver_unavailable",
    protocolId: "ddp",
    protocolVersion: "missing",
  });
  assert.deepEqual(decision.patches, []);
  assert.deepEqual(decision.stagedPatches, []);
  assert.deepEqual(decision.commands, []);
});

test("a failed non-Plain driver returns a conservative no-op", async () => {
  const client = new FakeLlmClient();
  client.enqueueError(new Error("DDP cognition unavailable"));
  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [driver("ddp", "1", "DDP")],
  });
  const context = makeContext({ narrativeSpaceId: "ddp" });
  const observation = makeObservation({ id: "failed-ddp-message", context });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "ddp",
    protocolId: "ddp",
    now: context.now,
  }));

  const decision = await understandCurrentSignal(protocol, { document, observation });

  assert.equal(decision.diagnostics?.status, "failed");
  assert.equal(decision.diagnostics?.details?.protocolId, "ddp");
  assert.equal(
    Object.hasOwn(decision.diagnostics?.details ?? {}, "deterministicFallbackAllowed"),
    false,
  );
  assert.deepEqual(decision.patches, []);
});

test("cross-protocol IDs cannot become OOC evidence in the execution space", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    comparison: {
      status: "resolved_ooc",
      reason: "attempted cross-space comparison",
      confidence: 0.99,
      relatedRoleIds: ["plain-role"],
      witnesses: [{
        relation: "contradicts",
        dimension: "constraint",
        relatedRoleIds: ["plain-role"],
        explanation: "not valid in DDP",
        confidence: 0.99,
      }],
    },
  });
  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [driver("ddp", "1", "DDP")],
  });
  const context = makeContext({ narrativeSpaceId: "ddp" });
  const observation = makeObservation({ id: "cross-space-message", content: "current claim", context });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "ddp",
    protocolId: "ddp",
    now: context.now,
  }));
  document.units.push(makeUnit({ id: "raw-current", level: "raw", sourceIds: [observation.id] }));
  document.narrative.items.push(item("plain-role", "Plain-only constraint", "raw-current"));

  const decision = await understandCurrentSignal(protocol, { document, observation });

  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  assert.equal(decision.projectionDirectives?.[0]?.kind, "hold_ungrounded_comparison");
  assert.match(decision.warnings?.join(" ") ?? "", /outside the disclosed ROLE_CATALOG_V1/u);
});

test("a protocol-driven OOC keeps the owning protocol identity on its Assessment", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    comparison: {
      status: "resolved_ooc",
      reason: "DDP sees a contradiction in its own narrative",
      confidence: 0.99,
      relatedRoleIds: ["ddp-role"],
      witnesses: [{
        relation: "contradicts",
        dimension: "constraint",
        relatedRoleIds: ["ddp-role"],
        explanation: "the current claim contradicts the DDP role",
        confidence: 0.99,
      }],
      expressionType: "assertion",
      requestedScope: "entity",
      temporalRelation: "same_state",
      exemption: "none",
    },
  });
  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [driver("ddp", "27", "DDP")],
  });
  const context = makeContext({ narrativeSpaceId: "ddp" });
  const observation = makeObservation({ id: "ddp-ooc-message", content: "contrary claim", context });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "27",
    now: context.now,
  }));
  document.units.push(
    makeUnit({ id: "raw-ddp-role", level: "raw", sourceIds: ["old-ddp-message"] }),
    makeUnit({ id: "raw-ddp-current", level: "raw", content: observation.content, sourceIds: [observation.id] }),
  );
  getNarrativeState(document, "ddp").items.push(item("ddp-role", "DDP constraint", "raw-ddp-role"));

  const decision = await understandCurrentSignal(protocol, { document, observation });
  const assessmentPatch = decision.patches?.find((patch) => patch.op === "upsert_assessment");

  assert.equal(assessmentPatch?.op, "upsert_assessment");
  if (assessmentPatch?.op !== "upsert_assessment") return;
  assert.equal(assessmentPatch.spaceId, "ddp");
  assert.equal(assessmentPatch.assessment.protocolId, "ddp");
  assert.equal(assessmentPatch.assessment.protocolVersion, "27");
  assert.deepEqual(assessmentPatch.assessment.relatedRefs.map((ref) => ref.id), ["ddp-role"]);
});

test("each protocol has a stable but distinct cognition prefix", async () => {
  const client = new FakeLlmClient();
  client.enqueue(noOpUnderstanding());
  client.enqueue(noOpUnderstanding());
  client.enqueue(noOpUnderstanding());
  client.enqueue(noOpUnderstanding());
  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [driver("ddp", "1", "DDP")],
  });
  const document = createEmptyMemoryDocument("user-1", 1);
  document.narrativeSpaces.push(createNarrativeSpace("user-1", {
    id: "ddp",
    protocolId: "ddp",
    now: 1,
  }));
  for (const [spaceId, suffix] of [["plain", "one"], ["ddp", "one"], ["plain", "two"], ["ddp", "two"]] as const) {
    const context = makeContext({ narrativeSpaceId: spaceId, turnId: `${spaceId}-${suffix}` });
    await understandCurrentSignal(protocol, {
      document,
      observation: makeObservation({
        id: `${spaceId}-${suffix}`,
        content: `${spaceId} ${suffix}`,
        context,
      }),
    });
  }

  const [plainOne, ddpOne, plainTwo, ddpTwo] = client.requests();
  const prefix = (request: (typeof plainOne)) => {
    const messages = request?.messages ?? [];
    const dynamicIndex = messages.findIndex((message) => message.content.startsWith("MEMORY_STATE_V1"));
    return messages.slice(0, dynamicIndex);
  };
  assert.deepEqual(prefix(plainOne), prefix(plainTwo));
  assert.deepEqual(prefix(ddpOne), prefix(ddpTwo));
  assert.notDeepEqual(prefix(plainOne), prefix(ddpOne));
  assert.match(prefix(plainOne).at(-1)?.content ?? "", /"id":"plain","version":"1"/u);
  assert.match(prefix(ddpOne).at(-1)?.content ?? "", /"id":"ddp","version":"1"/u);
  assert.match(plainOne?.messages.at(-1)?.content ?? "", /plain one/u);
  assert.match(ddpTwo?.messages.at(-1)?.content ?? "", /ddp two/u);
});

test("protocol references are selected, integrity-checked, and kept out of the stable prefix", async () => {
  const client = new FakeLlmClient();
  client.enqueue(noOpUnderstanding());
  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [{
      ...driver("book", "1", "Book"),
      referenceBundle: {
        catalog: [
          { id: "book.valid", title: "Valid", summary: "selected", contentHash: "hash-valid", version: "1" },
          { id: "book.bad", title: "Bad", summary: "tampered", contentHash: "hash-catalog", version: "1" },
        ],
        select: () => ["book.valid", "book.bad", "book.unknown"],
        load: () => [
          { id: "book.valid", title: "Valid", summary: "selected", contentHash: "hash-valid", version: "1", content: "Only selected excerpt" },
          { id: "book.bad", title: "Bad", summary: "tampered", contentHash: "hash-other", version: "1", content: "Must be withheld" },
          { id: "book.unknown", title: "Unknown", summary: "not catalogued", contentHash: "hash-unknown", version: "1", content: "Must be withheld" },
        ],
      },
    }],
  });
  const context = makeContext({ narrativeSpaceId: "book" });
  const observation = makeObservation({
    id: "book-reference-message",
    content: "请验证这个生产流程",
    context,
  });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "book",
    protocolId: "book",
    protocolVersion: "1",
    now: context.now,
  }));

  await understandCurrentSignal(protocol, { document, observation });
  const messages = client.requests()[0]?.messages ?? [];
  const reference = messages.find((message) => message.content.startsWith("PROTOCOL_REFERENCES_V1"));
  assert.match(reference?.content ?? "", /book\.valid/u);
  assert.match(reference?.content ?? "", /Only selected excerpt/u);
  assert.doesNotMatch(reference?.content ?? "", /Must be withheld/u);
  const stateIndex = messages.findIndex((message) => message.content.startsWith("MEMORY_STATE_V1"));
  const referenceIndex = messages.findIndex((message) => message.content.startsWith("PROTOCOL_REFERENCES_V1"));
  const currentIndex = messages.findIndex((message) => message.content.startsWith("CURRENT_MESSAGE_V1"));
  assert.ok(stateIndex >= 0 && referenceIndex > stateIndex && currentIndex > referenceIndex);
  assert.equal(messages.at(-1)?.content.startsWith("CURRENT_MESSAGE_V1"), true);
});

test("protocol reference failures fail open without borrowing another protocol", async () => {
  const client = new FakeLlmClient();
  client.enqueue(noOpUnderstanding());
  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [{
      ...driver("broken-book", "1", "Broken book"),
      referenceBundle: {
        catalog: [{ id: "broken.page", title: "Broken", summary: "broken", contentHash: "hash", version: "1" }],
        select: () => { throw new Error("selection failed"); },
        load: () => { throw new Error("load failed"); },
      },
    }],
  });
  const context = makeContext({ narrativeSpaceId: "broken-book" });
  const observation = makeObservation({ id: "broken-reference-message", content: "普通消息", context });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "broken-book",
    protocolId: "broken-book",
    protocolVersion: "1",
    now: context.now,
  }));

  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(decision.diagnostics?.status, "ok");
  const prompt = client.requests()[0]?.messages.map((message) => message.content).join("\n") ?? "";
  assert.doesNotMatch(prompt, /PROTOCOL_REFERENCES_V1/u);
  assert.doesNotMatch(prompt, /Plain/u);
});

test("driver registration is exact, deterministic, and rejects duplicate identities", () => {
  const registry = new NarrativeProtocolRegistry([
    driver("mbti", "2", "MBTI"),
    driver("ddp", "1", "DDP"),
  ]);
  assert.deepEqual(registry.list().map((value) => `${value.id}@${value.version}`), ["ddp@1", "mbti@2"]);
  assert.equal(registry.resolve("ddp", "1")?.comparisonGuidance, "DDP comparison guidance");
  assert.equal(registry.resolve("ddp", "2"), undefined);
  assert.throws(
    () => new NarrativeProtocolRegistry([driver("ddp", "1", "A"), driver("ddp", "1", "B")]),
    /registered more than once/u,
  );
});

function driver(id: string, version: string, label: string): NarrativeProtocolDriver {
  return {
    id,
    version,
    currentSignalGuidance: `${label} current signal guidance`,
    formationRoutingGuidance: `${label} formation routing guidance`,
    comparisonGuidance: `${label} comparison guidance`,
    roleFormationGuidance: `${label} role formation guidance`,
    closedSegmentGuidance: `${label} closed segment guidance`,
  };
}

function task(id: string, title: string): TaskState {
  return {
    id,
    application: "coding",
    title,
    status: "active",
    narrativeRole: "mainline",
    summary: title,
    epochId: `${id}-epoch`,
    sourceIds: [],
    updatedAt: 1,
  };
}

function item(id: string, statement: string, sourceId: string): NarrativeItem {
  return {
    id,
    facet: "negative_constraint",
    statement,
    confidence: 0.99,
    authority: "confirmed",
    sourceIds: [sourceId],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: 1,
    updatedAt: 1,
  };
}

function segment(
  id: string,
  taskId: string,
  sessionId: string,
  sourceId: string,
  now: number,
): SegmentRecord {
  return {
    id,
    taskId,
    sessionId,
    branchRole: "mainline",
    status: "frozen",
    epochId: `${taskId}-epoch`,
    startTurnId: "turn-1",
    sourceIds: [sourceId],
    createdAt: now,
    frozenAt: now,
    updatedAt: now,
  };
}
