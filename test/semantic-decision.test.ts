import assert from "node:assert/strict";
import test from "node:test";

import { splitObservation } from "../src/core/memory-tape.js";
import {
  materializeClosedSegmentResult,
  materializeBeforeTurnDecision,
  parseRoleFormationUnderstanding,
  parseSegmentUnderstanding,
  parseTurnUnderstanding,
} from "../src/protocol/semantic-decision.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeObservation, makeUnit } from "./helpers.js";
import { noOpUnderstanding } from "./fake-llm.js";

test("a continuing task delivers its explicit unresolved question without creating an OOC", () => {
  const observation = makeObservation();
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  const question = "你指哪项已保存的要求？";
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({ ...noOpUnderstanding(),
    task: { relation: "continue", confidence: 1 },
    comparison: { status: "ambiguous", reason: "multiple rule targets remain", confidence: 1 },
    probe: { question, reason: "target is unresolved", confidence: 1 },
  }), { document, observation }, []);
  assert.equal(decision.probes?.filter((probe) => probe.question === question).length, 1);
  assert.deepEqual(decision.pendingProbeProposals ?? [], []);
  assert.ok(!(decision.patches ?? []).some((patch) => patch.op === "upsert_assessment"));
});

test("semantic schema rejects unknown task relations", () => {
  assert.throws(() => parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    task: { relation: "teleport", confidence: 1 },
    promptNotes: [],
  }));
});

test("semantic schema rejects Event decisionUse field combinations without guessing", () => {
  const base = noOpUnderstanding();
  assert.throws(() => parseTurnUnderstanding({ ...base, events: [{
    relation: "create", kind: "fact", decisionUse: "current", summary: "附件约定",
    sourceIndexes: [0], confidence: 1,
  }] }));
  assert.throws(() => parseTurnUnderstanding({ ...base, events: [{
    relation: "create", kind: "decision", summary: "附件约定",
    sourceIndexes: [0], confidence: 1,
  }] }));
  assert.throws(() => parseTurnUnderstanding({ ...base, events: [{
    relation: "replace_decision", targetEventId: "old", kind: "decision", decisionUse: "historical",
    summary: "附件约定", sourceIndexes: [0], confidence: 1,
  }] }));
});

test("profile mode suppresses narrative task-continuity probes", () => {
  const observation = makeObservation({ id: "profile-probe", content: "这次只回答当前问题" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  const space = document.narrativeSpaces[0];
  assert.ok(space !== undefined);
  space.mode = "profile";
  const decision = materializeBeforeTurnDecision(
    {
      schemaVersion: 2,
      retrieval: { needed: false, queries: [] },
      memoryActions: [],
      roleProposals: [],
      task: { relation: "uncertain", constraints: [], decisions: [], confidence: 0.99 },
      promptNotes: [],
      review: { intent: "none", includeEvidence: false, confidence: 0 },
      probe: { question: "继续当前任务吗？", reason: "ambiguous", confidence: 0.99 },
      events: [],
    },
    { document, observation },
    [],
  );

  assert.deepEqual(decision.probes, []);
});

test("semantic schema rejects lossy shape salvage and defaults only absent collections", () => {
  assert.throws(() => parseTurnUnderstanding({
    schemaVersion: "1",
    retrieval: null,
    memoryActions: null,
    task: {
      relation: "new",
      title: "Inspect memory",
      constraints: "Only JSON output",
      decisions: null,
      summary: "",
      nextStep: "   ",
      confidence: 0.99,
      commentary: "ignored",
    },
    promptNotes: null,
    probe: null,
    commentary: "ignored",
  }));
  const result = parseTurnUnderstanding({ schemaVersion: "1", task: { relation: "new", title: "Inspect memory", confidence: 0.99 } });
  assert.equal(result.schemaVersion, 1);
  assert.deepEqual(result.retrieval, { needed: false, queries: [] });
  assert.deepEqual(result.memoryActions, []);
  assert.deepEqual(result.task.constraints, []);
  assert.deepEqual(result.task.decisions, []);
  assert.equal(result.task.summary, undefined);
  assert.equal(result.task.nextStep, undefined);
  assert.equal(result.probe, undefined);
  assert.equal(result.review.intent, "none");
  assert.deepEqual(result.events, []);
});

test("semantic schema unwraps a protocol current_signal envelope", () => {
  const result = parseTurnUnderstanding({
    type: "current_signal",
    current_signal: {
      schemaVersion: 4,
      retrieval: { needed: false, queries: [] },
      memoryActions: [],
      roleProposals: [],
      task: {
        relation: "new",
        title: "Billing export",
        goal: "Validate the export flow",
        constraints: [],
        decisions: [],
        confidence: 0.9,
      },
      promptNotes: [],
      events: [],
    },
    protocolObservation: {
      status: "observed",
      coordinates: [{
        axis: "action_stage",
        value: "verify",
        sourceIndexes: [0],
        confidence: 0.9,
      }],
      evidence: [],
      breakpoints: [],
      resolvedEventIds: [],
      unknowns: [],
      suggestions: ["Verify tenant isolation"],
      confidence: 0.9,
    },
  });

  assert.equal(result.schemaVersion, 4);
  assert.equal(result.task.title, "Billing export");
  assert.equal(result.protocolObservation?.status, "observed");
  assert.equal(result.protocolObservation?.coordinates[0]?.axis, "action_stage");
});

test("semantic schema rejects an incomplete protocol wrapper instead of treating it as a signal", () => {
  assert.throws(() => parseTurnUnderstanding({
    type: "current_signal",
    current_signal: {
      retrieval: { needed: false, queries: [] },
      roleProposals: [],
      promptNotes: [],
    },
    protocolObservation: {
      status: "observed",
      coordinates: [],
      evidence: [],
      breakpoints: [],
      unknowns: [],
      suggestions: [],
      confidence: 0.8,
    },
  }));
});

test("role formation rejects malformed siblings instead of silently discarding them", () => {
  assert.throws(() => parseRoleFormationUnderstanding({
    schemaVersion: "1",
    depth: "direct",
    proposals: [{
      action: "new",
      statement: "Use TypeScript for this task",
      facet: "task_domain",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "task",
      targetItemId: "task-1",
      validUntil: null,
      exclusions: null,
      sourceIndexes: [0],
      evidenceQuotes: ["all examples must use TypeScript"],
      confidence: 0.99,
    }, {
      action: "new",
      statement: "Malformed sibling",
      facet: "not_a_role",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "task",
      sourceIndexes: [0],
      evidenceQuotes: ["malformed sibling"],
      confidence: 0.99,
    }],
    ambiguities: null,
  }));
});

test("role formation v2 preserves an explicit cross-role reframe and its narrative reason", () => {
  const understanding = parseRoleFormationUnderstanding({
    schemaVersion: "2",
    depth: "contextual",
    proposals: [{
      action: "reframe",
      targetItemId: "task-rule-1",
      statement: "Prefer seeing two alternatives before choosing",
      facet: "long_term_preference",
      roleReason: "The user says the pattern describes how they generally choose, beyond the original task.",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      exclusions: [{
        kind: "definitional",
        statement: "Do not collapse meaningful choices into one unexplained option",
        axis: "choice_presentation",
      }],
      sourceIndexes: [0],
      evidenceQuotes: ["这不是当前任务的特例，以后都先给我两个方案再选"],
      confidence: 0.98,
    }],
    ambiguities: [],
  });

  assert.equal(understanding.schemaVersion, 2);
  assert.equal(understanding.proposals[0]?.action, "reframe");
  assert.equal(understanding.proposals[0]?.targetItemId, "task-rule-1");
  assert.match(understanding.proposals[0]?.roleReason ?? "", /generally choose/u);
  assert.equal(understanding.proposals[0]?.exclusions[0]?.axis, "choice_presentation");
});

test("a lifecycle deletion owns its selected target without a duplicate legacy correction placeholder", () => {
  const observation = makeObservation({ id: "delete-role-owner", content: "忘记这条已保存的验收约定。" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.narrative.items.push({ id: "delete-target", revision: 1, statement: "验收报告附样例。",
    facet: "task_domain", status: "published", scope: "entity", confidence: 1, authority: "explicit",
    sourceIds: [], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned",
    createdAt: observation.timestamp - 1, updatedAt: observation.timestamp - 1 });
  const understanding = parseTurnUnderstanding({ ...noOpUnderstanding(), schemaVersion: 6,
    lifecycle: { action: "delete", itemId: "delete-target", revision: 1, sourceIndexes: [0],
      evidenceQuotes: [observation.content], confidence: 1 },
    comparison: { status: "resolved_compatible", expressionType: "change", temporalRelation: "later_state",
      exemption: "none", relatedRefIds: ["delete-target"], reason: "Deletion changes future loading.", confidence: 1,
      witnesses: [] },
  });
  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  assert.equal(decision.operationOutcomes?.some((outcome) => outcome.reasonCode === "selected_correction_unresolved"), false);
  assert.equal(decision.operationOutcomes?.filter((outcome) => outcome.kind === "lifecycle").length, 1);
});

test("lifecycle deletion suppresses only a same-source duplicate decision Event", () => {
  const observation = makeObservation({ id: "delete-event-owner",
    content: "请忘记报告附十行去姓名样例的已保存记忆。另外，本轮由小李负责确认验收结果。" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.narrative.items.push({ id: "delete-event-target", revision: 1,
    statement: "账单验收报告附十行去姓名样例。", facet: "task_domain", status: "published", scope: "entity",
    confidence: 1, authority: "explicit", sourceIds: [], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned",
    createdAt: observation.timestamp - 1, updatedAt: observation.timestamp - 1 });
  const understanding = parseTurnUnderstanding({ ...noOpUnderstanding(), schemaVersion: 6,
    task: { relation: "new", title: "账单验收", confidence: 1 },
    lifecycle: { action: "delete", itemId: "delete-event-target", revision: 1, sourceIndexes: [0],
      evidenceQuotes: [observation.content], confidence: 1 },
    events: [
      { relation: "create", kind: "decision", decisionUse: "current",
        summary: "不再采用报告附十行去姓名样例的记忆", sourceIndexes: [0], confidence: 1 },
      { relation: "create", kind: "decision", decisionUse: "current",
        summary: "本轮由小李负责确认验收结果", sourceIndexes: [0], confidence: 1 },
    ],
  });

  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  const duplicateOutcome = decision.operationOutcomes?.find((outcome) => outcome.originPaths.includes("events[0]"));
  const independentOutcome = decision.operationOutcomes?.find((outcome) => outcome.originPaths.includes("events[1]"));
  assert.equal(duplicateOutcome?.reasonCode, "represented_by_lifecycle");
  assert.equal(duplicateOutcome?.status, "not_required");
  assert.equal(independentOutcome?.status, "prepared");
  assert.ok(independentOutcome?.refs.some((ref) => ref.kind === "event" && ref.change === "created"));
  assert.equal(duplicateOutcome?.refs.some((ref) => ref.kind === "event"), false);
});

test("a null confidence on a no-op review does not discard the turn understanding", () => {
  const result = parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
    review: { intent: "none", includeEvidence: false, confidence: null },
    events: [],
  });

  assert.deepEqual(result.review, {
    intent: "none",
    includeEvidence: false,
    confidence: 0,
  });
});

test("a review with missing confidence is conservatively ignored without losing task understanding", () => {
  const understanding = parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
    review: { intent: "memory_lookup", query: "evening log", confidence: null },
    events: [],
  });
  const context = makeContext();
  const decision = materializeBeforeTurnDecision(understanding, {
    document: createEmptyMemoryDocument("user-1", context.now),
    observation: makeObservation({ content: "Find the evening log", context }),
  }, []);

  assert.equal(understanding.review.confidence, 0);
  assert.equal(decision.review, undefined);
});

test("timeline comparisons and exact-date lookups preserve their temporal meaning", () => {
  const now = Date.parse("2026-07-23T12:00:00+08:00");
  const context = makeContext({ now, timezone: "Asia/Shanghai" });
  const document = createEmptyMemoryDocument("user-1", now);

  const comparison = materializeBeforeTurnDecision(parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
    review: {
      intent: "timeline_review",
      query: "tonight",
      includeEvidence: false,
      confidence: 0.99,
    },
    events: [],
  }), {
    document,
    observation: makeObservation({ content: "Which dates did both mentions of tonight mean?", context }),
  }, []);
  assert.equal(comparison.review?.intent, "timeline_review");

  const explicitTimeline = materializeBeforeTurnDecision(parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
    review: {
      intent: "timeline_review",
      taskReference: "窗边天气札记 ORBIT-742",
      query: "今晚",
      includeEvidence: false,
      confidence: 0.99,
    },
    events: [],
  }), {
    document,
    observation: makeObservation({
      content: "在窗边天气札记中，我两次说今晚分别对应哪一天？",
      context,
    }),
  }, []);
  assert.equal(explicitTimeline.review?.intent, "timeline_review");
  assert.equal(explicitTimeline.review?.asOf, undefined);

  const exactDate = materializeBeforeTurnDecision(parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
    review: {
      intent: "memory_lookup",
      query: "evening log",
      includeEvidence: true,
      confidence: 0.99,
    },
    events: [],
  }), {
    document,
    observation: makeObservation({ content: "Quote the July 21 evening log", context }),
  }, []);
  assert.deepEqual(exactDate.review?.temporal, {
    kind: "calendar_date",
    year: 2026,
    month: 7,
    day: 21,
    originalText: "July 21",
    confidence: 1,
  });
  assert.equal(
    new Date(exactDate.review?.occurredWithin?.start ?? 0).toISOString(),
    "2026-07-20T16:00:00.000Z",
  );
});

test("an event keeps the user's relative time phrase when the model normalizes the date", () => {
  const now = Date.parse("2026-07-21T19:00:00+08:00");
  const context = makeContext({ taskId: "task-evening", now, timezone: "Asia/Shanghai" });
  const observation = makeObservation({
    id: "evening-message",
    content: "Tonight I will attend a reading group at the south-city bookstore.",
    context,
    timestamp: now,
  });
  const document = createEmptyMemoryDocument("user-1", now);
  document.narrative.tasks.push({
    id: "task-evening",
    epochId: "epoch-evening",
    application: context.application,
    title: "Evening log",
    status: "active",
    narrativeRole: "mainline",
    summary: "Evening log",
    sourceIds: [],
    updatedAt: now,
  });
  document.sessions.push({
    sessionId: context.sessionId,
    currentTaskId: "task-evening",
    focus: { mainThreadId: "task-evening", currentThreadId: "task-evening", currentRole: "mainline" },
    turns: [],
  });
  document.units.push(...splitObservation(observation, { maxTokens: 500 }));
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    task: { relation: "continue", targetTaskId: "task-evening", confidence: 0.99 },
    promptNotes: [],
    review: { intent: "none", includeEvidence: false, confidence: 0 },
    events: [{
      relation: "create",
      kind: "fact",
      summary: "The user will attend a reading group.",
      temporal: {
        kind: "calendar_date",
        year: 2026,
        month: 7,
        day: 21,
        originalText: "July 21, 2026",
      },
      anchors: [],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  }), { document, observation }, []);
  const patch = decision.stagedPatches?.find((candidate) => candidate.op === "upsert_event" && candidate.event.kind === "fact");
  assert.equal(patch?.op, "upsert_event");
  if (patch?.op === "upsert_event") assert.equal(patch.event.originalTimeText, "Tonight");
});

test("event proposals resolve relative dates against report time and preserve provenance", () => {
  const reportedAt = Date.parse("2026-07-23T10:00:00+08:00");
  const context = makeContext({
    taskId: "task-timeline",
    now: reportedAt,
    timezone: "Asia/Shanghai",
  });
  const observation = makeObservation({
    id: "timeline-message",
    content: "前天完成了缓存命中分析。",
    context,
    timestamp: reportedAt,
  });
  const document = createEmptyMemoryDocument("user-1", reportedAt);
  document.narrative.tasks.push({
    id: "task-timeline",
    epochId: "epoch-timeline",
    application: context.application,
    title: "缓存分析",
    status: "active",
    narrativeRole: "mainline",
    summary: "分析缓存命中",
    sourceIds: [],
    updatedAt: reportedAt,
  });
  document.sessions.push({
    sessionId: context.sessionId,
    currentTaskId: "task-timeline",
    focus: {
      mainThreadId: "task-timeline",
      currentThreadId: "task-timeline",
      currentRole: "mainline",
    },
    turns: [],
  });
  document.units.push(...splitObservation(observation, { maxTokens: 500 }));
  const understanding = parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    review: { intent: "none", includeEvidence: false, confidence: 0 },
    events: [{
      relation: "create",
      kind: "milestone",
      summary: "完成缓存命中分析",
      temporal: {
        kind: "relative_day",
        offsetDays: -2,
        originalText: "前天",
        confidence: 0.99,
      },
      anchors: [{ kind: "result", text: "缓存命中分析已完成", sourceIndexes: [0] }],
      sourceIndexes: [0],
      confidence: 0.98,
    }],
    task: { relation: "continue", targetTaskId: "task-timeline", confidence: 0.99 },
    promptNotes: [],
  });

  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  const eventPatch = decision.stagedPatches?.find((item) => item.op === "upsert_event");
  assert.equal(eventPatch?.op, "upsert_event");
  if (eventPatch?.op !== "upsert_event") return;
  assert.equal(eventPatch.event.originalTimeText, "前天");
  assert.equal(new Date(eventPatch.event.occurredAt?.start ?? 0).toISOString(), "2026-07-20T16:00:00.000Z");
  assert.ok(eventPatch.event.sourceIds.every((id) => id.startsWith("mu_")));
  assert.deepEqual(eventPatch.event.anchors[0]?.sourceIds, eventPatch.event.sourceIds);
});

test("an explicit time anchor grounds a relative phrase in the same event", () => {
  const reportedAt = Date.parse("2026-07-24T10:00:00+08:00");
  const context = makeContext({
    taskId: "task-night-log",
    now: reportedAt,
    timezone: "Asia/Shanghai",
  });
  const observation = makeObservation({
    id: "anchored-tonight-message",
    content: "港湾夜行记录：2026年7月14日，我说“今晚留在东岸咖啡馆看书”。",
    context,
    timestamp: reportedAt,
  });
  const document = createEmptyMemoryDocument("user-1", reportedAt);
  document.narrative.tasks.push({
    id: "task-night-log",
    epochId: "epoch-night-log",
    application: context.application,
    title: "港湾夜行记录",
    status: "active",
    narrativeRole: "mainline",
    summary: "港湾夜行记录",
    sourceIds: [],
    updatedAt: reportedAt,
  });
  document.sessions.push({
    sessionId: context.sessionId,
    currentTaskId: "task-night-log",
    focus: {
      mainThreadId: "task-night-log",
      currentThreadId: "task-night-log",
      currentRole: "mainline",
    },
    turns: [],
  });
  document.units.push(...splitObservation(observation, { maxTokens: 500 }));
  const understanding = parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    review: { intent: "none", includeEvidence: false, confidence: 0 },
    events: [{
      relation: "create",
      kind: "fact",
      summary: "用户今晚留在东岸咖啡馆看书。",
      temporal: {
        kind: "relative_day",
        offsetDays: 0,
        originalText: "今晚",
        confidence: 0.99,
      },
      originalTimeText: "今晚",
      anchors: [
        { kind: "time", text: "2026年7月14日", sourceIndexes: [0] },
        { kind: "place", text: "东岸咖啡馆", sourceIndexes: [0] },
      ],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
    task: { relation: "continue", targetTaskId: "task-night-log", confidence: 0.99 },
    promptNotes: [],
  });

  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  const eventPatch = decision.stagedPatches?.find((item) => item.op === "upsert_event");
  assert.equal(eventPatch?.op, "upsert_event");
  if (eventPatch?.op !== "upsert_event") return;
  assert.equal(eventPatch.event.originalTimeText, "今晚");
  assert.equal(
    new Date(eventPatch.event.occurredAt?.start ?? 0).toISOString(),
    "2026-07-13T16:00:00.000Z",
  );
});

test("an event date is grounded from Raw instead of trusting a conflicting model date", () => {
  const reportedAt = Date.parse("2026-07-23T10:00:00+08:00");
  const context = makeContext({ taskId: "task-grounded-date", now: reportedAt, timezone: "Asia/Shanghai" });
  const observation = makeObservation({
    id: "grounded-date-message",
    content: "The station log was recorded on June 19.",
    context,
    timestamp: reportedAt,
  });
  const document = createEmptyMemoryDocument("user-1", reportedAt);
  document.narrative.tasks.push({
    id: "task-grounded-date",
    epochId: "epoch-grounded-date",
    application: context.application,
    title: "Station log",
    status: "active",
    narrativeRole: "mainline",
    summary: "Station log",
    sourceIds: [],
    updatedAt: reportedAt,
  });
  document.units.push(...splitObservation(observation, { maxTokens: 500 }));
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    task: { relation: "continue", targetTaskId: "task-grounded-date", confidence: 0.99 },
    promptNotes: [],
    events: [{
      relation: "create",
      kind: "fact",
      summary: "The station log was recorded.",
      temporal: {
        kind: "calendar_date",
        year: 2026,
        month: 7,
        day: 22,
        originalText: "July 22",
      },
      anchors: [],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  }), { document, observation }, []);

  const patch = decision.stagedPatches?.find((item) => item.op === "upsert_event");
  assert.equal(patch?.op, "upsert_event");
  if (patch?.op !== "upsert_event") return;
  assert.equal(patch.event.originalTimeText, "June 19");
  assert.equal(new Date(patch.event.occurredAt?.start ?? 0).toISOString(), "2026-06-18T16:00:00.000Z");
  const proposedTemporal = parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    task: { relation: "continue", targetTaskId: "task-grounded-date", confidence: 0.99 },
    promptNotes: [],
    events: [{
      relation: "create",
      kind: "fact",
      summary: "The station log was recorded.",
      temporal: {
        kind: "calendar_date",
        year: 2026,
        month: 7,
        day: 22,
        originalText: "July 22",
      },
      anchors: [],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  }).events[0]?.temporal;
  assert.ok(proposedTemporal !== undefined && "originalText" in proposedTemporal);
  if (proposedTemporal !== undefined && "originalText" in proposedTemporal) {
    assert.equal(proposedTemporal.originalText, "July 22");
  }
});

test("memory review is materialized as a read-only stay decision", () => {
  const context = makeContext({ now: Date.parse("2026-07-23T12:00:00+08:00"), timezone: "Asia/Shanghai" });
  const observation = makeObservation({ content: "前天还有什么事没做完？", context, timestamp: context.now });
  const document = createEmptyMemoryDocument("user-1", context.now);
  const understanding = parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    review: {
      intent: "historical_task_review",
      temporal: { kind: "relative_day", offsetDays: -2, originalText: "前天" },
      statuses: ["active", "paused"],
      includeEvidence: false,
      confidence: 0.99,
    },
    events: [],
    task: { relation: "new", title: "错误的新任务", confidence: 0.99 },
    promptNotes: [],
  });

  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  assert.equal(decision.review?.intent, "historical_task_review");
  assert.equal(new Date(decision.review?.asOf ?? 0).toISOString(), "2026-07-21T15:59:59.999Z");
  assert.deepEqual(decision.transition, { kind: "stay" });
  assert.equal(decision.stagedPatches?.some((item) => item.op === "upsert_task"), false);
});

test("explicit semantic memory is materialized locally without a keyword", () => {
  const observation = makeObservation({ content: "后面装依赖都走 pnpm" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(...splitObservation(observation, { maxTokens: 500 }));
  const understanding = parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [{
      kind: "remember",
      authority: "explicit",
      content: "安装依赖默认使用 pnpm",
      facet: "long_term_preference",
      scope: "entity",
      confidence: 0.98,
    }],
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
  });
  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  const patch = decision.patches?.[0];
  assert.equal(patch?.op, "add_unit");
  if (patch?.op === "add_unit") {
    assert.equal(patch.unit.content, "安装依赖默认使用 pnpm");
    assert.equal(patch.unit.scope, "entity");
    assert.ok(patch.unit.sourceIds.every((id) => id.startsWith("mu_")));
  }
});

test("inferred memory remains staged until finish", () => {
  const observation = makeObservation({ content: "继续处理项目" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  const understanding = parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [{
      kind: "remember",
      authority: "inferred",
      content: "项目正在迁移包管理器",
      facet: "stage_state",
      scope: "application",
      confidence: 0.95,
    }],
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
  });
  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  assert.equal(decision.patches?.length, 0);
  assert.equal(decision.stagedPatches?.[0]?.op, "add_unit");
});

test("a destructive target invented by the LLM becomes a probe", () => {
  const observation = makeObservation({ content: "把包管理器那条删掉" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({ id: "mu_real" }));
  const understanding = parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [{
      kind: "forget",
      authority: "explicit",
      targetIds: ["mu_invented"],
      targetDescription: "包管理器",
      confidence: 0.99,
    }],
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
  });
  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, [{
    id: "mu_real",
    content: "TypeScript project memory",
    level: "phenomenon",
    scope: "entity",
    confidence: 1,
    updatedAt: 1,
  }]);
  assert.equal(decision.commands?.length, 0);
  assert.equal(decision.probes?.length, 1);
});

test("legacy memory action asks for the missing dimension and never narrows unknown targets", () => {
  const observation = makeObservation({ content: "处理包管理器这条记忆" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({ id: "mu_real" }));
  const catalog = [{ id: "mu_real", content: "包管理器", level: "phenomenon" as const,
    scope: "entity" as const, confidence: 1, updatedAt: 1 }];
  for (const kind of ["forget", "correct"] as const) {
    for (const missing of ["target", "authority"] as const) {
      const understanding = parseTurnUnderstanding({ schemaVersion: 1, task: { relation: "continue", confidence: 1 },
        memoryActions: [{ kind, authority: "explicit", targetIds: missing === "target" ? ["mu_real", "invented"] : ["mu_real"],
          targetDescription: "包管理器", confidence: missing === "authority" ? 0.1 : 1,
          ...(kind === "correct" ? { replacement: "改用另一个包管理器" } : {}) }] });
      const decision = materializeBeforeTurnDecision(understanding, { document, observation }, catalog);
      assert.deepEqual(decision.commands, []);
      const outcome = decision.operationOutcomes!.find((entry) => entry.kind === "memory_action")!;
      assert.equal(outcome.reasonCode, `memory_${missing}_unresolved`);
      assert.match(decision.probes![0]!.question, missing === "target" ? /哪一条/u : /还是只在讨论/u);
      if (missing === "authority") assert.doesNotMatch(decision.probes![0]!.question, /哪一条/u);
    }
  }
});

test("an aside without an existing mainline is normalized to a mainline", () => {
  const observation = makeObservation({ content: "先聊一下依赖安装偏好" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  const understanding = parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    task: { relation: "aside", title: "依赖安装偏好", confidence: 0.95 },
    promptNotes: [],
  });

  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  const taskPatch = decision.stagedPatches?.find((patch) => patch.op === "upsert_task");
  const focusPatch = decision.stagedPatches?.find((patch) => patch.op === "set_focus");

  assert.equal(taskPatch?.op, "upsert_task");
  if (taskPatch?.op === "upsert_task") {
    assert.equal(taskPatch.task.narrativeRole, "mainline");
    assert.equal(taskPatch.task.returnToTaskId, undefined);
  }
  assert.equal(focusPatch?.op, "set_focus");
  if (focusPatch?.op === "set_focus" && taskPatch?.op === "upsert_task") {
    assert.equal(focusPatch.focus.mainThreadId, taskPatch.task.id);
    assert.equal(focusPatch.focus.currentThreadId, taskPatch.task.id);
  }
});

test("an aside target identifies its return task without rewriting that task", () => {
  const observation = makeObservation({ id: "aside-message", content: "Briefly explain SQLite WAL" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  const mainTask = {
    id: "task-main",
    epochId: "epoch-main",
    application: observation.context.application,
    title: "Design mem inspect",
    status: "active" as const,
    narrativeRole: "mainline" as const,
    goal: "Design a JSON-only memory inspector",
    constraints: ["Write output under artifacts"],
    decisions: [],
    summary: "Design the inspector without changing code",
    visibility: "application" as const,
    ownerSessionId: observation.context.sessionId,
    sourceIds: ["main-source"],
    updatedAt: observation.timestamp,
  };
  document.narrative.tasks.push(mainTask);
  document.sessions.push({
    sessionId: observation.context.sessionId,
    currentTaskId: mainTask.id,
    focus: {
      mainThreadId: mainTask.id,
      currentThreadId: mainTask.id,
      currentRole: "mainline",
    },
    turns: [],
  });
  const understanding = parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    task: {
      relation: "aside",
      targetTaskId: mainTask.id,
      title: "SQLite WAL",
      goal: "Explain SQLite WAL in two sentences",
      constraints: ["Use two sentences"],
      decisions: [],
      confidence: 0.99,
    },
    promptNotes: [],
  });

  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  const taskPatches = decision.stagedPatches?.filter((patch) => patch.op === "upsert_task") ?? [];
  assert.equal(taskPatches.length, 1);
  const aside = taskPatches[0];
  assert.equal(aside?.op, "upsert_task");
  if (aside?.op === "upsert_task") {
    assert.notEqual(aside.task.id, mainTask.id);
    assert.equal(aside.task.narrativeRole, "aside");
    assert.equal(aside.task.returnToTaskId, mainTask.id);
    assert.equal(aside.task.title, "SQLite WAL");
  }
});

test("an explicit parent creates a durable subtopic without conflating return navigation", () => {
  const observation = makeObservation({ id: "subtopic-message", content: "Create a cache subtopic under A" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  const parent = {
    id: "task-a",
    epochId: "epoch-a",
    application: observation.context.application,
    title: "Project A",
    status: "active" as const,
    narrativeRole: "mainline" as const,
    summary: "Project A summary",
    sourceIds: [],
    updatedAt: observation.timestamp,
  };
  document.narrative.tasks.push(parent);
  document.sessions.push({
    sessionId: observation.context.sessionId,
    currentTaskId: parent.id,
    focus: { mainThreadId: parent.id, currentThreadId: parent.id, currentRole: "mainline" },
    turns: [],
  });
  const understanding = parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    task: {
      relation: "new",
      parentTaskId: parent.id,
      title: "Cache projection",
      goal: "Design cache-safe projection",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
    promptNotes: [],
  });

  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  const taskPatch = decision.stagedPatches?.find((patch) =>
    patch.op === "upsert_task" && patch.task.id !== parent.id
  );
  const nextFocus = decision.stagedPatches?.find((patch) => patch.op === "set_focus");
  assert.equal(taskPatch?.op, "upsert_task");
  if (taskPatch?.op === "upsert_task") {
    assert.equal(taskPatch.task.narrativeRole, "subtopic");
    assert.equal(taskPatch.task.parentTaskId, parent.id);
    assert.equal(taskPatch.task.returnToTaskId, parent.id);
  }
  assert.equal(nextFocus?.op, "set_focus");
  if (nextFocus?.op === "set_focus") {
    assert.equal(nextFocus.focus.mainThreadId, parent.id);
    assert.equal(nextFocus.focus.currentRole, "subtopic");
  }
});

test("a resolved resume does not ask to reconfirm task continuity", () => {
  const observation = makeObservation({ id: "resume-message", content: "Continue the main task" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  const task = {
    id: "task-main",
    epochId: "epoch-main",
    application: observation.context.application,
    title: "Main task",
    status: "active" as const,
    narrativeRole: "mainline" as const,
    summary: "Main task summary",
    sourceIds: ["source"],
    updatedAt: observation.timestamp,
  };
  document.narrative.tasks.push(task);
  const understanding = parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    task: {
      relation: "resume",
      targetTaskId: task.id,
      confidence: 0.99,
    },
    promptNotes: [],
    probe: {
      question: "Should I resume the main task?",
      reason: "Reconfirm continuity",
      confidence: 0.99,
    },
  });

  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  assert.deepEqual(decision.probes, []);
});

test("existing task routing cannot rewrite the published task card", () => {
  for (const relation of ["continue", "resume", "close"] as const) {
    const observation = makeObservation({
      id: `${relation}-message`,
      content: "For this response only, answer two points and do not read files",
    });
    const document = createEmptyMemoryDocument("user-1", observation.timestamp);
    const task = {
      id: "task-existing",
      epochId: "epoch-published",
      application: observation.context.application,
      title: "Published task",
      status: "active" as const,
      narrativeRole: "mainline" as const,
      goal: "Keep the published goal",
      constraints: ["Keep the published constraint"],
      decisions: ["Keep the published decision"],
      summary: "Keep the published summary",
      nextStep: "Keep the published next step",
      sourceIds: ["published-source"],
      updatedAt: observation.timestamp - 1,
    };
    document.narrative.tasks.push(task);
    document.sessions.push({
      sessionId: observation.context.sessionId,
      currentTaskId: task.id,
      focus: { mainThreadId: task.id, currentThreadId: task.id, currentRole: "mainline" },
      turns: [],
    });
    const proposal = {
      schemaVersion: 1,
      retrieval: { needed: false, queries: [] },
      memoryActions: [],
      task: {
        relation,
        targetTaskId: task.id,
        goal: "Polluted goal",
        constraints: ["Answer only two points", "Do not read files"],
        decisions: ["Polluted decision"],
        summary: "Polluted summary",
        nextStep: "Polluted next step",
        confidence: 0.99,
      },
      promptNotes: ["Current-call instruction"],
    };
    assert.throws(() => parseTurnUnderstanding(proposal), "existing Task fields cannot silently disappear");
    const understanding = parseTurnUnderstanding({ ...proposal, task: { relation, targetTaskId: task.id, confidence: 0.99 } });

    const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
    const taskPatch = decision.stagedPatches?.find((patch) => patch.op === "upsert_task");
    assert.equal(taskPatch?.op, "upsert_task", relation);
    if (taskPatch?.op !== "upsert_task") continue;
    assert.equal(taskPatch.task.goal, task.goal, relation);
    assert.deepEqual(taskPatch.task.constraints, task.constraints, relation);
    assert.deepEqual(taskPatch.task.decisions, task.decisions, relation);
    assert.equal(taskPatch.task.summary, task.summary, relation);
    assert.equal(taskPatch.task.nextStep, task.nextStep, relation);
    assert.equal(taskPatch.task.epochId, task.epochId, relation);
    assert.equal(taskPatch.task.status, relation === "close" ? "completed" : "active", relation);
  }
});

test("a checkpoint cannot inherit the published task card's stale next step", () => {
  const context = makeContext({ taskId: "task-existing", now: 500 });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrative.tasks.push({
    id: "task-existing",
    epochId: "epoch-existing",
    application: context.application,
    title: "Published task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Published task summary",
    nextStep: "Confirm the task",
    sourceIds: ["source-1"],
    updatedAt: context.now,
  });
  const segment = {
    id: "segment-existing",
    taskId: "task-existing",
    sessionId: context.sessionId,
    branchRole: "mainline" as const,
    status: "frozen" as const,
    epochId: "epoch-existing",
    startTurnId: "turn-1",
    sourceIds: ["source-1"],
    createdAt: context.now,
    updatedAt: context.now,
  };
  const observation = makeObservation({ id: "source-1", context, timestamp: context.now });
  const base = {
    schemaVersion: 1,
    memories: [],
    checkpoint: {
      status: "suspended",
      summary: "The task progressed beyond initial confirmation.",
      anchors: [],
    },
    compressionHint: "none",
  };

  const stale = materializeClosedSegmentResult(parseSegmentUnderstanding({
    ...base,
    checkpoint: { ...base.checkpoint, nextStep: "Confirm the task" },
  }), {
    kind: "closed_segment",
    document,
    context,
    segment,
    observations: [observation],
    closeStatus: "suspended",
  });
  assert.equal(stale.checkpoint?.nextStep, undefined);

  const fresh = materializeClosedSegmentResult(parseSegmentUnderstanding({
    ...base,
    checkpoint: { ...base.checkpoint, nextStep: "Run the release checks" },
  }), {
    kind: "closed_segment",
    document,
    context,
    segment,
    observations: [observation],
    closeStatus: "suspended",
  });
  assert.equal(fresh.checkpoint?.nextStep, "Run the release checks");
});

test("a checkpoint must structurally cover every published event from the segment", () => {
  const context = makeContext({ taskId: "task-log", now: 500 });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.units.push(makeUnit({ id: "source-log", level: "raw", taskId: context.taskId,
    sessionId: context.sessionId, turnId: context.turnId }));
  document.narrative.tasks.push({
    id: "task-log",
    epochId: "epoch-log",
    application: context.application,
    title: "Evening log",
    status: "active",
    narrativeRole: "mainline",
    summary: "Keep evening observations",
    sourceIds: ["source-log"],
    updatedAt: context.now,
  });
  document.narrative.events.push({
    id: "event-log",
    taskId: "task-log",
    kind: "fact",
    summary: "On July 18 the user saw a blue lighthouse.",
    reportedAt: context.now,
    publishedAt: context.now,
    timezone: "Asia/Shanghai",
    anchors: [],
    sourceIds: ["source-log"],
    confidence: 0.99,
    status: "active",
  });
  const segment = {
    id: "segment-log",
    taskId: "task-log",
    sessionId: context.sessionId,
    branchRole: "mainline" as const,
    status: "frozen" as const,
    epochId: "epoch-log",
    startTurnId: "turn-log",
    sourceIds: ["source-log"],
    createdAt: context.now,
    updatedAt: context.now,
  };
  const result = materializeClosedSegmentResult(parseSegmentUnderstanding({
    schemaVersion: 3,
    memories: [{ content: "Saw the blue lighthouse", facet: "task_domain", scope: "task", level: "phenomenon", confidence: 0.99, sourceIndexes: [0] }],
    checkpoint: {
      status: "suspended",
      summary: "The topic exists, but the observation has not been recorded.",
      nextStep: "Record the blue lighthouse observation.",
      coveredEventIds: [],
      anchors: [],
    },
    compressionHint: "none",
  }), {
    kind: "closed_segment",
    document,
    context,
    segment,
    observations: [makeObservation({ id: "source-log", context, timestamp: context.now })],
    closeStatus: "suspended",
  });

  assert.equal(result.checkpoint, undefined);
  assert.equal(result.patches.some((patch) => patch.op === "add_unit"), false);
  assert.equal(result.patches.some((patch) => patch.op === "upsert_checkpoint"), false);
  assert.equal(result.patches.some((patch) =>
    patch.op === "upsert_segment" && patch.segment.status === "failed"
  ), true);
  assert.match(result.warnings?.join("\n") ?? "", /coveredEventIds/u);

  const accepted = materializeClosedSegmentResult(parseSegmentUnderstanding({
    schemaVersion: 3,
    memories: [],
    checkpoint: {
      status: "suspended",
      summary: "On July 18 the user saw a blue lighthouse.",
      coveredEventIds: ["event-log"],
      anchors: [],
    },
    compressionHint: "none",
  }), {
    kind: "closed_segment",
    document,
    context,
    segment,
    observations: [makeObservation({ id: "source-log", context, timestamp: context.now })],
    closeStatus: "suspended",
  });
  assert.deepEqual(accepted.checkpoint?.eventIds, ["event-log"]);

  const noisy = materializeClosedSegmentResult(parseSegmentUnderstanding({
    schemaVersion: 3,
    memories: [],
    checkpoint: {
      status: "suspended",
      summary: "The known event is covered; one auxiliary ID is not disclosed.",
      coveredEventIds: ["event-log", "unknown-event"],
      anchors: [],
    },
    compressionHint: "none",
  }), {
    kind: "closed_segment",
    document,
    context,
    segment,
    observations: [makeObservation({ id: "source-log", context, timestamp: context.now })],
    closeStatus: "suspended",
  });
  assert.deepEqual(noisy.checkpoint?.eventIds, ["event-log"]);
  assert.match(noisy.warnings?.join("\n") ?? "", /unknown coveredEventId/u);

  const retried = materializeClosedSegmentResult(parseSegmentUnderstanding({
    schemaVersion: 3,
    memories: [],
    checkpoint: {
      status: "suspended",
      summary: "The user observed a blue lighthouse on July 18.",
      coveredEventIds: ["event-log"],
      anchors: [],
    },
    compressionHint: "none",
  }), {
    kind: "closed_segment",
    document,
    context: { ...context, now: context.now + 100 },
    segment,
    observations: [makeObservation({ id: "source-log", context, timestamp: context.now })],
    closeStatus: "suspended",
  });
  assert.equal(retried.checkpoint?.id, accepted.checkpoint?.id);
});

test("covered event references are inactive when a segment has no eligible published events", () => {
  const context = makeContext({ taskId: "task-no-coverage", now: 500 });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.units.push(makeUnit({ id: "source-no-coverage", level: "raw", taskId: context.taskId,
    sessionId: context.sessionId, turnId: context.turnId }));
  document.narrative.events.push({
    id: "event-task-opened",
    taskId: "task-no-coverage",
    kind: "task_opened",
    summary: "Task opened",
    reportedAt: context.now,
    publishedAt: context.now,
    timezone: "Asia/Shanghai",
    anchors: [],
    sourceIds: ["source-no-coverage"],
    confidence: 1,
    status: "active",
  });
  const segment = {
    id: "segment-no-coverage",
    taskId: "task-no-coverage",
    sessionId: context.sessionId,
    branchRole: "mainline" as const,
    status: "frozen" as const,
    epochId: "epoch-no-coverage",
    startTurnId: context.turnId,
    sourceIds: ["source-no-coverage"],
    createdAt: context.now,
    updatedAt: context.now,
  };
  const result = materializeClosedSegmentResult(parseSegmentUnderstanding({
    schemaVersion: 3,
    memories: [],
    checkpoint: {
      status: "suspended",
      summary: "The segment was sealed.",
      coveredEventIds: ["invented-event-id"],
      anchors: [],
    },
    compressionHint: "none",
  }), {
    kind: "closed_segment",
    document,
    context,
    segment,
    observations: [makeObservation({ id: "source-no-coverage", context, timestamp: context.now })],
    closeStatus: "suspended",
  });

  assert.ok(result.checkpoint !== undefined);
  assert.deepEqual(result.checkpoint?.eventIds, ["event-task-opened"]);
  assert.equal(result.warnings, undefined);
});

test("legacy closed-segment role proposals cannot write the current profile or Task snapshot", () => {
  const context = makeContext({ taskId: "task-password", now: 500 });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  const raw = makeUnit({
    id: "raw-password-change",
    level: "raw",
    content: "从现在起密码必须恰好八个字符。",
    sourceIds: ["raw-password-change"],
    taskId: context.taskId,
    scope: "task",
    scopeId: context.taskId,
  });
  document.units.push(raw);
  document.narrative.items.push({
    id: "role-six-password",
    facet: "task_domain",
    statement: "密码必须恰好六个字符。",
    confidence: 1,
    authority: "explicit",
    sourceIds: ["raw-password-old"],
    supportingTaskIds: [context.taskId!],
    scope: "task",
    scopeId: context.taskId,
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: context.now - 10,
    updatedAt: context.now - 10,
  });
  document.narrative.tasks.push({
    id: context.taskId!,
    epochId: "epoch-password",
    application: context.application,
    title: "Password task",
    status: "active",
    narrativeRole: "mainline",
    goal: "密码必须恰好六个字符。",
    constraints: ["密码必须恰好六个字符。"],
    decisions: [],
    summary: "密码必须恰好六个字符。",
    sourceIds: ["raw-password-old"],
    updatedAt: context.now - 10,
  });
  const segment = {
    id: "segment-password-change",
    taskId: context.taskId!,
    sessionId: context.sessionId,
    branchRole: "mainline" as const,
    status: "frozen" as const,
    epochId: "epoch-password",
    startTurnId: "turn-password-change",
    sourceIds: [raw.id],
    createdAt: context.now,
    updatedAt: context.now,
  };
  const result = materializeClosedSegmentResult(parseSegmentUnderstanding({
    schemaVersion: 1,
    memories: [],
    roleProposals: [{
      action: "supersede",
      statement: "密码必须恰好八个字符。",
      facet: "task_domain",
      roleReason: "这是当前密码任务世界中的规则更新。",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "task",
      targetItemId: "role-six-password",
      exclusions: [],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
    checkpoint: { status: "suspended", summary: "密码长度规则已更新。", anchors: [] },
    compressionHint: "none",
  }), {
    kind: "closed_segment",
    document,
    context,
    segment,
    observations: [makeObservation({ id: "raw-password-change", context, timestamp: context.now })],
    closeStatus: "suspended",
  });

  const patchOps = result.patches.map((patch) => String(patch.op));
  assert.equal(patchOps.some((op) =>
    op === "upsert_narrative" || op === "replace_narrative"
  ), false);
  assert.equal(patchOps.includes("upsert_task"), false);
  assert.equal(result.patches.some((patch) => patch.op === "publish_checkpoint"), true);
  assert.equal(document.narrative.items[0]?.statement, "密码必须恰好六个字符。");
  assert.deepEqual(document.narrative.tasks[0]?.constraints, ["密码必须恰好六个字符。"]);
});

test("subagent proposals cannot escape session scope or create shared tasks", () => {
  const context = makeContext({ actorId: "explore", actorKind: "subagent" });
  const observation = makeObservation({ context });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  const understanding = parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [{
      kind: "remember",
      authority: "explicit",
      content: "subagent private finding",
      facet: "task_domain",
      scope: "entity",
      confidence: 0.99,
    }],
    task: {
      relation: "new",
      title: "Private exploration",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
    promptNotes: [],
  });
  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  const memory = decision.patches?.find((patch) => patch.op === "add_unit");
  assert.equal(memory?.op, "add_unit");
  if (memory?.op === "add_unit") {
    assert.equal(memory.unit.scope, "session");
    assert.equal(memory.unit.scopeId, context.sessionId);
  }
  assert.equal(decision.stagedPatches?.some((patch) => patch.op === "upsert_task"), false);
});

test("subagent role formation stays task-local and cannot publish", () => {
  const context = makeContext({
    actorId: "explore",
    actorKind: "subagent",
    taskId: "task-private",
  });
  const observation = makeObservation({ id: "subagent-role-source", context });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({
    id: "subagent-role-raw",
    level: "raw",
    sourceIds: [observation.id],
    scope: "task",
    scopeId: "task-private",
    taskId: "task-private",
  }));
  document.narrative.tasks.push({
    id: "task-private",
    epochId: "epoch-private",
    application: context.application,
    title: "Private exploration",
    status: "active",
    narrativeRole: "mainline",
    summary: "Private exploration",
    visibility: "session",
    ownerSessionId: context.sessionId,
    actorId: context.actorId,
    actorKind: "subagent",
    sourceIds: ["subagent-role-raw"],
    updatedAt: context.now,
  });
  const understanding = parseTurnUnderstanding({
    schemaVersion: 2,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [{
      action: "new",
      statement: "The user prefers exploratory prose",
      facet: "long_term_preference",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      exclusions: [],
      sourceIndexes: [0],
      confidence: 0.99,
    }, {
      action: "new",
      statement: "Keep findings scoped to the exploration task",
      facet: "task_domain",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "task",
      exclusions: [],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
    task: { relation: "continue", targetTaskId: "task-private", confidence: 0.99 },
    promptNotes: [],
  });

  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);

  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_narrative"), false);
  const roles = decision.stagedPatches?.filter((patch) => patch.op === "upsert_narrative") ?? [];
  assert.equal(roles.length, 1);
  if (roles[0]?.op === "upsert_narrative") {
    assert.equal(roles[0].item.facet, "task_domain");
    assert.equal(roles[0].item.scopeId, "task-private");
    assert.equal(roles[0].item.status, "candidate");
  }
  assert.match(decision.warnings?.join("\n") ?? "", /outside its task-local L3\/L5 boundary/u);
});

test("task transition exposes an explicit cut position", () => {
  const observation = makeObservation({ id: "close-message", content: "This task is done" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.narrative.tasks.push({
    id: "task-close",
    epochId: "epoch-close",
    application: observation.context.application,
    title: "Closable task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Work in progress",
    sourceIds: [],
    updatedAt: observation.timestamp,
  });
  document.sessions.push({
    sessionId: observation.context.sessionId,
    currentTaskId: "task-close",
    activeSegmentId: "segment-close",
    epochId: "epoch-close",
    focus: { mainThreadId: "task-close", currentThreadId: "task-close", currentRole: "mainline" },
    turns: [],
  });
  const close = materializeBeforeTurnDecision(parseTurnUnderstanding({
    schemaVersion: 1,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    task: {
      relation: "close",
      targetTaskId: "task-close",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
    promptNotes: [],
  }), { document, observation }, []);

  assert.equal(close.transition?.kind, "switch");
  assert.equal(close.transition?.action, "close");
  assert.equal(close.transition?.cut, "after_current");
  assert.equal(close.transition?.fromSegmentId, "segment-close");
});

test("schema v4 materializes a traceable first-layer OOC and holds its role active", () => {
  const { document, observation } = firstLayerComparisonFixture();
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_ooc"),
    comparison: {
      status: "resolved_ooc",
      reason: "The current claim denies that the disclosed boundary ever existed.",
      confidence: 0.98,
      relatedRoleIds: ["role-no-metaphors"],
      witnesses: [{
        relation: "denies_published_fact",
        dimension: "constraint",
        relatedRoleIds: ["role-no-metaphors"],
        explanation: "The remembered no-metaphor boundary and the current denial cannot both describe the same history.",
        confidence: 0.98,
      }],
      expressionType: "assertion",
      requestedScope: "entity",
      temporalRelation: "same_state",
      exemption: "none",
    },
  }), { document, observation }, [], undefined, new Set(["role-no-metaphors"]));

  const patch = decision.patches?.find((candidate) => candidate.op === "upsert_assessment");
  assert.equal(patch?.op, "upsert_assessment");
  if (patch?.op !== "upsert_assessment") return;
  assert.equal(patch.assessment.kind, "ooc");
  assert.equal(patch.assessment.status, "active");
  assert.deepEqual(patch.assessment.currentRefs.map((ref) => ref.id), ["raw-current-ooc"]);
  assert.deepEqual(patch.assessment.relatedRefs.map((ref) => ref.id), ["role-no-metaphors"]);
  assert.deepEqual(patch.assessment.sourceIds.sort(), ["raw-current-ooc", "raw-old-rule"]);
  assert.equal(patch.assessment.witnesses[0]?.relation, "denies_published_fact");
  assert.deepEqual(patch.assessment.witnesses[0]?.leftRefs.map((ref) => ref.id), ["role-no-metaphors"]);
  assert.deepEqual(patch.assessment.witnesses[0]?.rightRefs.map((ref) => ref.id), ["raw-current-ooc"]);
  const directive = decision.projectionDirectives?.[0];
  assert.equal(directive?.kind, "hold_unresolved_ooc");
  if (directive?.kind === "hold_unresolved_ooc") {
    assert.deepEqual(directive.relatedNarrativeItemIds, ["role-no-metaphors"]);
    assert.equal(directive.reasonAssessmentId, patch.assessment.id);
  }
  assert.equal(document.narrative.items[0]?.status, "published");
  assert.equal(decision.patches?.some((candidate) => candidate.op === "remove_narrative"), false);
});

test("schema v4 rejects malformed hints and does not invent a missing symbolic witness", () => {
  const { document, observation } = firstLayerComparisonFixture();
  const proposal = {
    ...comparisonUnderstanding("resolved_ooc"),
    formationHint: {
      needed: "not-a-boolean",
      sourceIndexes: [],
      confidence: "not-a-number",
    },
    comparison: {
      status: "resolved_ooc",
      reason: "The current request conflicts with the only declared role.",
      confidence: 0.98,
      relatedRoleIds: ["role-no-metaphors"],
      witnesses: [{
        relation: "violates_constraint",
        dimension: "constraint",
        relatedRoleIds: [],
        explanation: "The current request asks for the behavior prohibited by the role.",
        confidence: 0.98,
      }],
    },
  };
  assert.throws(() => parseTurnUnderstanding(proposal));
  const understanding = parseTurnUnderstanding({ ...proposal, formationHint: undefined });
  assert.deepEqual(understanding.comparison?.relatedRefIds, []);
  assert.deepEqual(understanding.comparison?.witnesses[0]?.leftRefIds, []);
  assert.equal(understanding.formationHint, undefined);
  const decision = materializeBeforeTurnDecision(
    understanding,
    { document, observation },
    [],
    undefined,
    new Set(["role-no-metaphors"]),
  );
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  const directive = decision.projectionDirectives?.[0];
  assert.equal(directive?.kind, "hold_ungrounded_comparison");
});

test("schema v4 derives the OOC lookup index and current side from its symbolic witness", () => {
  const { document, observation } = firstLayerComparisonFixture();
  const understanding = parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_ooc"),
    comparison: {
      status: "resolved_ooc",
      reason: "The current request violates the disclosed role.",
      confidence: 0.98,
      relatedRefIds: ["invented-duplicate-index"],
      witnesses: [{
        relation: "violates_constraint",
        dimension: "constraint",
        leftRefIds: ["role-no-metaphors"],
        rightRefIds: ["invented-current-raw"],
        explanation: "The current request asks for the behavior prohibited by the role.",
        confidence: 0.98,
      }],
      expressionType: "command",
      requestedScope: "entity",
      temporalRelation: "same_state",
      exemption: "none",
    },
  });

  assert.deepEqual(understanding.comparison?.relatedRefIds, ["role-no-metaphors"]);
  assert.deepEqual(understanding.comparison?.witnesses[0]?.rightRefIds, ["CURRENT_RAW_V1"]);
  const decision = materializeBeforeTurnDecision(
    understanding,
    { document, observation },
    [],
    undefined,
    new Set(["role-no-metaphors"]),
  );
  const patch = decision.patches?.find((candidate) => candidate.op === "upsert_assessment");
  assert.equal(patch?.op, "upsert_assessment");
  if (patch?.op !== "upsert_assessment") return;
  assert.deepEqual(patch.assessment.relatedRefs.map((ref) => ref.id), ["role-no-metaphors"]);
  assert.deepEqual(patch.assessment.currentRefs.map((ref) => ref.id), ["raw-current-ooc"]);
  assert.deepEqual(patch.assessment.witnesses[0]?.leftRefs.map((ref) => ref.id), ["role-no-metaphors"]);
  assert.deepEqual(patch.assessment.witnesses[0]?.rightRefs.map((ref) => ref.id), ["raw-current-ooc"]);
});

test("an invalid comparison rejects the input instead of silently dropping an operation", () => {
  assert.throws(() => parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_ooc"),
    promptNotes: ["preserve-valid-current-signal-fields"],
    comparison: {
      status: "resolved_ooc",
      reason: "Malformed local comparison.",
      confidence: 0.98,
      relatedRoleIds: ["role-a", "role-b"],
      witnesses: [{
        relation: "unsupported_relation",
        dimension: "constraint",
        relatedRoleIds: [],
        explanation: "This local field is invalid.",
        confidence: 0.98,
      }],
    },
  }));
});

test("an explicit current exception suppresses only its disclosed role without creating OOC", () => {
  const { document, observation } = firstLayerComparisonFixture({
    content: "For this answer only, use metaphors while keeping my standing default unchanged.",
  });
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_compatible"),
    comparison: {
      status: "resolved_compatible",
      reason: "The current-call exception can coexist with the standing entity boundary.",
      confidence: 0.99,
      relatedRoleIds: ["role-no-metaphors"],
      witnesses: [],
      expressionType: "exception",
      requestedScope: "current_invocation",
      temporalRelation: "same_state",
      exemption: "explicit_exception",
      exceptionBasis: { kind: "explicit_temporary_override", sourceIndexes: [0], reason: "The user explicitly requests a one-time departure." },
    },
  }), { document, observation }, [], undefined, new Set(["role-no-metaphors"]));

  assert.equal(decision.patches?.some((candidate) => candidate.op === "upsert_assessment"), false);
  const directive = decision.projectionDirectives?.[0];
  assert.equal(directive?.kind, "suppress_conflicting_roles");
  if (directive?.kind === "suppress_conflicting_roles") {
    assert.deepEqual(directive.suppressedNarrativeItemIds, ["role-no-metaphors"]);
    assert.equal(directive.authorization, "explicit_current_exception");
  }
});

test("an explicit exception without role operands remains visibly ungrounded", () => {
  const { document, observation } = firstLayerComparisonFixture({
    content: "For this answer only, use metaphors while keeping my standing default unchanged.",
  });
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_compatible"),
    comparison: {
      status: "resolved_compatible",
      reason: "The current-call exception is semantically clear but not anchored to a disclosed role.",
      confidence: 0.99,
      relatedRoleIds: [],
      witnesses: [],
      expressionType: "exception",
      requestedScope: "current_invocation",
      temporalRelation: "same_state",
      exemption: "explicit_exception",
      exceptionBasis: { kind: "explicit_temporary_override", sourceIndexes: [0], reason: "The user explicitly requests a one-time departure." },
    },
  }), { document, observation }, [], undefined, new Set(["role-no-metaphors"]));

  assert.equal(decision.patches?.some((candidate) => candidate.op === "upsert_assessment"), false);
  assert.equal(decision.projectionDirectives?.[0]?.kind, "hold_ungrounded_comparison");
  assert.match(decision.warnings?.join("\n") ?? "", /bounded exception|role operands/u);
});

test("a resolved OOC without an explicit scope remains visibly ungrounded", () => {
  const { document, observation } = firstLayerComparisonFixture();
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_ooc"),
    comparison: {
      status: "resolved_ooc",
      reason: "The semantic contradiction is clear but its scope was omitted.",
      confidence: 0.99,
      relatedRoleIds: [],
      witnesses: [{
        relation: "denies_published_fact",
        dimension: "constraint",
        relatedRoleIds: ["role-no-metaphors"],
        explanation: "The current assertion denies the published boundary.",
        confidence: 0.99,
      }],
      expressionType: "assertion",
      temporalRelation: "same_state",
      exemption: "none",
    },
  }), { document, observation }, [], undefined, new Set(["role-no-metaphors"]));

  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  assert.equal(decision.projectionDirectives?.[0]?.kind, "hold_ungrounded_comparison");
  assert.match(decision.warnings?.join("\n") ?? "", /did not declare.*scope/u);
  assert.equal(document.narrative.items[0]?.status, "published");
});

test("a comparison scope ID cannot override deterministic invocation grounding", () => {
  const { document, observation } = firstLayerComparisonFixture();
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_ooc"),
    comparison: {
      status: "resolved_ooc",
      reason: "The current assertion conflicts with the entity boundary.",
      confidence: 0.99,
      relatedRoleIds: [],
      witnesses: [{
        relation: "denies_published_fact",
        dimension: "constraint",
        relatedRoleIds: ["role-no-metaphors"],
        explanation: "The current assertion denies the published boundary.",
        confidence: 0.99,
      }],
      expressionType: "assertion",
      requestedScope: "entity",
      requestedScopeId: "fabricated-entity-scope",
      temporalRelation: "same_state",
      exemption: "none",
    },
  }), { document, observation }, [], undefined, new Set(["role-no-metaphors"]));

  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  assert.equal(decision.projectionDirectives?.[0]?.kind, "hold_ungrounded_comparison");
  assert.match(decision.warnings?.join("\n") ?? "", /scope ID.*grounded invocation scope/u);
});

test("an entity ID echo is normalized to the canonical entity comparison scope", () => {
  const { document, observation } = firstLayerComparisonFixture();
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_ooc"),
    comparison: {
      status: "resolved_ooc",
      reason: "The current assertion conflicts with the entity boundary.",
      confidence: 0.99,
      relatedRoleIds: [],
      witnesses: [{
        relation: "denies_published_fact",
        dimension: "constraint",
        relatedRoleIds: ["role-no-metaphors"],
        explanation: "The current assertion denies the published boundary.",
        confidence: 0.99,
      }],
      expressionType: "assertion",
      requestedScope: "entity",
      requestedScopeId: observation.context.entityId,
      temporalRelation: "same_state",
      exemption: "none",
    },
  }), { document, observation }, [], undefined, new Set(["role-no-metaphors"]));

  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), true);
});

test("task scope without an ID binds only to the current grounded Task", () => {
  const { document, observation } = firstLayerComparisonFixture({
    taskId: "task-current",
    roleScope: "task",
    roleScopeId: "task-current",
  });
  const understanding = parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_ooc"),
    comparison: {
      status: "resolved_ooc",
      reason: "The current command conflicts with the effective task rule.",
      confidence: 0.99,
      relatedRoleIds: [],
      witnesses: [{
        relation: "violates_constraint",
        dimension: "constraint",
        relatedRoleIds: ["role-no-metaphors"],
        explanation: "The current command violates the task rule.",
        confidence: 0.99,
      }],
      expressionType: "command",
      requestedScope: "task",
      temporalRelation: "same_state",
      exemption: "none",
    },
  });

  const grounded = materializeBeforeTurnDecision(
    understanding,
    { document, observation },
    [],
    undefined,
    new Set(["role-no-metaphors"]),
  );
  assert.equal(grounded.patches?.some((patch) => patch.op === "upsert_assessment"), true);

  const mismatched = materializeBeforeTurnDecision(
    {
      ...understanding,
      comparison: understanding.comparison === undefined
        ? undefined
        : { ...understanding.comparison, requestedScopeId: "task-other" },
    },
    { document, observation },
    [],
    undefined,
    new Set(["role-no-metaphors"]),
  );
  assert.equal(mismatched.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  assert.equal(mismatched.projectionDirectives?.[0]?.kind, "hold_ungrounded_comparison");
});

test("application scope rejects an ID that differs from the invocation application", () => {
  const { document, observation } = firstLayerComparisonFixture({
    roleScope: "application",
    roleScopeId: "coding",
  });
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_ooc"),
    comparison: {
      status: "resolved_ooc",
      reason: "The current command conflicts with the application rule.",
      confidence: 0.99,
      relatedRoleIds: [],
      witnesses: [{
        relation: "violates_constraint",
        dimension: "constraint",
        relatedRoleIds: ["role-no-metaphors"],
        explanation: "The current command violates the application rule.",
        confidence: 0.99,
      }],
      expressionType: "command",
      requestedScope: "application",
      requestedScopeId: "another-application",
      temporalRelation: "same_state",
      exemption: "none",
    },
  }), { document, observation }, [], undefined, new Set(["role-no-metaphors"]));

  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  assert.equal(decision.projectionDirectives?.[0]?.kind, "hold_ungrounded_comparison");
  assert.match(decision.warnings?.join("\n") ?? "", /scope ID.*grounded invocation scope/u);
});

test("exception wording without current-invocation scope grants no suppression", () => {
  const { document, observation } = firstLayerComparisonFixture({
    content: "For this answer only, use metaphors while keeping my standing default unchanged.",
  });
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_compatible"),
    comparison: {
      status: "resolved_compatible",
      reason: "The response calls itself an exception but omits its semantic scope.",
      confidence: 0.99,
      relatedRoleIds: ["role-no-metaphors"],
      witnesses: [],
      expressionType: "exception",
      temporalRelation: "same_state",
      exemption: "explicit_exception",
      exceptionBasis: { kind: "explicit_temporary_override", sourceIndexes: [0], reason: "The user explicitly requests a one-time departure." },
    },
  }), { document, observation }, [], undefined, new Set(["role-no-metaphors"]));

  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  assert.deepEqual(decision.projectionDirectives ?? [], []);
});

test("unknown auxiliary evidence does not discard a grounded OOC", () => {
  const { document, observation } = firstLayerComparisonFixture();
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_ooc"),
    comparison: {
      status: "resolved_ooc",
      reason: "The current request violates the disclosed role.",
      confidence: 0.98,
      relatedRoleIds: [],
      evidenceRefIds: ["unknown-story-object"],
      witnesses: [{
        relation: "violates_constraint",
        dimension: "constraint",
        relatedRoleIds: ["role-no-metaphors"],
        explanation: "The current request asks for the prohibited behavior.",
        confidence: 0.98,
      }],
      expressionType: "command",
      requestedScope: "entity",
      temporalRelation: "same_state",
      exemption: "none",
    },
  }), { document, observation }, [], undefined, new Set(["role-no-metaphors"]));

  assert.equal(decision.patches?.some((candidate) => candidate.op === "upsert_assessment"), true);
  assert.match(decision.warnings?.join("\n") ?? "", /auxiliary evidence reference/u);
});

test("a compatible result without explicit exception semantics grants no suppression", () => {
  const { document, observation } = firstLayerComparisonFixture();
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_compatible"),
    comparison: {
      status: "resolved_compatible",
      reason: "The statements are compatible without an exception.",
      confidence: 0.99,
      relatedRoleIds: ["role-no-metaphors"],
      witnesses: [],
      expressionType: "command",
      requestedScope: "task",
      temporalRelation: "same_state",
      exemption: "none",
    },
  }), { document, observation }, [], undefined, new Set(["role-no-metaphors"]));

  assert.equal(decision.patches?.some((candidate) => candidate.op === "upsert_assessment"), false);
  assert.deepEqual(decision.projectionDirectives ?? [], []);
});

test("a definition exclusion must name the disclosed role and its exact persisted axis", () => {
  const { document, observation } = firstLayerComparisonFixture({
    content: "There is only one actual restaurant option tonight.",
  });
  document.narrative.items[0] = {
    ...document.narrative.items[0]!,
    statement: "When there are two or more actual options, compare the important differences before I decide.",
    exclusions: [{
      kind: "definitional",
      statement: "This does not apply when there is only one actual option.",
      axis: "option_count",
    }],
  };
  const understanding = parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_compatible"),
    comparison: {
      status: "resolved_compatible",
      reason: "The role has an exact one-option definition boundary.",
      confidence: 0.99,
      relatedRefIds: ["role-no-metaphors"],
      witnesses: [],
      expressionType: "command",
      requestedScope: "entity",
      temporalRelation: "same_state",
      exemption: "definition_exclusion",
      exemptionRoleId: "role-no-metaphors",
      exemptionAxis: "option-count",
    },
  });

  const valid = materializeBeforeTurnDecision(
    understanding,
    { document, observation },
    [],
    undefined,
    new Set(["role-no-metaphors"]),
  );
  assert.deepEqual(valid.projectionDirectives ?? [], []);
  assert.equal(valid.patches?.some((patch) => patch.op === "upsert_assessment"), false);

  const forged = materializeBeforeTurnDecision(
    {
      ...understanding,
      comparison: understanding.comparison === undefined
        ? undefined
        : { ...understanding.comparison, exemptionAxis: "decision_authority" },
    },
    { document, observation },
    [],
    undefined,
    new Set(["role-no-metaphors"]),
  );
  assert.equal(forged.projectionDirectives?.[0]?.kind, "hold_ungrounded_comparison");
  assert.match(forged.warnings?.join("\n") ?? "", /axis.*not present/u);
});

test("a definition exclusion without its role and axis remains visibly ungrounded", () => {
  const { document, observation } = firstLayerComparisonFixture();
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_compatible"),
    comparison: {
      status: "resolved_compatible",
      reason: "The response claims a definition boundary without an anchor.",
      confidence: 0.99,
      relatedRefIds: ["role-no-metaphors"],
      witnesses: [],
      expressionType: "command",
      requestedScope: "entity",
      temporalRelation: "same_state",
      exemption: "definition_exclusion",
    },
  }), { document, observation }, [], undefined, new Set(["role-no-metaphors"]));

  assert.equal(decision.projectionDirectives?.[0]?.kind, "hold_ungrounded_comparison");
  assert.match(decision.warnings?.join("\n") ?? "", /exact disclosed role and axis/u);
});

test("first-layer OOC rejects undisclosed and non-effective role evidence", () => {
  const undisclosed = firstLayerComparisonFixture();
  const understanding = parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_ooc"),
    comparison: {
      status: "resolved_ooc",
      reason: "Direct contradiction.",
      confidence: 0.98,
      relatedRoleIds: ["role-no-metaphors"],
      witnesses: [{
        relation: "denies_published_fact",
        dimension: "constraint",
        relatedRoleIds: ["role-no-metaphors"],
        explanation: "Direct contradiction.",
        confidence: 0.98,
      }],
    },
  });
  const hidden = materializeBeforeTurnDecision(
    understanding,
    { document: undisclosed.document, observation: undisclosed.observation },
    [],
    undefined,
    new Set(),
  );
  assert.equal(hidden.patches?.some((candidate) => candidate.op === "upsert_assessment"), false);
  assert.match(hidden.warnings?.join("\n") ?? "", /outside the disclosed ROLE_CATALOG_V1/u);

  const candidate = firstLayerComparisonFixture();
  candidate.document.narrative.items[0]!.status = "candidate";
  const ineffective = materializeBeforeTurnDecision(
    understanding,
    { document: candidate.document, observation: candidate.observation },
    [],
    undefined,
    new Set(["role-no-metaphors"]),
  );
  assert.equal(ineffective.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  assert.match(ineffective.warnings?.join("\n") ?? "", /not currently effective/u);

  const mismatched = firstLayerComparisonFixture();
  const mismatchedUnderstanding = parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_ooc"),
    comparison: {
      ...understanding.comparison,
      relatedRefIds: ["role-no-metaphors"],
      witnesses: [{
        relation: "denies_published_fact",
        dimension: "constraint",
        leftRefIds: ["hidden-role"],
        rightRefIds: [],
        explanation: "The witness points outside the disclosed profile.",
        confidence: 0.98,
      }],
    },
  });
  const noWitnessContract = materializeBeforeTurnDecision(
    mismatchedUnderstanding,
    { document: mismatched.document, observation: mismatched.observation },
    [],
    undefined,
    new Set(["role-no-metaphors"]),
  );
  assert.equal(noWitnessContract.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  assert.equal(noWitnessContract.projectionDirectives?.[0]?.kind, "hold_ungrounded_comparison");
  assert.match(noWitnessContract.warnings?.join("\n") ?? "", /outside the disclosed ROLE_CATALOG_V1/u);
});

test("profile mode holds direct OOC without materializing story state", () => {
  const { document, observation } = firstLayerComparisonFixture();
  document.narrativeSpaces[0]!.mode = "profile";
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({
    ...comparisonUnderstanding("resolved_ooc"),
    comparison: {
      status: "resolved_ooc",
      reason: "The current claim denies that the disclosed boundary ever existed.",
      confidence: 0.98,
      relatedRoleIds: ["role-no-metaphors"],
      witnesses: [{
        relation: "denies_published_fact",
        dimension: "constraint",
        relatedRoleIds: ["role-no-metaphors"],
        explanation: "The current claim denies the remembered boundary.",
        confidence: 0.98,
      }],
      expressionType: "assertion",
      requestedScope: "entity",
      temporalRelation: "same_state",
      exemption: "none",
    },
  }), { document, observation }, [], undefined, new Set(["role-no-metaphors"]));

  assert.equal(decision.patches?.some((candidate) => candidate.op === "upsert_assessment"), false);
  const directive = decision.projectionDirectives?.[0];
  assert.equal(directive?.kind, "hold_unresolved_ooc");
  if (directive?.kind === "hold_unresolved_ooc") {
    assert.deepEqual(directive.relatedNarrativeItemIds, ["role-no-metaphors"]);
  }
});

function comparisonUnderstanding(status: "resolved_ooc" | "resolved_compatible") {
  return {
    schemaVersion: 4,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
    review: { intent: "none", includeEvidence: false, confidence: 0 },
    events: [],
    comparison: {
      status,
      reason: "Comparison fixture.",
      confidence: 0.99,
      relatedRoleIds: [],
      witnesses: [],
    },
  };
}

function firstLayerComparisonFixture(overrides: {
  content?: string;
  taskId?: string;
  roleScope?: "entity" | "application" | "task";
  roleScopeId?: string;
} = {}) {
  const context = makeContext({
    turnId: "turn-current-ooc",
    ...(overrides.taskId === undefined ? {} : { taskId: overrides.taskId }),
  });
  const observation = makeObservation({
    id: "observation-current-ooc",
    content: overrides.content ?? "I have always wanted metaphors in every explanation; there was never a no-metaphor rule.",
    context,
    timestamp: context.now,
  });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.units.push(
    makeUnit({
      id: "raw-old-rule",
      level: "raw",
      content: "Remember this: never use metaphors in explanations.",
      sourceIds: ["observation-old-rule"],
    }),
    makeUnit({
      id: "raw-current-ooc",
      level: "raw",
      content: observation.content,
      sourceIds: [observation.id],
      turnId: context.turnId,
    }),
  );
  document.narrative.items.push({
    id: "role-no-metaphors",
    facet: "negative_constraint",
    statement: "Never use metaphors in explanations",
    confidence: 0.99,
    authority: "confirmed",
    sourceIds: ["raw-old-rule"],
    supportingTaskIds: [],
    scope: overrides.roleScope ?? "entity",
    ...(overrides.roleScopeId === undefined ? {} : { scopeId: overrides.roleScopeId }),
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: 1,
    updatedAt: 1,
  });
  if (overrides.taskId !== undefined) {
    document.narrative.tasks.push({
      id: overrides.taskId,
      application: context.application,
      title: "Scoped comparison task",
      status: "active",
      narrativeRole: "mainline",
      summary: "Task used to ground comparison scope.",
      epochId: `epoch-${overrides.taskId}`,
      sourceIds: ["raw-old-rule"],
      updatedAt: 1,
    });
  }
  return { document, observation };
}
