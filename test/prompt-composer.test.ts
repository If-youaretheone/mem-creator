import assert from "node:assert/strict";
import test from "node:test";

import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { protocolEffectKey } from "../src/prompt-flow/protocol-effects.js";
import type { ProtocolDecision } from "../src/protocol/MemoryProtocol.js";
import type { MemoryPatch } from "../src/core/types.js";
import { isCurrentTurnOnlyFrame } from "../src/prompt-flow/frame-replay.js";
import { createMemoryReadEntry, createMemoryReadRef, createUnitMemoryReadRef } from "../src/core/memory-read.js";
import type { MemoryReadState, MemoryView, NarrativeCheckpoint, NarrativeItem } from "../src/core/types.js";
import type { MemoryReviewView } from "../src/prompt-flow/types.js";
import { makeContext, makeUnit } from "./helpers.js";

function makeView(): MemoryView {
  return {
    narrative: [narrativeItem({
      id: "narrative-1",
      facet: "long_term_preference",
      statement: "Prefer concise answers",
      sourceIds: ["source-1"],
    })],
    evidence: [makeUnit({ id: "mu-evidence", content: "The project uses pnpm" })],
    constraints: [narrativeItem({
      id: "constraint-1",
      facet: "negative_constraint",
      statement: "Do not use metaphors",
      confidence: 1,
      sourceIds: ["source-2"],
    })],
    probes: [],
    withheldCount: 0,
  };
}

function freezeTree<T>(value: T): T {
  if (value !== null && typeof value === "object") {
    Object.values(value).forEach(freezeTree);
    Object.freeze(value);
  }
  return value;
}

test("prompt projection repeatedly reads frozen canonical or legacy effects without migrating or granting ownership", () => {
  const item = narrativeItem({ id: "projection-only", facet: "long_term_preference", statement: "projection-only statement" });
  const patch: MemoryPatch = { op: "upsert_narrative", item };
  for (const legacy of [false, true]) {
    const decision: ProtocolDecision = freezeTree<ProtocolDecision>({
      memoryOperationResult: { operation: "integrate_memory" as const, status: "prepared" as const,
        requestId: "request", entityId: "entity", spaceId: "plain", protocolId: "plain", protocolVersion: "1", reason: "ready" },
      ...(legacy ? {} : { stagedPatches: [patch] }),
      candidateFormation: { operation: "integrate_memory" as const, status: "ready" as const, reason: "ready",
        ...(legacy ? { patches: [patch] } : { effectKeys: [protocolEffectKey(patch)] }) },
    });
    const before = JSON.stringify(decision); const composer = new PromptComposer();
    const first = composer.buildPromptFrames(freezeTree(makeView()), decision);
    assert.deepEqual(composer.buildPromptFrames(freezeTree(makeView()), decision), first);
    assert.equal(JSON.stringify(decision), before);
    assert.equal(JSON.stringify(first).includes(item.statement), !legacy,
      "a legacy secondary payload is not turned into executable/current prepared effects by rendering");
  }
});

function narrativeItem(overrides: Partial<NarrativeItem> & Pick<NarrativeItem, "id" | "facet" | "statement">): NarrativeItem {
  return {
    confidence: 0.95,
    authority: "explicit",
    sourceIds: [],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: 1,
    updatedAt: 1,
    ...overrides,
  };
}

test("PromptComposer produces deterministic ordered frames", () => {
  const composer = new PromptComposer({ stableInstructions: ["Stable memory protocol"] });
  const first = composer.buildPromptFrames(makeView(), {});
  const second = composer.buildPromptFrames(makeView(), {});
  assert.deepEqual(first, second);
  assert.equal(first[0]?.kind, "stable");
  assert.equal(first.some((frame) => frame.kind === "warning" && frame.priority === "critical"), true);
  assert.equal(first.some((frame) => frame.content === "Keep the current task focused"), false);
  assert.equal(composer.renderFrames(first).includes("Date.now"), false);
});

test("candidate feedback carries a current-turn replay policy while evidence remains replayable", () => {
  const composer = new PromptComposer();
  for (const decision of [
    { candidateDecision: { action: "confirm" as const, status: "prepared" as const, reason: "pending" } },
    { memoryOperationResult: { operation: "confirm_candidate" as const, status: "prepared" as const,
      requestId: "request", entityId: "entity", spaceId: "plain", protocolId: "plain", protocolVersion: "1", reason: "pending" } },
    { operationTrace: [{ stage: "candidate_decision" as const, status: "blocked" as const, code: "denied" }] },
  ]) {
    const frames = composer.buildPromptFrames(makeView(), decision);
    assert.equal(frames.filter((frame) => frame.replay === "current_turn").length, 1);
    assert.equal(frames.find((frame) => frame.kind === "evidence")?.replay, undefined);
  }
});

test("turn evidence does not change the stable prefix hash", () => {
  const composer = new PromptComposer({ stableInstructions: ["Stable memory protocol"] });
  const first = composer.buildPromptFrames(makeView(), {});
  const changed = makeView();
  changed.evidence = [makeUnit({ id: "mu-new", content: "A different turn fact" })];
  const second = composer.buildPromptFrames(changed, {});
  assert.equal(composer.hashStablePrefix(first), composer.hashStablePrefix(second));
});

test("ordinary outcome preserves necessary proposal content without replaying archive diagnostics", () => {
  const statement = "Keep sample checks separate from production verification. ".repeat(100);
  const composer = new PromptComposer({ maxMemoryTokens: 1 });
  const frames = composer.buildPromptFrames(makeView(), {
    memoryOperationResult: { operation: "create_candidate", status: "prepared", requestId: "archive-request-only",
      entityId: "archive-entity-only", spaceId: "plain", protocolId: "plain", protocolVersion: "1", reason: "Draft ready",
      trace: [{ stage: "role_formation", status: "completed", sequence: 7, timestamp: 12345, detail: "archive-diagnostic-only" }] },
    pendingCandidate: { context: makeContext({ entityId: "archive-entity-only" }),
      userObservationId: "user", before: [], patches: [{ op: "upsert_narrative", item: narrativeItem({ id: "draft", facet: "task_domain", statement }) }],
      result: { operation: "create_candidate", status: "prepared", requestId: "archive-request-only", entityId: "archive-entity-only",
        spaceId: "plain", protocolId: "plain", protocolVersion: "1", reason: "Draft ready" } },
  });
  const feedback = frames.find((frame) => frame.content.startsWith("Memory operation preparation"));
  assert.ok(feedback);
  assert.match(feedback.content, /Prepared only/u);
  assert.match(feedback.content, /not another user confirmation/u);
  assert.match(feedback.content, /candidate target remains held/u);
  assert.match(feedback.content, /without claiming new effects are already saved/u);
  assert.ok(feedback.content.includes(statement));
  assert.doesNotMatch(feedback.content, /archive-request-only|archive-entity-only|archive-diagnostic-only|timestamp|sequence/u);
});

test("prepared adoption distinguishes user approval from the host commit gate", () => {
  const composer = new PromptComposer();
  for (const result of [
    { candidateDecision: { action: "confirm" as const, status: "prepared" as const, reason: "pending" } },
    { memoryOperationResult: { operation: "integrate_memory" as const, status: "prepared" as const,
      requestId: "request", entityId: "entity", spaceId: "plain", protocolId: "plain", protocolVersion: "1", reason: "pending",
      items: [{ itemId: "rule", revision: 1, status: "published" as const }] } },
  ]) {
    const feedback = composer.buildPromptFrames(makeView(), result).find((frame) => frame.replay === "current_turn")!.content;
    assert.match(feedback, /not another user confirmation/u);
    assert.match(feedback, /do not say the user still needs to approve it/u);
    assert.match(feedback, /without claiming new effects are already saved/u);
    assert.match(feedback, /module owns the commit/u);
  }
});

for (const evolution of ["supersede", "reframe", "revoke"] as const) {
  test(`prepared ${evolution} includes the actual final effect without claiming persistence`, () => {
    const item = narrativeItem({ id: "corrected", facet: "task_domain", scope: "task", scopeId: "task-1",
      statement: "报告日期用中文年月日", revision: 2, status: evolution === "revoke" ? "revoked" : "published" });
    const result = { operation: "integrate_memory" as const, status: "prepared" as const, requestId: "req", entityId: "entity",
      spaceId: "plain", protocolId: "plain", protocolVersion: "1", reason: "pending" };
    const patch: MemoryPatch = { op: "replace_narrative", targetItemId: item.id, evolution, item };
    const frames = new PromptComposer({ maxMemoryTokens: 1 }).buildPromptFrames(makeView(), {
      memoryOperationResult: result,
      stagedPatches: [patch],
      candidateFormation: { operation: "integrate_memory", status: "ready", reason: "pending",
        effectKeys: [protocolEffectKey(patch)] },
    });
    const feedback = frames.find((frame) => frame.content.startsWith("Memory operation preparation"))!.content;
    assert.ok(feedback.includes(item.statement));
    assert.ok(feedback.includes(`"evolution":"${evolution}"`));
    assert.match(feedback, /"revision":2/u);
    assert.match(feedback, /not proof of persistence/u);
    assert.match(feedback, /not another user confirmation/u);
    assert.match(feedback, /revoked or deleted rule is no longer an instruction/u);
    const failed = new PromptComposer().buildPromptFrames(makeView(), {
      memoryOperationResult: { ...result, status: "failed" },
      candidateFormation: { operation: "integrate_memory", status: "failed", reason: "failed",
        patches: [{ op: "replace_narrative", targetItemId: item.id, evolution, item }] },
    }).find((frame) => frame.content.startsWith("Memory operation result"))!.content;
    assert.ok(!failed.includes(item.statement), "a failed plan is not a current decision effect");
    assert.match(failed, /resend a fresh request/u);
  });
}

test("failure feedback locates the stopped stage without claiming rollback; successful traces add no frame", () => {
  const composer = new PromptComposer();
  const frames = composer.buildPromptFrames(makeView(), {
    memoryOperationResult: { operation: "confirm_candidate", status: "failed", requestId: "request", entityId: "entity",
      spaceId: "plain", protocolId: "plain", protocolVersion: "1", reason: "Understanding failed",
      trace: [{ stage: "intent", status: "completed", detail: "not needed" },
        { stage: "signal_understanding", status: "failed", errorType: "LlmTransportError", code: "understanding_failed" }] },
  });
  const feedback = frames.find((frame) => frame.content.startsWith("Memory operation result"))!.content;
  assert.match(feedback, /signal_understanding/u);
  assert.match(feedback, /LlmTransportError/u);
  assert.match(feedback, /do not infer that an earlier saved state reverted/u);
  assert.doesNotMatch(feedback, /not needed/u);
  const successful = composer.buildPromptFrames(makeView(), { operationTrace: [{ stage: "inspection", status: "completed" }] });
  assert.equal(successful.some((frame) => frame.replay === "current_turn"), false);
  const repeated = composer.buildPromptFrames(makeView(), {
    candidateDecision: { action: "confirm", status: "already_applied", decisionId: "original", reason: "Already saved" },
  }).find((frame) => frame.replay === "current_turn")!.content;
  assert.match(repeated, /already saved; no duplicate/u);
  assert.doesNotMatch(repeated, /Prepared only/u);
});

test("ungrounded comparison is projected as a critical hold instead of disappearing", () => {
  const composer = new PromptComposer();
  const frames = composer.buildPromptFrames(makeView(), {
    projectionDirectives: [{
      id: "projection-ungrounded",
      kind: "hold_ungrounded_comparison",
      effectiveNarrativeItemIds: ["constraint-1"],
      reason: "The comparison did not identify an authorized role witness.",
      sourceIds: ["source-2"],
    }],
  });
  const frame = frames.find((candidate) => candidate.content.includes("could not be grounded"));
  assert.equal(frame?.priority, "critical");
  assert.match(frame?.content ?? "", /could not be grounded/u);
  assert.match(frame?.content ?? "", /Do not infer an exception/u);
});

test("critical frames survive a tight token budget", () => {
  const composer = new PromptComposer({
    stableInstructions: ["Critical protocol"],
    maxMemoryTokens: 1,
  });
  const frames = composer.buildPromptFrames(makeView(), {});
  assert.ok(frames.some((frame) => frame.content === "Critical protocol"));
  assert.ok(frames.some((frame) => frame.content.includes("Do not use metaphors")));
});

test("B5-B preserves selected required context above the soft token budget", () => {
  const view = makeView();
  const optionalEvidence = makeUnit({ id: "unrelated-evidence", content: "Unrelated evidence marker" });
  const selected = createMemoryReadEntry(
    createMemoryReadRef("item", "narrative-1", "plain", "role"),
    "protocol_selected",
    true,
  );
  const optional = createMemoryReadEntry(createUnitMemoryReadRef(optionalEvidence, "plain"), "retrieval_query");
  view.memoryRead = memoryReadState([selected, optional]);
  view.evidence = [optionalEvidence];

  const frames = new PromptComposer({ maxMemoryTokens: 1 }).buildPromptFrames(view, {});
  const rendered = frames.map((frame) => frame.content).join("\n");

  assert.match(rendered, /Prefer concise answers/u);
  assert.doesNotMatch(rendered, /Unrelated evidence marker/u);
  assert.match(rendered, /This view is incomplete/u);

  const inherited = new PromptComposer({ maxMemoryTokens: 1 }).applyTokenBudget([{
    id: "inherited-context",
    kind: "narrative",
    content: "Inherited Task context",
    priority: "high",
    stability: "turn",
    sourceIds: [],
    contentHash: "inherited-hash",
    readReason: "inherited_context",
  }]);
  assert.equal(inherited.some((frame) => frame.id === "inherited-context"), true);
});

test("definition exclusions stay attached to a preference without becoming a hard constraint", () => {
  const composer = new PromptComposer();
  const view = makeView();
  const preference = view.narrative[0];
  assert.ok(preference !== undefined);
  preference.exclusions = [{ kind: "definitional", statement: "Avoid unnecessary verbosity" }];

  const frames = composer.buildPromptFrames(view, {});
  const narrative = frames.find((frame) => frame.kind === "narrative");
  assert.match(narrative?.content ?? "", /Definition boundary \(not a hard prohibition\)/u);
  assert.match(narrative?.content ?? "", /Avoid unnecessary verbosity/u);
  assert.equal(frames.filter((frame) => frame.kind === "warning").length, 1);
});

test("negative constraints render as critical behavioral boundaries", () => {
  const composer = new PromptComposer();
  const frames = composer.buildPromptFrames(makeView(), {});
  const constraint = frames.find((frame) => frame.kind === "warning");

  assert.equal(constraint?.priority, "critical");
  assert.match(constraint?.content ?? "", /Published negative constraint/u);
  assert.match(constraint?.content ?? "", /Do not invent exceptions/u);
});

function memoryReadState(selected: MemoryReadState["selected"]): MemoryReadState {
  return {
    spaceId: "plain",
    protocolId: "plain",
    protocolVersion: "1",
    hostVisibleSourceIds: [],
    eligible: selected,
    candidates: selected,
    selected,
    withheld: [],
    depth: "profile",
    completeness: {
      candidateCatalog: "complete",
      rawEvidence: "not_requested",
      requiredContent: "complete",
    },
  };
}

function checkpointFor(taskId: string): NarrativeCheckpoint {
  return {
    id: "checkpoint-1", taskId, segmentId: "segment-1", branchRole: "mainline", status: "suspended",
    summary: "240 条样例已验收，生产规模尚未验证", nextStep: "必要的验证步骤".repeat(300),
    sourceIds: ["checkpoint-source"], anchors: [], eventIds: [], evidenceStatus: "aligned", createdAt: 1, updatedAt: 2,
  };
}

test("empty effective catalog explicitly overrides historical obligations without erasing progress", () => {
  const task = reviewTask("report", "验收报告");
  const checkpoint = { ...checkpointFor(task.id), summary: "样例导出正常。曾要求日期使用中文年月日。",
    nextStep: "按中文年月日写报告。" };
  const view: MemoryView = { narrative: [], constraints: [], evidence: [], probes: [], withheldCount: 0,
    task, checkpoint, memoryRead: memoryReadState([]) };
  const frames = new PromptComposer({ maxMemoryTokens: 100_000 }).buildPromptFrames(view, {});
  const inventory = frames.find((frame) => frame.content.startsWith("Current effective rule inventory"))!;
  assert.match(inventory.content, /NO effective saved behavioral rules/u);
  assert.match(inventory.content, /must not resurrect former requirements/u);
  assert.match(inventory.content, /Task: report/u);
  assert.ok(frames.some((frame) => frame.content.includes(checkpoint.summary)), "history and progress remain available");
  assert.equal(isCurrentTurnOnlyFrame(inventory), true);
  assert.equal(isCurrentTurnOnlyFrame({ ...inventory, replay: undefined }), true, "older snapshots retain the no-replay boundary");
  const small = new PromptComposer({ maxMemoryTokens: 1 }).buildPromptFrames(view, {});
  assert.ok(small.some((frame) => frame.id === inventory.id), "absence is not dropped by a soft capacity limit");
});

test("unselected effective rules never become an empty catalog or body disclosure", () => {
  const entry = createMemoryReadEntry(createMemoryReadRef("item", "existing-rule", "plain", "v1"), "scope_visible");
  const memoryRead = { ...memoryReadState([]), eligible: [entry], withheld: [{ entry, reason: "not_selected" as const }] };
  const frames = new PromptComposer({ maxMemoryTokens: 1 }).buildPromptFrames({ narrative: [], constraints: [],
    evidence: [], probes: [], withheldCount: 0, memoryRead }, {});
  const frame = frames.find((frame) => frame.content.startsWith("Current effective rule inventory"))!;
  assert.match(frame.content, /Effective scope-visible rules: 1; selected role bodies: 0; not selected: 1/u);
  assert.match(frame.content, /unknown here, not absent/u);
  assert.doesNotMatch(frame.content, /NO effective saved/u);
  assert.equal(frame.readRefs, undefined, "catalog counts do not disclose unselected rule bodies");
});

test("one story checkpoint retains full next step, sources and disclosure refs above a soft budget", () => {
  const task = reviewTask("task-a", "账单验收");
  const checkpoint = checkpointFor(task.id);
  const checkpointRef = createMemoryReadRef("checkpoint", checkpoint.id, "plain", "checkpoint-version");
  const taskEntry = createMemoryReadEntry(createMemoryReadRef("task", task.id, "plain", "task-version"), "protocol_selected", true);
  const view: MemoryView = { narrative: [], evidence: [], constraints: [], probes: [], withheldCount: 0,
    task, checkpoint, memoryRead: memoryReadState([taskEntry, createMemoryReadEntry(checkpointRef, "protocol_selected")]),
    story: { checkpoint, events: [], assessments: [], probes: [], choices: [], evidenceSourceIds: [], completeness: "complete" },
  };
  const snapshot = structuredClone(view);
  const frames = new PromptComposer({ maxMemoryTokens: 1 }).buildPromptFrames(view, {});
  const checkpointFrames = frames.filter((frame) => frame.content.includes(checkpoint.summary));
  assert.equal(checkpointFrames.length, 1);
  assert.match(checkpointFrames[0]!.content, /task story index/u);
  assert.ok(checkpointFrames[0]!.content.includes(checkpoint.nextStep!));
  assert.ok(checkpointFrames[0]!.sourceIds.includes("checkpoint-source"));
  assert.ok(checkpointFrames[0]!.readRefs?.some((ref) => ref.id === checkpoint.id && ref.contentHash === checkpointRef.contentHash));
  assert.equal(frames.some((frame) => frame.content.includes("This view is incomplete")), false);
  assert.deepEqual(view, snapshot);
  // A standalone checkpoint is still necessary when no story can carry it.
  for (const variant of [{ ...view, story: undefined }, { ...view, memoryRead: undefined }, { ...view, task: undefined }]) {
    const fallback = new PromptComposer({ maxMemoryTokens: 100_000 }).buildPromptFrames(variant, {}).filter((frame) => frame.content.includes(checkpoint.summary));
    assert.equal(fallback.length, 1);
    assert.match(fallback[0]!.content, /Historical narrative checkpoint/u);
    assert.ok(fallback[0]!.content.includes(checkpoint.nextStep!));
  }
  const otherCheckpoint = { ...checkpoint, id: "checkpoint-2", summary: "另一个独立的断点" };
  const distinct = new PromptComposer({ maxMemoryTokens: 100_000 }).buildPromptFrames({ ...view, checkpoint: otherCheckpoint }, {});
  assert.equal(distinct.filter((frame) => frame.content.includes(checkpoint.summary) || frame.content.includes(otherCheckpoint.summary)).length, 2);
});

test("Task status review labels the initial card as history and tracks checkpoint next-step changes", () => {
  const task = { ...reviewTask("task-a", "账单验收"), goal: "历史规则副本", summary: "本轮不读取来源" };
  const checkpoint = checkpointFor(task.id);
  const review: MemoryReviewView = {
    intent: "historical_task_review", scope: { kind: "cross_task", taskIds: [task.id] },
    result: { kind: "task_status", entries: [{ task, status: "active", latestCheckpoint: checkpoint, matchingEvents: [], score: 1 }] }, evidence: [],
  };
  const composer = new PromptComposer();
  const frame = composer.buildMemoryReviewFrames(review)[0]!;
  assert.match(frame.content, /Initial task-card summary \(historical context; not current progress or a behavioral rule\): 本轮不读取来源/u);
  assert.match(frame.content, /Initial task-card goal \(historical context; not a current behavioral rule\): 历史规则副本/u);
  assert.ok(frame.content.includes(checkpoint.summary));
  assert.ok(frame.content.includes(checkpoint.nextStep!));
  const oldHash = frame.readRefs?.find((ref) => ref.kind === "checkpoint")?.contentHash;
  checkpoint.nextStep = "用户后来选择改为先核对异常数据";
  const changed = composer.buildMemoryReviewFrames(review)[0]!;
  assert.notEqual(changed.readRefs?.find((ref) => ref.kind === "checkpoint")?.contentHash, oldHash);
});

test("task audit snapshots never enter the functional task frame", () => {
  const view = makeView();
  view.task = {
    id: "task-audit",
    application: "coding",
    title: "Moon Harbor password",
    status: "active",
    narrativeRole: "mainline",
    goal: "Prepare the acceptance report",
    constraints: ["AUDIT_CONSTRAINT_OLD_RULE"],
    decisions: ["AUDIT_DECISION"],
    summary: "AUDIT_SUMMARY_OLD_RULE",
    nextStep: "AUDIT_NEXT_STEP",
    epochId: "epoch-audit",
    sourceIds: ["audit-source"],
    updatedAt: 1,
  };

  const frames = new PromptComposer().buildPromptFrames(view, {});
  const functionalTaskFrame = frames.find((frame) => frame.kind === "task");
  assert.ok(functionalTaskFrame !== undefined);
  assert.match(functionalTaskFrame?.content ?? "", /Moon Harbor password/u);
  assert.doesNotMatch(functionalTaskFrame?.content ?? "", /Prepare the acceptance report/u);
  assert.doesNotMatch(functionalTaskFrame?.content ?? "", /AUDIT_/u);
});

test("an unresolved OOC keeps anchored roles active and remains turn-local", () => {
  const composer = new PromptComposer({ stableInstructions: ["Stable memory protocol"] });
  const view = makeView();
  const baseline = composer.buildPromptFrames(view, {});
  const projected = composer.buildPromptFrames(view, {
    projectionDirectives: [{
      id: "projection-ooc",
      kind: "hold_unresolved_ooc",
      relatedNarrativeItemIds: ["constraint-1"],
      sourceIds: ["raw-old-rule", "raw-current-ooc"],
    }],
  });

  assert.equal(projected.some((frame) =>
    frame.stability === "epoch" && frame.content.includes("Do not use metaphors")
  ), true);
  assert.equal(projected.some((frame) => frame.content.includes("Prefer concise answers")), true);
  const directive = projected.find((frame) =>
    frame.content.includes("unresolved narrative contradiction")
  );
  assert.equal(directive?.stability, "turn");
  assert.equal(directive?.priority, "critical");
  assert.match(directive?.content ?? "", /Keep these remembered statements active/u);
  assert.match(directive?.content ?? "", /Do not use metaphors/u);
  assert.match(directive?.content ?? "", /Do not infer a one-time exception, rule change, or task switch/u);
  assert.match(directive?.content ?? "", /Do not perform the incompatible part/u);
  assert.equal(composer.hashStablePrefix(projected), composer.hashStablePrefix(baseline));
  assert.deepEqual(
    projected.filter((frame) => frame.stability === "stable"),
    baseline.filter((frame) => frame.stability === "stable"),
  );
});

test("an explicit exception suppresses only its anchored role and remains turn-local", () => {
  const composer = new PromptComposer({ stableInstructions: ["Stable memory protocol"] });
  const view = makeView();
  const baseline = composer.buildPromptFrames(view, {});
  const projected = composer.buildPromptFrames(view, {
    projectionDirectives: [{
      id: "projection-exception",
      kind: "suppress_conflicting_roles",
      suppressedNarrativeItemIds: ["constraint-1"],
      authorization: "explicit_current_exception",
      sourceIds: ["raw-old-rule", "raw-current-exception"],
    }],
  });

  const directive = projected.find((frame) =>
    frame.content.includes("explicitly authorizes an exception")
  );
  assert.equal(directive?.stability, "turn");
  assert.equal(directive?.priority, "critical");
  assert.match(directive?.content ?? "", /temporarily inactive/u);
  assert.match(directive?.content ?? "", /Do not use metaphors/u);
  assert.match(directive?.content ?? "", /turn-local/u);
  assert.equal(composer.hashStablePrefix(projected), composer.hashStablePrefix(baseline));
});

test("memory review renders each occurrence under its owning task", () => {
  const composer = new PromptComposer();
  const review: MemoryReviewView = {
    intent: "timeline_review",
    query: "green comet",
    scope: { kind: "cross_task", taskIds: ["task-orbit", "task-harbor"] },
    result: {
      kind: "event_occurrences",
      occurrences: [
        {
          task: reviewTask("task-orbit", "Orbit notebook"),
          event: reviewEvent("event-orbit", "task-orbit", "Green comet over the station"),
        },
        {
          task: reviewTask("task-harbor", "Harbor notebook"),
          event: reviewEvent("event-harbor", "task-harbor", "Green comet over the harbor"),
        },
      ],
    },
    evidence: [],
  };
  const content = composer.buildMemoryReviewFrames(review)[0]?.content ?? "";

  assert.ok(content.indexOf("Task: Orbit notebook [task-orbit]") < content.indexOf("Green comet over the station"));
  assert.ok(content.indexOf("Task: Harbor notebook [task-harbor]") < content.indexOf("Green comet over the harbor"));
  assert.equal(content.match(/Occurrence:/gu)?.length, 2);
});

test("not-found memory review closes the lookup without exposing task content", () => {
  const composer = new PromptComposer();
  const review: MemoryReviewView = {
    intent: "memory_lookup",
    taskReference: "Mountain notebook NEBULA-471",
    query: "silver chime",
    scope: { kind: "not_found" },
    result: { kind: "memory_lookup", occurrences: [], units: [] },
    evidence: [],
  };

  const frame = composer.buildMemoryReviewFrames(review)[0];
  const content = frame?.content ?? "";

  assert.equal(frame?.kind, "warning");
  assert.equal(frame?.priority, "critical");
  assert.match(content, /complete memory lookup result/iu);
  assert.match(content, /Do not search workspace files, tools, conversation history, or external sources/iu);
  assert.match(content, /ask the user to clarify or provide the correct task reference/iu);
  assert.doesNotMatch(content, /Task: /u);
  assert.doesNotMatch(content, /Occurrence:|Memory \[/u);
});

test("story, review and relation frames retain imported event provenance", () => {
  const composer = new PromptComposer();
  const task = reviewTask("task-risk", "CSV release risk judgment");
  const local = reviewEvent("risk-event", task.id, "Release judgment remains pending");
  const imported = {
    ...reviewEvent("imported-completed", task.id, "CSV acceptance completed"),
    kind: "task_completed" as const,
    relationOrigin: { relationId: "relation-csv", taskId: "task-csv", eventId: "csv-completed", direction: "source_to_linked" as const },
  };
  const view: MemoryView = {
    ...makeView(), task, memoryRead: memoryReadState([]),
    story: {
      events: [local, imported], assessments: [], probes: [], choices: [],
      evidenceSourceIds: imported.sourceIds, completeness: "complete",
    },
  };
  const story = composer.buildPromptFrameCandidates(view, {}).find((frame) => frame.content.includes("task story index"))?.content ?? "";
  const review = composer.buildMemoryReviewFrames({
    intent: "timeline_review", scope: { kind: "cross_task", taskIds: [task.id] },
    result: { kind: "event_occurrences", occurrences: [{ task, event: local }, { task, event: imported }] }, evidence: [],
  })[0]?.content ?? "";
  // The source may itself contain synchronized evidence from another Task.
  const linked = composer.buildLinkedTaskFrames({
    status: "found", relationId: "relation-next", sourceTaskId: task.id, task,
    events: [local, imported], segments: [], checkpoints: [], units: [], refs: [],
    items: [], transitions: [], assessments: [], probes: [], choices: [],
  }, "task-next")[0]?.content ?? "";
  for (const content of [story, review, linked]) {
    assert.match(content, /Source Task ID: task-csv; Relation ID: relation-csv; Source Event ID: csv-completed/u);
    assert.match(content, /source lifecycle evidence, not the current Task's lifecycle/u);
    assert.match(content, /CSV acceptance completed/u);
    const ownLine = content.split("\n").find((line) => line.includes(local.summary));
    assert.ok(ownLine);
    assert.doesNotMatch(ownLine, /Source Task ID/u);
  }
});

test("ambiguous memory review exposes identities only and requires clarification", () => {
  const composer = new PromptComposer({ maxMemoryTokens: 1 });
  const review: MemoryReviewView = {
    intent: "memory_lookup",
    taskReference: "Mountain notebook",
    scope: {
      kind: "ambiguous",
      candidates: [
        { ...reviewTask("task-417", "Mountain notebook NEBULA-417"), score: 0.8 },
        { ...reviewTask("task-619", "Mountain notebook NEBULA-619"), score: 0.7 },
      ],
    },
    result: { kind: "memory_lookup", occurrences: [], units: [] },
    evidence: [],
  };

  const frames = composer.buildMemoryReviewFrames(review);
  const content = frames[0]?.content ?? "";

  assert.equal(frames[0]?.kind, "warning");
  assert.equal(frames[0]?.priority, "critical");
  assert.match(content, /Candidate identity only: Mountain notebook NEBULA-417/iu);
  assert.match(content, /Do not search workspace files, tools, conversation history, or external sources/iu);
  assert.doesNotMatch(content, /Goal:|Summary:|Occurrence:|Memory \[/u);
});

function reviewTask(id: string, title: string) {
  return {
    id,
    application: "coding" as const,
    title,
    status: "active" as const,
    narrativeRole: "mainline" as const,
    summary: title,
    epochId: `epoch-${id}`,
    sourceIds: [`source-${id}`],
    updatedAt: 1,
  };
}

function reviewEvent(id: string, taskId: string, summary: string) {
  return {
    id,
    taskId,
    kind: "fact" as const,
    summary,
    reportedAt: 1,
    publishedAt: 1,
    timezone: "UTC",
    anchors: [],
    sourceIds: [`source-${id}`],
    confidence: 1,
    status: "active" as const,
  };
}
