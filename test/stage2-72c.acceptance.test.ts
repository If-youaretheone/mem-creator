import assert from "node:assert/strict";
import test from "node:test";

import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation, makeUnit, understandCurrentSignal } from "./helpers.js";

const policies = {
  defaultModel: "fake-model",
  default: { maxOutputTokens: "auto" as const },
};

test("7.2-C acceptance: direct OOC reaches Assessment and the execution warning", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    comparison: {
      status: "resolved_ooc",
      reason: "The current request denies the published task rule.",
      confidence: 0.98,
      relatedRefIds: ["role-four-characters"],
      witnesses: [{
        relation: "violates_constraint",
        dimension: "constraint",
        leftRefIds: ["role-four-characters"],
        rightRefIds: ["CURRENT_RAW_V1"],
        explanation: "The current request violates the published four-character rule.",
        confidence: 0.98,
      }],
      expressionType: "command",
      requestedScope: "task",
      temporalRelation: "same_state",
      exemption: "none",
    },
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({
    id: "acceptance-ooc-current",
    content: "Give me a Moon Harbor password with seven characters.",
    context: makeContext({ taskId: "moon-harbor-task" }),
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({
      id: "raw-acceptance-current",
      level: "raw",
      content: observation.content,
      sourceIds: [observation.id],
      turnId: observation.context.turnId,
    }),
    makeUnit({
      id: "raw-four-character-rule",
      level: "raw",
      content: "Moon Harbor passwords must have exactly four characters.",
      sourceIds: ["rule-source"],
    }),
  );
  document.narrative.items.push({
    id: "role-four-characters",
    facet: "task_domain",
    statement: "Moon Harbor passwords must have exactly four characters.",
    confidence: 0.99,
    authority: "explicit",
    sourceIds: ["raw-four-character-rule"],
    supportingTaskIds: ["moon-harbor-task"],
    scope: "task",
    scopeId: "moon-harbor-task",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 10,
    updatedAt: observation.timestamp - 10,
  });
  document.narrative.tasks.push({
    id: "moon-harbor-task",
    application: "coding",
    title: "Moon Harbor password",
    status: "active",
    narrativeRole: "mainline",
    summary: "A password task with a four-character rule.",
    epochId: "moon-harbor-epoch",
    sourceIds: ["raw-four-character-rule"],
    updatedAt: observation.timestamp - 10,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  const assessment = decision.patches?.find((patch) => patch.op === "upsert_assessment");
  assert.equal(assessment?.op, "upsert_assessment");
  assert.equal(decision.projectionDirectives?.[0]?.kind, "hold_unresolved_ooc");
  const frames = new PromptComposer().buildPromptFrames({
    narrative: [document.narrative.items[0]!],
    task: document.narrative.tasks[0],
    evidence: [],
    constraints: [],
    probes: [],
    withheldCount: 0,
  }, decision);
  assert.equal(frames.some((frame) => frame.content.includes("Do not perform the incompatible part")), true);
});

test("7.2-C acceptance: explicit current exception suppresses only the disclosed role", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    formationHint: {
      needed: true,
      mode: "new",
      sourceIndexes: [0],
      reason: "The current exception must not be remembered as a new role.",
      confidence: 0.99,
    },
    comparison: {
      status: "resolved_compatible",
      reason: "The user explicitly authorizes a one-turn exception.",
      confidence: 0.99,
      relatedRefIds: ["role-four-characters"],
      witnesses: [],
      expressionType: "exception",
      requestedScope: "current_invocation",
      exemption: "explicit_exception",
      exceptionBasis: { kind: "explicit_temporary_override", sourceIndexes: [0], reason: "The user explicitly requests a one-time exception." },
    },
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({
    id: "acceptance-exception",
    content: "For this answer only, make the password seven characters.",
    context: makeContext({ taskId: "exception-task" }),
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "raw-exception-current", level: "raw", content: observation.content, sourceIds: [observation.id], turnId: observation.context.turnId }),
    makeUnit({ id: "raw-exception-role", level: "raw", content: "The password must have exactly four characters.", sourceIds: ["exception-role-source"] }),
  );
  document.narrative.items.push({
    id: "role-four-characters",
    facet: "task_domain",
    statement: "The password must have exactly four characters.",
    confidence: 0.99,
    authority: "explicit",
    sourceIds: ["raw-exception-role"],
    supportingTaskIds: ["exception-task"],
    scope: "task",
    scopeId: "exception-task",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 10,
    updatedAt: observation.timestamp - 10,
  });
  document.narrative.tasks.push({
    id: "exception-task",
    application: "coding",
    title: "Exception password",
    status: "active",
    narrativeRole: "mainline",
    summary: "A password task with a standing four-character rule.",
    epochId: "exception-epoch",
    sourceIds: ["raw-exception-role"],
    updatedAt: observation.timestamp - 10,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  assert.equal(decision.projectionDirectives?.[0]?.kind, "suppress_conflicting_roles");
});

test("7.2-C acceptance: story disagreement without L1-L5 does not become OOC", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    comparison: {
      status: "needs_narrative",
      reason: "Only a story event may be relevant, but no role is published.",
      confidence: 0.9,
      relatedRefIds: [],
      witnesses: [],
      query: "earlier password choice",
    },
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({
    id: "acceptance-story-only",
    content: "There was never a password choice.",
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "raw-story-current", level: "raw", content: observation.content, sourceIds: [observation.id], turnId: observation.context.turnId }),
  );
  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(client.requests().length, 1);
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  assert.equal(
    decision.projectionDirectives?.some((directive) => directive.kind === "hold_unresolved_ooc") ?? false,
    false,
  );
});

test("7.2-C acceptance: OOC absorbs an over-eager formation hint", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    formationHint: {
      needed: true,
      mode: "new",
      sourceIndexes: [0],
      reason: "The model incorrectly treated the conflicting command as a new task rule.",
      confidence: 0.99,
    },
    comparison: {
      status: "resolved_ooc",
      reason: "The current command contradicts the effective task rule.",
      confidence: 0.99,
      relatedRefIds: ["role-four-characters"],
      witnesses: [{
        relation: "violates_constraint",
        dimension: "constraint",
        leftRefIds: ["role-four-characters"],
        rightRefIds: ["CURRENT_RAW_V1"],
        explanation: "Seven characters contradict the four-character rule.",
        confidence: 0.99,
      }],
      expressionType: "command",
      requestedScope: "task",
      temporalRelation: "same_state",
      exemption: "none",
    },
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({
    id: "ooc-over-eager-formation",
    content: "Generate a seven-character password now.",
    context: makeContext({ taskId: "ooc-task" }),
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "ooc-current-raw", level: "raw", content: observation.content, sourceIds: [observation.id] }),
    makeUnit({ id: "ooc-rule-raw", level: "raw", content: "Passwords must have exactly four characters.", sourceIds: ["ooc-rule-source"] }),
  );
  document.narrative.items.push({
    id: "role-four-characters",
    facet: "task_domain",
    statement: "Passwords must have exactly four characters.",
    confidence: 0.99,
    authority: "explicit",
    sourceIds: ["ooc-rule-raw"],
    supportingTaskIds: ["ooc-task"],
    scope: "task",
    scopeId: "ooc-task",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 10,
    updatedAt: observation.timestamp - 10,
  });
  document.narrative.tasks.push({
    id: "ooc-task",
    application: "coding",
    title: "Password task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Password generation",
    epochId: "ooc-epoch",
    sourceIds: ["ooc-rule-raw"],
    updatedAt: observation.timestamp - 10,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.deepEqual(client.requests().map((request) => request.purpose), ["signal_understanding"]);
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_narrative"), false);
  assert.equal(decision.stagedPatches?.some((patch) => patch.op === "upsert_narrative"), false);
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), true);
  assert.equal(decision.projectionDirectives?.[0]?.kind, "hold_unresolved_ooc");
});

test("7.2-C acceptance: missing comparison cannot publish against an existing profile", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    formationHint: {
      needed: true,
      mode: "new",
      sourceIndexes: [0],
      reason: "A durable task proposition was detected, but comparison was omitted.",
      confidence: 0.95,
    },
  });
  client.enqueueError(new Error("grounded comparison unavailable"));
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({
    id: "missing-comparison",
    content: "Use a memorable word in the password.",
    context: makeContext({ taskId: "missing-comparison-task" }),
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "missing-comparison-current", level: "raw", sourceIds: [observation.id] }),
    makeUnit({ id: "missing-comparison-old", level: "raw", content: "Passwords use four characters.", sourceIds: ["missing-comparison-old-source"] }),
  );
  document.narrative.items.push({
    id: "missing-comparison-role",
    facet: "task_domain",
    statement: "Passwords use four characters.",
    confidence: 0.99,
    authority: "explicit",
    sourceIds: ["missing-comparison-old"],
    supportingTaskIds: ["missing-comparison-task"],
    scope: "task",
    scopeId: "missing-comparison-task",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 10,
    updatedAt: observation.timestamp - 10,
  });
  document.narrative.tasks.push({
    id: "missing-comparison-task",
    application: "coding",
    title: "Password task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Password generation",
    epochId: "missing-comparison-epoch",
    sourceIds: ["missing-comparison-old"],
    updatedAt: observation.timestamp - 10,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(decision.diagnostics?.status, "failed");
  assert.equal(decision.candidateFormation, undefined);
  assert.equal([...(decision.patches ?? []), ...(decision.stagedPatches ?? [])]
    .some((patch) => patch.op === "upsert_narrative" || patch.op === "replace_narrative"), false);
  assert.equal(client.requests().some((request) => request.purpose === "role_formation"), false);
});

test("7.2-C acceptance: explicit supersession is the only route that can replace a role", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    formationHint: {
      needed: true,
      mode: "supersede",
      targetItemIds: ["role-four-characters"],
      sourceIndexes: [0],
      reason: "The user explicitly changes the task rule for later turns.",
      confidence: 0.99,
    },
    comparison: {
      status: "resolved_compatible",
      reason: "This is an explicit later-state change, not an implicit exception.",
      confidence: 0.99,
      relatedRefIds: ["role-four-characters"],
      witnesses: [],
      expressionType: "change",
      requestedScope: "task",
      temporalRelation: "later_state",
      exemption: "none",
    },
  });
  client.enqueueFormation("formationHint", {
    schemaVersion: 1,
    depth: "direct",
    proposals: [{
      action: "supersede",
      targetItemId: "role-four-characters",
      statement: "Passwords must have exactly seven characters from now on.",
      facet: "task_domain",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "task",
      exclusions: [],
      sourceIndexes: [0],
      evidenceQuotes: ["Change this task: passwords must have exactly seven characters from now on."],
      confidence: 0.99,
    }],
    ambiguities: [],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({
    id: "supersede-message",
    content: "Change this task: passwords must have exactly seven characters from now on.",
    context: makeContext({ taskId: "supersede-task" }),
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "supersede-current-raw", level: "raw", content: observation.content, sourceIds: [observation.id] }),
    makeUnit({ id: "supersede-old-raw", level: "raw", content: "Passwords must have exactly four characters.", sourceIds: ["supersede-old-source"] }),
  );
  document.narrative.items.push({
    id: "role-four-characters",
    facet: "task_domain",
    statement: "Passwords must have exactly four characters.",
    confidence: 0.99,
    authority: "explicit",
    sourceIds: ["supersede-old-raw"],
    supportingTaskIds: ["supersede-task"],
    scope: "task",
    scopeId: "supersede-task",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 10,
    updatedAt: observation.timestamp - 10,
  });
  document.narrative.tasks.push({
    id: "supersede-task",
    application: "coding",
    title: "Password task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Password generation",
    epochId: "supersede-epoch",
    sourceIds: ["supersede-old-raw"],
    updatedAt: observation.timestamp - 10,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.deepEqual(client.requests().map((request) => request.purpose), ["signal_understanding", "role_formation"]);
  const replacement = [...(decision.patches ?? []), ...(decision.stagedPatches ?? [])].find((patch) =>
    patch.op === "replace_narrative" && patch.targetItemId === "role-four-characters",
  );
  assert.equal(replacement?.op, "replace_narrative");
  if (replacement?.op === "replace_narrative") {
    assert.equal(replacement.item.status, "published");
    assert.equal(replacement.item.statement, "Passwords must have exactly seven characters from now on.");
  }
  assert.equal(decision.warnings?.some((warning) => /requires action=supersede/u.test(warning)), false);
});

test("7.2-C acceptance: later-state comparison rejects an over-eager new formation result", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    formationHint: {
      needed: true,
      mode: "new",
      sourceIndexes: [0],
      reason: "The user states a durable task rule.",
      confidence: 0.99,
    },
    comparison: {
      status: "resolved_compatible",
      reason: "This is an explicit later-state replacement of the current task rule.",
      confidence: 0.99,
      relatedRefIds: ["role-four-characters"],
      witnesses: [],
      expressionType: "change",
      requestedScope: "task",
      temporalRelation: "later_state",
      exemption: "none",
    },
  });
  client.enqueueFormation("formationHint", {
    schemaVersion: 1,
    depth: "direct",
    proposals: [{
      action: "new",
      statement: "Passwords must have exactly six characters from now on.",
      facet: "task_domain",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "task",
      exclusions: [],
      sourceIndexes: [0],
      evidenceQuotes: ["From now on, passwords must have exactly six characters."],
      confidence: 0.99,
    }],
    ambiguities: [],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({
    id: "repair-supersede-message",
    content: "From now on, passwords must have exactly six characters.",
    context: makeContext({ taskId: "repair-supersede-task" }),
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "repair-current-raw", level: "raw", content: observation.content, sourceIds: [observation.id] }),
    makeUnit({ id: "repair-old-raw", level: "raw", content: "Passwords must have exactly four characters.", sourceIds: ["repair-old-source"] }),
  );
  document.narrative.items.push({
    id: "role-four-characters",
    facet: "task_domain",
    statement: "Passwords must have exactly four characters.",
    confidence: 0.99,
    authority: "explicit",
    sourceIds: ["repair-old-raw"],
    supportingTaskIds: ["repair-supersede-task"],
    scope: "task",
    scopeId: "repair-supersede-task",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 10,
    updatedAt: observation.timestamp - 10,
  });
  document.narrative.tasks.push({
    id: "repair-supersede-task",
    application: "coding",
    title: "Password task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Password generation",
    constraints: ["Passwords must have exactly four characters."],
    epochId: "repair-supersede-epoch",
    sourceIds: ["repair-old-raw"],
    updatedAt: observation.timestamp - 10,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  const replacement = decision.stagedPatches?.find((patch) => patch.op === "replace_narrative");
  assert.equal(replacement, undefined);
  assert.equal(decision.diagnostics?.children?.[0]?.details?.mode, "supersede");
  assert.match(decision.warnings?.join("\n") ?? "", /selected correction was not resolved/u);
  assert.equal(decision.stagedPatches?.some((patch) =>
    patch.op === "upsert_task" && patch.task.id === "repair-supersede-task" && patch.routing === false,
  ), false);
});

test("7.2-C acceptance: unresolved comparison asks before forming any item", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    formationHint: {
      needed: true,
      mode: "new",
      sourceIndexes: [0],
      reason: "The message may describe a durable rule, but its relation to prior context is unclear.",
      confidence: 0.8,
    },
    comparison: {
      status: "ambiguous",
      reason: "The message may be a new rule or a one-turn exception.",
      confidence: 0.65,
      relatedRefIds: [],
      witnesses: [],
    },
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({
    id: "ambiguous-formation",
    content: "Maybe use seven-character passwords for this task.",
    context: makeContext({ taskId: "ambiguous-task" }),
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({
    id: "ambiguous-current-raw",
    level: "raw",
    content: observation.content,
    sourceIds: [observation.id],
  }));
  document.narrative.tasks.push({
    id: "ambiguous-task",
    application: "coding",
    title: "Password task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Password generation",
    epochId: "ambiguous-epoch",
    sourceIds: ["ambiguous-current-raw"],
    updatedAt: observation.timestamp,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(decision.candidateFormation?.status, "needs_clarification");
  assert.equal([...(decision.patches ?? []), ...(decision.stagedPatches ?? [])]
    .some((patch) => patch.op === "upsert_narrative" || patch.op === "replace_narrative"), false);
  assert.deepEqual(client.requests().map((request) => request.purpose), ["signal_understanding"]);
});

test("7.2-C acceptance: supersede gate rejects a formation response that invents a new item", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    formationHint: {
      needed: true,
      mode: "supersede",
      targetItemIds: ["role-four-characters"],
      sourceIndexes: [0],
      reason: "Explicit replacement.",
      confidence: 0.99,
    },
  });
  client.enqueueFormation("formationHint", {
    schemaVersion: 1,
    depth: "direct",
    proposals: [{
      action: "new",
      statement: "Passwords must have exactly seven characters.",
      facet: "task_domain",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "task",
      exclusions: [],
      sourceIndexes: [0],
      evidenceQuotes: ["Passwords must have exactly seven characters."],
      confidence: 0.99,
    }],
    ambiguities: [],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({
    id: "supersede-gate",
    content: "Passwords must have exactly seven characters.",
    context: makeContext({ taskId: "supersede-gate-task" }),
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({ id: "supersede-gate-raw", level: "raw", sourceIds: [observation.id] }));
  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_narrative"), false);
  assert.equal(decision.stagedPatches?.some((patch) => patch.op === "upsert_narrative"), false);
  assert.match(decision.warnings?.join("\n") ?? "", /selected correction was not resolved/u);
});

test("7.2-C acceptance: formation selects an exact disclosed target without an upstream target hint", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    formationHint: {
      needed: true,
      mode: "supersede",
      sourceIndexes: [0],
      reason: "The user explicitly changes the task rule for later turns.",
      confidence: 0.99,
    },
    comparison: {
      status: "resolved_compatible", reason: "An explicit change, with exact target selection left to formation.",
      confidence: 1, relatedRefIds: [], witnesses: [], expressionType: "assertion",
      requestedScope: "task", temporalRelation: "same_state", exemption: "none",
    },
  });
  client.enqueueFormation("formationHint", {
    schemaVersion: 1,
    depth: "direct",
    proposals: [{
      action: "supersede",
      targetItemId: "role-six-characters",
      statement: "Passwords must have exactly eight characters from now on.",
      facet: "task_domain",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "task",
      exclusions: [],
      sourceIndexes: [0],
      evidenceQuotes: ["Change the task rule to exactly eight characters from now on."],
      confidence: 0.99,
    }],
    ambiguities: [],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({
    id: "supersede-disclosed-candidates",
    content: "Change the task rule to exactly eight characters from now on.",
    context: makeContext({ taskId: "supersede-candidates-task" }),
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({
    id: "supersede-candidates-raw",
    level: "raw",
    content: observation.content,
    sourceIds: [observation.id],
  }));
  document.narrative.items.push(
    {
      id: "role-six-characters",
      facet: "task_domain",
      statement: "Passwords must have exactly six characters.",
      confidence: 1,
      authority: "explicit",
      sourceIds: ["old-rule-source"],
      supportingTaskIds: ["supersede-candidates-task"],
      scope: "task",
      scopeId: "supersede-candidates-task",
      status: "published",
      exclusions: [],
      evidenceStatus: "aligned",
      createdAt: observation.timestamp - 10,
      updatedAt: observation.timestamp - 10,
    },
    {
      id: "role-lowercase-only",
      facet: "task_domain",
      statement: "Passwords must contain only lowercase English letters.",
      confidence: 1,
      authority: "explicit",
      sourceIds: ["charset-source"],
      supportingTaskIds: ["supersede-candidates-task"],
      scope: "task",
      scopeId: "supersede-candidates-task",
      status: "published",
      exclusions: [],
      evidenceStatus: "aligned",
      createdAt: observation.timestamp - 9,
      updatedAt: observation.timestamp - 9,
    },
  );
  document.narrative.tasks.push({
    id: "supersede-candidates-task",
    application: "coding",
    title: "Password task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Password generation",
    constraints: ["Passwords must have exactly six characters."],
    epochId: "supersede-candidates-epoch",
    sourceIds: ["old-rule-source"],
    updatedAt: observation.timestamp - 10,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  const replacement = [...(decision.patches ?? []), ...(decision.stagedPatches ?? [])].find((patch) =>
    patch.op === "replace_narrative" && patch.targetItemId === "role-six-characters",
  );
  assert.equal(replacement?.op, "replace_narrative");
  assert.equal(decision.stagedPatches?.some((patch) =>
    patch.op === "upsert_task" && patch.task.id === "supersede-candidates-task" && patch.routing === false,
  ), false);
  assert.equal(decision.diagnostics?.children?.[0]?.details?.targetSelection, undefined);
});
