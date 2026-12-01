import assert from "node:assert/strict";
import test from "node:test";

import {
  createInvocationMemoryRead,
  createMemoryReadEntry,
  createMemoryReadRef,
  finalizeMemoryReadState,
  memoryReadRefKey,
  updateInvocationMemoryReadDisclosure,
} from "../src/core/memory-read.js";
import type {
  InvocationContext,
  MemoryReadState,
  MemoryView,
  NarrativeItem,
  PromptFrame,
} from "../src/core/types.js";
import { MEMORY_READ_OBJECT_KINDS } from "../src/core/types.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { createEmptyMemoryDocument, validateMemoryDocument } from "../src/storage/schema.js";

test("Read provenance kinds survive storage validation; unknown kinds remain rejected", () => {
  const document = createEmptyMemoryDocument("read-kind-contract", 1);
  document.sessions.push({
    sessionId: "read-kind-session", focus: { currentRole: "mainline" }, turns: [{
      turnId: "read-kind-turn", userMessageId: "read-kind-message", taskId: "task-1",
      segmentId: "segment-1", epochId: "epoch-1", sourceIds: [], status: "prepared", createdAt: 1,
      frameSnapshot: MEMORY_READ_OBJECT_KINDS.map((kind) =>
        frame(`frame-${kind}`, createMemoryReadRef(kind, `${kind}-1`, "plain", kind)),
      ),
    }],
  });
  const loaded = validateMemoryDocument(JSON.parse(JSON.stringify(document)), document.entityId);
  assert.deepEqual(loaded.sessions[0]?.turns[0]?.frameSnapshot.flatMap((item) => item.readRefs?.map((ref) => ref.kind) ?? []), [...MEMORY_READ_OBJECT_KINDS]);
  const invalid = JSON.parse(JSON.stringify(document));
  invalid.sessions[0].turns[0].frameSnapshot[0].readRefs[0].kind = "unknown-object";
  assert.throws(() => validateMemoryDocument(invalid, document.entityId), /readRefs\[0\]\.kind/u);
});

test("B1-A provenance stays non-rendered; complete eligible catalog adds a separate current-state inventory", () => {
  const composer = new PromptComposer({ stableInstructions: ["Stable memory protocol"] });
  const plainView = makeView();
  const trackedView = makeView();
  trackedView.memoryRead = baseReadState([
    createMemoryReadEntry(
      createMemoryReadRef("item", "role-1", "plain", "tracked-role-content"),
      "scope_visible",
    ),
  ]);

  const plain = composer.buildPromptFrames(plainView, {});
  const tracked = composer.buildPromptFrames(trackedView, {});

  const inventory = tracked.find((frame) => frame.content.startsWith("Current effective rule inventory"))!;
  assert.match(inventory.content, /Effective scope-visible rules: 1/u);
  assert.doesNotMatch(inventory.content, /tracked-role-content|scope_visible/u);
  const bodies = tracked.filter((frame) => frame !== inventory);
  assert.deepEqual(plain.map(functionalFrame), bodies.map(functionalFrame));
  assert.equal(composer.renderFrames(plain), composer.renderFrames(bodies));
  assert.equal(composer.hashStablePrefix(plain), composer.hashStablePrefix(tracked));
  assert.equal(
    tracked.find((frame) => frame.kind === "narrative")?.readRefs?.[0]?.contentHash,
    createMemoryReadRef("item", "role-1", "plain", "tracked-role-content").contentHash,
  );
});

test("B1-A records capacity and actual disclosure with monotonic read sets", () => {
  const selectedRef = createMemoryReadRef("item", "role-selected", "plain", "selected");
  const capacityRef = createMemoryReadRef("memory", "memory-capacity", "plain", "capacity");
  const base = baseReadState([
    createMemoryReadEntry(selectedRef, "scope_visible"),
    createMemoryReadEntry(capacityRef, "retrieval_query"),
  ]);
  const selectedFrame = frame("frame-selected", selectedRef);
  const capacityFrame = frame("frame-capacity", capacityRef);
  const state = finalizeMemoryReadState(
    base,
    [selectedFrame, capacityFrame],
    [selectedFrame],
    {
      spaceId: "plain",
      protocolId: "plain",
      protocolVersion: "1",
      hostVisibleSourceIds: ["visible-source"],
    },
  );
  const invocation = createInvocationMemoryRead(state, invocationContext(), []);
  const disclosed = updateInvocationMemoryReadDisclosure(invocation, [selectedFrame.id]);

  assertSubset(disclosed.candidates, disclosed.eligible);
  assertSubset(disclosed.selected, disclosed.candidates);
  assertSubset(disclosed.disclosed, disclosed.selected);
  assert.deepEqual(disclosed.disclosed.map((entry) => entry.ref.id), [selectedRef.id]);
  assert.equal(disclosed.withheld.some((value) =>
    value.reason === "capacity" && value.entry.ref.id === capacityRef.id
  ), true);
  assert.equal(disclosed.invocationId, "invocation-1");
  assert.equal(disclosed.actorId, "subagent-1");
  assert.equal(disclosed.actorKind, "subagent");
  assert.equal(disclosed.taskId, "task-1");
  assert.equal(disclosed.spaceId, "plain");
});

test("B5-B distinguishes required incompleteness from optional capacity withholding", () => {
  const requiredRef = createMemoryReadRef("item", "required", "plain", "required");
  const optionalRef = createMemoryReadRef("memory", "optional", "plain", "optional");
  const requiredEntry = createMemoryReadEntry(requiredRef, "protocol_selected", true);
  const optionalEntry = createMemoryReadEntry(optionalRef, "retrieval_query");
  const requiredFrame = frame("required-frame", requiredRef);
  const optionalFrame = frame("optional-frame", optionalRef);
  const fallback = {
    spaceId: "plain",
    protocolId: "plain",
    protocolVersion: "1",
    hostVisibleSourceIds: [],
  };

  const optionalWithheld = finalizeMemoryReadState(
    baseReadState([requiredEntry, optionalEntry]),
    [requiredFrame, optionalFrame],
    [requiredFrame],
    fallback,
  );
  assert.equal(optionalWithheld.completeness.requiredContent, "complete");
  assert.equal(optionalWithheld.withheld.find((value) => value.entry.ref.id === optionalRef.id)?.reason, "capacity");

  const requiredWithheld = finalizeMemoryReadState(
    baseReadState([requiredEntry]),
    [requiredFrame],
    [],
    fallback,
  );
  assert.equal(requiredWithheld.completeness.requiredContent, "partial");
  assert.equal(requiredWithheld.withheld.find((value) => value.entry.ref.id === requiredRef.id)?.reason, "capacity");
});

function makeView(): MemoryView {
  return {
    narrative: [narrativeItem()],
    evidence: [],
    constraints: [],
    probes: [],
    withheldCount: 0,
  };
}

function narrativeItem(): NarrativeItem {
  return {
    id: "role-1",
    facet: "long_term_preference",
    statement: "Prefer concise answers",
    confidence: 0.95,
    authority: "explicit",
    sourceIds: ["source-1"],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: 1,
    updatedAt: 1,
  };
}

function baseReadState(entries: ReturnType<typeof createMemoryReadEntry>[]): MemoryReadState {
  return {
    spaceId: "plain",
    protocolId: "plain",
    protocolVersion: "1",
    hostVisibleSourceIds: ["visible-source"],
    eligible: entries,
    candidates: entries,
    selected: [],
    withheld: [],
    depth: "profile",
    completeness: {
      candidateCatalog: "complete",
      rawEvidence: "not_requested",
    },
  };
}

function frame(id: string, ref: ReturnType<typeof createMemoryReadRef>): PromptFrame {
  return {
    id,
    kind: "narrative",
    content: id,
    priority: "normal",
    stability: "epoch",
    sourceIds: [],
    contentHash: ref.contentHash,
    readRefs: [ref],
  };
}

function invocationContext(): InvocationContext {
  return {
    sessionId: "session-1",
    turnId: "turn-1",
    invocationId: "invocation-1",
    actorId: "subagent-1",
    actorKind: "subagent",
    purpose: "tool",
    taskId: "task-1",
    epochId: "epoch-1",
    visibilityKey: "visibility-1",
    executionSpaceId: "plain",
  };
}

function functionalFrame(value: PromptFrame) {
  return {
    id: value.id,
    kind: value.kind,
    content: value.content,
    priority: value.priority,
    stability: value.stability,
    sourceIds: value.sourceIds,
    contentHash: value.contentHash,
  };
}

function assertSubset(
  subset: MemoryReadState["eligible"],
  superset: MemoryReadState["eligible"],
): void {
  const keys = new Set(superset.map((entry) => memoryReadRefKey(entry.ref)));
  assert.equal(subset.every((entry) => keys.has(memoryReadRefKey(entry.ref))), true);
}
