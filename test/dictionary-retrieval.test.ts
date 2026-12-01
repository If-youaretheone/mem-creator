import assert from "node:assert/strict";
import test from "node:test";

import {
  expandEvidence,
  findCurrentPlot,
  findTaskCandidates,
  findUnfinishedTasksAt,
  queryNarrativeEvents,
  queryNarrativeEventOccurrences,
  resolveTaskReference,
  traceNarrativeEvent,
} from "../src/core/retrieval.js";
import type { NarrativeEvent, TaskState, TemporalRange } from "../src/core/types.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeUnit } from "./helpers.js";

const END_OF_JULY_21 = Date.parse("2026-07-21T15:59:59.999Z");

test("task catalog answers historical unfinished queries from narrative events", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const refund = task("task-refund", "供应商退款", "completed");
  const release = task("task-release", "版本发布", "completed");
  document.narrative.tasks.push(refund, release);
  document.narrative.events.push(
    event("refund-open", refund.id, "task_opened", "开始处理退款", "2026-07-19T01:00:00Z"),
    event("refund-pause", refund.id, "task_suspended", "等待供应商确认", "2026-07-21T10:00:00Z"),
    event("refund-done", refund.id, "task_completed", "退款已经完成", "2026-07-23T09:00:00Z"),
    event("release-open", release.id, "task_opened", "开始发布", "2026-07-19T02:00:00Z"),
    event("release-done", release.id, "task_completed", "发布完成", "2026-07-20T09:00:00Z"),
  );

  const unfinished = findUnfinishedTasksAt(document, END_OF_JULY_21, { application: "coding" });
  assert.deepEqual(unfinished.map((entry) => [entry.task.id, entry.status]), [
    [refund.id, "paused"],
  ]);

  const candidates = findTaskCandidates(document, {
    text: "退款",
    application: "coding",
    asOf: END_OF_JULY_21,
    statuses: ["active", "paused"],
  });
  assert.equal(candidates.length, 1);
  assert.equal(candidates[0]?.task.id, refund.id);
  assert.equal(candidates[0]?.status, "paused");
  assert.equal(candidates[0]?.task.status, "completed");
});

test("current plot reads compact events and checkpoints without expanding Raw", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const current = task("task-refund", "供应商退款", "paused");
  const raw = makeUnit({
    id: "raw-refund",
    level: "raw",
    content: "供应商确认退款路径",
    sourceIds: ["observation-raw"],
  });
  const derived = makeUnit({
    id: "derived-refund",
    taskId: current.id,
    scope: "task",
    scopeId: current.id,
    content: "退款路径已确认",
    sourceIds: [raw.id],
  });
  const progress = event(
    "refund-progress",
    current.id,
    "progressed",
    "与供应商确认了退款路径",
    "2026-07-19T11:00:00Z",
    [raw.id],
  );
  document.units.push(raw, derived);
  document.narrative.tasks.push(current);
  document.narrative.events.push(progress);
  document.narrative.checkpoints.push({
    id: "checkpoint-refund",
    taskId: current.id,
    segmentId: "segment-refund",
    branchRole: "mainline",
    status: "suspended",
    summary: "退款路径已确认，等待到账",
    nextStep: "检查退款到账",
    sourceIds: [derived.id],
    anchors: [],
    eventIds: [progress.id],
    evidenceStatus: "aligned",
    createdAt: Date.parse("2026-07-21T12:00:00Z"),
    updatedAt: Date.parse("2026-07-21T12:00:00Z"),
  });

  const plot = findCurrentPlot(document, current.id);
  assert.equal(plot?.latestCheckpoint?.nextStep, "检查退款到账");
  assert.deepEqual(plot?.timeline.map((item) => item.id), [progress.id]);
  assert.deepEqual(plot?.evidenceSourceIds.sort(), [raw.id, derived.id, "source-task-refund"].sort());

  const queried = queryNarrativeEvents(document, {
    taskId: current.id,
    occurredWithin: dayRange("2026-07-19T00:00:00Z", "2026-07-20T00:00:00Z"),
  });
  assert.deepEqual(queried.map((item) => item.id), [progress.id]);

  const trace = traceNarrativeEvent(document, progress.id);
  assert.deepEqual(trace?.units.map((unit) => unit.id), [raw.id]);
  assert.deepEqual(trace?.missingSourceIds, []);
});

test("evidence expansion reports unavailable sources instead of silently dropping them", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  document.units.push(makeUnit({ id: "derived", sourceIds: ["raw-missing"] }));
  const expanded = expandEvidence(document, ["derived"]);
  assert.deepEqual(expanded.units.map((unit) => unit.id), ["derived"]);
  assert.deepEqual(expanded.missingSourceIds, ["raw-missing"]);
});

test("an unknown coded task reference cannot authorize a fuzzy candidate", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const orbit = task("task-orbit", "Weather notebook ORBIT-742", "active");
  document.narrative.tasks.push(orbit);
  document.narrative.events.push(event(
    "orbit-comet",
    orbit.id,
    "fact",
    "A green comet appeared above the station",
    "2026-07-21T11:00:00Z",
  ));
  const catalog = findTaskCandidates(document, {
    application: "coding",
    text: "Weather notebook AURORA-936",
  });

  assert.equal(catalog.length, 1, "the lexical index may still return a weak candidate");
  assert.deepEqual(resolveTaskReference(catalog, "Weather notebook AURORA-936"), {
    kind: "not_found",
  });
});

test("a single weak task match remains a candidate instead of becoming query scope", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const orbit = task("task-orbit", "Weather notebook ORBIT-742", "active");
  document.narrative.tasks.push(orbit);
  const catalog = findTaskCandidates(document, {
    application: "coding",
    text: "weather notebook",
  });

  assert.deepEqual(resolveTaskReference(catalog, "weather notebook"), {
    kind: "ambiguous",
    candidates: [{ id: orbit.id, title: orbit.title, score: catalog[0]?.score }],
  });
  assert.deepEqual(resolveTaskReference(catalog, orbit.title), {
    kind: "resolved",
    taskIds: [orbit.id],
  });
});

test("event occurrences preserve both the task relation and the event text filter", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const orbit = task("task-orbit", "Weather notebook ORBIT-742", "active");
  const harbor = task("task-harbor", "Harbor notebook HARBOR-581", "active");
  document.narrative.tasks.push(orbit, harbor);
  document.narrative.events.push(
    event("orbit-comet", orbit.id, "fact", "A green comet appeared above the station", "2026-07-21T11:00:00Z"),
    event("orbit-rain", orbit.id, "fact", "Heavy rain reached the station", "2026-07-22T11:00:00Z"),
    event("harbor-comet", harbor.id, "fact", "A green comet appeared above the harbor", "2026-07-23T11:00:00Z"),
  );

  const scoped = queryNarrativeEventOccurrences(document, {
    taskIds: [orbit.id],
    text: "green comet",
  });
  assert.deepEqual(scoped.map(({ event, task: owner }) => [event.id, owner.id]), [
    ["orbit-comet", orbit.id],
  ]);

  const crossTask = queryNarrativeEventOccurrences(document, { text: "green comet" });
  assert.deepEqual(crossTask.map(({ event, task: owner }) => [event.id, owner.id]), [
    ["orbit-comet", orbit.id],
    ["harbor-comet", harbor.id],
  ]);
});

function task(id: string, title: string, status: TaskState["status"]): TaskState {
  return {
    id,
    application: "coding",
    title,
    status,
    narrativeRole: "mainline",
    summary: `${title}当前状态`,
    nextStep: status === "completed" ? undefined : `继续${title}`,
    epochId: `epoch-${id}`,
    sourceIds: [`source-${id}`],
    updatedAt: Date.parse("2026-07-23T09:00:00Z"),
  };
}

function event(
  id: string,
  taskId: string,
  kind: NarrativeEvent["kind"],
  summary: string,
  occurredAt: string,
  sourceIds: string[] = [`source-${id}`],
): NarrativeEvent {
  const start = Date.parse(occurredAt);
  return {
    id,
    taskId,
    kind,
    summary,
    occurredAt: {
      start,
      end: start + 60_000,
      precision: "minute",
      timezone: "UTC",
      confidence: 1,
    },
    reportedAt: start,
    publishedAt: start,
    timezone: "UTC",
    anchors: [],
    sourceIds,
    confidence: 0.95,
    status: "active",
  };
}

function dayRange(start: string, end: string): TemporalRange {
  return {
    start: Date.parse(start),
    end: Date.parse(end),
    precision: "day",
    timezone: "UTC",
    confidence: 1,
  };
}
