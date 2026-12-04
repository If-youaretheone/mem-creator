import assert from "node:assert/strict";
import test from "node:test";

import { deleteUnits } from "../src/core/memory-tape.js";
import {
  formatTemporalRange,
  renderNarrativeEvent,
  renderNarrativeEventSummary,
  resolveTemporalReference,
  sortNarrativeEvents,
  taskStatusAt,
} from "../src/core/timeline.js";
import type { NarrativeEvent, TaskState, TemporalRange } from "../src/core/types.js";
import { createEmptyMemoryDocument, validateMemoryDocument } from "../src/storage/schema.js";
import { makeUnit } from "./helpers.js";

const SHANGHAI = "Asia/Shanghai";
const JULY_21_EVENING = Date.parse("2026-07-21T14:00:00.000Z");

test("relative days resolve from the report timestamp instead of the query date", () => {
  const dayBeforeYesterday = resolveTemporalReference(
    { kind: "relative_day", offsetDays: -2, originalText: "前天" },
    { reportedAt: JULY_21_EVENING, timezone: SHANGHAI },
  );
  const yesterday = resolveTemporalReference(
    { kind: "relative_day", offsetDays: -1, originalText: "昨天" },
    { reportedAt: JULY_21_EVENING, timezone: SHANGHAI },
  );

  assert.ok(dayBeforeYesterday);
  assert.ok(yesterday);
  assert.equal(dayBeforeYesterday.start, Date.parse("2026-07-18T16:00:00.000Z"));
  assert.equal(dayBeforeYesterday.end, Date.parse("2026-07-19T16:00:00.000Z"));
  assert.equal(formatTemporalRange(dayBeforeYesterday), "2026-07-19");
  assert.equal(formatTemporalRange(yesterday), "2026-07-20");
});

test("relative day boundaries follow the configured time zone across daylight saving", () => {
  const range = resolveTemporalReference(
    { kind: "relative_day", offsetDays: -1 },
    {
      reportedAt: Date.parse("2026-03-09T16:00:00.000Z"),
      timezone: "America/New_York",
    },
  );
  assert.ok(range);
  assert.equal(range.start, Date.parse("2026-03-08T05:00:00.000Z"));
  assert.equal(range.end, Date.parse("2026-03-09T04:00:00.000Z"));
  assert.equal(range.end - range.start, 23 * 60 * 60 * 1_000);
});

test("a narrative event renders absolute occurrence time and retains report provenance", () => {
  const occurredAt = dayRange("2026-07-18T16:00:00.000Z", "2026-07-19T16:00:00.000Z");
  const event = narrativeEvent({
    id: "event-refund",
    summary: "与供应商确认了退款方案",
    occurredAt,
    reportedAt: JULY_21_EVENING,
    originalTimeText: "前天",
  });

  assert.equal(renderNarrativeEvent(event), "2026-07-19: 与供应商确认了退款方案");
  assert.equal(event.reportedAt, JULY_21_EVENING);
  assert.equal(event.originalTimeText, "前天");
});

test("task status at a historical instant is reconstructed from immutable lifecycle events", () => {
  const task = taskState();
  const opened = narrativeEvent({
    id: "event-opened",
    kind: "task_opened",
    occurredAt: instantRange("2026-07-19T01:00:00.000Z"),
  });
  const suspended = narrativeEvent({
    id: "event-suspended",
    kind: "task_suspended",
    occurredAt: instantRange("2026-07-21T10:00:00.000Z"),
  });
  const completed = narrativeEvent({
    id: "event-completed",
    kind: "task_completed",
    occurredAt: instantRange("2026-07-23T09:00:00.000Z"),
  });
  const events = [completed, opened, suspended];

  assert.equal(taskStatusAt(task, events, Date.parse("2026-07-21T23:59:59.999Z"))?.status, "paused");
  assert.equal(taskStatusAt(task, events, Date.parse("2026-07-23T23:59:59.999Z"))?.status, "completed");
  assert.deepEqual(sortNarrativeEvents(events).map((event) => event.id), [
    "event-opened",
    "event-suspended",
    "event-completed",
  ]);
});

test("source lifecycle evidence never defines the linked Task's historical status", () => {
  const task = taskState();
  const opened = narrativeEvent({
    id: "own-opened", kind: "task_opened",
    occurredAt: instantRange("2026-07-21T01:00:00Z"),
  });
  const paused = narrativeEvent({
    id: "own-paused", kind: "task_suspended",
    occurredAt: instantRange("2026-07-21T03:00:00Z"),
  });
  const sourceKinds = ["task_opened", "task_suspended", "task_resumed", "task_completed", "task_abandoned"] as const;
  for (const kind of sourceKinds) {
    const imported = narrativeEvent({
      id: `imported-${kind}`, kind,
      occurredAt: instantRange("2026-07-21T02:00:00Z"),
      relationOrigin: { relationId: "relation-1", taskId: "source-task", eventId: `source-${kind}`, direction: "source_to_linked" },
    });
    assert.equal(taskStatusAt(task, [imported], Date.parse("2026-07-21T02:00:00Z")), undefined);
    assert.equal(taskStatusAt(task, [opened, imported], Date.parse("2026-07-21T02:00:00Z"))?.event.id, opened.id);
    assert.equal(taskStatusAt(task, [opened, imported], Date.parse("2026-07-21T02:00:00Z"))?.status, "active");
    assert.equal(taskStatusAt(task, [opened, imported, paused], Date.parse("2026-07-21T03:00:00Z"))?.status, "paused");
  }
  const earlyImport = narrativeEvent({
    kind: "task_opened", occurredAt: instantRange("2026-07-20T01:00:00Z"),
    relationOrigin: { relationId: "relation-1", taskId: "source-task", direction: "source_to_linked" },
  });
  assert.equal(taskStatusAt(task, [earlyImport, opened], Date.parse("2026-07-20T02:00:00Z")), undefined);
});

test("event rendering preserves source identity and distinguishes source lifecycle from local state", () => {
  const local = narrativeEvent({ summary: "Production verification pending" });
  assert.equal(renderNarrativeEventSummary(local), local.summary);
  const imported = narrativeEvent({
    kind: "task_completed", summary: "CSV acceptance completed",
    relationOrigin: { relationId: "relation-1", taskId: "source-task", eventId: "source-event", direction: "source_to_linked" },
  });
  const rendered = renderNarrativeEvent(imported);
  assert.match(rendered, /Source Task ID: source-task; Relation ID: relation-1; Source Event ID: source-event/u);
  assert.match(rendered, /source lifecycle evidence, not the current Task's lifecycle/u);
  assert.match(rendered, /CSV acceptance completed$/u);
  const withoutEventId = narrativeEvent({
    relationOrigin: { relationId: "relation-1", taskId: "source-task", direction: "source_to_linked" },
  });
  assert.match(renderNarrativeEventSummary(withoutEventId), /source_to_linked; source evidence/u);
  assert.doesNotMatch(renderNarrativeEventSummary(withoutEventId), /Source Event ID|undefined/u);
});

test("deleting Raw evidence invalidates its event and referencing checkpoint locally", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const raw = makeUnit({ id: "raw-event", level: "raw", sourceIds: ["observation-event"] });
  const task = taskState();
  const event = narrativeEvent({ id: "event-progress", sourceIds: [raw.id] });
  document.units.push(raw);
  document.narrative.tasks.push(task);
  document.narrative.events.push(event);
  document.narrative.checkpoints.push({
    id: "checkpoint-1",
    taskId: task.id,
    segmentId: "segment-1",
    branchRole: "mainline",
    status: "suspended",
    summary: "任务暂停",
    sourceIds: [raw.id],
    anchors: [],
    eventIds: [event.id],
    evidenceStatus: "aligned",
    createdAt: 1,
    updatedAt: 1,
  });

  const result = deleteUnits(document, { ids: [raw.id] }, 2);
  assert.deepEqual(result.staleNarrativeIds, [event.id, "checkpoint-1"]);
  assert.equal(document.narrative.events[0]?.status, "stale");
  assert.equal(document.narrative.checkpoints[0]?.status, "stale");
});

test("current schema rejects published events without evidence", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  document.narrative.tasks.push(taskState());
  document.narrative.events.push(narrativeEvent({ sourceIds: [] }));
  assert.throws(() => validateMemoryDocument(document), /at least one source ID/u);
});

function narrativeEvent(overrides: Partial<NarrativeEvent> = {}): NarrativeEvent {
  return {
    id: "event-1",
    taskId: "task-1",
    kind: "progressed",
    summary: "任务取得进展",
    reportedAt: JULY_21_EVENING,
    publishedAt: JULY_21_EVENING,
    timezone: SHANGHAI,
    anchors: [],
    sourceIds: ["raw-1"],
    confidence: 0.95,
    status: "active",
    ...overrides,
  };
}

function taskState(): TaskState {
  return {
    id: "task-1",
    application: "coding",
    title: "阶段 2 实现",
    status: "completed",
    narrativeRole: "mainline",
    summary: "实现时间线",
    epochId: "epoch-1",
    sourceIds: ["raw-1"],
    updatedAt: Date.parse("2026-07-23T09:00:00.000Z"),
  };
}

function dayRange(start: string, end: string): TemporalRange {
  return {
    start: Date.parse(start),
    end: Date.parse(end),
    precision: "day",
    timezone: SHANGHAI,
    confidence: 1,
  };
}

function instantRange(start: string): TemporalRange {
  const value = Date.parse(start);
  return {
    start: value,
    end: value + 60_000,
    precision: "minute",
    timezone: "UTC",
    confidence: 1,
  };
}
