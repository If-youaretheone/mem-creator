import assert from "node:assert/strict";
import test from "node:test";

import {
  applyNarrativePatch,
  createEmptyNarrative,
  getLatestCheckpoint,
} from "../src/core/narrative.js";
import type { NarrativeCheckpoint, SegmentRecord, TaskState } from "../src/core/types.js";

test("out-of-order closed segments cannot replace the logically newer recovery pointer", () => {
  const state = createEmptyNarrative("user-1", 0);
  const task: TaskState = {
    id: "task-1",
    application: "coding",
    title: "Task",
    status: "active",
    narrativeRole: "mainline",
    goal: "Current foreground goal",
    constraints: ["Current foreground constraint"],
    summary: "Current foreground summary",
    epochId: "epoch-current",
    sourceIds: ["raw-current"],
    updatedAt: 30,
  };
  const older = segment("segment-older", 10);
  const newer = segment("segment-newer", 20);
  const olderCheckpoint = checkpoint("checkpoint-older", older, 10);
  const newerCheckpoint = checkpoint("checkpoint-newer", newer, 20);
  state.tasks.push(task);
  state.segments.push(older, newer);
  state.checkpoints.push(olderCheckpoint, newerCheckpoint);

  applyNarrativePatch(state, {
    op: "publish_checkpoint",
    taskId: task.id,
    checkpointId: newerCheckpoint.id,
  }, 100);
  const versionAfterNewer = state.version;
  applyNarrativePatch(state, {
    op: "publish_checkpoint",
    taskId: task.id,
    checkpointId: olderCheckpoint.id,
  }, 200);

  assert.equal(task.publishedCheckpointId, newerCheckpoint.id);
  assert.equal(state.version, versionAfterNewer);
  assert.equal(getLatestCheckpoint(state, task.id)?.id, newerCheckpoint.id);
  assert.equal(task.goal, "Current foreground goal");
  assert.deepEqual(task.constraints, ["Current foreground constraint"]);
  assert.equal(task.summary, "Current foreground summary");
  assert.equal(task.epochId, "epoch-current");
});

test("closed-segment pointer cleanup is compare-and-clear", () => {
  const state = createEmptyNarrative("user-1", 0);
  const task: TaskState = {
    id: "task-1",
    application: "coding",
    title: "Task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Current foreground summary",
    epochId: "epoch-current",
    sourceIds: [],
    publishedCheckpointId: "checkpoint-newer",
    updatedAt: 30,
  };
  state.tasks.push(task);

  const initialVersion = state.version;
  applyNarrativePatch(state, {
    op: "unpublish_checkpoint",
    taskId: task.id,
    checkpointId: "checkpoint-older",
  }, 100);
  assert.equal(task.publishedCheckpointId, "checkpoint-newer");
  assert.equal(state.version, initialVersion);

  applyNarrativePatch(state, {
    op: "unpublish_checkpoint",
    taskId: task.id,
    checkpointId: "checkpoint-newer",
  }, 200);
  assert.equal(task.publishedCheckpointId, undefined);
  assert.equal(task.epochId, "epoch-current");
});

function segment(id: string, createdAt: number): SegmentRecord {
  return {
    id,
    taskId: "task-1",
    sessionId: "session-1",
    branchRole: "mainline",
    status: "consolidated",
    epochId: "epoch-current",
    startTurnId: `${id}-start`,
    sourceIds: [`${id}-raw`],
    createdAt,
    frozenAt: createdAt,
    updatedAt: createdAt,
  };
}

function checkpoint(
  id: string,
  sourceSegment: SegmentRecord,
  createdAt: number,
): NarrativeCheckpoint {
  return {
    id,
    taskId: sourceSegment.taskId,
    segmentId: sourceSegment.id,
    branchRole: sourceSegment.branchRole,
    status: "suspended",
    summary: id,
    sourceIds: [...sourceSegment.sourceIds],
    eventIds: [],
    anchors: [],
    evidenceStatus: "aligned",
    createdAt,
    updatedAt: createdAt,
  };
}
