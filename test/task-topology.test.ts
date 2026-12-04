import assert from "node:assert/strict";
import test from "node:test";

import { DocumentValidationError } from "../src/core/errors.js";
import {
  getRootTask,
  getTaskAncestors,
  getTaskChildren,
  getTaskLineage,
} from "../src/core/narrative.js";
import type { TaskState } from "../src/core/types.js";
import {
  createEmptyMemoryDocument,
  validateMemoryDocument,
} from "../src/storage/schema.js";

test("task topology distinguishes parentage from return navigation", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const root = task("task-a", "mainline");
  const child = task("task-b", "subtopic", {
    parentTaskId: root.id,
    returnToTaskId: root.id,
  });
  const nested = task("task-b1", "subtopic", {
    parentTaskId: child.id,
    returnToTaskId: root.id,
  });
  const aside = task("task-c", "aside", { returnToTaskId: root.id });
  document.narrative.tasks.push(root, child, nested, aside);

  validateMemoryDocument(document, "user-1");
  assert.deepEqual(getTaskChildren(document.narrative, root.id).map((item) => item.id), [child.id]);
  assert.deepEqual(getTaskAncestors(document.narrative, nested.id).map((item) => item.id), [root.id, child.id]);
  assert.deepEqual(getTaskLineage(document.narrative, nested.id).map((item) => item.id), [
    root.id,
    child.id,
    nested.id,
  ]);
  assert.equal(getRootTask(document.narrative, nested.id)?.id, root.id);
  assert.equal(aside.parentTaskId, undefined);
});

test("task topology rejects missing parents and parent cycles", () => {
  const missing = createEmptyMemoryDocument("user-1", 1);
  missing.narrative.tasks.push(task("task-b", "subtopic", { parentTaskId: "missing" }));
  assert.throws(() => validateMemoryDocument(missing), DocumentValidationError);

  const cyclic = createEmptyMemoryDocument("user-1", 1);
  cyclic.narrative.tasks.push(
    task("task-a", "subtopic", { parentTaskId: "task-b" }),
    task("task-b", "subtopic", { parentTaskId: "task-a" }),
  );
  assert.throws(() => validateMemoryDocument(cyclic), DocumentValidationError);
});

function task(
  id: string,
  narrativeRole: TaskState["narrativeRole"],
  relationships: Pick<TaskState, "parentTaskId" | "returnToTaskId"> = {},
): TaskState {
  return {
    id,
    application: "coding",
    title: id,
    status: "active",
    narrativeRole,
    ...relationships,
    summary: `${id} summary`,
    epochId: `epoch-${id}`,
    sourceIds: [],
    updatedAt: 1,
  };
}
