import { InvalidMemoryOperationError } from "../core/errors.js";
import { getNarrativeState, resolveNarrativeSpaceId } from "../core/narrative-spaces.js";
import type {
  MemoryDocument,
  TaskState,
  TaskVisibilitySnapshot,
  TurnContext,
  TurnRecord,
} from "../core/types.js";
import type { VisibilityDirective } from "../protocol/MemoryProtocol.js";

const MAX_SELECTED_TASKS = 64;

export function resolveVisibilityDirective(
  document: MemoryDocument,
  context: TurnContext,
  currentTaskId: string,
  directive?: VisibilityDirective,
): TaskVisibilitySnapshot {
  const contextTaskIds = unique(directive?.contextTaskIds ?? []).filter((id) => id !== currentTaskId);
  const historyTaskIds = unique([currentTaskId, ...(directive?.historyTaskIds ?? [])]);
  if (contextTaskIds.length + historyTaskIds.length > MAX_SELECTED_TASKS) {
    throw new InvalidMemoryOperationError(
      `Visibility directive selects more than ${MAX_SELECTED_TASKS} tasks`,
    );
  }
  for (const taskId of [...contextTaskIds, ...historyTaskIds]) {
    requireVisibleTask(document, context, currentTaskId, taskId);
  }
  return {
    contextTaskIds,
    historyTaskIds,
    visibleTaskIds: unique([...contextTaskIds, ...historyTaskIds]),
  };
}

export function collectVisibleHostTurns(
  document: MemoryDocument,
  visibility: TaskVisibilitySnapshot,
  hostMessageIds: readonly string[],
  narrativeSpaceId?: string,
): TurnRecord[] {
  const spaceId = resolveNarrativeSpaceId(document, narrativeSpaceId);
  const hostOrder = new Map(hostMessageIds.map((id, index) => [id, index]));
  const historyTasks = new Set(visibility.historyTaskIds);
  return document.sessions
    .flatMap((session) => session.turns)
    .filter((turn) =>
      (turn.purpose ?? "task") === "task" &&
      (turn.narrativeSpaceId ?? document.defaultNarrativeSpaceId) === spaceId &&
      turn.taskId !== undefined &&
      historyTasks.has(turn.taskId) &&
      hostTurnIndex(turn, hostOrder) !== undefined
    )
    .sort((left, right) =>
      (hostTurnIndex(left, hostOrder) ?? Number.MAX_SAFE_INTEGER) -
        (hostTurnIndex(right, hostOrder) ?? Number.MAX_SAFE_INTEGER) ||
      left.createdAt - right.createdAt ||
      left.turnId.localeCompare(right.turnId)
    );
}

export function collectVisibleFrameIds(
  document: MemoryDocument,
  visibility: TaskVisibilitySnapshot,
  hostMessageIds: readonly string[],
  narrativeSpaceId?: string,
): Set<string> {
  return new Set(
    collectVisibleHostTurns(document, visibility, hostMessageIds, narrativeSpaceId)
      .flatMap((turn) => turn.frameSnapshot.map((frame) => frame.id)),
  );
}

export function getContextTasks(
  document: MemoryDocument,
  visibility: TaskVisibilitySnapshot,
  narrativeSpaceId?: string,
): TaskState[] {
  const tasks = new Map(
    getNarrativeState(document, narrativeSpaceId).tasks.map((task) => [task.id, task]),
  );
  return visibility.contextTaskIds.flatMap((taskId) => {
    const task = tasks.get(taskId);
    return task === undefined ? [] : [task];
  });
}

function requireVisibleTask(
  document: MemoryDocument,
  context: TurnContext,
  currentTaskId: string,
  taskId: string,
): TaskState {
  const task = getNarrativeState(document, context.narrativeSpaceId).tasks.find(
    (candidate) => candidate.id === taskId,
  );
  if (task === undefined) {
    throw new InvalidMemoryOperationError(`Visibility directive references missing task '${taskId}'`);
  }
  if (task.application !== context.application) {
    throw new InvalidMemoryOperationError(`Visibility directive crosses application at task '${taskId}'`);
  }
  if (task.visibility === "session" && task.ownerSessionId !== context.sessionId) {
    throw new InvalidMemoryOperationError(`Visibility directive cannot access session task '${taskId}'`);
  }
  if (
    context.actorKind === "subagent" &&
    task.id !== currentTaskId &&
    task.ownerSessionId !== context.sessionId
  ) {
    throw new InvalidMemoryOperationError(`Subagent cannot access shared task '${taskId}'`);
  }
  return task;
}

function hostTurnIndex(
  turn: TurnRecord,
  hostOrder: ReadonlyMap<string, number>,
): number | undefined {
  return hostOrder.get(turn.turnId)
    ?? hostOrder.get(turn.userMessageId.replace(/^opencode-message-/u, ""));
}

function unique(values: readonly string[]): string[] {
  return [...new Set(values)];
}
