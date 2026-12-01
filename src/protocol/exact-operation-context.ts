import { getNarrativeSpace } from "../core/narrative-spaces.js";
import { resolveTaskCandidateReferences } from "../core/retrieval.js";
import type { TurnContext } from "../core/types.js";
import type { ProtocolTurnInput } from "./MemoryProtocol.js";

export interface ExactTaskReference { targetTaskId?: string; targetTaskReference?: string }

/** Context only: this helper never routes, opens or switches a Task. */
export function exactOperationContext(input: ProtocolTurnInput): TurnContext {
  const context = input.observation.context;
  const session = input.document.sessions.find((entry) => entry.sessionId === context.sessionId);
  return { ...context, taskId: context.taskId ?? (session?.narrativeSpaceId ===
    (context.narrativeSpaceId ?? input.document.defaultNarrativeSpaceId)
    ? session.focus.currentThreadId ?? session.currentTaskId : undefined) };
}

/** Both exact-operation families corroborate the same authorized current focus. */
export function exactTaskReferenceProblem(input: ProtocolTurnInput, reference?: ExactTaskReference): string | undefined {
  if (reference?.targetTaskId === undefined && reference?.targetTaskReference === undefined) return undefined;
  const context = exactOperationContext(input);
  const space = getNarrativeSpace(input.document, context.narrativeSpaceId);
  const session = input.document.sessions.find((entry) => entry.sessionId === context.sessionId);
  const focus = session?.narrativeSpaceId === space.id ? session.focus.currentThreadId ?? session.currentTaskId : undefined;
  const tasks = space.state.tasks.filter((task) => task.application === context.application &&
    (task.visibility !== "session" || task.ownerSessionId === context.sessionId));
  if (context.taskId === undefined || context.taskId !== focus || !tasks.some((task) => task.id === context.taskId)) {
    return "当前没有一致且可访问的 Task 焦点；请先切换到要处理的工作，再提出记忆操作。";
  }
  if (reference?.targetTaskId !== undefined && reference.targetTaskId !== context.taskId) {
    return "所引用的 Task 不是当前工作；请先切换 Task，再处理其记忆，本次未切换或写入。";
  }
  if (reference?.targetTaskReference !== undefined) {
    const resolved = resolveTaskCandidateReferences(tasks.map((task) => ({ taskId: task.id, title: task.title, score: 0 })),
      reference.targetTaskReference);
    if (resolved.kind !== "resolved" || resolved.taskIds.length !== 1 || resolved.taskIds[0] !== context.taskId) {
      return "Task 引用不能唯一对应当前工作；请澄清所指工作，其他 Task 必须先切换后再操作。";
    }
  }
  return undefined;
}
