import { isDeepStrictEqual } from "node:util";
import { narrativeScopeMatches } from "./narrative-roles.js";
import type { CandidateDecisionRecord, MemoryDocument, NarrativeItem, NarrativeSpace, TurnContext } from "./types.js";

/** ID matching selects a catalog, never authorizes an action without semantic understanding. */
export function exactReferences(content: string): Set<string> {
  return new Set(content.split(/[^a-zA-Z0-9_-]+/u));
}

export function candidateTaskContext(
  document: MemoryDocument, space: NarrativeSpace, context: TurnContext, content: string, item: NarrativeItem,
): TurnContext | undefined {
  if (item.scope !== "task") return narrativeScopeMatches(item, context) ? context : undefined;
  const task = space.state.tasks.find((entry) => entry.id === item.scopeId && entry.application === context.application &&
    (entry.visibility !== "session" || entry.ownerSessionId === context.sessionId));
  if (task === undefined || document.entityId !== context.entityId) return undefined;
  const refs = exactReferences(content);
  const namedTasks = space.state.tasks.filter((entry) => refs.has(entry.id));
  if (namedTasks.length > 0 && (namedTasks.length !== 1 || namedTasks[0]!.id !== task.id)) return undefined;
  // Exact references locate objects; they never bypass the current Task.
  if (context.taskId !== task.id) return undefined;
  return context;
}

/** Repetition requires the same whole object, not merely the same wording/status. */
export function candidateDecisionStillMatches(item: NarrativeItem, decision: CandidateDecisionRecord): boolean {
  return isDeepStrictEqual(item, decision.after);
}
