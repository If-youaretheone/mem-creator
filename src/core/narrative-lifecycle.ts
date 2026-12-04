import { InvalidMemoryOperationError } from "./errors.js";
import { narrativeItemEffectiveState, narrativeMutationBaseline } from "./narrative-roles.js";
import type {
  MemoryFacet,
  NarrativeLifecycleSelector,
  NarrativeLifecycleTarget,
  NarrativeState,
} from "./types.js";

/**
 * Validate the shape of a lifecycle selector without looking at stored data.
 * Keeping this separate makes malformed intent fail before any commit path is
 * entered, while a well-formed selector with no matches simply returns [].
 */
export function assertNarrativeLifecycleSelector(selector: NarrativeLifecycleSelector): void {
  if (selector.scope !== undefined && !["entity", "application", "task"].includes(selector.scope)) {
    throw new InvalidMemoryOperationError(`Unsupported narrative scope '${String(selector.scope)}'`);
  }
  if (selector.action === "delete") {
    if (!nonEmpty(selector.itemId)) {
      throw new InvalidMemoryOperationError("Narrative deletion requires an itemId");
    }
  } else if (selector.action === "reset_scope") {
    if (selector.itemId !== undefined) {
      throw new InvalidMemoryOperationError("A narrative scope reset cannot include itemId");
    }
    if (selector.scope === undefined) {
      throw new InvalidMemoryOperationError("Narrative scope reset requires a scope");
    }
  } else {
    throw new InvalidMemoryOperationError(`Unsupported narrative lifecycle action '${String(selector.action)}'`);
  }

  if (selector.scope === "entity" && selector.scopeId !== undefined) {
    throw new InvalidMemoryOperationError("Entity-scoped narrative selectors cannot include scopeId");
  }
  if ((selector.scope === "application" || selector.scope === "task") && !nonEmpty(selector.scopeId)) {
    throw new InvalidMemoryOperationError(`${selector.scope} narrative selectors require scopeId`);
  }
  if (selector.scopeId !== undefined && selector.scope === undefined) {
    throw new InvalidMemoryOperationError("scopeId requires an explicit narrative scope");
  }
  if (selector.scope === "application" && !["work", "life", "coding", "custom"].includes(selector.scopeId!)) {
    throw new InvalidMemoryOperationError(`Unsupported application scopeId '${String(selector.scopeId)}'`);
  }
  if (selector.facet !== undefined && !isFacet(selector.facet)) {
    throw new InvalidMemoryOperationError(`Unsupported narrative facet '${String(selector.facet)}'`);
  }
}

/**
 * Resolve C-D lifecycle intent against one narrative space.  This is a pure
 * read: it never changes status, removes objects, or follows successors.
 * Only candidate/published records are actionable; stale/revoked/deleted
 * records remain available for history and therefore are not re-written.
 */
export function selectNarrativeLifecycleTargets(
  state: NarrativeState,
  selector: NarrativeLifecycleSelector,
  now: number,
): NarrativeLifecycleTarget[] {
  assertNarrativeLifecycleSelector(selector);
  if (!Number.isFinite(now)) {
    throw new InvalidMemoryOperationError("Narrative lifecycle selection requires a finite timestamp");
  }
  return state.items
    .filter((item) => item.status === "candidate" || item.status === "published")
    .filter((item) => selector.itemId === undefined || item.id === selector.itemId)
    .filter((item) => selector.scope === undefined || item.scope === selector.scope)
    .filter((item) => selector.scopeId === undefined || item.scopeId === selector.scopeId)
    .filter((item) => selector.facet === undefined || item.facet === selector.facet)
    .map((item) => ({
      ...narrativeMutationBaseline(item),
      facet: item.facet,
      scope: item.scope,
      ...(item.scopeId === undefined ? {} : { scopeId: item.scopeId }),
      status: item.status,
      effectiveState: narrativeItemEffectiveState(item, now, state.tasks),
    }));
}

function nonEmpty(value: string | undefined): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function isFacet(value: MemoryFacet): boolean {
  return [
    "long_term_preference",
    "stage_state",
    "task_domain",
    "transfer_preference",
    "negative_constraint",
  ].includes(value);
}
