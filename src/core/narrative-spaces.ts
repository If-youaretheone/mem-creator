import { InvalidMemoryOperationError } from "./errors.js";
import { createEmptyNarrative } from "./narrative.js";
import type {
  MemoryDocument,
  MemoryPatch,
  MemoryMode,
  NarrativeSpace,
  NarrativeState,
} from "./types.js";

export const DEFAULT_NARRATIVE_SPACE_ID = "plain";
export const DEFAULT_NARRATIVE_PROTOCOL_ID = "plain";
export const DEFAULT_NARRATIVE_PROTOCOL_VERSION = "1";

export function createNarrativeSpace(
  entityId: string,
  options: {
    id?: string;
    protocolId?: string;
    protocolVersion?: string;
    mode?: MemoryMode;
    status?: NarrativeSpace["status"];
    state?: NarrativeState;
    now?: number;
  } = {},
): NarrativeSpace {
  return {
    id: options.id ?? DEFAULT_NARRATIVE_SPACE_ID,
    protocolId: options.protocolId ?? DEFAULT_NARRATIVE_PROTOCOL_ID,
    protocolVersion: options.protocolVersion ?? DEFAULT_NARRATIVE_PROTOCOL_VERSION,
    mode: options.mode ?? "narrative",
    status: options.status ?? "active",
    state: options.state ?? createEmptyNarrative(entityId, options.now),
  };
}

export function getNarrativeSpace(
  document: MemoryDocument,
  spaceId = document.defaultNarrativeSpaceId,
): NarrativeSpace {
  const space = document.narrativeSpaces.find((candidate) => candidate.id === spaceId);
  if (space === undefined) {
    throw new InvalidMemoryOperationError(`Narrative space '${spaceId}' was not found`);
  }
  return space;
}

/** Provision a protocol-owned space exactly once for a new entity. */
export function ensureNarrativeSpace(
  document: MemoryDocument,
  spaceId: string,
  options: {
    protocolId?: string;
    protocolVersion?: string;
    mode?: MemoryMode;
    now?: number;
  } = {},
): { space: NarrativeSpace; created: boolean } {
  const existing = document.narrativeSpaces.find((space) => space.id === spaceId);
  if (existing !== undefined) return { space: existing, created: false };
  const space = createNarrativeSpace(document.entityId, {
    id: spaceId,
    protocolId: options.protocolId ?? spaceId,
    protocolVersion: options.protocolVersion ?? "1",
    mode: options.mode ?? "narrative",
    now: options.now,
  });
  document.narrativeSpaces.push(space);
  return { space, created: true };
}

export function attachDefaultNarrativeView<T extends Omit<MemoryDocument, "narrative">>(
  document: T,
): T & MemoryDocument {
  Object.defineProperty(document, "narrative", {
    configurable: true,
    enumerable: false,
    get: () => getNarrativeState(document as unknown as MemoryDocument),
  });
  return document as T & MemoryDocument;
}

export function cloneMemoryDocument(document: MemoryDocument): MemoryDocument {
  return attachDefaultNarrativeView(
    structuredClone(document) as Omit<MemoryDocument, "narrative">,
  );
}

/** A space-local compatibility view for helpers that still read document.narrative. */
export function projectNarrativeSpace(
  document: MemoryDocument,
  spaceId?: string,
): MemoryDocument {
  const projected = cloneMemoryDocument(document);
  projected.defaultNarrativeSpaceId = resolveNarrativeSpaceId(document, spaceId);
  return projected;
}

export function getNarrativeState(
  document: MemoryDocument,
  spaceId = document.defaultNarrativeSpaceId,
): NarrativeState {
  return getNarrativeSpace(document, spaceId).state;
}

export function getNarrativeStates(
  document: MemoryDocument,
): Array<{ space: NarrativeSpace; state: NarrativeState }> {
  return document.narrativeSpaces.map((space) => ({ space, state: space.state }));
}

export function resolveNarrativeSpaceId(
  document: MemoryDocument,
  requested?: string,
): string {
  return getNarrativeSpace(document, requested ?? document.defaultNarrativeSpaceId).id;
}

export function narrativeMaterializationEnabled(
  document: MemoryDocument,
  spaceId?: string,
): boolean {
  const space = getNarrativeSpace(document, spaceId ?? document.defaultNarrativeSpaceId);
  return space.status === "active" && space.mode === "narrative";
}

export function setNarrativeSpaceMode(
  document: MemoryDocument,
  spaceId: string,
  mode: MemoryMode,
): NarrativeSpace {
  const space = getNarrativeSpace(document, spaceId);
  space.mode = mode;
  return space;
}

export function bindNarrativePatches<T extends MemoryPatch>(
  patches: readonly T[],
  spaceId: string,
): T[] {
  return patches.map((patch): T => {
    if (patch.op === "add_unit" && patch.unit.level !== "raw") {
      return {
        ...patch,
        unit: {
          ...patch.unit,
          metadata: { ...patch.unit.metadata, narrativeSpaceId: spaceId },
        },
      } as T;
    }
    return (isNarrativePatch(patch) ? { ...patch, spaceId } : patch) as T;
  });
}

export function isNarrativePatch(
  patch: MemoryPatch,
): patch is Exclude<MemoryPatch,
  | { op: "add_unit" }
  | { op: "update_unit" }
  | { op: "delete_unit" }
  | { op: "save_turn" }
  | { op: "append_audit" }
> {
  return [
    "upsert_narrative",
    "decide_candidate",
    "replace_narrative",
    "remove_narrative",
    "upsert_task",
    "upsert_segment",
    "upsert_checkpoint",
    "publish_checkpoint",
    "unpublish_checkpoint",
    "remove_checkpoint",
    "upsert_event",
    "remove_event",
    "upsert_transition",
    "upsert_assessment",
    "upsert_probe",
    "upsert_choice",
    "upsert_task_relation",
    "set_focus",
  ].includes(patch.op);
}
