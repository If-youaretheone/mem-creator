import { hashContent } from "./memory-tape.js";
import type {
  AbstractionLevel,
  InvocationContext,
  InvocationMemoryRead,
  MemoryReadEntry,
  MemoryReadObjectKind,
  MemoryReadReason,
  MemoryReadRef,
  MemoryReadState,
  MemoryReadWithheld,
  MemoryUnit,
  PromptFrame,
} from "./types.js";

export function createMemoryReadRef(
  kind: MemoryReadObjectKind,
  id: string,
  spaceId: string,
  content: string,
  level?: AbstractionLevel,
): MemoryReadRef {
  return {
    kind,
    id,
    spaceId,
    contentHash: hashContent(content),
    ...(level === undefined ? {} : { level }),
  };
}

export function createUnitMemoryReadRef(unit: MemoryUnit, spaceId: string): MemoryReadRef {
  return {
    kind: unit.level === "raw" ? "raw" : "memory",
    id: unit.id,
    spaceId,
    contentHash: unit.contentHash,
    level: unit.level,
  };
}

export function createMemoryReadEntry(
  ref: MemoryReadRef,
  reason: MemoryReadReason,
  required = false,
  frameIds: readonly string[] = [],
): MemoryReadEntry {
  return {
    ref: { ...ref },
    reasons: [reason],
    frameIds: unique(frameIds),
    required,
  };
}

export function mergeMemoryReadEntries(
  entries: readonly MemoryReadEntry[],
): MemoryReadEntry[] {
  const merged = new Map<string, MemoryReadEntry>();
  for (const entry of entries) {
    const key = memoryReadRefKey(entry.ref);
    const existing = merged.get(key);
    if (existing === undefined) {
      merged.set(key, cloneMemoryReadEntry(entry));
      continue;
    }
    existing.reasons = uniqueTyped([...existing.reasons, ...entry.reasons]);
    existing.frameIds = unique([...existing.frameIds, ...entry.frameIds]);
    existing.required ||= entry.required;
  }
  return [...merged.values()].sort(compareMemoryReadEntries);
}

export function finalizeMemoryReadState(
  base: MemoryReadState | undefined,
  candidateFrames: readonly PromptFrame[],
  selectedFrames: readonly PromptFrame[],
  fallback: Pick<MemoryReadState, "spaceId" | "protocolId" | "protocolVersion" | "hostVisibleSourceIds">,
): MemoryReadState {
  const candidateEntries = entriesFromFrames(candidateFrames, "current_projection");
  const selectedEntries = entriesFromFrames(selectedFrames, "current_projection");
  const state = base ?? {
    ...fallback,
    eligible: [],
    candidates: [],
    selected: [],
    withheld: [],
    depth: "profile" as const,
    completeness: {
      candidateCatalog: "complete" as const,
      rawEvidence: "not_requested" as const,
      requiredContent: "complete" as const,
    },
  };
  const eligible = mergeMemoryReadEntries([...state.eligible, ...candidateEntries]);
  const candidates = mergeMemoryReadEntries([...state.candidates, ...candidateEntries]);
  const selectedKeys = new Set(selectedEntries.map((entry) => memoryReadRefKey(entry.ref)));
  const selected = mergeMemoryReadEntries(selectedEntries.map((entry) => {
    const candidate = candidates.find((value) => memoryReadRefKey(value.ref) === memoryReadRefKey(entry.ref));
    return candidate === undefined
      ? entry
      : {
          ...candidate,
          frameIds: unique([...candidate.frameIds, ...entry.frameIds]),
        };
  }));
  const retainedWithheld = state.withheld.filter((value) => value.reason !== "capacity");
  const capacityWithheld = candidates
    .filter((entry) => entry.frameIds.length > 0 && !selectedKeys.has(memoryReadRefKey(entry.ref)))
    .map((entry): MemoryReadWithheld => ({ entry: cloneMemoryReadEntry(entry), reason: "capacity" }));
  const requiredCapacityMiss = capacityWithheld.some((value) => value.entry.required);
  return {
    spaceId: state.spaceId,
    protocolId: state.protocolId,
    protocolVersion: state.protocolVersion,
    hostVisibleSourceIds: unique(state.hostVisibleSourceIds),
    eligible,
    candidates,
    selected,
    withheld: mergeWithheld([...retainedWithheld, ...capacityWithheld]),
    depth: memoryReadDepth(selected),
    completeness: {
      ...state.completeness,
      requiredContent: requiredCapacityMiss ? "partial" : "complete",
    },
  };
}

export function createInvocationMemoryRead(
  state: MemoryReadState,
  context: InvocationContext,
  disclosedFrameIds: readonly string[],
): InvocationMemoryRead {
  const disclosed = disclosedEntries(state.selected, disclosedFrameIds);
  return {
    ...cloneMemoryReadState(state),
    invocationId: context.invocationId,
    actorId: context.actorId,
    actorKind: context.actorKind,
    ...(context.taskId === undefined ? {} : { taskId: context.taskId }),
    disclosed,
  };
}

export function updateInvocationMemoryReadDisclosure(
  state: InvocationMemoryRead,
  disclosedFrameIds: readonly string[],
): InvocationMemoryRead {
  return {
    ...cloneMemoryReadState(state),
    invocationId: state.invocationId,
    actorId: state.actorId,
    actorKind: state.actorKind,
    ...(state.taskId === undefined ? {} : { taskId: state.taskId }),
    disclosed: disclosedEntries(state.selected, disclosedFrameIds),
  };
}

export function cloneMemoryReadState(state: MemoryReadState): MemoryReadState {
  return {
    spaceId: state.spaceId,
    protocolId: state.protocolId,
    protocolVersion: state.protocolVersion,
    hostVisibleSourceIds: [...state.hostVisibleSourceIds],
    eligible: state.eligible.map(cloneMemoryReadEntry),
    candidates: state.candidates.map(cloneMemoryReadEntry),
    selected: state.selected.map(cloneMemoryReadEntry),
    withheld: state.withheld.map((value) => ({
      entry: cloneMemoryReadEntry(value.entry),
      reason: value.reason,
    })),
    depth: state.depth,
    completeness: { ...state.completeness },
  };
}

export function memoryReadRefKey(ref: MemoryReadRef): string {
  return `${ref.spaceId}\0${ref.kind}\0${ref.id}`;
}

function entriesFromFrames(
  frames: readonly PromptFrame[],
  reason: MemoryReadReason,
): MemoryReadEntry[] {
  return mergeMemoryReadEntries(frames.flatMap((frame) =>
    (frame.readRefs ?? []).map((ref) => createMemoryReadEntry(
      ref,
      frame.readReason ?? reason,
      frame.priority === "critical",
      [frame.id],
    ))
  ));
}

function disclosedEntries(
  selected: readonly MemoryReadEntry[],
  disclosedFrameIds: readonly string[],
): MemoryReadEntry[] {
  const frameIds = new Set(disclosedFrameIds);
  return mergeMemoryReadEntries(selected.flatMap((entry) => {
    const matchingFrames = entry.frameIds.filter((frameId) => frameIds.has(frameId));
    return matchingFrames.length === 0
      ? []
      : [{ ...cloneMemoryReadEntry(entry), frameIds: matchingFrames }];
  }));
}

function memoryReadDepth(entries: readonly MemoryReadEntry[]): MemoryReadState["depth"] {
  if (entries.some((entry) => entry.ref.kind === "raw")) return "raw";
  if (entries.some((entry) =>
    entry.ref.kind === "task" ||
    entry.ref.kind === "event" ||
    entry.ref.kind === "checkpoint" ||
    entry.ref.kind === "transition" ||
    entry.ref.kind === "assessment" ||
    entry.ref.kind === "probe" ||
    entry.ref.kind === "choice"
  )) return "story_index";
  return "profile";
}

function cloneMemoryReadEntry(entry: MemoryReadEntry): MemoryReadEntry {
  return {
    ref: { ...entry.ref },
    reasons: [...entry.reasons],
    frameIds: [...entry.frameIds],
    required: entry.required,
  };
}

function mergeWithheld(values: readonly MemoryReadWithheld[]): MemoryReadWithheld[] {
  const merged = new Map<string, MemoryReadWithheld>();
  for (const value of values) {
    const key = `${memoryReadRefKey(value.entry.ref)}\0${value.reason}`;
    const existing = merged.get(key);
    if (existing === undefined) {
      merged.set(key, { entry: cloneMemoryReadEntry(value.entry), reason: value.reason });
    } else {
      existing.entry = mergeMemoryReadEntries([existing.entry, value.entry])[0] ?? existing.entry;
    }
  }
  return [...merged.values()].sort((left, right) =>
    compareMemoryReadEntries(left.entry, right.entry) || left.reason.localeCompare(right.reason)
  );
}

function compareMemoryReadEntries(left: MemoryReadEntry, right: MemoryReadEntry): number {
  return memoryReadRefKey(left.ref).localeCompare(memoryReadRefKey(right.ref));
}

function unique(values: readonly string[]): string[] {
  return [...new Set(values)];
}

function uniqueTyped<T extends string>(values: readonly T[]): T[] {
  return [...new Set(values)];
}
