import { hashContent } from "../core/memory-tape.js";
import type { MemoryCommand, MemoryDocument, MemoryPatch, OperationEffectHistoryV2, TurnPreparationRecord } from "../core/types.js";
import { memoryCommandKey, protocolEffectKey, protocolWriteAddresses } from "./protocol-effects.js";

type Entry = { kind: OperationEffectHistoryV2["objectKind"]; id: string; spaceId?: string; value: Record<string, unknown> };
const hash = (value: unknown) => hashContent(JSON.stringify(value ?? null));
const key = (entry: Entry) => JSON.stringify([entry.kind, entry.spaceId, entry.id]);

/** Transaction-local projections; never persisted as executable effects. */
export function effectHistoryBaseline(document: MemoryDocument): Map<string, Entry> {
  const entries: Entry[] = [];
  for (const space of document.narrativeSpaces) {
    for (const [collection, kind] of [["items", "item"], ["tasks", "task"], ["segments", "segment"],
      ["events", "event"], ["checkpoints", "checkpoint"]] as const) {
      for (const value of space.state[collection]) {
        // Existing role snapshots own content history. Do not copy those bodies.
        const projected = kind === "item" ? { id: value.id, revision: (value as { revision?: number }).revision,
          sourceIds: value.sourceIds, status: value.status,
          transitionIds: space.state.transitions.filter((entry) => entry.profileItemId === value.id).map((entry) => entry.id) } : value;
        entries.push({ kind, id: value.id, spaceId: space.id, value: structuredClone(projected) as unknown as Record<string, unknown> });
      }
    }
  }
  for (const unit of document.units.filter((entry) => entry.level !== "raw")) entries.push({ kind: "unit", id: unit.id,
    value: structuredClone(unit) as unknown as Record<string, unknown> });
  for (const session of document.sessions) entries.push({ kind: "focus", id: session.sessionId,
    value: structuredClone({ focus: session.focus, currentTaskId: session.currentTaskId,
      activeSegmentId: session.activeSegmentId, epochId: session.epochId }) });
  return new Map(entries.map((entry) => [key(entry), entry]));
}

/** Only changed fields, with explicit absence. No opcodes and no inverse replay. */
export function committedEffectHistory(before: ReturnType<typeof effectHistoryBaseline>, document: MemoryDocument,
  owner: TurnPreparationRecord, effects: readonly { entryId: string; effectKeys: string[] }[],
  patches: readonly MemoryPatch[], commands: readonly MemoryCommand[] = []): OperationEffectHistoryV2[] {
  const owners = new Map(effects.flatMap((effect) => effect.effectKeys.map((effectKey) => [effectKey, effect.entryId] as const)));
  const writes = new Map<string, { effectKey: string; entryId: string }>();
  const add = (effectKey: string, addresses: string[]) => {
    const entryId = owners.get(effectKey);
    if (entryId !== undefined) for (const address of addresses) writes.set(address, { effectKey, entryId });
  };
  for (const patch of patches) {
    const effectKey = protocolEffectKey(patch);
    add(effectKey, protocolWriteAddresses(patch, owner.spaceId));
    // A transition is recorded inside the profile Item's transitionIds; the
    // history baseline intentionally does not duplicate transition objects.
    if (patch.op === "upsert_transition") add(effectKey, [JSON.stringify(["items", patch.spaceId ?? owner.spaceId, patch.transition.profileItemId])]);
  }
  for (const command of commands) {
    const ids = command.op === "correct" ? [command.unitId, ...command.replacementId === undefined ? [] : [command.replacementId]] : command.selector.ids ?? [];
    add(memoryCommandKey(command), ids.map((id) => JSON.stringify(["units", id])));
  }
  const after = effectHistoryBaseline(document);
  return [...new Set([...before.keys(), ...after.keys()])].flatMap((id) => {
    const a = before.get(id), b = after.get(id), entry = (b ?? a)!;
    if (hash(a?.value) === hash(b?.value)) return [];
    const delta = (value: Entry | undefined, other: Entry | undefined): Record<string, unknown> => ({ exists: value !== undefined,
      fields: Object.fromEntries([...new Set([...Object.keys(value?.value ?? {}), ...Object.keys(other?.value ?? {})])]
        .filter((field) => Object.hasOwn(value?.value ?? {}, field) !== Object.hasOwn(other?.value ?? {}, field) ||
          hash(value?.value[field]) !== hash(other?.value[field]))
        .map((field) => [field, { present: value !== undefined && Object.hasOwn(value.value, field),
          ...(value?.value[field] === undefined ? {} : { value: value.value[field] }) }])),
    });
    const collection = { item: "items", task: "tasks", segment: "segments", event: "events", checkpoint: "checkpoints", unit: "units", focus: "focus" }[entry.kind];
    const owned = writes.get(JSON.stringify(entry.kind === "unit" ? [collection, entry.id] :
      [collection, entry.spaceId ?? owner.spaceId, entry.id]));
    return [{ objectKind: entry.kind, objectId: entry.id, ...(entry.spaceId === undefined ? {} : { spaceId: entry.spaceId }),
      attribution: { requestId: owner.userMessageId, entryId: owned?.entryId ?? "commit_projection",
        effectKey: owned?.effectKey ?? JSON.stringify(["commit_projection", entry.spaceId ?? "default", entry.kind, entry.id]),
        protocolId: owner.protocolId, protocolVersion: owner.protocolVersion },
      beforeHash: hash(a?.value), afterHash: hash(b?.value), before: delta(a, b), after: delta(b, a) }];
  });
}
