import { hashContent } from "../core/memory-tape.js";
import type { PromptFrame } from "../core/types.js";

export const CURRENT_TURN_FRAME_IDENTITIES = [
  "candidate-decision-result", "memory-operation-result", "memory-operation-trace",
  "current-rule-inventory",
] as const;

/** Old snapshots lack replay metadata; recognize module-generated IDs, not prose keywords. */
export function isCurrentTurnOnlyFrame(frame: PromptFrame): boolean {
  if (frame.replay === "current_turn") return true;
  if (frame.kind !== "task") return false;
  // Relation identities contain a dynamic ID. Reconstruct it from the module's
  // exact metadata line, then verify the deterministic ID; matching prose alone
  // must never suppress ordinary historical evidence.
  const relationId = /^Relation: (\S+) \([^\r\n]+\)$/mu.exec(frame.content)?.[1];
  const identities: string[] = [...CURRENT_TURN_FRAME_IDENTITIES];
  if (relationId !== undefined) identities.push(`task-relation:${relationId}`);
  return identities.some((identity) =>
    frame.id === `frame_${hashContent(`${frame.kind}\0${identity}\0${frame.contentHash}`).slice(0, 24)}`);
}
