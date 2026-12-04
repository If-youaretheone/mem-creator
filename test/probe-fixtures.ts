import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeObservation, makeUnit } from "./helpers.js";

/** Real visible Probe/Assessment/Raw prerequisites, shared by compiler and LLM adapter tests. */
export function probeFixture(ids = ["p1", "p2"]) {
  const observation = makeObservation();
  const document = createEmptyMemoryDocument("user-1", observation.timestamp, { mode: "narrative" });
  document.units.push(makeUnit({ id: "raw-answer", level: "raw", sourceIds: [observation.id] }));
  for (const id of ids) {
    document.narrative.assessments.push({ id: `assessment-${id}`, kind: "ambiguity", status: "active", subject: "current_signal",
      spaceId: document.defaultNarrativeSpaceId, protocolId: "plain", protocolVersion: "1", comparedStateVersion: 1,
      turnId: observation.context.turnId, currentRefs: [], relatedRefs: [], witnesses: [], sourceIds: [], confidence: 1,
      dedupeKey: id, createdAt: observation.timestamp });
    document.narrative.probes.push({ id, kind: "narrative_ambiguity", status: "pending", delivery: "blocking",
      sessionId: observation.context.sessionId, assessmentId: `assessment-${id}`, question: "Which?", candidateRefs: [], sourceIds: [],
      confidence: 1, dedupeKey: id, createdAt: observation.timestamp, expiresAt: observation.timestamp + 60_000,
      deliveredTurnId: observation.context.turnId });
  }
  return { document, observation };
}

export const probeAnswer = (probeId: string) => ({ probeId, outcome: "confirm" as const, decision: "confirmed", sourceIndexes: [0], confidence: 1 });
