import type {
  MemoryUnit,
  Observation,
  TurnContext,
} from "../src/core/types.js";
import { hashContent, estimateTokens } from "../src/core/memory-tape.js";
import type {
  MemoryProtocol,
  ProtocolDecision,
  ProtocolTurnInput,
} from "../src/protocol/MemoryProtocol.js";

export function makeContext(overrides: Partial<TurnContext> = {}): TurnContext {
  return {
    entityId: "user-1",
    sessionId: "session-1",
    turnId: "turn-1",
    application: "coding",
    purpose: "dialogue",
    now: 1_700_000_000_000,
    ...overrides,
  };
}

export function makeObservation(overrides: Partial<Observation> = {}): Observation {
  const context = overrides.context ?? makeContext();
  return {
    id: "observation-1",
    role: "user",
    kind: "message",
    content: "请记住使用 TypeScript",
    timestamp: context.now,
    context,
    ...overrides,
  };
}

export function makeUnit(overrides: Partial<MemoryUnit> = {}): MemoryUnit {
  const content = overrides.content ?? "TypeScript project memory";
  return {
    id: "mu_test_1",
    entityId: "user-1",
    application: "coding",
    scope: "entity",
    content,
    tokenCount: estimateTokens(content),
    contentHash: hashContent(content),
    level: "phenomenon",
    sourceIds: ["observation-1"],
    confidence: 1,
    status: "active",
    createdAt: 1_700_000_000_000,
    updatedAt: 1_700_000_000_000,
    ...overrides,
  };
}

export async function understandCurrentSignal(
  protocol: MemoryProtocol,
  input: ProtocolTurnInput,
): Promise<ProtocolDecision> {
  const result = await protocol.understand({ kind: "current_signal", ...input });
  if (result.kind !== "current_signal") throw new Error("Expected current_signal cognition result");
  return result.decision;
}
