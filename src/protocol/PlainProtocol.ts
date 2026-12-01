import { hashContent, estimateTokens } from "../core/memory-tape.js";
import type {
  MemoryFacet,
  MemoryScope,
  MemoryUnit,
  Observation,
  Probe,
} from "../core/types.js";
import type {
  MemoryProtocol,
  ProtocolDecision,
  ProtocolTurnInput,
} from "./MemoryProtocol.js";

export interface PlainProtocolOptions {
  temporaryMemoryTtlMs?: number;
}

interface ExplicitMemory {
  content: string;
  facet: MemoryFacet;
  scope: MemoryScope;
  scopeId?: string;
  expiresAt?: number;
  signal: string;
}

/** Stage 0's local deterministic fallback. It is not the Stage 2 plain@1 content driver. */
export function createPlainFallbackProtocol(options: PlainProtocolOptions = {}): MemoryProtocol {
  return {
    id: "plain",
    stableInstruction: "Respect explicit user memory, correction, and deletion instructions.",
    async understand(input) {
      if (input.kind === "closed_segment") {
        return { kind: "closed_segment", result: { patches: [] } };
      }
      return {
        kind: "current_signal",
        decision: decideBeforeTurn(input, options),
      };
    },
    async groundComparison() {
      return { patches: [] };
    },
    async compress() {
      return { patches: [], compressionHint: "none" };
    },
  };
}

/** @deprecated Use createPlainFallbackProtocol when configuring fallback behavior. */
export function createPlainProtocol(options: PlainProtocolOptions = {}): MemoryProtocol {
  return createPlainFallbackProtocol(options);
}

export function detectExplicitSignal(
  observation: Observation,
  options: PlainProtocolOptions = {},
): ExplicitMemory | undefined {
  const text = observation.content.trim();
  const negative = matchPayload(text, ["以后不要", "以后别", "别再", "不要再", "一律不要"]);
  if (negative !== undefined) {
    return {
      content: `不要${negative.payload}`,
      facet: "negative_constraint",
      scope: "entity",
      signal: negative.signal,
    };
  }

  const temporary = matchPayload(text, ["仅这次", "只在这次", "这次", "暂时", "先这样", "先用"]);
  if (temporary !== undefined) {
    const taskId = observation.context.taskId;
    const expiresAt = options.temporaryMemoryTtlMs === undefined
      ? undefined
      : observation.context.now + options.temporaryMemoryTtlMs;
    return {
      content: temporary.payload,
      facet: "stage_state",
      scope: taskId === undefined ? "session" : "task",
      scopeId: taskId ?? observation.context.sessionId,
      ...(expiresAt === undefined ? {} : { expiresAt }),
      signal: temporary.signal,
    };
  }

  const preference = matchPayload(text, ["请记住", "记住", "以后都", "默认", "一律"]);
  if (preference !== undefined) {
    return {
      content: preference.payload,
      facet: "long_term_preference",
      scope: "entity",
      signal: preference.signal,
    };
  }
  return undefined;
}

function decideBeforeTurn(
  input: ProtocolTurnInput,
  options: PlainProtocolOptions,
): ProtocolDecision {
  const text = input.observation.content.trim();
  const correction = text.match(/^(?:请)?(?:修正|更正)(?:记忆)?\s*(mu_[a-f0-9]+)\s*(?:为|成|：|:)\s*(.+)$/iu);
  if (correction !== null) {
    const unitId = correction[1];
    const content = correction[2]?.trim();
    if (unitId !== undefined && content !== undefined && content.length > 0) {
      const sourceIds = input.document.units
        .filter((unit) => unit.sourceIds.includes(input.observation.id))
        .map((unit) => unit.id);
      return {
        commands: [{
          op: "correct",
          unitId,
          content,
          sourceIds: sourceIds.length === 0 ? [input.observation.id] : sourceIds,
          context: input.observation.context,
        }],
      };
    }
  }

  const turnDeletion = text.match(/^(?:请)?(?:删除|忘记)(?:第)?\s*([\p{L}\p{N}_-]+)\s*(?:轮|回合)(?:对话|记忆)?$/u);
  if (turnDeletion?.[1] !== undefined) {
    return { commands: [{ op: "forget", selector: { turnId: turnDeletion[1] } }] };
  }
  const unitDeletion = text.match(/^(?:请)?(?:删除|忘记)(?:记忆)?\s*(mu_[a-f0-9]+)$/iu);
  if (unitDeletion?.[1] !== undefined) {
    return { commands: [{ op: "forget", selector: { ids: [unitDeletion[1]] } }] };
  }
  if (/^(?:请)?(?:删除|忘记)/u.test(text)) {
    return {
      probes: [ambiguousDeletionProbe(input.observation)],
      warnings: ["Deletion was not applied because its target was ambiguous."],
    };
  }

  const query = text.match(/^(?:查找|搜索|查询|回忆)(?:一下)?(?:记忆)?\s*(?:：|:)?\s*(.+)$/u);
  if (query?.[1] !== undefined && query[1].trim().length > 0) {
    return {
      retrievalQueries: [contextualQuery(input.observation, query[1].trim())],
    };
  }

  const explicitMemory = detectExplicitSignal(input.observation, options);
  if (explicitMemory === undefined) return {};
  const sourceIds = input.document.units
    .filter((unit) => unit.sourceIds.includes(input.observation.id))
    .map((unit) => unit.id);
  const unit = createExplicitUnit(input.observation, explicitMemory, sourceIds);
  return { patches: [{ op: "add_unit", unit }] };
}

function createExplicitUnit(
  observation: Observation,
  memory: ExplicitMemory,
  sourceIds: string[],
): MemoryUnit {
  const contentHash = hashContent(memory.content);
  return {
    id: `mu_${hashContent(`${observation.id}\0plain\0${memory.facet}\0${memory.content}`).slice(0, 24)}`,
    entityId: observation.context.entityId,
    application: observation.context.application,
    scope: memory.scope,
    ...(memory.scopeId === undefined ? {} : { scopeId: memory.scopeId }),
    sessionId: observation.context.sessionId,
    turnId: observation.context.turnId,
    ...(observation.context.taskId === undefined ? {} : { taskId: observation.context.taskId }),
    content: memory.content,
    tokenCount: estimateTokens(memory.content),
    contentHash,
    level: "phenomenon",
    facet: memory.facet,
    sourceIds: sourceIds.length === 0 ? [observation.id] : sourceIds,
    confidence: 1,
    status: "active",
    createdAt: observation.timestamp,
    updatedAt: observation.timestamp,
    ...(memory.expiresAt === undefined ? {} : { expiresAt: memory.expiresAt }),
    metadata: {
      confirmed: true,
      explicit: true,
      signal: memory.signal,
      requestedScope: memory.scope,
    },
  };
}

function contextualQuery(observation: Observation, text: string) {
  return {
    text,
    application: observation.context.application,
    sessionId: observation.context.sessionId,
    ...(observation.context.taskId === undefined ? {} : { taskId: observation.context.taskId }),
    now: observation.context.now,
    limit: 10,
  };
}

function ambiguousDeletionProbe(observation: Observation): Probe {
  return {
    id: `probe_${hashContent(`${observation.id}\0ambiguous-delete`).slice(0, 20)}`,
    question: "你想删除哪一轮或哪一条记忆？给我对应的轮次 ID 或记忆 ID 就可以。",
    reason: "The deletion target is ambiguous.",
    confidence: 1,
  };
}

function matchPayload(
  text: string,
  signals: readonly string[],
): { signal: string; payload: string } | undefined {
  for (const signal of signals) {
    const index = text.indexOf(signal);
    if (index === -1) continue;
    const payload = text
      .slice(index + signal.length)
      .replace(/^[\s，,：:。.!！]+/u, "")
      .trim();
    if (payload.length > 0) return { signal, payload };
  }
  return undefined;
}
