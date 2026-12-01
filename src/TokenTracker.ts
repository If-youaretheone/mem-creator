import type { LlmCallPurpose, LlmUsage } from "./llm/types.js";
import type { ActorKind } from "./core/types.js";

export interface LlmUsageRecord {
  id: string;
  sessionId: string;
  turnId?: string;
  actorId?: string;
  actorKind?: ActorKind;
  purpose: LlmCallPurpose;
  model: string;
  usage: LlmUsage;
  durationMs: number;
  timestamp: number;
}

export interface PromptUsageRecord {
  id: string;
  sessionId: string;
  actorId?: string;
  actorKind?: ActorKind;
  turnId: string;
  estimatedTokens: number;
  stablePrefixHash: string;
  changeReason?: string;
  timestamp: number;
}

export interface TokenSummary {
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  cacheReadTokens: number;
  uncachedInputTokens: number;
  calls: number;
}

export class TokenTracker {
  private readonly llmRecords: LlmUsageRecord[] = [];
  private readonly promptRecords: PromptUsageRecord[] = [];

  constructor(
    private readonly defaultSessionId?: string,
    private readonly now: () => number = Date.now,
  ) {}

  recordLlm(
    input: Omit<LlmUsageRecord, "id" | "sessionId" | "timestamp"> & { sessionId?: string },
  ): void {
    this.llmRecords.push({
      ...input,
      id: `llm-${this.llmRecords.length + 1}`,
      sessionId: this.resolveSessionId(input.sessionId),
      timestamp: this.now(),
    });
  }

  recordPrompt(
    input: Omit<PromptUsageRecord, "id" | "sessionId" | "timestamp"> & { sessionId?: string },
  ): void {
    this.promptRecords.push({
      ...input,
      id: `prompt-${this.promptRecords.length + 1}`,
      sessionId: this.resolveSessionId(input.sessionId),
      timestamp: this.now(),
    });
  }

  summary(): TokenSummary {
    return this.llmRecords.reduce<TokenSummary>((summary, record) => {
      summary.inputTokens += record.usage.inputTokens;
      summary.outputTokens += record.usage.outputTokens;
      summary.totalTokens += record.usage.totalTokens;
      summary.cacheReadTokens += record.usage.cacheReadTokens;
      summary.uncachedInputTokens += Math.max(
        0,
        record.usage.inputTokens - record.usage.cacheReadTokens,
      );
      summary.calls += 1;
      return summary;
    }, {
      inputTokens: 0,
      outputTokens: 0,
      totalTokens: 0,
      cacheReadTokens: 0,
      uncachedInputTokens: 0,
      calls: 0,
    });
  }

  records(): { llm: readonly LlmUsageRecord[]; prompt: readonly PromptUsageRecord[] } {
    return { llm: [...this.llmRecords], prompt: [...this.promptRecords] };
  }

  reset(): void {
    this.llmRecords.length = 0;
    this.promptRecords.length = 0;
  }

  private resolveSessionId(sessionId?: string): string {
    const resolved = sessionId ?? this.defaultSessionId;
    if (resolved === undefined || resolved.trim().length === 0) {
      throw new Error("TokenTracker requires a sessionId for each record or a default sessionId");
    }
    return resolved;
  }
}
