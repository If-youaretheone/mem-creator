import type {
  JsonCompletionRequest,
  LlmCallPurpose,
  LlmClient,
  LlmResult,
  LlmUsage,
  ResolvedLlmCallPolicy,
} from "../src/llm/types.js";

interface QueuedResponse {
  value?: unknown;
  fromRequest?: (request: JsonCompletionRequest<unknown>) => unknown;
  error?: Error;
  usage: LlmUsage;
  model: string;
  durationMs: number;
}

export interface RecordedLlmRequest {
  signal?: AbortSignal;
  purpose: LlmCallPurpose;
  messages: JsonCompletionRequest<unknown>["messages"];
  policy: ResolvedLlmCallPolicy;
}

const EMPTY_USAGE: LlmUsage = {
  inputTokens: 0,
  outputTokens: 0,
  totalTokens: 0,
  cacheReadTokens: 0,
};

export class FakeLlmClient implements LlmClient {
  private readonly queue: QueuedResponse[] = [];
  private readonly recorded: RecordedLlmRequest[] = [];

  enqueue(
    value: unknown,
    options: {
      usage?: LlmUsage;
      model?: string;
      durationMs?: number;
    } = {},
  ): void {
    this.queue.push({
      value,
      usage: options.usage ?? EMPTY_USAGE,
      model: options.model ?? "fake-memory-model",
      durationMs: options.durationMs ?? 1,
    });
  }

  enqueueError(error: Error): void {
    this.queue.push({
      error,
      usage: EMPTY_USAGE,
      model: "fake-memory-model",
      durationMs: 1,
    });
  }

  /** Explicitly return the disclosed ID for this declared source request.
   * Ordinary enqueue remains literal, including missing/forged-ID fixtures. */
  enqueueFormation(originPath: string, value: unknown, options: Parameters<FakeLlmClient["enqueue"]>[1] = {}): void {
    this.enqueue(value, options);
    this.queue[this.queue.length - 1]!.fromRequest = (request) => {
      if (request.purpose !== "role_formation") throw new Error("Expected role_formation");
      const message = request.messages.find((m) => m.content.startsWith("FORMATION_INPUT_V1\n"));
      const input = JSON.parse(message!.content.slice("FORMATION_INPUT_V1\n".length));
      const matches = input.requests.filter((r: { originPaths: string[] }) => r.originPaths.includes(originPath));
      if (matches.length !== 1) throw new Error(`Fixture request not disclosed: ${originPath}`);
      const formed = structuredClone(value) as { proposals?: Record<string, unknown>[]; blockingClarifications?: Record<string, unknown>[] };
      for (const entry of [...formed.proposals ?? [], ...formed.blockingClarifications ?? []]) {
        if (entry.requestEntryId === undefined) entry.requestEntryId = matches[0].requestEntryId;
      }
      return formed;
    };
  }

  requests(): readonly RecordedLlmRequest[] {
    return [...this.recorded];
  }

  async completeJson<T>(request: JsonCompletionRequest<T>): Promise<LlmResult<T>> {
    this.recorded.push({
      signal: request.signal,
      purpose: request.purpose,
      messages: request.messages,
      policy: request.policy,
    });
    const response = this.queue.shift();
    if (response === undefined) throw new Error("FakeLlmClient response queue is empty");
    if (response.error !== undefined) throw response.error;
    const raw = response.fromRequest?.(request as JsonCompletionRequest<unknown>) ?? response.value;
    const value = request.parse(raw);
    return {
      value,
      rawText: JSON.stringify(raw),
      model: response.model,
      usage: response.usage,
      durationMs: response.durationMs,
    };
  }
}

export function noOpUnderstanding() {
  return {
    schemaVersion: 2 as const,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    task: { relation: "uncertain" as const, confidence: 0 },
    promptNotes: [],
  };
}

export function noOpSegmentUnderstanding() {
  return {
    schemaVersion: 3 as const,
    memories: [],
    checkpoint: {
      status: "suspended" as const,
      summary: "No durable segment outcome was identified.",
      coveredEventIds: [],
      anchors: [],
    },
    compressionHint: "none" as const,
  };
}
