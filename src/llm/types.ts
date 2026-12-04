export type LlmCallPurpose =
  | "turn_understanding"
  | "turn_reflection"
  | "signal_understanding"
  | "role_formation"
  | "segment_understanding"
  | "narrative_assessment"
  | "memory_compression"
  | "narrative_synthesis"
  | "probe_generation";

export type LlmRole = "system" | "user" | "assistant";

export interface LlmMessage {
  role: LlmRole;
  content: string;
}

export interface LlmUsage {
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  cacheReadTokens: number;
  reasoningTokens?: number;
}

export interface LlmCallPolicy {
  model?: string;
  temperature?: number;
  maxOutputTokens?: number | "auto";
  timeoutMs?: number;
  responseMode?: "json" | "text";
  thinking?: { enabled: boolean; budgetTokens?: number };
}

export interface ResolvedLlmCallPolicy {
  model: string;
  temperature?: number;
  maxOutputTokens?: number;
  timeoutMs?: number;
  responseMode: "json" | "text";
  thinking?: { enabled: boolean; budgetTokens?: number };
}

export interface LlmPurposePolicies {
  defaultModel: string;
  default?: LlmCallPolicy;
  purposes?: Partial<Record<LlmCallPurpose, LlmCallPolicy>>;
}

export interface LlmBudgetInput {
  catalogItems?: number;
  taskCandidates?: number;
  transcriptMessages?: number;
  observations?: number;
  sourceTokens?: number;
  targetTokens?: number;
}

export interface JsonCompletionRequest<T> {
  purpose: LlmCallPurpose;
  messages: LlmMessage[];
  policy: ResolvedLlmCallPolicy;
  parse(value: unknown): T;
  signal?: AbortSignal;
}

export interface LlmResult<T> {
  value: T;
  rawText: string;
  model: string;
  usage: LlmUsage;
  durationMs: number;
  /** One bounded correction of malformed provider output, not an operation retry. */
  outputRepair?: { attempts: 2; firstFailure: Record<string, unknown> };
}

export interface LlmClient {
  completeJson<T>(request: JsonCompletionRequest<T>): Promise<LlmResult<T>>;
}

/** A low-cost provider reachability check. It never performs a chat completion. */
export type LlmConnectionStatus =
  | "ok"
  | "auth_failed"
  | "rate_limited"
  | "timeout"
  | "unreachable"
  | "endpoint_error";

export interface LlmConnectionCheck {
  status: LlmConnectionStatus;
  endpoint: string;
  modelCount?: number;
  detail?: string;
}

export class LlmError extends Error {
  readonly details: Record<string, unknown> | undefined;
  readonly usage: LlmUsage | undefined;
  readonly model: string | undefined;
  readonly durationMs: number | undefined;

  constructor(message: string, options?: ErrorOptions & {
    details?: Record<string, unknown>;
    usage?: LlmUsage;
    model?: string;
    durationMs?: number;
  }) {
    super(message, options);
    this.name = new.target.name;
    this.details = options?.details;
    this.usage = options?.usage;
    this.model = options?.model;
    this.durationMs = options?.durationMs;
  }
}

export class LlmTransportError extends LlmError {}
/** The provider did not answer before the configured request deadline. */
export class LlmTimeoutError extends LlmTransportError {}
export class LlmResponseError extends LlmError {}
export class LlmEmptyResponseError extends LlmResponseError {}
export class LlmInvalidJsonError extends LlmResponseError {}
export class LlmSchemaError extends LlmError {}

export function resolveLlmPolicy(
  policies: LlmPurposePolicies,
  purpose: LlmCallPurpose,
  budget: LlmBudgetInput = {},
): ResolvedLlmCallPolicy {
  const legacyPurpose = purpose === "signal_understanding"
    ? "turn_understanding"
    : purpose === "segment_understanding"
      ? "turn_reflection"
      : undefined;
  const merged = {
    ...policies.default,
    ...(legacyPurpose === undefined ? {} : policies.purposes?.[legacyPurpose]),
    ...policies.purposes?.[purpose],
  };
  const maxOutputTokens = merged.maxOutputTokens === "auto"
    ? estimateOutputBudget(purpose, budget)
    : merged.maxOutputTokens;
  // Turn understanding and formation are structured semantic classification, so
  // their defaults favor repeatability. Purpose-specific overrides remain available.
  const temperature = purpose === "role_formation"
    ? policies.purposes?.role_formation?.temperature ?? 0.1
    : purpose === "signal_understanding"
      ? policies.purposes?.signal_understanding?.temperature
        ?? policies.purposes?.turn_understanding?.temperature
        ?? 0.1
      : merged.temperature;
  return {
    model: merged.model ?? policies.defaultModel,
    ...(temperature === undefined ? {} : { temperature }),
    ...(maxOutputTokens === undefined ? {} : { maxOutputTokens }),
    ...(merged.timeoutMs === undefined ? {} : { timeoutMs: merged.timeoutMs }),
    responseMode: merged.responseMode ?? "json",
    ...(merged.thinking === undefined ? {} : { thinking: merged.thinking }),
  };
}

export function estimateOutputBudget(
  purpose: LlmCallPurpose,
  input: LlmBudgetInput,
): number | undefined {
  switch (purpose) {
    case "signal_understanding":
    case "turn_understanding":
      return 1_536
        + (input.catalogItems ?? 0) * 24
        + (input.taskCandidates ?? 0) * 64
        + (input.transcriptMessages ?? 0) * 24;
    case "role_formation":
      return 1_024 + (input.catalogItems ?? 0) * 32 + (input.observations ?? 0) * 64;
    case "segment_understanding":
    case "turn_reflection":
      return 2_048 + (input.observations ?? 0) * 128;
    case "narrative_assessment":
      return 1_024 + (input.catalogItems ?? 0) * 48 + (input.sourceTokens ?? 0) * 2;
    case "probe_generation":
      return 256;
    case "memory_compression":
      if (input.targetTokens !== undefined) return Math.max(256, input.targetTokens);
      if (input.sourceTokens !== undefined) return Math.max(256, Math.ceil(input.sourceTokens * 0.4));
      return undefined;
    case "narrative_synthesis":
      return input.targetTokens;
  }
}
