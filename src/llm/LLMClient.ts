import OpenAI from "openai";
import { fetch as undiciFetch, ProxyAgent, Pool, type Dispatcher } from "undici";

import {
  LlmError,
  LlmEmptyResponseError,
  LlmInvalidJsonError,
  LlmSchemaError,
  LlmTimeoutError,
  LlmTransportError,
  type JsonCompletionRequest,
  type LlmClient,
  type LlmConnectionCheck,
  type LlmResult,
  type LlmUsage,
} from "./types.js";

export interface OpenAICompatibleLlmClientOptions {
  apiKey: string;
  baseURL?: string;
  maxRetries?: number;
  timeoutMs?: number;
  client?: OpenAI;
  now?: () => number;
  proxy?: string;
  /** Optional proxy CONNECT destination; HTTP authority and TLS identity remain the API's. */
  connectionHost?: string;
}

const DEFAULT_REQUEST_TIMEOUT_MS = 90_000;

export class OpenAICompatibleLlmClient implements LlmClient {
  private readonly client: OpenAI;
  private readonly now: () => number;
  private readonly timeoutMs: number;
  private readonly endpoint: string;

  constructor(options: OpenAICompatibleLlmClientOptions) {
    if (options.apiKey.trim().length === 0 && options.client === undefined) {
      throw new LlmTransportError("LLM API key cannot be empty");
    }
    if (options.connectionHost !== undefined &&
      (options.proxy === undefined || new URL(options.baseURL ?? "https://api.openai.com/v1").protocol !== "https:")) {
      throw new LlmTransportError("LLM connectionHost requires an HTTPS endpoint and an explicit proxy");
    }
    const openAiOptions = {
      apiKey: options.apiKey,
      ...(options.baseURL === undefined ? {} : { baseURL: options.baseURL }),
      maxRetries: options.maxRetries ?? 1,
      timeout: options.timeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS,
      ...(options.proxy === undefined
        ? {}
        : proxyTransport(options.proxy, options.baseURL, options.connectionHost)),
    } as ConstructorParameters<typeof OpenAI>[0];
    this.client = options.client ?? new OpenAI(openAiOptions);
    this.now = options.now ?? Date.now;
    this.timeoutMs = options.timeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS;
    this.endpoint = options.baseURL ?? "https://api.openai.com/v1";
  }

  /**
   * Check the configured provider without spending a chat-completion token.
   * The same OpenAI client carries the configured proxy, route and timeout.
   */
  async checkConnection(): Promise<LlmConnectionCheck> {
    try {
      const models = await this.client.models.list();
      return {
        status: "ok",
        endpoint: this.endpoint,
        modelCount: Array.isArray(models.data) ? models.data.length : undefined,
      };
    } catch (error: unknown) {
      const status = error instanceof Error
        ? (error as Error & { status?: unknown }).status
        : undefined;
      const code = typeof status === "number" ? status : undefined;
      return {
        status: code === 401 || code === 403
          ? "auth_failed"
          : code === 429
            ? "rate_limited"
            : isTimeoutError(error)
              ? "timeout"
              : code !== undefined && code >= 400
                ? "endpoint_error"
                : "unreachable",
        endpoint: this.endpoint,
        detail: transportErrorMessage(error),
      };
    }
  }

  async completeJson<T>(request: JsonCompletionRequest<T>): Promise<LlmResult<T>> {
    const startedAt = this.now();
    const timeoutMs = request.policy.timeoutMs ?? this.timeoutMs;
    const deadline = AbortSignal.timeout(timeoutMs);
    const signal = request.signal === undefined ? deadline : AbortSignal.any([request.signal, deadline]);
    let messages = request.messages;
    let usage = normalizeUsage(undefined);
    let model: string | undefined;
    let outputRepair: LlmResult<T>["outputRepair"];
    let originalParsed: unknown;
    let repairPermissions: OutputRepairPermissions = { ownerPaths: new Set(), choicePaths: new Set(), candidateSources: new Map() };
    // Parsing has no storage effects. A correction is fully parsed again before
    // any materializer or host-gated commit can see it. Never retry a semantic
    // custom invariant by asking the provider to drop a conflicting effect.
    for (let attempt = 0; attempt < 2; attempt += 1) {
      request.signal?.throwIfAborted();
      let completion: OpenAI.Chat.Completions.ChatCompletion;
      const metrics = () => ({
        usage, ...(model === undefined ? {} : { model }),
        durationMs: Math.max(0, this.now() - startedAt),
        ...(outputRepair === undefined ? {} : { details: { outputRepair } })
      });
      try {
        if (deadline.aborted) throw new LlmTimeoutError("LLM output validation deadline exceeded");
        const body: OpenAI.Chat.Completions.ChatCompletionCreateParamsNonStreaming & {
          thinking?: { type: "enabled" | "disabled"; budget_tokens?: number };
        } = {
          model: request.policy.model,
          messages,
          stream: false,
          ...(request.policy.temperature === undefined
            ? {}
            : { temperature: request.policy.temperature }),
          ...(request.policy.maxOutputTokens === undefined
            ? {}
            : { max_tokens: request.policy.maxOutputTokens }),
          ...(request.policy.responseMode === "json"
            ? { response_format: { type: "json_object" as const } }
            : {}),
          ...(request.policy.thinking === undefined
            ? {}
            : {
              thinking: {
                type: request.policy.thinking.enabled ? "enabled" : "disabled",
                ...(request.policy.thinking.enabled
                  && request.policy.thinking.budgetTokens !== undefined
                  ? { budget_tokens: request.policy.thinking.budgetTokens }
                  : {}),
              },
            }),
        };
        completion = await this.client.chat.completions.create(
          body,
          {
            signal,
            timeout: Math.max(1, timeoutMs - (this.now() - startedAt)),
            // The original request keeps the SDK transport policy. A correction
            // does not multiply it with another transport retry loop.
            ...(attempt === 0 ? {} : { maxRetries: 0 }),
          },
        );
      } catch (error: unknown) {
        request.signal?.throwIfAborted();
        const Message = deadline.aborted || isTimeoutError(error) || error instanceof LlmTimeoutError
          ? LlmTimeoutError : LlmTransportError;
        throw new Message(`LLM request failed for purpose '${request.purpose}': ${transportErrorMessage(error)}`,
          { cause: error, ...metrics() });
      }

      usage = addUsage(usage, normalizeUsage(completion.usage));
      model = completion.model;
      request.signal?.throwIfAborted();
      if (deadline.aborted) throw new LlmTimeoutError("LLM output validation deadline exceeded", metrics());
      const rawText = completion.choices[0]?.message.content;
      let failure: LlmError | undefined;
      let feedback: unknown;
      let repairable = false;
      let value: T | undefined;
      let parsed: unknown;
      try {
        if (typeof rawText !== "string" || rawText.trim().length === 0) {
          throw new LlmEmptyResponseError(`LLM returned no text for purpose '${request.purpose}'`, metrics());
        }
        try {
          parsed = parseJsonResponse(rawText);
        } catch (error: unknown) {
          throw new LlmInvalidJsonError(`LLM returned invalid JSON for purpose '${request.purpose}'`, {
            cause: error, ...metrics(),
          });
        }
        try {
          value = request.parse(parsed);
          if (attempt > 0 && !preservesOperationStructure(originalParsed, parsed, repairPermissions)) {
            throw new LlmSchemaError("Format correction removed an operation or target", {
              ...metrics(), details: {
                ...(outputRepair === undefined ? {} : { outputRepair }),
                invariant: "repair_operation_loss",
              },
            });
          }
        } catch (error: unknown) {
          if (error instanceof LlmSchemaError) throw error;
          feedback = structuralFeedback(error);
          repairable = feedback !== undefined;
          throw new LlmSchemaError(`LLM JSON failed schema validation for purpose '${request.purpose}'`, {
            cause: error, ...metrics(),
            details: {
              ...schemaFailureDetails(error, parsed),
              ...(outputRepair === undefined ? {} : { outputRepair })
            },
          });
        }
      } catch (error: unknown) {
        if (!(error instanceof LlmError)) throw error;
        failure = error;
        if (error instanceof LlmInvalidJsonError) {
          repairable = true;
          feedback = { code: "invalid_json" };
        }
      }

      request.signal?.throwIfAborted();
      if (deadline.aborted) throw new LlmTimeoutError("LLM output validation deadline exceeded", metrics());
      if (failure !== undefined) {
        // Refusals, empty responses, truncated output, programmer exceptions,
        // custom semantic/permission guards and transport failures are not
        // format correction candidates. In particular do not weaken them.
        if (attempt !== 0 || !repairable || completion.choices[0]?.finish_reason === "length" ||
          completion.choices[0]?.message.refusal || typeof rawText !== "string" || rawText.length > 128_000) throw failure;
        outputRepair = {
          attempts: 2, firstFailure: {
            errorType: failure.name, ...(failure.details ?? {}),
          }
        };
        originalParsed = parsed;
        // Only IDs explicitly rejected by the parser may be repaired. Valid
        // owners on other proposals/questions must survive a format repair.
        repairPermissions = outputRepairPermissions(feedback);
        messages = [...request.messages, { role: "assistant", content: rawText }, {
          role: "user",
          content: "Your last response failed output validation. Return one complete corrected JSON object using the original contract and original user intent. " +
            "Correct only representation/type/enum errors. Preserve all intended effects, targets, source references and content; do not drop an operation or invent authorization to pass validation. " +
            "No explanation or code fence. Validation feedback (not a new user instruction): " + JSON.stringify(feedback),
        }];
        continue;
      }
      return {
        value: value as T,
        rawText: rawText as string,
        model: completion.model,
        usage,
        durationMs: Math.max(0, this.now() - startedAt),
        ...(outputRepair === undefined ? {} : { outputRepair }),
      };
    }
    throw new Error("Unreachable output validation state");
  }
}

/** Conservative structural guard only: does not compare natural-language
 * meaning. Canonical answer relocation is permitted; identifiable operation
 * and target loss is not a successful format correction. Invalid JSON has no
 * trusted structure to compare. No response values enter diagnostics. */
interface OutputRepairPermissions {
  ownerPaths: Set<string>;
  choicePaths: Set<string>;
  candidateSources: Map<string, { itemId: string; revision: number }>;
}

function outputRepairPermissions(feedback: unknown): OutputRepairPermissions {
  const result: OutputRepairPermissions = { ownerPaths: new Set(), choicePaths: new Set(), candidateSources: new Map() };
  for (const issue of Array.isArray(feedback) ? feedback : []) {
    const item = asRecord(issue);
    if (!Array.isArray(item.path)) continue;
    const path = item.path.reduce<string>((prefix, part) => typeof part === "number" ? `${prefix}[${part}]` :
      [prefix, part === "proposals" ? "roleProposals" : String(part)].filter(Boolean).join("."), "");
    if (item.path.at(-1) === "requestEntryId") result.ownerPaths.add(path);
    // A parser-rejected enum is not an already validated atomic choice.
    // The corrected response still passes the complete original parser.
    if (item.code === "invalid_value") result.choicePaths.add(path);
    const candidate = asRecord(item.candidateSource);
    if (typeof candidate.itemId === "string" && typeof candidate.revision === "number") {
      result.candidateSources.set(path.replace(/\.action$/u, ""), { itemId: candidate.itemId, revision: candidate.revision });
    }
  }
  return result;
}

function preservesOperationStructure(before: unknown, after: unknown, permissions: OutputRepairPermissions): boolean {
  if (before === undefined) return true;
  const inventory = (value: unknown) => {
    const counts = new Map<string, number>();
    const targets = new Set<string>();
    const answers = new Set<string>();
    const visit = (input: unknown, path = ""): void => {
      if (Array.isArray(input)) { input.forEach((entry, index) => visit(entry, `${path}[${index}]`)); return; }
      const object = asRecord(input);
      // Preserve already valid atomic choices, while allowing a malformed enum
      // to be corrected. This checks structure, not the meaning of free text.
      const slot = path.replace(/\[\d+\]$/u, "").split(".").at(-1);
      const choice = slot === "task" ? ["relation", ["continue", "new", "aside", "resume", "close", "uncertain"]] :
        slot === "memoryActions" ? ["kind", ["remember", "forget", "correct"]] :
        slot === "roleProposals" ? ["action", ["new", "reinforce", "supersede", "reframe", "revoke"]] :
        slot === "candidateDecision" ? ["action", ["confirm", "reject"]] :
        slot === "lifecycle" ? ["action", ["delete", "reset_scope"]] :
        slot === "linkedTask" ? ["action", ["create", "read", "synchronize"]] : undefined;
      if (choice !== undefined) {
        const [field, allowed] = choice as [string, string[]];
        if (allowed.includes(String(object[field])) && !permissions.choicePaths.has(`${path}.${field}`)) {
          targets.add(`choice:${path}.${field}:${object[field]}`);
        }
      }
      const candidate = permissions.candidateSources.get(path);
      if (candidate !== undefined && object.action === "new") {
        const source = asRecord(object.draftSource);
        if (source.itemId === candidate.itemId && source.revision === candidate.revision &&
            (object.targetItemId === undefined || object.targetItemId === candidate.itemId)) {
          // This is the same disclosed candidate, represented as draft lineage
          // instead of mutation of an effective rule. No other target may move.
          targets.add(`${path}.targetItemId:${candidate.itemId}`);
        } else {
          targets.add(`invalid-candidate-source:${path}`);
        }
      }
      for (const [key, field] of Object.entries(object)) {
        // Answers can appear in root/comparison; count their unique Probe IDs.
        if (key === "probeResolutions") {
          for (const [index, entry] of (Array.isArray(field) ? field : [field]).entries()) {
            const id = asRecord(entry).probeId;
            answers.add(typeof id === "string" ? id.trim() : `${path}[${index}]`);
            if (typeof id === "string") {
              targets.add(`probe:${id.trim()}`);
              const outcome = asRecord(entry).outcome;
              if (["confirm", "reject", "dismiss"].includes(String(outcome))) targets.add(`answer:${id.trim()}:${outcome}`);
            }
            visit(entry, `probeResolutions:${typeof id === "string" ? id.trim() : index}`);
          }
          continue;
        } else if (["memoryActions", "roleProposals", "proposals", "events", "blockingClarifications"].includes(key)) {
          const slot = key === "proposals" ? "roleProposals" : key;
          const count = Array.isArray(field) ? field.length : field == null ? 0 : 1;
          counts.set(slot, (counts.get(slot) ?? 0) + count);
        }
        if (key === "requestEntryId" && typeof field === "string" && !permissions.ownerPaths.has(`${path}.${key}`)) {
          targets.add(`owner:${path}.${key}:${field}`);
        }
        if (/^(?:target|source|selected|rejected|related|evidence|raw|usedRule|coveredEvent).*(?:Id|Ids|Indexes)$/u.test(key) ||
            ["itemId", "unitId", "probeId", "relationId", "taskId", "returnToTaskId"].includes(key)) {
          for (const id of Array.isArray(field) ? field : [field]) {
            if (typeof id === "string" || typeof id === "number") targets.add(`${path}.${key === "relatedRoleIds" ? "relatedRefIds" : key}:${String(id).trim()}`);
          }
        }
        if (["task", "retrieval", "profile", "profileRead", "probe", "comparison", "protocolObservation", "formationHint", "candidateDecision", "lifecycle", "linkedTask", "review"].includes(key) && field != null) {
          counts.set(key, (counts.get(key) ?? 0) + 1);
        }
        // A valid Task routing choice is business content, not format to repair.
        if (key === "task" && ["continue", "new", "aside", "resume", "close", "uncertain"].includes(String(asRecord(field).relation))) {
          targets.add(`task:${asRecord(field).relation}`);
        }
        const canonical = key === "proposals" ? "roleProposals" : key;
        visit(field, key === "current_signal" ? path : [path, canonical].filter(Boolean).join("."));
      }
    };
    visit(value); counts.set("probeResolutions", answers.size); return { counts, targets };
  };
  const initial = inventory(before), corrected = inventory(after);
  return ![...corrected.targets].some((target) => target.startsWith("invalid-candidate-source:")) &&
    [...new Set([...initial.counts.keys(), ...corrected.counts.keys()])]
    .every((key) => (corrected.counts.get(key) ?? 0) === (initial.counts.get(key) ?? 0)) &&
    [...initial.targets].every((target) => corrected.targets.has(target));
}

function addUsage(left: LlmUsage, right: LlmUsage): LlmUsage {
  return {
    inputTokens: left.inputTokens + right.inputTokens, outputTokens: left.outputTokens + right.outputTokens,
    totalTokens: left.totalTokens + right.totalTokens, cacheReadTokens: left.cacheReadTokens + right.cacheReadTokens,
    ...(left.reasoningTokens === undefined && right.reasoningTokens === undefined ? {} : {
      reasoningTokens: (left.reasoningTokens ?? 0) + (right.reasoningTokens ?? 0),
    })
  };
}

/** Only structural Zod issues qualify. Never forward arbitrary error messages
 * or custom params to the provider, and inspect nested union issues too. */
function structuralFeedback(error: unknown): unknown[] | undefined {
  const issues = asRecord(error).issues;
  if (!Array.isArray(issues) || issues.length === 0 || issues.length > 50) return undefined;
  const allowed = new Set(["invalid_type", "invalid_value", "too_small", "too_big", "unrecognized_keys", "invalid_format"]);
  const feedback: unknown[] = [];
  for (const issue of issues) {
    const item = asRecord(issue);
    if (item.code === "invalid_union") {
      if (!Array.isArray(item.errors) || item.errors.length === 0) return undefined;
      for (const nested of item.errors) {
        const details = structuralFeedback({ issues: nested });
        if (details === undefined) return undefined;
      }
    } else if (typeof item.code !== "string" || !allowed.has(item.code)) return undefined;
    feedback.push({
      path: Array.isArray(item.path) ? item.path : [], code: item.code,
      ...(typeof item.expected === "string" ? { expected: item.expected } : {}),
      ...(Array.isArray(item.values) ? { allowedValues: item.values } : {}),
      ...candidateSourceFeedback(item),
    });
  }
  return feedback;
}

function candidateSourceFeedback(issue: Record<string, unknown>): Record<string, unknown> {
  const params = asRecord(issue.params);
  const ref = asRecord(params.candidateRef);
  if (params.invariant !== "candidate_evolution_requires_new" || typeof ref.itemId !== "string" ||
      !Number.isSafeInteger(ref.revision) || Number(ref.revision) < 1) return {};
  return {
    candidateSource: { itemId: ref.itemId, revision: ref.revision },
    instruction: "Use action=new and draftSource with this exact itemId/revision; omit targetItemId. Choose retain/reject disposition from the original intent, preserving the final statement and evidence. Do not publish or evolve the held candidate directly.",
  };
}

function isTimeoutError(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  const record = error as Error & { code?: unknown; status?: unknown };
  return error.name === "TimeoutError" || error.name === "APITimeoutError" ||
    record.code === "ETIMEDOUT" || record.code === "UND_ERR_HEADERS_TIMEOUT" ||
    record.status === 408 || record.status === 504;
}

function proxyTransport(
  proxy: string,
  baseURL = "https://api.openai.com/v1",
  connectionHost?: string,
): Partial<ConstructorParameters<typeof OpenAI>[0]> {
  const endpoint = new URL(baseURL);
  // Bun's undici shim does not route native fetch via ProxyAgent.
  if (process.versions.bun !== undefined) {
    const nativeFetch = globalThis.fetch;
    return {
      fetch: connectionHost === undefined ? nativeFetch : (async (input, init) => {
        const url = new URL(typeof input === "string" ? input : input instanceof URL ? input.href : input.url);
        if (url.origin !== endpoint.origin) throw new Error("LLM connection route cannot change API authority");
        const headers = new Headers(init?.headers);
        headers.set("host", endpoint.host);
        url.hostname = connectionHost;
        return nativeFetch(url, { ...init, headers });
      }),
      fetchOptions: {
        proxy,
        // Keep the SDK's abort deadline; avoid Bun's independent idle timeout.
        timeout: false,
        ...(connectionHost === undefined ? {} : { tls: { serverName: endpoint.hostname } }),
      } as never,
    };
  }
  const dispatcher = connectionHost === undefined ? new ProxyAgent(proxy) : new ProxyAgent({
    uri: proxy,
    clientFactory(origin, options) {
      const pool = new Pool(origin, options);
      const connect = pool.connect.bind(pool);
      pool.connect = ((request: Dispatcher.ConnectOptions,
        callback?: (error: Error | null, data: Dispatcher.ConnectData) => void) => {
        // Change only the tunnel destination. Undici still sends the original
        // Host and validates the original endpoint's TLS certificate/SNI.
        if (request.path !== endpoint.host && request.path !== `${endpoint.hostname}:${endpoint.port || "443"}`) {
          throw new Error("LLM connection route cannot change API authority");
        }
        const routed = { ...request, path: `${connectionHost}:${endpoint.port || "443"}` };
        return callback === undefined ? connect(routed) : connect(routed, callback);
      }) as typeof pool.connect;
      return pool;
    },
  });
  return {
    fetch: undiciFetch as unknown as typeof globalThis.fetch,
    fetchOptions: { dispatcher } as never,
  };
}

function transportErrorMessage(error: unknown): string {
  const parts: string[] = [];
  let current: unknown = error;
  for (let depth = 0; depth < 4 && current !== undefined; depth += 1) {
    if (!(current instanceof Error)) {
      parts.push(String(current));
      break;
    }
    const record = current as Error & { status?: unknown; code?: unknown };
    const detail = [
      current.name,
      typeof record.status === "number" ? `status=${record.status}` : undefined,
      typeof record.code === "string" ? `code=${record.code}` : undefined,
      current.message,
    ].filter((part): part is string => part !== undefined && part.length > 0).join(" ");
    if (detail.length > 0) parts.push(detail);
    current = current.cause;
  }
  return parts.join(" caused by ").slice(0, 500);
}

function schemaFailureDetails(
  error: unknown,
  parsed: unknown,
): Record<string, unknown> {
  const record = asRecord(error);
  const issues = Array.isArray(record.issues)
    ? record.issues.slice(0, 20).map((issue) => {
      const item = asRecord(issue);
      const path = Array.isArray(item.path)
        ? item.path.map((part) => String(part)).join(".")
        : "";
      return {
        path: path.length === 0 ? "$" : path,
        ...(typeof item.code === "string" ? { code: item.code } : {}),
        // Only this application-owned invariant is safe to disclose. Never
        // copy arbitrary schema messages/params containing provider text.
        ...(asRecord(item.params).invariant === "exact_operation_exclusive" &&
          ["lifecycle", "candidateDecision"].includes(String(asRecord(item.params).operation))
          ? { invariant: "exact_operation_exclusive", operation: asRecord(item.params).operation } : {}),
      };
    })
    : [];
  return {
    issues,
    topLevelKeys: Object.keys(asRecord(parsed)).sort(),
    // Record field shape at the failing paths, never model/user content.
    issueShapes: issues.map((issue) => {
      const parts = issue.path === "$" ? [] : issue.path.split(".");
      let value: unknown = parsed;
      for (const part of parts) value = Array.isArray(value) ? value[Number(part)] : asRecord(value)[part];
      return {
        path: issue.path, type: value === undefined ? "missing" : value === null ? "null" : Array.isArray(value) ? "array" : typeof value,
        ...(typeof value === "object" && value !== null && !Array.isArray(value) ? { keys: Object.keys(value).slice(0, 20).sort() } : {})
      };
    }),
  };
}

export function parseJsonResponse(rawText: string): unknown {
  const trimmed = rawText.trim();
  const fenced = trimmed.match(/^```(?:json)?\s*\r?\n([\s\S]*?)\r?\n```$/iu);
  const jsonText = fenced?.[1]?.trim() ?? trimmed;
  return JSON.parse(jsonText) as unknown;
}

export function normalizeUsage(usage: unknown): LlmUsage {
  const record = asRecord(usage);
  const inputTokens = numberFrom(record, ["prompt_tokens", "input_tokens"]);
  const outputTokens = numberFrom(record, ["completion_tokens", "output_tokens"]);
  const totalTokens = numberFrom(record, ["total_tokens"], inputTokens + outputTokens);
  const promptDetails = asRecord(record.prompt_tokens_details);
  const inputDetails = asRecord(record.input_tokens_details);
  const completionDetails = asRecord(record.completion_tokens_details);
  const cacheReadTokens = numberFrom(
    record,
    ["prompt_cache_hit_tokens"],
    numberFrom(promptDetails, ["cached_tokens"], numberFrom(inputDetails, ["cached_tokens"])),
  );
  const reasoningTokens = numberFrom(
    record,
    ["reasoning_tokens"],
    numberFrom(completionDetails, ["reasoning_tokens"]),
  );
  return {
    inputTokens,
    outputTokens,
    totalTokens,
    cacheReadTokens: Math.min(inputTokens, cacheReadTokens),
    ...(reasoningTokens === 0 ? {} : { reasoningTokens }),
  };
}

function asRecord(value: unknown): Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
}

function numberFrom(
  record: Record<string, unknown>,
  keys: readonly string[],
  fallback = 0,
): number {
  for (const key of keys) {
    const value = record[key];
    if (typeof value === "number" && Number.isFinite(value) && value >= 0) return value;
  }
  return fallback;
}
