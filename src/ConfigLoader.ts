import { readFileSync } from "node:fs";
import path from "node:path";

import { parse as parseToml } from "smol-toml";
import { z } from "zod";

import { OpenAICompatibleLlmClient } from "./llm/LLMClient.js";
import type {
  LlmCallPolicy,
  LlmCallPurpose,
  LlmPurposePolicies,
} from "./llm/types.js";
import type { MemoryMode } from "./core/types.js";

const callPolicySchema = z.object({
  model: z.string().optional(),
  temperature: z.number().optional(),
  max_output_tokens: z.union([z.number().int().positive(), z.literal("auto")]).optional(),
  timeout_ms: z.number().int().positive().optional(),
  response_mode: z.enum(["json", "text"]).optional(),
  thinking: z.object({
    enable: z.boolean(),
    budget: z.number().int().positive().optional(),
  }).optional(),
}).passthrough();

const rawConfigSchema = z.object({
  LLM: z.object({
    api_key: z.string().optional(),
    OPENAI_API_KEY: z.string().optional(),
    base_url: z.string().optional(),
    proxy: z.string().url().optional(),
    connection_host: z.string().regex(/^(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?\.)*[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?$/u).optional(),
    model: z.object({ queue: z.array(z.string()).optional() }).optional(),
  }).optional(),
  "LLM.model": z.object({ queue: z.array(z.string()).optional() }).optional(),
  temperature: z.object({ default: z.number().optional() }).optional(),
  thinking: z.object({ enable: z.boolean().optional(), budget: z.number().int().positive().optional() }).optional(),
  llm_policies: z.record(z.string(), callPolicySchema).optional(),
  memory: z.object({
    mode: z.enum(["profile", "narrative"]).optional(),
    protocol: z.enum(["plain", "ddp"]).optional(),
    entity_id: z.string().optional(),
    root: z.string().optional(),
    unit_max_tokens: z.number().int().positive().optional(),
    processed_event_limit: z.number().int().positive().optional(),
    timezone: z.string().trim().min(1).optional(),
  }).optional(),
  prompt: z.object({ max_memory_tokens: z.number().int().positive().optional() }).optional(),
  opencode: z.object({ enabled: z.boolean().optional() }).optional(),
}).passthrough();

export interface MemModuleConfig {
  entityId: string;
  timezone: string;
  memoryRoot: string;
  unitMaxTokens: number;
  processedEventLimit: number;
  memoryMode: MemoryMode;
  memoryProtocol: "plain" | "ddp";
  llm: {
    endpoint: string;
    apiKey?: string;
    proxy?: string;
    connectionHost?: string;
    policies: LlmPurposePolicies;
  };
  prompt: { maxMemoryTokens: number };
  opencode: { enabled: boolean };
}

export interface LoadConfigOptions {
  configPath?: string;
  cwd?: string;
  env?: NodeJS.ProcessEnv;
  purposePolicies?: Partial<Record<LlmCallPurpose, LlmCallPolicy>>;
}

export function loadConfig(options: LoadConfigOptions | string = {}): MemModuleConfig {
  const normalized = typeof options === "string" ? { configPath: options } : options;
  const cwd = path.resolve(normalized.cwd ?? process.cwd());
  const configPath = path.resolve(cwd, normalized.configPath ?? "config.toml");
  const env = normalized.env ?? process.env;
  const raw = rawConfigSchema.parse(parseToml(readFileSync(configPath, "utf8")));
  const apiKey = env.MEM_MODULE_LLM_API_KEY
    ?? env.OPENAI_API_KEY
    ?? raw.LLM?.api_key
    ?? raw.LLM?.OPENAI_API_KEY;
  const defaultModel = env.MEM_MODULE_LLM_MODEL
    ?? raw.LLM?.model?.queue?.[0]
    ?? raw["LLM.model"]?.queue?.[0]
    ?? "deepseek-chat";
  const defaultPolicy: LlmCallPolicy = {
    responseMode: "json",
    ...(raw.temperature?.default === undefined
      ? {}
      : { temperature: raw.temperature.default }),
    ...(raw.thinking?.enable === undefined
      ? {}
      : {
          thinking: {
            enabled: raw.thinking.enable,
            ...(raw.thinking.budget === undefined ? {} : { budgetTokens: raw.thinking.budget }),
          },
        }),
  };
  const configuredPurposePolicies = Object.fromEntries(
    Object.entries(raw.llm_policies ?? {}).map(([purpose, policy]) => [
      purpose,
      policyFromConfig(policy),
    ]),
  ) as Partial<Record<LlmCallPurpose, LlmCallPolicy>>;
  return {
    entityId: env.MEM_MODULE_ENTITY_ID ?? raw.memory?.entity_id ?? "local-user",
    timezone: env.MEM_MODULE_TIMEZONE
      ?? raw.memory?.timezone
      ?? Intl.DateTimeFormat().resolvedOptions().timeZone
      ?? "UTC",
    memoryRoot: path.resolve(cwd, raw.memory?.root ?? path.join("data", "memory-v1")),
    unitMaxTokens: raw.memory?.unit_max_tokens ?? 500,
    processedEventLimit: raw.memory?.processed_event_limit ?? 1_000,
    memoryMode: parseMemoryMode(env.MEM_MODULE_MEMORY_MODE ?? raw.memory?.mode),
    memoryProtocol: parseMemoryProtocol(env.MEM_MODULE_PROTOCOL ?? raw.memory?.protocol),
    llm: {
      endpoint: env.MEM_MODULE_LLM_BASE_URL
        ?? raw.LLM?.base_url
        ?? "https://api.deepseek.com",
      ...(apiKey === undefined ? {} : { apiKey }),
      ...(raw.LLM?.proxy === undefined ? {} : { proxy: raw.LLM.proxy }),
      ...(raw.LLM?.connection_host === undefined ? {} : { connectionHost: raw.LLM.connection_host }),
      policies: {
        defaultModel,
        default: defaultPolicy,
        purposes: mergePurposePolicies(configuredPurposePolicies, normalized.purposePolicies),
      },
    },
    prompt: { maxMemoryTokens: raw.prompt?.max_memory_tokens ?? 2_000 },
    opencode: { enabled: raw.opencode?.enabled ?? true },
  };
}

function parseMemoryMode(value: string | undefined): MemoryMode {
  if (value === undefined) return "narrative";
  if (value === "profile" || value === "narrative") return value;
  throw new Error(`Invalid memory mode '${value}'; expected 'profile' or 'narrative'`);
}

function parseMemoryProtocol(value: string | undefined): "plain" | "ddp" {
  if (value === undefined) return "plain";
  if (value === "plain" || value === "ddp") return value;
  throw new Error(`Invalid memory protocol '${value}'; expected 'plain' or 'ddp'`);
}

function policyFromConfig(policy: z.infer<typeof callPolicySchema>): LlmCallPolicy {
  return {
    ...(policy.model === undefined ? {} : { model: policy.model }),
    ...(policy.temperature === undefined ? {} : { temperature: policy.temperature }),
    ...(policy.max_output_tokens === undefined
      ? {}
      : { maxOutputTokens: policy.max_output_tokens }),
    ...(policy.timeout_ms === undefined ? {} : { timeoutMs: policy.timeout_ms }),
    ...(policy.response_mode === undefined ? {} : { responseMode: policy.response_mode }),
    ...(policy.thinking === undefined
      ? {}
      : {
          thinking: {
            enabled: policy.thinking.enable,
            ...(policy.thinking.budget === undefined
              ? {}
              : { budgetTokens: policy.thinking.budget }),
          },
        }),
  };
}

function mergePurposePolicies(
  configured: Partial<Record<LlmCallPurpose, LlmCallPolicy>>,
  overrides: Partial<Record<LlmCallPurpose, LlmCallPolicy>> | undefined,
): Partial<Record<LlmCallPurpose, LlmCallPolicy>> {
  const result = { ...configured };
  if (overrides === undefined) return result;
  for (const [purpose, policy] of Object.entries(overrides) as Array<
    [LlmCallPurpose, LlmCallPolicy]
  >) {
    result[purpose] = { ...result[purpose], ...policy };
  }
  return result;
}

export function createLLMClient(config: MemModuleConfig): OpenAICompatibleLlmClient {
  if (config.llm.apiKey === undefined || config.llm.apiKey.trim().length === 0) {
    throw new Error("Memory LLM API key is not configured");
  }
  return new OpenAICompatibleLlmClient({
    apiKey: config.llm.apiKey,
    baseURL: config.llm.endpoint,
    ...(config.llm.proxy === undefined ? {} : { proxy: config.llm.proxy }),
    ...(config.llm.connectionHost === undefined ? {} : { connectionHost: config.llm.connectionHost }),
  });
}
