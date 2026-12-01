import type { Event, Message, Part, UserMessage } from "@opencode-ai/sdk";

import { hashContent } from "../../core/memory-tape.js";
import type {
  ActorKind,
  Application,
  Observation,
  TurnContext,
  TurnPurpose,
} from "../../core/types.js";
import type { PreparedTurn, TurnOutput } from "../../prompt-flow/types.js";
import type { ProtocolTranscript } from "../../protocol/MemoryProtocol.js";

export interface OpencodeContextOptions {
  entityId: string;
  timezone?: string;
  application?: Application;
  purpose?: TurnPurpose;
  now?: () => number;
  actorKind?: ActorKind;
  parentSessionId?: string;
  narrativeSpaceId?: string;
  narrativeProtocolId?: string;
  narrativeProtocolVersion?: string;
}

export interface OpencodeMessageWithParts {
  info: Message;
  parts: Part[];
}

export function observationFromChatMessage(
  input: { sessionID: string; messageID?: string },
  output: { message: UserMessage; parts: Part[] },
  options: OpencodeContextOptions,
): Observation | undefined {
  const content = extractTextParts(output.parts);
  if (content.length === 0) return undefined;
  const messageId = input.messageID ?? output.message.id;
  const timestamp = output.message.time.created;
  return {
    id: `opencode-message-${messageId}`,
    role: "user",
    kind: "message",
    content,
    timestamp,
    context: contextFor(options, input.sessionID, messageId, timestamp, output.message.agent),
    metadata: {
      host: "opencode",
      hostMessageId: messageId,
      agent: output.message.agent,
      model: output.message.model,
    },
  };
}

export function observationFromToolResult(
  input: { tool: string; sessionID: string; callID: string; args: unknown },
  output: { title: string; output: string; metadata: unknown },
  context: TurnContext,
  now = Date.now(),
): Observation {
  return {
    id: `opencode-tool-${input.callID}-result`,
    role: "tool",
    kind: "tool_result",
    content: output.output,
    timestamp: now,
    context: { ...context, sessionId: input.sessionID, now },
    metadata: {
      host: "opencode",
      callId: input.callID,
      tool: input.tool,
      title: output.title,
      args: sanitizeHostValue(input.args),
      resultMetadata: sanitizeHostValue(output.metadata),
    },
  };
}

/**
 * OpenCode's question tool does not create a user message for the answer.
 * Promote its structured answer to a semantic input so the memory gateway can
 * resolve the clarification before the host continues the model invocation.
 */
export function observationFromQuestionAnswer(
  input: { tool: string; sessionID: string; callID: string },
  output: { output: string; metadata: unknown },
  context: TurnContext,
  now = Date.now(),
  candidateAction?: "confirm" | "reject",
  origin?: import("../../prompt-flow/types.js").ClarificationOrigin,
): Observation | undefined {
  if (input.tool !== "question") return undefined;
  const answers = extractQuestionAnswers(output.metadata);
  if (answers.length === 0) return undefined;
  const formation = (origin?.target as { kind?: string } | undefined)?.kind === "formation";
  const operations = (origin?.target as { kind?: string } | undefined)?.kind === "operations";
  const content = [
    "The user answered the previous clarification question.",
    ...(origin === undefined ? [] : [
      `Original request (${origin.requestId}): ${origin.request}`,
      `Original target and scope: ${JSON.stringify({ target: origin.target, taskId: origin.context.taskId,
        spaceId: origin.context.narrativeSpaceId, application: origin.context.application })}`,
      `Question: ${origin.question}`,
    ]),
    `Answer: ${answers.join("; ")}`,
    operations
      ? "Resolve only the pending entries in the bound operations target, referencing their entryIds. Already accepted siblings are compiled and transferred by the module; do not replay them from the quoted request. Keep unanswered entries pending. The current answer may explicitly add other independent operations. Do not create or switch a Task from quoted history."
      : formation
      ? "Continue only the original memory formation using this answer, in its original Task. The quoted request is history, not renewed authorization: cancellation means no formation; an unclear answer requires another question; a one-call exception is not a lasting rule. Do not create/switch a Task or repeat business actions."
      : candidateAction === undefined
      ? "Continue the prior memory review using this answer; do not create a new task."
      : `Continue the prior user request to ${candidateAction} an unconfirmed memory candidate using this answer. Cancellation or an unclear answer is not authorization. Do not create a task or change the opposite decision.`,
  ].join("\n");
  return {
    id: `opencode-question-${input.callID}-answer`,
    role: "user",
    kind: "message",
    content,
    timestamp: now,
    context: {
      ...context,
      sessionId: input.sessionID,
      turnId: `opencode-question-${input.callID}-answer`,
      purpose: formation || operations ? origin!.context.purpose : "review",
      now,
    },
    metadata: {
      host: "opencode",
      tool: input.tool,
      callId: input.callID,
      clarificationAnswer: true,
      answers,
      ...(origin === undefined ? {} : { clarificationOrigin: origin }),
    },
  };
}

function extractQuestionAnswers(metadata: unknown): string[] {
  if (typeof metadata !== "object" || metadata === null) return [];
  const raw = (metadata as { answers?: unknown }).answers;
  if (!Array.isArray(raw)) return [];
  return raw.flatMap((answer) => {
    if (typeof answer === "string") return [answer.trim()];
    if (Array.isArray(answer)) {
      return answer.filter((value): value is string => typeof value === "string")
        .map((value) => value.trim());
    }
    return [];
  }).filter((answer) => answer.length > 0);
}

export function observationsFromSessionMessages(
  messages: readonly OpencodeMessageWithParts[],
  prepared: PreparedTurn,
): Observation[] {
  const hostUserId = prepared.hostUserMessageId ?? prepared.userObservationId.replace(/^opencode-message-/u, "");
  const userIndex = messages.findIndex((message) => message.info.id === hostUserId);
  if (userIndex === -1) return [];
  const turnMessages = messages.slice(userIndex + 1);
  const nextUserIndex = turnMessages.findIndex((message) => message.info.role === "user");
  const boundedMessages = nextUserIndex === -1 ? turnMessages : turnMessages.slice(0, nextUserIndex);
  return boundedMessages.flatMap(({ info, parts }) => {
    if (info.role !== "assistant" || info.parentID !== hostUserId || info.sessionID !== prepared.context.sessionId) return [];
    const content = extractTextParts(parts);
    const assistantObservations: Observation[] = content.length === 0 ? [] : [{
      id: `opencode-assistant-${info.id}`,
      role: "assistant",
      kind: "message",
      content,
      timestamp: info.time.completed ?? info.time.created,
      context: {
        ...prepared.context,
        now: info.time.completed ?? info.time.created,
      },
      metadata: {
        host: "opencode",
        hostMessageId: info.id,
        providerId: info.providerID,
        modelId: info.modelID,
        finish: info.finish,
      },
    }];
    return [...assistantObservations, ...observationsFromToolParts(parts, prepared.context)];
  });
}

export function turnOutputFromSession(
  messages: readonly OpencodeMessageWithParts[],
  prepared: PreparedTurn,
  toolObservations: readonly Observation[] = [],
): TurnOutput | undefined {
  const hostUserId = prepared.hostUserMessageId ?? prepared.userObservationId.replace(/^opencode-message-/u, "");
  const assistants = messages.filter(({ info }) => info.role === "assistant" &&
    info.parentID === hostUserId && info.sessionID === prepared.context.sessionId && !info.summary);
  const last = assistants.at(-1);
  if (last?.info.role !== "assistant") return undefined;
  const finishReason = last.info.error !== undefined
    ? last.info.error.name === "MessageAbortedError" ? "aborted" : "error"
    : last.info.time.completed !== undefined && last.info.finish === "stop" &&
      !assistants.some(({ parts }) => parts.some((part) => part.type === "tool" &&
        (part.state.status === "pending" || part.state.status === "running")))
      ? "complete" : undefined;
  if (finishReason === undefined) return undefined;
  const combined = [
    ...observationsFromSessionMessages(messages, prepared),
    ...toolObservations,
  ];
  const unique = new Map(combined.map((observation) => [observation.id, observation]));
  return {
    observations: [...unique.values()],
    finishReason,
  };
}

export function observationsFromToolParts(
  parts: readonly Part[],
  context: TurnContext,
): Observation[] {
  const observations: Observation[] = [];
  for (const part of parts) {
    if (part.type !== "tool") continue;
    if (part.state.status === "completed") {
      observations.push({
        id: `opencode-tool-${part.callID}-result`,
        role: "tool",
        kind: "tool_result",
        content: part.state.output,
        timestamp: part.state.time.end,
        context: { ...context, now: part.state.time.end },
        metadata: {
          host: "opencode",
          callId: part.callID,
          tool: part.tool,
          title: part.state.title,
          args: sanitizeHostValue(part.state.input),
          resultMetadata: sanitizeHostValue(part.state.metadata),
        },
      });
      continue;
    }
    if (part.state.status === "error") {
      observations.push({
        id: `opencode-tool-${part.callID}-error`,
        role: "tool",
        kind: "tool_error",
        content: part.state.error,
        timestamp: part.state.time.end,
        context: { ...context, now: part.state.time.end },
        metadata: {
          host: "opencode",
          callId: part.callID,
          tool: part.tool,
          args: sanitizeHostValue(part.state.input),
          errorMetadata: sanitizeHostValue(part.state.metadata),
        },
      });
    }
  }
  return observations;
}

export function transcriptFromMessages(
  messages: readonly OpencodeMessageWithParts[],
): ProtocolTranscript {
  const transcriptMessages: ProtocolTranscript["messages"] = [];
  for (const { info, parts } of messages) {
    if (info.role === "assistant" && info.summary) continue;
    const text = extractTextParts(parts);
    if (text.length > 0) transcriptMessages.push({
      messageId: info.id,
      role: info.role,
      text,
      sourceIds: [`opencode-message-${info.id}`],
      timestamp: info.time.created,
    });
    if (info.role !== "assistant") continue;
    for (const part of parts) {
      if (part.type !== "tool" || (part.state.status !== "completed" && part.state.status !== "error")) continue;
      const sourceId = `opencode-tool-${part.callID}-${part.state.status === "completed" ? "result" : "error"}`;
      transcriptMessages.push({
        messageId: sourceId, role: "tool", sourceIds: [sourceId],
        text: JSON.stringify({ tool: part.tool, input: sanitizeHostValue(part.state.input),
          status: part.state.status,
          ...(part.state.status === "completed" ? { output: part.state.output } : { error: part.state.error }) }),
        timestamp: part.state.time.end,
      });
    }
  }
  return {
    messages: transcriptMessages,
    visibleSourceIds: transcriptMessages.flatMap((message) => message.sourceIds),
  };
}

export function eventIdentity(event: Event): string {
  const record = event as unknown as { type: string; properties?: Record<string, unknown> };
  const properties = record.properties ?? {};
  const sessionId = typeof properties.sessionID === "string" ? properties.sessionID : "global";
  const stableProperties = JSON.stringify(properties);
  return `opencode:${sessionId}:${record.type}:${hashContent(stableProperties).slice(0, 20)}`;
}

export function extractTextParts(parts: readonly Part[]): string {
  return parts
    .filter((part) => part.type === "text" && part.synthetic !== true && part.ignored !== true)
    .map((part) => part.type === "text" ? part.text : "")
    .filter((text) => text.trim().length > 0)
    .join("\n");
}

function contextFor(
  options: OpencodeContextOptions,
  sessionId: string,
  turnId: string,
  timestamp: number,
  actorId?: string,
): TurnContext {
  return {
    entityId: options.entityId,
    ...(options.timezone === undefined ? {} : { timezone: options.timezone }),
    sessionId,
    turnId,
    application: options.application ?? "coding",
    purpose: options.purpose ?? "execute",
    ...(actorId === undefined ? {} : { actorId }),
    actorKind: options.actorKind ?? "primary",
    ...(options.parentSessionId === undefined ? {} : { parentSessionId: options.parentSessionId }),
    ...(options.narrativeSpaceId === undefined ? {} : { narrativeSpaceId: options.narrativeSpaceId }),
    ...(options.narrativeProtocolId === undefined ? {} : { narrativeProtocolId: options.narrativeProtocolId }),
    ...(options.narrativeProtocolVersion === undefined ? {} : { narrativeProtocolVersion: options.narrativeProtocolVersion }),
    now: options.now?.() ?? timestamp,
  };
}

function sanitizeHostValue(value: unknown, depth = 0): unknown {
  if (depth >= 4) return "[truncated]";
  if (typeof value === "string") {
    return value.length <= 1_000 ? value : `${value.slice(0, 700)}...[truncated]...${value.slice(-200)}`;
  }
  if (typeof value === "number" || typeof value === "boolean" || value === null) return value;
  if (Array.isArray(value)) return value.slice(0, 30).map((item) => sanitizeHostValue(item, depth + 1));
  if (typeof value === "object") {
    const omitted = new Set(["preview", "loaded", "output", "content", "text", "stdout", "stderr"]);
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>)
        .filter(([key]) => !omitted.has(key))
        .slice(0, 50)
        .map(([key, item]) => [key, sanitizeHostValue(item, depth + 1)]),
    );
  }
  return String(value);
}
