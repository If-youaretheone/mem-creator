import type { Observation, TurnContext } from "../../core/types.js";
import type { PreparedTurn, TurnOutput } from "../../prompt-flow/types.js";
import type { ProtocolTranscript } from "../../protocol/MemoryProtocol.js";

export interface DshContentBlock {
  type?: string;
  text?: unknown;
}

export interface DshMessage {
  id: string;
  role: string;
  content: readonly DshContentBlock[];
  source?: { kind?: string; [key: string]: unknown };
  [key: string]: unknown;
}

export interface DshSessionEvent {
  type: string;
  seq: number;
  time: number;
  data: Record<string, unknown>;
}

export interface DshSessionLike {
  id: string;
  header?: { origin?: string };
}

export function dshText(content: readonly DshContentBlock[]): string {
  return content.flatMap((block) =>
    block.type === "text" && typeof block.text === "string" && block.text.trim().length > 0
      ? [block.text]
      : [],
  ).join("\n");
}

export function isMemModuleMessage(message: DshMessage): boolean {
  return message.source?.kind === "mem-module";
}

export function withoutMemModuleMessages(messages: readonly DshMessage[]): DshMessage[] {
  return messages.filter((message) => !isMemModuleMessage(message));
}

export function userObservation(
  messages: readonly DshMessage[],
  context: TurnContext,
): Observation | undefined {
  const userMessages = messages.filter((message) =>
    message.role === "user" && message.source?.kind === "user" && !isMemModuleMessage(message),
  );
  const content = userMessages.map((message) => dshText(message.content)).filter(Boolean).join("\n");
  if (content.length === 0 || userMessages.length === 0) return undefined;
  return {
    id: `dsh-user-${context.sessionId}-${context.turnId}`,
    role: "user",
    kind: "message",
    content,
    timestamp: context.now,
    context,
    metadata: {
      host: "dsh",
      hostMessageIds: userMessages.map((message) => message.id),
    },
  };
}

export function transcriptFromDshEvents(events: readonly DshSessionEvent[]): ProtocolTranscript {
  const seenMessageIds = new Set<string>();
  const messages = events.flatMap((event) => {
    const payload = event.data;
    const rawMessage = event.type === "user/message" ? payload
      : event.type === "assistant/message" || event.type === "tool/result" ||
          event.type === "system/message" || event.type === "developer/message"
        ? payload.message
        : undefined;
    if (typeof rawMessage !== "object" || rawMessage === null) return [];
    const message = rawMessage as DshMessage;
    if (isMemModuleMessage(message)) return [];
    if (seenMessageIds.has(message.id)) return [];
    seenMessageIds.add(message.id);
    const text = dshText(message.content);
    if (text.length === 0) return [];
    let role: ProtocolTranscript["messages"][number]["role"];
    switch (message.role) {
      case "user":
      case "assistant":
      case "tool":
      case "system":
        role = message.role;
        break;
      case "developer":
        role = "system";
        break;
      default:
        return [];
    }
    return [{
      messageId: message.id,
      role,
      text,
      sourceIds: [`dsh-message-${message.id}`],
      timestamp: event.time,
    }];
  });
  return {
    messages,
    visibleSourceIds: messages.flatMap((message) => message.sourceIds),
  };
}

export function turnOutputFromDshEvents(
  events: readonly DshSessionEvent[],
  prepared: PreparedTurn,
  turn: number,
  successful: boolean,
): TurnOutput {
  const start = [...events].reverse().find((event) =>
    event.type === "turn/start" && event.data.turn === turn,
  );
  const end = events.find((event) => event.type === "turn/end" && event.data.turn === turn &&
    (start === undefined || event.seq > start.seq));
  const relevant = start === undefined ? [] : events.filter((event) => event.seq >= start.seq &&
    (end === undefined || event.seq <= end.seq) && (event.data.turn === turn || event.type === "user/message"));
  const observations: Observation[] = [];
  for (const event of relevant) {
    const payload = event.data;
    if (event.type === "user/message") continue;
    if (event.type !== "assistant/message" && event.type !== "tool/result") continue;
    const message = payload.message as DshMessage | undefined;
    if (message === undefined) continue;
    const content = dshText(message.content);
    if (content.length === 0) continue;
    observations.push({
      id: `dsh-${event.type.replace("/", "-")}-${message.id}`,
      role: event.type === "assistant/message" ? "assistant" : "tool",
      kind: event.type === "assistant/message" ? "message" : "tool_result",
      content,
      timestamp: event.time,
      context: { ...prepared.context, now: event.time },
      metadata: { host: "dsh", hostMessageId: message.id },
    });
  }
  return { observations, finishReason: successful ? "complete" : "error" };
}

export function shouldCommitDshTurn(reason: unknown): boolean {
  return typeof reason === "object" && reason !== null &&
    (reason as { kind?: unknown }).kind === "completed";
}

export function dshTranscriptForTurn(
  events: readonly DshSessionEvent[],
  incoming: readonly DshMessage[],
): ProtocolTranscript {
  const transcript = transcriptFromDshEvents(events);
  const known = new Set(transcript.messages.map((message) => message.messageId));
  const additions = incoming.flatMap((message) => {
    if (message.source?.kind !== "user" || isMemModuleMessage(message) || known.has(message.id)) return [];
    const text = dshText(message.content);
    if (text.length === 0) return [];
    return [{
      messageId: message.id,
      role: "user" as const,
      text,
      sourceIds: [`dsh-message-${message.id}`],
    }];
  });
  const messages = [...transcript.messages, ...additions];
  return { messages, visibleSourceIds: messages.flatMap((message) => message.sourceIds) };
}
