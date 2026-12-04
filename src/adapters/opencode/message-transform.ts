import type { Message, Part, TextPart } from "@opencode-ai/sdk";

import { estimateTokens, hashContent } from "../../core/memory-tape.js";
import type { PromptFrame, TurnRecord } from "../../core/types.js";
import type { PreparedTurn } from "../../prompt-flow/types.js";
import type { PromptProjection } from "../../prompt-flow/types.js";
import { isCurrentTurnOnlyFrame } from "../../prompt-flow/frame-replay.js";

export interface OpencodeTransformMessage {
  info: Message;
  parts: Part[];
}

const FRAME_VERSION = 1;

export function getSessionId(messages: readonly OpencodeTransformMessage[]): string | undefined {
  return [...messages].reverse().find((message) => message.info.sessionID.length > 0)?.info.sessionID;
}

export function getLatestUserMessage(
  messages: readonly OpencodeTransformMessage[],
): OpencodeTransformMessage | undefined {
  return [...messages].reverse().find((message) => message.info.role === "user");
}

export function removeGeneratedFrames(
  messages: readonly OpencodeTransformMessage[],
): OpencodeTransformMessage[] {
  return messages.map((message) => ({
    info: message.info,
    parts: message.parts.filter((part) => !isMemoryFramePart(part)),
  }));
}

export function replayTurnFrames(
  messages: readonly OpencodeTransformMessage[],
  turnRecords: readonly TurnRecord[],
): OpencodeTransformMessage[] {
  const latestUserId = getLatestUserMessage(messages)?.info.id;
  const snapshots = new Map(
    turnRecords.map((turn) => [turn.userMessageId.replace(/^opencode-message-/u, ""), turn.frameSnapshot]),
  );
  return messages.map((message) => {
    if (message.info.role !== "user") return message;
    const frames = snapshots.get(message.info.id)?.filter((frame) =>
      message.info.id === latestUserId || !isCurrentTurnOnlyFrame(frame));
    if (frames === undefined || frames.length === 0) return message;
    return {
      info: message.info,
      parts: [...framesToOpencodeParts(frames, message.info), ...message.parts],
    };
  });
}

export function framesToOpencodeParts(
  frames: readonly PromptFrame[],
  message: Message,
): TextPart[] {
  return frames.map((frame) => ({
    id: `mem-${hashContent(`${message.id}\0${frame.id}`).slice(0, 24)}`,
    sessionID: message.sessionID,
    messageID: message.id,
    type: "text",
    synthetic: true,
    text: [
      `<mem-module-frame version="${FRAME_VERSION}" frame="${frame.id}">`,
      frame.content,
      "</mem-module-frame>",
    ].join("\n"),
    metadata: {
      memModuleFrameVersion: FRAME_VERSION,
      memModuleFrameId: frame.id,
      contentHash: frame.contentHash,
    },
  }));
}

export function rebuildOpencodeMessages(
  originalMessages: readonly OpencodeTransformMessage[],
  turnRecords: readonly TurnRecord[],
  prepared?: PreparedTurn,
): OpencodeTransformMessage[] {
  const clean = removeGeneratedFrames(originalMessages);
  const records = prepared === undefined
    ? turnRecords
    : [
        ...turnRecords.filter((turn) => turn.userMessageId !== prepared.userObservationId),
        {
          turnId: prepared.context.turnId,
          userMessageId: prepared.userObservationId,
          purpose: prepared.purpose,
          ...(prepared.taskId === undefined ? {} : { taskId: prepared.taskId }),
          ...(prepared.segmentId === undefined ? {} : { segmentId: prepared.segmentId }),
          ...(prepared.purpose === "task" ? { epochId: prepared.epochId } : {}),
          sourceIds: prepared.sourceIds,
          frameSnapshot: prepared.frameSnapshot,
          status: "prepared" as const,
          createdAt: prepared.preparedAt,
        },
      ];
  return replayTurnFrames(clean, records);
}

export function deriveInvocationId(
  messages: readonly OpencodeTransformMessage[],
  purpose = "model",
): string | undefined {
  const sessionId = getSessionId(messages);
  const latestUser = getLatestUserMessage(messages);
  if (sessionId === undefined || latestUser === undefined) return undefined;
  const lastAssistant = [...messages].reverse().find((message) => message.info.role === "assistant");
  return `inv_${hashContent([
    sessionId,
    latestUser.info.id,
    lastAssistant?.info.id ?? "first",
    purpose,
  ].join("\0")).slice(0, 24)}`;
}

export function projectVisibleMessages(
  messages: readonly OpencodeTransformMessage[],
  projection: PromptProjection,
  turnRecords: readonly TurnRecord[],
): OpencodeTransformMessage[] {
  const clean = removeGeneratedFrames(messages);
  const visibleTurnIds = new Set(projection.visibleTurnIds);
  const allowedUserIds = new Set(
    turnRecords
      .filter((turn) => visibleTurnIds.has(turn.turnId))
      .flatMap((turn) => [turn.turnId, turn.userMessageId.replace(/^opencode-message-/u, "")]),
  );
  allowedUserIds.add(projection.context.turnId);
  const visible = clean.filter((message) => {
    if (message.info.role === "user") return allowedUserIds.has(message.info.id);
    if (message.info.role === "assistant") return allowedUserIds.has(message.info.parentID);
    return false;
  });
  const userMessages = visible.filter((message) => message.info.role === "user");
  const latestUser = userMessages[userMessages.length - 1];
  const visibleTaskTurns = turnRecords
    .filter((turn) =>
      (turn.purpose ?? "task") === "task" &&
      visibleTurnIds.has(turn.turnId) &&
      turn.taskId === projection.context.taskId
    )
    .sort((left, right) => left.createdAt - right.createdAt || left.turnId.localeCompare(right.turnId));
  const epochFramesByUserId = new Map<string, PromptFrame[]>();
  const publishedEpochs = new Set<string>();
  for (const turn of visibleTaskTurns) {
    if (turn.epochId === undefined) continue;
    if (publishedEpochs.has(turn.epochId)) continue;
    publishedEpochs.add(turn.epochId);
    const frames = turn.frameSnapshot.filter((frame) => frame.stability === "epoch");
    epochFramesByUserId.set(turn.turnId, frames);
    epochFramesByUserId.set(turn.userMessageId.replace(/^opencode-message-/u, ""), frames);
  }
  const currentEpochUserIds = new Set(
    visibleTaskTurns
      .filter((turn) => turn.epochId === projection.context.epochId)
      .flatMap((turn) => [turn.turnId, turn.userMessageId.replace(/^opencode-message-/u, "")]),
  );
  const currentEpochFirstUser = userMessages.find((message) => currentEpochUserIds.has(message.info.id))
    ?? latestUser;
  if (currentEpochFirstUser !== undefined) {
    epochFramesByUserId.set(currentEpochFirstUser.info.id, projection.epochFrames);
  }
  const historicalTailFrames = new Map<string, PromptFrame[]>();
  for (const turn of turnRecords) {
    if (!visibleTurnIds.has(turn.turnId)) continue;
    const frames = turn.frameSnapshot.filter((frame) => frame.stability === "turn" && !isCurrentTurnOnlyFrame(frame));
    historicalTailFrames.set(turn.turnId, frames);
    historicalTailFrames.set(turn.userMessageId.replace(/^opencode-message-/u, ""), frames);
  }
  return visible.map((message) => {
    const turnFrames = message.info.role === "user"
      ? historicalTailFrames.get(message.info.id) ?? []
      : [];
    const prepend = [
      ...(message.info.role === "user" ? epochFramesByUserId.get(message.info.id) ?? [] : []),
      ...(message === latestUser ? projection.tailFrames : turnFrames),
    ];
    if (prepend.length === 0) return message;
    return {
      info: message.info,
      parts: [...framesToOpencodeParts(prepend, message.info), ...message.parts],
    };
  });
}

export function getInjectedFrameIds(
  messages: readonly OpencodeTransformMessage[],
): string[] {
  const ids: string[] = [];
  const seen = new Set<string>();
  for (const message of messages) {
    for (const part of message.parts) {
      if (!isMemoryFramePart(part)) continue;
      const id = part.metadata?.memModuleFrameId;
      if (typeof id === "string" && !seen.has(id)) {
        seen.add(id);
        ids.push(id);
      }
    }
  }
  return ids;
}

export function replaceMessagesInPlace(
  target: OpencodeTransformMessage[],
  replacement: readonly OpencodeTransformMessage[],
): void {
  target.length = 0;
  for (const message of replacement) target.push(message);
}

export function applyPromptProjectionInPlace(
  messages: OpencodeTransformMessage[],
  projection: PromptProjection,
  turnRecords: readonly TurnRecord[],
): void {
  const projected = projectVisibleMessages(messages, projection, turnRecords);
  const hasCurrentUser = projected.some(
    (message) => message.info.role === "user" && message.info.id === projection.context.turnId,
  );
  if (!hasCurrentUser) {
    throw new Error(`Prompt projection removed current user message '${projection.context.turnId}'`);
  }
  replaceMessagesInPlace(messages, projected);
}

export function summarizeOpencodePrompt(
  messages: readonly OpencodeTransformMessage[],
): { promptHash: string; estimatedTokens: number } {
  const serialized = JSON.stringify(messages);
  return {
    promptHash: hashContent(serialized),
    estimatedTokens: estimateTokens(serialized),
  };
}

function isMemoryFramePart(part: Part): part is TextPart {
  if (part.type !== "text" || part.synthetic !== true) return false;
  return part.metadata?.memModuleFrameVersion === FRAME_VERSION
    || part.text.includes("<mem-module-frame");
}
