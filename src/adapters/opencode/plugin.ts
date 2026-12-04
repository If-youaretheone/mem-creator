import type { Plugin } from "@opencode-ai/plugin";
import type { Event, Message, Part } from "@opencode-ai/sdk";

import { createLLMClient, type MemModuleConfig } from "../../ConfigLoader.js";
import { MemoryEngine } from "../../core/MemoryEngine.js";
import { preparationError, preparationFailureCategory, preparationFailureGuidance, TurnPreparationError } from "../../core/errors.js";
import { estimateTokens, hashContent } from "../../core/memory-tape.js";
import type { Observation } from "../../core/types.js";
import type { TurnTermination } from "../../core/turn-lifecycle.js";
import type { LlmClient } from "../../llm/types.js";
import { PromptComposer } from "../../prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../../prompt-flow/PromptFlowController.js";
import type { PreparedTurn, PromptProjection, TurnInput, TurnResult } from "../../prompt-flow/types.js";
import { createEntrustProtocol } from "../../protocol/EntrustProtocol.js";
import { DDP_PROTOCOL_DRIVER } from "../../protocol/DdpProtocol.js";
import { SessionRuntime } from "../../runtime/SessionRuntime.js";
import { JsonFileStore } from "../../storage/JsonFileStore.js";
import { referencedMemoryStates } from "../../inspect/operation-view.js";
import { TokenTracker } from "../../TokenTracker.js";
import { createMemoryInspectTool } from "./memory-inspect-tool.js";
import { MEMORY_HOST_INSTRUCTIONS } from "../memory-host-instructions.js";
import {
  observationFromChatMessage,
  observationFromQuestionAnswer,
  observationFromToolResult,
  transcriptFromMessages,
  turnOutputFromSession,
  type OpencodeMessageWithParts,
} from "./event-bridge.js";
import {
  getLatestUserMessage,
  getSessionId,
  getInjectedFrameIds,
  applyPromptProjectionInPlace,
  deriveInvocationId,
  removeGeneratedFrames,
  replaceMessagesInPlace,
  framesToOpencodeParts,
  summarizeOpencodePrompt,
} from "./message-transform.js";

export interface OpencodeMemoryPluginOptions {
  config: MemModuleConfig;
  llmClient?: LlmClient;
  onError?: (error: unknown, operation: string) => void;
  now?: () => number;
}

type SessionActor =
  | { kind: "primary" }
  | { kind: "subagent"; parentSessionId: string }
  | { kind: "unknown" };

interface HostExecution {
  hostTurnId: string;
  abort: AbortController;
  input?: TurnInput;
}

interface HostCompletionIdentity {
  hostUserMessageId: string;
  assistantMessageId: string;
  completedAt: number;
  finishReason: "complete";
}

interface PendingTransferredCommit {
  prepared: PreparedTurn;
  preparationId: string;
  preparationTurnId: string;
  preparationUserMessageId: string;
  hostUserMessageId: string;
  hostTurnId: string;
  execution: HostExecution;
  assistantMessageId: string;
  completedAt: number;
  reconciliationJob?: Promise<void>;
}

interface FinishSessionOutcome {
  transferredUnknown?: HostCompletionIdentity;
}

export function createOpencodeMemoryPlugin(options: OpencodeMemoryPluginOptions): Plugin {
  return async (host) => {
    if (!options.config.opencode.enabled) return {};

    const now = options.now ?? Date.now;
    if (process.env.MEM_MODULE_DEBUG === "1" && options.onError !== undefined) {
      options.onError(new Error(JSON.stringify({
        cwd: process.cwd(),
        endpoint: options.config.llm.endpoint,
        proxyConfigured: options.config.llm.proxy !== undefined,
        model: options.config.llm.policies.defaultModel,
      })), "plugin.config");
    }
    const store = new JsonFileStore(options.config.memoryRoot, {
      now,
      defaultMode: options.config.memoryMode,
    });
    const engine = new MemoryEngine(store, {
      maxUnitTokens: options.config.unitMaxTokens,
      now,
    });
    const llmClient = options.llmClient ?? createLLMClient(options.config);
    const protocol = createEntrustProtocol({
      client: llmClient,
      policies: options.config.llm.policies,
      drivers: options.config.memoryProtocol === "ddp" ? [DDP_PROTOCOL_DRIVER] : [],
    });
    const composer = new PromptComposer({
      stableInstructions: [],
      maxMemoryTokens: options.config.prompt.maxMemoryTokens,
    });
    const controller = new PromptFlowController({
      engine,
      protocol,
      composer,
      processedEventLimit: options.config.processedEventLimit,
      tokenTracker: new TokenTracker(undefined, now),
      now,
      onConsolidation: async (context, segmentId, result) => {
        const success = result.status === "committed";
        const message = success ? result.publication === "current" ? "工作摘要已保存，可用于后续继续。" :
          result.publication === "not_current" ? "本段整理已保存，未替换当前工作摘要。" : "本段整理已完成，没有生成工作摘要。" :
          result.status === "discarded" ? "后台整理结果因来源或状态变化未采用；前台已保存内容保留。" :
          result.status === "unknown" ? "后台整理的保存状态尚未核实，请查看原工作状态；不要直接重复执行。" :
          "后台整理未完成；前台已保存内容保留，请查看原工作状态。";
        try {
          const response = await host.client.tui.showToast({ body: {
            title: "记忆模块 · 后台整理", message: `${message}\nTask: ${context.taskId}\n${result.status}: ${result.reason}`,
            variant: success ? "success" : "warning", duration: 8000,
          }, signal: AbortSignal.timeout(5000) });
          if (response.error !== undefined || response.data !== true) throw new Error("Host did not acknowledge background notification");
          await controller.consolidationNotification(context, segmentId, result, "delivered");
        } catch (error) {
          try { await controller.consolidationNotification(context, segmentId, result, "failed"); }
          catch (storageError) { reportError(options, storageError, "memory.background.notification.record"); }
          reportError(options, error, "memory.background.notification");
        }
      },
    });
    const runtime = new SessionRuntime(controller);
    const notificationJobs = new Map<string, Promise<void>>();
    const notifyOperation = async (prepared: PreparedTurn, turn: TurnResult): Promise<void> => {
      const result = turn.operationResult;
      if (result === undefined || result.notifyUser !== true || result.status === "prepared") return;
      const active = notificationJobs.get(result.requestId);
      if (active !== undefined) return active;
      const job = (async () => {
        const success = ["applied", "already_applied", "unchanged"].includes(result.status) &&
          (result.outcomeVersion !== 1 || result.fulfillment === "full");
        const withdrawn = (result.items ?? []).filter((item) => item.status === "revoked");
        const stopped = [...(result.trace ?? [])].reverse().find((entry) => entry.status === "failed" || entry.status === "blocked");
        const message = result.status === "unknown" ? "本次提交状态尚未核实；需只读核对原回执，不能直接重放。" :
          result.outcomeVersion === 1 && result.fulfillment === "partial" ? `本次请求部分完成；${result.outcomes?.filter((entry) => entry.purpose === "request" && ["denied", "failed", "needs_clarification"].includes(entry.status)).length ?? 0} 项未完成，请查看逐项回执。` :
          result.outcomeVersion === 1 && result.fulfillment === "unknown" ? "本次请求仍有未核实事项，请查看逐项回执；不能据辅助步骤成功判断全部完成。" :
          result.outcomeVersion === 1 && result.fulfillment === "none" && ["applied", "unchanged", "already_applied"].includes(result.status)
            ? result.outcomes?.some((entry) => entry.purpose === "request") ? "本次业务事项未完成，请查看逐项回执。" : "本轮未产生需要保存的业务事项。" :
          success && result.lifecycle !== undefined ? result.status === "unchanged"
          ? "已核实：目标已删除或指定范围没有可清理记忆；没有重复变更，原文与历史保留。"
          : result.lifecycle.partial === true ? "已忘记指定部分，其余内容及原有采用状态保留；原文、任务及版本历史保留。"
          : `已逻辑删除 ${result.items?.length ?? 0} 条记忆，不再作为当前规则加载；原文、任务及历史保留。` :
          result.status === "unchanged" ? withdrawn.length > 0 ? "已核实该要求此前已撤销，本次没有重复变更。" : "已核实原有记忆，本次没有改变内容。" :
          result.status === "already_applied" ? "此前已完成，本次没有重复写入。" :
          result.status === "applied" ? result.operation === "create_candidate" ? "草稿已保存为待确认候选，尚未生效。" :
            result.operation === "integrate_memory" ? (result.items?.length ?? 0) === 0 ? "本次记忆事项已处理，详情见逐项回执。" : (result.items ?? []).every((item) => item.change === "evidence_only" || item.change === "unchanged")
              ? "原有记忆已保留，本次只补充依据。" :
              `记忆已整合：${(result.items ?? []).filter((item) => item.effectiveState === "effective").length} 条当前生效，${(result.items ?? []).filter((item) => item.status === "candidate").length} 条未采用${withdrawn.length === 0 ? "" : `，${withdrawn.length} 条已撤销（保留历史）`}。` :
            result.operation === "confirm_candidate" ? "候选已确认生效。" : "候选已驳回，保留历史记录。" :
          result.status === "needs_clarification" ? "记忆操作等待内容澄清，尚未变更；请回答缺失的选择。" :
          `本次记忆操作未完成${stopped === undefined ? "" : `（${stopped.stage}）`}；已有记忆不会因此回退。请按回执原因处理后，在当前任务重新提出请求。`;
        try {
          if (await runtime.operationNotification(prepared)) return;
          const response = await host.client.tui.showToast({ body: {
            title: "记忆模块", message: `${message}${result.itemId === undefined ? "" : `\n${result.itemId}`}`,
            variant: success ? "success" : "warning", duration: 8000,
          }, signal: AbortSignal.timeout(5000) });
          if (response.error !== undefined || response.data !== true) throw new Error("Host did not acknowledge the memory notification");
          await runtime.operationNotification(prepared, "delivered");
        } catch (error) {
          // Notification errors never undo or relabel an atomic memory commit.
          try { await runtime.operationNotification(prepared, "failed"); }
          catch (storageError) { reportError(options, storageError, "memory.notification.record"); }
          reportError(options, error, "memory.notification");
        }
      })();
      notificationJobs.set(result.requestId, job);
      try { await job; } finally { notificationJobs.delete(result.requestId); }
    };
    const currentTurns = new Map<string, PreparedTurn>();
    const pendingTransferredCommits = new Map<string, PendingTransferredCommit>();
    const toolObservations = new Map<string, Observation[]>();
    const clarificationAnswerCalls = new Set<string>();
    const questionOwners = new Map<string, { prepared: PreparedTurn; origin: import("../../prompt-flow/types.js").ClarificationOrigin }>();
    const toolOwners = new Map<string, PreparedTurn>();
    const commitRetries = new Set<PreparedTurn>();
    const completionJobs = new Map<PreparedTurn, Promise<void>>();
    const refreshJobs = new Map<string, Promise<void>>();
    const systemPrompts = new Map<string, { hash: string; estimatedTokens: number }>();
    const messagePrompts = new Map<string, { hash: string; estimatedTokens: number }>();
    const messageFrameIds = new Map<string, string[]>();
    const messageProjections = new Map<string, {
      inputMessageIds: string[];
      projectedMessageIds: string[];
      removedMessageIds: string[];
    }>();
    const currentProjections = new Map<string, PromptProjection>();
    const preparationAttempts = new Map<string, symbol>();
    const preparingHostTurns = new Map<string, { messageId: string; completion: Promise<void> }>();
    const hostTurnIds = new Map<string, string>();
    const hostExecutions = new Map<string, HostExecution>();
    const preparationFailures = new Map<string, TurnPreparationError>();
    const sessionActors = new Map<string, Exclude<SessionActor, { kind: "unknown" }>>();
    const terminalChecks = new Map<string, { execution: object; completion: Promise<void> }>();
    const abortJobs = new Set<Promise<void>>();
    let disposed = false;

    const clearTurnCaches = (sessionId: string, reason?: unknown, preserveToolOwners = false): void => {
      for (const [key, owner] of questionOwners) if (owner.prepared.context.sessionId === sessionId) questionOwners.delete(key);
      if (!preserveToolOwners) {
        for (const [key, owner] of toolOwners) if (owner.context.sessionId === sessionId) toolOwners.delete(key);
      }
      for (const turn of commitRetries) if (turn.context.sessionId === sessionId) commitRetries.delete(turn);
      const pendingTransferred = pendingTransferredCommits.get(sessionId);
      if (pendingTransferred !== undefined) {
        pendingTransferredCommits.delete(sessionId);
        runtime.revokeTransferredCommitReconciliation(pendingTransferred.prepared);
      }
      currentTurns.delete(sessionId);
      toolObservations.delete(sessionId);
      systemPrompts.delete(sessionId);
      messagePrompts.delete(sessionId);
      messageFrameIds.delete(sessionId);
      messageProjections.delete(sessionId);
      currentProjections.delete(sessionId);
      // An already-finished transferred unknown has no live commit authority.
      // Invalidate its in-memory controller execution without persisting a new
      // terminal result over the still-unknown durable claim.
      controller.invalidateSession(sessionId, pendingTransferred === undefined, reason);
    };
    const beginPreparation = (sessionId: string, hostTurnId: string, semanticTurnId = hostTurnId,
      clarificationAnswerId?: string): { attempt: symbol; settled: Promise<void> } => {
      const previous = hostExecutions.get(sessionId);
      const previousPrepared = currentTurns.get(sessionId);
      const previousTransferredUnknown = pendingTransferredCommits.has(sessionId);
      const reason: TurnTermination = { outcome: "superseded", cause: "new_turn", supersededBy: semanticTurnId,
        ...(clarificationAnswerId === undefined ? {} : { clarificationAnswerId }) };
      // A transferred unknown already completed on the host. Aborting its
      // external signal would invoke the controller's normal abort listener
      // and persist a cancellation over the unresolved transfer claim.
      if (!previousTransferredUnknown) previous?.abort.abort(reason);
      // Keep in-flight tool call ownership across replacement so a late
      // tool.execute.after cannot be rebound to the new current turn.
      clearTurnCaches(sessionId, reason, true);
      hostExecutions.set(sessionId, { hostTurnId, abort: new AbortController() });
      preparationFailures.delete(sessionId);
      hostTurnIds.set(sessionId, hostTurnId);
      const attempt = Symbol();
      preparationAttempts.set(sessionId, attempt);
      // A refresh may already have revoked previousPrepared while its successor
      // is still being built. Cancel the owned user input, not that stale plan.
      const settled = refreshJobs.has(sessionId) && previous?.input !== undefined
        ? runtime.abortInput(previous.input, reason)
        : previousPrepared !== undefined
        ? runtime.abort(previousPrepared, reason)
        : !previousTransferredUnknown && previous?.input !== undefined ? runtime.abortInput(previous.input, reason) : Promise.resolve();
      return { attempt, settled };
    };
    const abortHostTurn = (sessionId: string, hostTurnId: string, error: unknown): Promise<void> => {
      const execution = hostExecutions.get(sessionId);
      if (execution?.hostTurnId !== hostTurnId) return Promise.resolve();
      const transferredUnknown = pendingTransferredCommits.has(sessionId);
      if (!transferredUnknown) execution.abort.abort(error);
      // Revoke before waiting for storage, so an in-flight request cannot publish.
      preparationAttempts.delete(sessionId);
      const prepared = currentTurns.get(sessionId);
      clearTurnCaches(sessionId, error);
      hostExecutions.delete(sessionId);
      const job = refreshJobs.has(sessionId) && execution.input !== undefined
        ? runtime.abortInput(execution.input, error)
        : prepared !== undefined ? runtime.abort(prepared, error) :
        !transferredUnknown && execution.input !== undefined ? runtime.abortInput(execution.input, error) : Promise.resolve();
      abortJobs.add(job);
      return job.finally(() => abortJobs.delete(job));
    };
    const failPreparation = (
      sessionId: string, hostTurnId: string, userObservationId: string,
      attempt: symbol, error: unknown,
    ): TurnPreparationError => {
      const failure = preparationError(error, {
        phase: "host_input", sessionId, turnId: hostTurnId, userObservationId,
        spaceId: options.config.memoryProtocol,
      });
      if (preparationAttempts.get(sessionId) === attempt) {
        clearTurnCaches(sessionId, { outcome: "failed", cause: "preparation_failure" } satisfies TurnTermination);
        preparationFailures.set(sessionId, failure);
      }
      return failure;
    };
    let foregroundPrimarySessionId: string | undefined;
    const stableInstruction = protocol.stableInstructionFor?.(
      options.config.memoryProtocol,
      "1",
    ) ?? protocol.stableInstruction;
    const stableSystem = stableInstruction === undefined
      ? undefined
      : [
          '<mem-module-system version="1">',
          stableInstruction,
          ...MEMORY_HOST_INSTRUCTIONS,
          "</mem-module-system>",
        ].join("\n");

    const recordPromptAudit = async (sessionId: string): Promise<void> => {
      const prepared = currentTurns.get(sessionId);
      const systemPrompt = systemPrompts.get(sessionId);
      const messagePrompt = messagePrompts.get(sessionId);
      const projection = currentProjections.get(sessionId);
      if (
        prepared === undefined || systemPrompt === undefined ||
        messagePrompt === undefined || projection === undefined
      ) return;
      try {
        await runtime.recordPromptInjection(prepared, {
          invocationId: projection.context.invocationId,
          visibilityKey: projection.context.visibilityKey,
          frameIds: messageFrameIds.get(sessionId) ?? [
            ...projection.stableFrames,
            ...projection.epochFrames,
            ...projection.tailFrames,
          ].map((frame) => frame.id),
          promptHash: hashContent(`${systemPrompt.hash}\0${messagePrompt.hash}`),
          estimatedTokens: systemPrompt.estimatedTokens + messagePrompt.estimatedTokens,
          visibleTaskIds: projection.visibleTaskIds,
          contextTaskIds: projection.contextTaskIds,
          historyTaskIds: projection.historyTaskIds,
          ...(messageProjections.get(sessionId) === undefined
            ? {}
            : { messageProjection: messageProjections.get(sessionId)! }),
          ...(projection.memoryRead === undefined ? {} : { memoryRead: projection.memoryRead }),
        });
      } catch (error: unknown) {
        // Prompt auditing is observational. A storage/inspector failure must
        // never prevent the already-built functional prompt from reaching the host.
        reportError(options, error, "recordPromptInjection");
      }
    };

    const renderPreparationFailure = async (sessionId: string, hostUserId: string,
      messages: OpencodeMessageWithParts[], failure: TurnPreparationError): Promise<void> => {
      const clean = removeGeneratedFrames(messages);
      if (hostTurnIds.get(sessionId) === hostUserId) {
        const latest = getLatestUserMessage(clean);
        if (latest !== undefined) {
          let verified: ReturnType<typeof referencedMemoryStates> = [];
          try {
            const document = await engine.openIndex({ entityId: options.config.entityId, application: "coding",
              sessionId, turnId: failure.diagnostic.turnId, purpose: "review",
              narrativeSpaceId: options.config.memoryProtocol, now: now() });
            verified = referencedMemoryStates(document, options.config.memoryProtocol,
              latest.parts.filter((part) => part.type === "text").map((part) => part.text).join("\n"), now(),
              { application: "coding", sessionId });
          } catch { /* A failed read must leave the object's state unknown, never guess a rollback. */ }
          if (hostTurnIds.get(sessionId) !== hostUserId || preparationFailures.get(sessionId) !== failure) {
            replaceMessagesInPlace(messages, clean);
            return;
          }
          const content = [
            `Memory preparation for this turn failed (${preparationFailureCategory(failure.diagnostic.errorType)}). No memory projection is available for this turn; previous generated frames are invalid. Use facts supplied in the conversation. Do not assume memory recall, relation creation, progress updates or synchronization succeeded merely because the conversation continued; a success claim requires a separate successful memory result. Do not scan workspace files or git to replace memory lookup. If stored context is essential, briefly explain that it is temporarily unavailable and ask for the necessary context; otherwise continue normally from the supplied facts. Do not expose internal diagnostics to the user.`,
            preparationFailureGuidance(failure.diagnostic.errorType),
            "This failure describes this request only. It does not revert any earlier commit and never proves that an existing object is still a draft, missing, or unchanged. Historical receipts and current state are separate. Without verified current state, report it as unknown rather than guessing.",
            ...(verified.length === 0 ? [] : ["Read-only verified current state for exact objects explicitly referenced in this request (not a successful result for this request):", JSON.stringify(verified)]),
          ].join("\n");
          latest.parts.unshift(...framesToOpencodeParts([{
            id: "memory-preparation-unavailable", kind: "warning", priority: "critical",
            stability: "turn", sourceIds: [], content, contentHash: hashContent(content),
          }], latest.info));
        }
      }
      replaceMessagesInPlace(messages, clean);
    };

    const readMessages = async (sessionId: string): Promise<OpencodeMessageWithParts[]> => {
      const response = await host.client.session.messages({
        path: { id: sessionId },
        query: { directory: host.directory },
      });
      return response.data ?? [];
    };

    const finishHostTurn = (sessionId: string): Promise<void> => {
      const refreshing = refreshJobs.get(sessionId);
      if (refreshing !== undefined) return refreshing.then(() => finishHostTurn(sessionId));
      const prepared = currentTurns.get(sessionId);
      if (prepared === undefined) return Promise.resolve();
      const existing = completionJobs.get(prepared);
      if (existing !== undefined) return existing;
      const execution = hostExecutions.get(sessionId);
      // Both idle event forms may arrive together. Serialize the entire finish,
      // including its notification, so recovery cannot overtake a failure receipt.
      let completion!: Promise<void>;
      completion = finishSession(sessionId, currentTurns, toolObservations, readMessages,
        runtime, hostTurnIds.get(sessionId), notifyOperation, commitRetries).then((outcome) => {
        const identity = outcome?.transferredUnknown;
        if (identity === undefined || execution === undefined || disposed ||
            hostExecutions.get(sessionId) !== execution || execution.abort.signal.aborted ||
            currentTurns.get(sessionId) !== undefined ||
            !runtime.hasPendingTransferredCommitReconciliation(prepared)) return;
        pendingTransferredCommits.set(sessionId, {
          prepared,
          preparationId: prepared.id,
          preparationTurnId: prepared.context.turnId,
          preparationUserMessageId: prepared.userObservationId,
          hostUserMessageId: identity.hostUserMessageId,
          hostTurnId: execution.hostTurnId,
          execution,
          assistantMessageId: identity.assistantMessageId,
          completedAt: identity.completedAt,
        });
      }).finally(() => {
        if (completionJobs.get(prepared) === completion) completionJobs.delete(prepared);
      });
      completionJobs.set(prepared, completion);
      return completion;
    };

    const expirePendingTransferredCommit = (sessionId: string, pending: PendingTransferredCommit): void => {
      if (pendingTransferredCommits.get(sessionId) !== pending) return;
      pendingTransferredCommits.delete(sessionId);
      runtime.revokeTransferredCommitReconciliation(pending.prepared);
    };

    const reconcilePendingTransferredCommit = (sessionId: string): Promise<void> => {
      const pending = pendingTransferredCommits.get(sessionId);
      if (pending === undefined) return Promise.resolve();
      if (pending.reconciliationJob !== undefined) return pending.reconciliationJob;
      const priorCompletion = completionJobs.get(pending.prepared);
      let completion!: Promise<void>;
      const reconcile = async (): Promise<void> => {
        if (pendingTransferredCommits.get(sessionId) !== pending) return;
        if (disposed || hostExecutions.get(sessionId) !== pending.execution ||
            pending.execution.abort.signal.aborted || pending.execution.hostTurnId !== pending.hostTurnId ||
            hostTurnIds.get(sessionId) !== pending.hostTurnId || currentTurns.has(sessionId) ||
            preparingHostTurns.has(sessionId) || pending.prepared.id !== pending.preparationId ||
            pending.prepared.context.turnId !== pending.preparationTurnId ||
            pending.prepared.userObservationId !== pending.preparationUserMessageId ||
            pending.prepared.hostUserMessageId !== pending.hostUserMessageId) {
          expirePendingTransferredCommit(sessionId, pending);
          return;
        }

        let messages: OpencodeMessageWithParts[];
        try {
          messages = await readMessages(sessionId);
        } catch (error) {
          // A temporarily unavailable host transcript is not evidence that the
          // original completion changed. Retain the isolated unknown reference.
          reportError(options, error, "memory.transferred.reconcile.readMessages");
          return;
        }
        if (pendingTransferredCommits.get(sessionId) !== pending) return;
        if (disposed || hostExecutions.get(sessionId) !== pending.execution ||
            pending.execution.abort.signal.aborted || currentTurns.has(sessionId) ||
            preparingHostTurns.has(sessionId) ||
            messages.filter((message) => message.info.sessionID === sessionId && message.info.role === "user")
              .at(-1)?.info.id !== pending.hostUserMessageId) {
          expirePendingTransferredCommit(sessionId, pending);
          return;
        }
        const identity = hostCompletionIdentity(messages, sessionId, pending.hostUserMessageId);
        if (identity === undefined || identity.hostUserMessageId !== pending.hostUserMessageId ||
            identity.assistantMessageId !== pending.assistantMessageId || identity.completedAt !== pending.completedAt ||
            identity.finishReason !== "complete") {
          expirePendingTransferredCommit(sessionId, pending);
          return;
        }
        const result = await runtime.reconcileTransferredCommit(pending.prepared);
        if (result.status !== "unknown") expirePendingTransferredCommit(sessionId, pending);
      };
      completion = (priorCompletion ?? Promise.resolve()).then(reconcile).finally(() => {
        if (completionJobs.get(pending.prepared) === completion) completionJobs.delete(pending.prepared);
        if (pending.reconciliationJob === completion) pending.reconciliationJob = undefined;
      });
      pending.reconciliationJob = completion;
      completionJobs.set(pending.prepared, completion);
      return completion;
    };

    const reconcileHostError = (sessionId: string): Promise<void> => {
      const execution = hostExecutions.get(sessionId);
      if (execution === undefined || execution.abort.signal.aborted) return Promise.resolve();
      const existing = terminalChecks.get(sessionId);
      if (existing?.execution === execution) return existing.completion;
      // 1.18.22 can emit error/idle before cleanup persists the assistant error.
      // Re-read briefly if the matching update is missed. Time/idle alone never
      // authorize cancellation, and an old check cannot act on a newer turn.
      const completion = (async () => {
        for (const delay of [0, 25, 100, 250]) {
          if (delay > 0) await new Promise<void>((resolve) => setTimeout(resolve, delay));
          if (hostExecutions.get(sessionId) !== execution || execution.abort.signal.aborted) return;
          const messages = await readMessages(sessionId);
          if (hostExecutions.get(sessionId) !== execution || execution.abort.signal.aborted) return;
          const failed = messages.find(({ info }) => info.role === "assistant" && !info.summary &&
            info.sessionID === sessionId && info.parentID === execution.hostTurnId && info.error !== undefined);
          if (failed?.info.role === "assistant") {
            await abortHostTurn(sessionId, execution.hostTurnId, hostErrorTermination(failed.info.error));
            return;
          }
        }
      })();
      terminalChecks.set(sessionId, { execution, completion });
      return completion.finally(() => {
        if (terminalChecks.get(sessionId)?.execution === execution) terminalChecks.delete(sessionId);
      });
    };

    const readSessionActor = async (sessionId: string): Promise<SessionActor> => {
      const cached = sessionActors.get(sessionId);
      if (cached !== undefined) return cached;
      try {
        const response = await host.client.session.get({
          path: { id: sessionId },
          query: { directory: host.directory },
        });
        if (response.data === undefined) return { kind: "unknown" };
        const parentSessionId = response.data.parentID?.trim();
        const actor: Exclude<SessionActor, { kind: "unknown" }> = parentSessionId
          ? { kind: "subagent", parentSessionId }
          : { kind: "primary" };
        sessionActors.set(sessionId, actor);
        return actor;
      } catch {
        return { kind: "unknown" };
      }
    };
    const ignoreMemoryForSession = (sessionId: string): void => {
      clearTurnCaches(sessionId);
      hostTurnIds.delete(sessionId);
      preparationAttempts.delete(sessionId);
      preparationFailures.delete(sessionId);
    };

    return {
      dispose: async () => {
        disposed = true;
        // The host awaits this hook; event callbacks themselves are fire-and-forget.
        // Drain durable aborts before teardown can strand a prepared turn on disk.
        const results = await Promise.allSettled([...hostExecutions].map(([sessionId, execution]) =>
          abortHostTurn(sessionId, execution.hostTurnId, "Host plugin disposed")));
        const pending = await Promise.allSettled([...abortJobs]);
        for (const result of [...results, ...pending]) {
          if (result.status === "rejected") reportError(options, result.reason, "dispose.abort");
        }
      },
      tool: {
        memory_inspect: createMemoryInspectTool({
          engine,
          context: {
            entityId: options.config.entityId,
            timezone: options.config.timezone,
            application: "coding",
            purpose: "execute",
            narrativeProtocolId: options.config.memoryProtocol,
            narrativeProtocolVersion: "1",
            actorKind: "primary",
          },
          now,
          narrativeSpaceId: options.config.memoryProtocol,
          resolveSessionActor: readSessionActor,
        }),
      },
      "experimental.session.compacting": async (_input, _output) => {
        // The message transform still projects the active task for the host's compaction call.
      },

      "experimental.compaction.autocontinue": async (input, _output) => {
        const prepared = currentTurns.get(input.sessionID);
        if (prepared === undefined) return;
        try {
          const rotated = await runtime.rotateEpoch(prepared);
          if (currentTurns.get(input.sessionID) === prepared && !prepared.signal?.aborted) currentTurns.set(input.sessionID, rotated);
        } catch (error: unknown) {
          reportError(options, error, "experimental.compaction.autocontinue");
        }
      },

      "experimental.chat.system.transform": async (input, output) => {
        const actor = input.sessionID === undefined
          ? { kind: "unknown" } as const
          : await readSessionActor(input.sessionID);
        if (actor.kind !== "primary") {
          if (input.sessionID !== undefined) ignoreMemoryForSession(input.sessionID);
          return;
        }
        if (stableSystem !== undefined && !output.system.includes(stableSystem)) {
          output.system.push(stableSystem);
        }
        if (input.sessionID !== undefined) {
          const rendered = output.system.join("\n");
          systemPrompts.set(input.sessionID, {
            hash: hashContent(rendered),
            estimatedTokens: estimateTokens(rendered),
          });
          await recordPromptAudit(input.sessionID);
        }
      },

      "chat.message": async (input, output) => {
        if (disposed) return;
        const ongoing = preparingHostTurns.get(input.sessionID);
        if (ongoing?.messageId === output.message.id) return ongoing.completion;
        if (hostTurnIds.get(input.sessionID) === output.message.id && currentTurns.has(input.sessionID)) return;
        let settle!: () => void;
        const marker = {
          messageId: output.message.id,
          completion: new Promise<void>((resolve) => { settle = resolve; }),
        };
        preparingHostTurns.set(input.sessionID, marker);
        const { attempt, settled } = beginPreparation(input.sessionID, output.message.id);
        try {
          await settled;
          const actor = await readSessionActor(input.sessionID);
          if (actor.kind !== "primary") {
            ignoreMemoryForSession(input.sessionID);
            return;
          }
          if (preparationAttempts.get(input.sessionID) !== attempt) return;
          const observation = observationFromChatMessage(input, output, {
            entityId: options.config.entityId,
            timezone: options.config.timezone,
            application: "coding",
            purpose: "execute",
            narrativeSpaceId: options.config.memoryProtocol,
            narrativeProtocolId: options.config.memoryProtocol,
            narrativeProtocolVersion: "1",
            actorKind: "primary",
            now,
          });
          if (observation === undefined) return;
          foregroundPrimarySessionId = input.sessionID;
          const execution = hostExecutions.get(input.sessionID)!;
          const turnInput: TurnInput = {
            signal: execution.abort.signal,
            context: observation.context,
            userObservation: observation,
            transcript: transcriptFromMessages([{ info: output.message, parts: output.parts }]),
          };
          execution.input = turnInput;
          const messages = await readMessages(input.sessionID);
          if (preparationAttempts.get(input.sessionID) !== attempt) return;
          const withCurrent = messages.some((message) => message.info.id === output.message.id)
            ? messages
            : [...messages, { info: output.message, parts: output.parts }];
          turnInput.transcript = transcriptFromMessages(withCurrent);
          const prepared = await runtime.prepare(turnInput);
          prepared.hostUserMessageId = output.message.id;
          if (preparationAttempts.get(input.sessionID) === attempt) {
            currentTurns.set(input.sessionID, prepared);
          }
        } catch (error: unknown) {
          reportError(options, failPreparation(
            input.sessionID, output.message.id, `opencode-message-${output.message.id}`, attempt, error,
          ), "chat.message");
        } finally {
          settle();
          if (preparingHostTurns.get(input.sessionID) === marker) preparingHostTurns.delete(input.sessionID);
        }
      },

      "experimental.chat.messages.transform": async (_input, output) => {
        try {
          const sessionId = getSessionId(output.messages);
          const latestUser = getLatestUserMessage(output.messages);
          if (sessionId === undefined || latestUser === undefined) return;
          const actor = await readSessionActor(sessionId);
          if (actor.kind !== "primary") {
            ignoreMemoryForSession(sessionId);
            replaceMessagesInPlace(output.messages, removeGeneratedFrames(output.messages));
            return;
          }
          const failure = preparationFailures.get(sessionId);
          if (failure !== undefined) {
            await renderPreparationFailure(sessionId, latestUser.info.id, output.messages, failure);
            return;
          }
          // Clarification turns use synthetic IDs, but remain bound to their host user turn.
          if (hostTurnIds.get(sessionId) !== latestUser.info.id) {
            replaceMessagesInPlace(output.messages, removeGeneratedFrames(output.messages));
            return;
          }
          const ongoingRefresh = refreshJobs.get(sessionId);
          if (ongoingRefresh !== undefined) await ongoingRefresh;
          let prepared = currentTurns.get(sessionId)
            ?? await runtime.getPrepared(sessionId, `opencode-message-${latestUser.info.id}`);
          if (prepared !== undefined && currentTurns.get(sessionId) === prepared) {
            const previous = prepared;
            const execution = hostExecutions.get(sessionId);
            const attempt = preparationAttempts.get(sessionId);
            let refresh!: Promise<void>;
            refresh = (async () => {
              try {
                // Core owns the new head and pending effects. This adapter only
                // supplies host evidence before each model invocation.
                const updated = await runtime.refresh(previous, transcriptFromMessages(output.messages));
                if (currentTurns.get(sessionId) !== previous || execution?.abort.signal.aborted) return;
                updated.hostUserMessageId = previous.hostUserMessageId;
                currentTurns.set(sessionId, updated);
                if (updated !== previous) {
                  for (const [key, owner] of toolOwners) if (owner === previous) toolOwners.set(key, updated);
                  messagePrompts.delete(sessionId);
                  messageFrameIds.delete(sessionId);
                  messageProjections.delete(sessionId);
                  currentProjections.delete(sessionId);
                }
              } catch (error) {
                if (attempt !== undefined && hostExecutions.get(sessionId) === execution && !execution?.abort.signal.aborted) {
                  failPreparation(sessionId, latestUser.info.id, previous.userObservationId, attempt, error);
                  reportError(options, error, "memory.refresh");
                }
              } finally {
                if (refreshJobs.get(sessionId) === refresh) refreshJobs.delete(sessionId);
              }
            })();
            refreshJobs.set(sessionId, refresh);
            await refresh;
            const refreshFailure = preparationFailures.get(sessionId);
            if (refreshFailure !== undefined && hostTurnIds.get(sessionId) === latestUser.info.id) {
              await renderPreparationFailure(sessionId, latestUser.info.id, output.messages, refreshFailure);
              return;
            }
            prepared = currentTurns.get(sessionId);
            if (prepared === undefined || hostTurnIds.get(sessionId) !== latestUser.info.id || prepared.signal?.aborted) {
              replaceMessagesInPlace(output.messages, removeGeneratedFrames(output.messages));
              return;
            }
            const invocationId = deriveInvocationId(output.messages);
            if (invocationId === undefined) return;
            const actorId = latestUser.info.role === "user"
              ? latestUser.info.agent
              : prepared.context.actorId ?? "primary";
            const visibilityKey = hashContent([
              prepared.context.actorKind ?? "primary",
              actorId,
              prepared.taskId,
            ].join("\0"));
            const projection = await runtime.prepareInvocation({
              context: {
                sessionId,
                turnId: latestUser.info.id,
                invocationId,
                actorId,
                actorKind: prepared.context.actorKind ?? "primary",
                purpose: "model",
                taskId: prepared.taskId,
                segmentId: prepared.segmentId,
                epochId: prepared.epochId,
                visibilityKey,
                executionSpaceId: prepared.context.narrativeSpaceId,
              },
              hostMessageIds: output.messages.map((message) => message.info.id),
            });
            if (projection === undefined) {
              replaceMessagesInPlace(output.messages, removeGeneratedFrames(output.messages));
              return;
            }
            // Prompt projection reads the already prepared state.  Do not use
            // lifecycle `open` here: rendering must not provision a space or
            // move session focus while it only needs the visible turn list.
            const document = await engine.openSnapshot(prepared.context);
            if (currentTurns.get(sessionId) !== prepared) {
              replaceMessagesInPlace(output.messages, removeGeneratedFrames(output.messages));
              return;
            }
            const turns = document.sessions.flatMap((session) => session.turns);
            const inputMessageIds = output.messages.map((message) => message.info.id);
            applyPromptProjectionInPlace(output.messages, projection, turns);
            const projectedMessageIds = output.messages.map((message) => message.info.id);
            const projectedIds = new Set(projectedMessageIds);
            messageProjections.set(sessionId, {
              inputMessageIds,
              projectedMessageIds,
              removedMessageIds: inputMessageIds.filter((id) => !projectedIds.has(id)),
            });
            currentProjections.set(sessionId, projection);
            messageFrameIds.set(sessionId, getInjectedFrameIds(output.messages));
            const messagePrompt = summarizeOpencodePrompt(output.messages);
            messagePrompts.set(sessionId, {
              hash: messagePrompt.promptHash,
              estimatedTokens: messagePrompt.estimatedTokens,
            });
          } else replaceMessagesInPlace(output.messages, removeGeneratedFrames(output.messages));
        } catch (error: unknown) {
          reportError(options, error, "experimental.chat.messages.transform");
        }
      },

      "tool.execute.before": async (input, output) => {
        const prepared = currentTurns.get(input.sessionID);
        if (prepared === undefined || prepared.signal?.aborted) return;
        toolOwners.set(`${input.sessionID}:${input.callID}`, prepared);
        if (input.tool !== "question") return;
        try {
          const origin = await runtime.registerHostClarification(prepared, input.callID, JSON.stringify(output.args));
          if (origin !== undefined && currentTurns.get(input.sessionID) === prepared && !prepared.signal?.aborted) {
            questionOwners.set(`${input.sessionID}:${input.callID}`, { prepared, origin });
          }
        } catch (error) {
          reportError(options, error, "tool.execute.before");
          // A failed ownership check must not leave a guessed memory effect
          // eligible for a later host-success commit. Business response remains
          // the host's responsibility; only this module turn is aborted.
          if (currentTurns.get(input.sessionID) === prepared) {
            try {
              await abortHostTurn(input.sessionID, hostTurnIds.get(input.sessionID) ?? prepared.context.turnId, error);
            } catch (abortError) {
              reportError(options, abortError, "memory.question.abort");
            }
          }
        }
      },

      "tool.execute.after": async (input, output) => {
        try {
          const ownerKey = `${input.sessionID}:${input.callID}`;
          const recordedOwner = toolOwners.get(ownerKey);
          toolOwners.delete(ownerKey);
          const prepared = recordedOwner;
          if (prepared === undefined || currentTurns.get(input.sessionID) !== prepared) return;
          const questionOwner = questionOwners.get(`${input.sessionID}:${input.callID}`);
          // Never assign an unbound/late question answer to the latest request.
          if (input.tool === "question" && (questionOwner?.prepared !== prepared || prepared.signal?.aborted)) return;
          const observation = observationFromToolResult(
            input,
            output,
            prepared.context,
            now(),
          );
          const existing = toolObservations.get(input.sessionID) ?? [];
          if (!existing.some((item) => item.id === observation.id)) existing.push(observation);
          toolObservations.set(input.sessionID, existing);
          await runtime.recordObservation(prepared, observation);
          if (currentTurns.get(input.sessionID) !== prepared) return;

          const clarification = observationFromQuestionAnswer(
            input,
            output,
            prepared.context,
            now(),
            prepared.decision.candidateDecision?.status === "needs_clarification"
              ? prepared.decision.candidateDecision.action : undefined,
            questionOwner?.origin,
          );
          if (
            clarification !== undefined &&
            questionOwner !== undefined &&
            !clarificationAnswerCalls.has(`${input.sessionID}:${input.callID}`)
          ) {
            await runtime.consumeClarification(prepared, clarification);
            // Close the unresolved control turn before preparing the answer
            // as a new semantic turn so the
            // original candidate frame cannot remain the active projection.
            await runtime.finish(prepared, {
              observations: [observation],
              finishReason: "tool",
            });
            if (currentTurns.get(input.sessionID) !== prepared) return;
            existing.push(clarification);
            toolObservations.set(input.sessionID, existing);
            const hostTurnId = hostTurnIds.get(input.sessionID) ?? prepared.context.turnId;
            // The answer is a new semantic turn within the original host response.
            // Keep hostTurnId for assistant events, but audit the actual successor.
            const { attempt, settled } = beginPreparation(input.sessionID, hostTurnId, clarification.context.turnId, clarification.id);
            try {
              await settled;
              const messages = await readMessages(input.sessionID);
              if (preparationAttempts.get(input.sessionID) !== attempt) return;
              const execution = hostExecutions.get(input.sessionID)!;
              const turnInput: TurnInput = {
                signal: execution.abort.signal,
                context: clarification.context,
                userObservation: clarification,
                transcript: transcriptFromMessages(messages),
              };
              execution.input = turnInput;
              const clarified = await runtime.prepare(turnInput);
              clarified.hostUserMessageId = hostTurnId;
              if (preparationAttempts.get(input.sessionID) === attempt) {
                currentTurns.set(input.sessionID, clarified);
                toolObservations.set(input.sessionID, [clarification]);
                clarificationAnswerCalls.add(`${input.sessionID}:${input.callID}`);
              }
            } catch (error: unknown) {
              throw failPreparation(input.sessionID, hostTurnId, clarification.id, attempt, error);
            }
          }
        } catch (error: unknown) {
          reportError(options, error, "tool.execute.after");
        }
      },

      event: async ({ event }) => {
        try {
          if (event.type === "message.updated" && event.properties.info.role === "assistant" &&
              !event.properties.info.summary && event.properties.info.error !== undefined) {
            const info = event.properties.info;
            await abortHostTurn(info.sessionID, info.parentID, hostErrorTermination(info.error));
            return;
          }
          if (event.type === "session.deleted") {
            const sessionId = event.properties.info.id;
            const execution = hostExecutions.get(sessionId);
            if (execution !== undefined) await abortHostTurn(sessionId, execution.hostTurnId,
              { outcome: "aborted", cause: "session_switch" } satisfies TurnTermination);
            sessionActors.delete(sessionId);
            hostTurnIds.delete(sessionId);
            preparationFailures.delete(sessionId);
            if (foregroundPrimarySessionId === sessionId) foregroundPrimarySessionId = undefined;
            return;
          }
          if (event.type === "tui.command.execute" && event.properties.command === "session.new") {
            const previousSessionId = foregroundPrimarySessionId;
            foregroundPrimarySessionId = undefined;
            if (previousSessionId !== undefined) {
              const execution = hostExecutions.get(previousSessionId);
              if (execution !== undefined) await abortHostTurn(previousSessionId, execution.hostTurnId, "Session boundary");
              await runtime.closeSessionSegment({
                entityId: options.config.entityId,
                timezone: options.config.timezone,
                sessionId: previousSessionId,
                turnId: `opencode-session-new-${previousSessionId}`,
                application: "coding",
                purpose: "execute",
                narrativeSpaceId: options.config.memoryProtocol,
                narrativeProtocolId: options.config.memoryProtocol,
                narrativeProtocolVersion: "1",
                actorKind: "primary",
                now: now(),
              }, "suspended");
            }
            return;
          }
          if (event.type === "session.idle" || event.type === "session.status" && event.properties.status.type === "idle") {
            const sessionId = event.properties.sessionID;
            const execution = hostExecutions.get(sessionId);
            const newerExecution = () => hostExecutions.has(sessionId) && hostExecutions.get(sessionId) !== execution;
            const prepared = currentTurns.get(sessionId);
            if (pendingTransferredCommits.has(sessionId)) await reconcilePendingTransferredCommit(sessionId);
            else await finishHostTurn(sessionId);
            if (newerExecution()) return;
            if (currentTurns.has(event.properties.sessionID) || preparingHostTurns.has(event.properties.sessionID)) {
              await reconcileHostError(event.properties.sessionID);
              if (newerExecution()) return;
              if (currentTurns.has(event.properties.sessionID) || preparingHostTurns.has(event.properties.sessionID)) return;
            }
            if (prepared?.context.actorKind === "subagent") {
              void runtime.closeSegment(prepared, "completed").catch((error: unknown) => {
                reportError(options, error, "subagent.closeSegment");
              });
            }
            for (const callId of [...clarificationAnswerCalls]) {
              if (callId.startsWith(`${event.properties.sessionID}:`)) {
                clarificationAnswerCalls.delete(callId);
              }
            }
            systemPrompts.delete(event.properties.sessionID);
            messagePrompts.delete(event.properties.sessionID);
            messageFrameIds.delete(event.properties.sessionID);
            currentProjections.delete(event.properties.sessionID);
            return;
          }
          if (event.type === "session.error" && event.properties.sessionID !== undefined) {
            await reconcileHostError(event.properties.sessionID);
          }
        } catch (error: unknown) {
          reportError(options, error, `event:${event.type}`);
        }
      },
    };
  };
}

function hostErrorTermination(error: unknown): TurnTermination {
  // MessageAbortedError proves an interrupted host turn, not who cancelled it.
  return typeof error === "object" && error !== null && "name" in error && error.name === "MessageAbortedError"
    ? { outcome: "aborted", cause: "unknown" }
    : { outcome: "failed", cause: "host_error" };
}

async function finishSession(
  sessionId: string,
  currentTurns: Map<string, PreparedTurn>,
  toolObservations: Map<string, Observation[]>,
  readMessages: (sessionId: string) => Promise<OpencodeMessageWithParts[]>,
  runtime: SessionRuntime,
  hostUserMessageId?: string,
  notifyOperation?: (prepared: PreparedTurn, result: TurnResult) => Promise<void>,
  commitRetries = new Set<PreparedTurn>(),
): Promise<FinishSessionOutcome | undefined> {
  const prepared = currentTurns.get(sessionId);
  if (prepared === undefined) return;
  const messages = await readMessages(sessionId);
  if (currentTurns.get(sessionId) !== prepared || prepared.signal?.aborted) return;
  const hostId = hostUserMessageId ?? prepared.hostUserMessageId ?? prepared.userObservationId.replace(/^opencode-message-/u, "");
  if (messages.filter((message) => message.info.sessionID === sessionId && message.info.role === "user").at(-1)?.info.id !== hostId) return;
  const output = turnOutputFromSession(
    messages,
    { ...prepared, hostUserMessageId: hostUserMessageId ?? prepared.hostUserMessageId },
    toolObservations.get(sessionId) ?? [],
  );
  if (output === undefined) return;
  let transferredUnknown: HostCompletionIdentity | undefined;
  if (output.finishReason === "error" || output.finishReason === "aborted") {
    for (const observation of output.observations) await runtime.recordObservation(prepared, observation);
    await runtime.abort(prepared, output.finishReason);
  } else {
    let result: TurnResult;
    try {
      result = commitRetries.has(prepared) ? await runtime.recover(prepared, output) : await runtime.finish(prepared, output);
    } catch (error) {
      if (currentTurns.get(sessionId) === prepared && !prepared.signal?.aborted) commitRetries.add(prepared);
      throw error;
    }
    if (output.finishReason === "complete" && result.operationResult?.status === "unknown" &&
        result.lifecycle?.commitStatus === "unknown" &&
        runtime.hasPendingTransferredCommitReconciliation(prepared)) {
      const identity = hostCompletionIdentity(messages, sessionId, hostId);
      if (identity !== undefined) transferredUnknown = identity;
    }
    await notifyOperation?.(prepared, result);
    if (result.commitRecovery === "revalidate_original_turn") {
      if (currentTurns.get(sessionId) === prepared && !prepared.signal?.aborted) commitRetries.add(prepared);
      return; // Keep original ownership for a later, explicitly re-entered host completion.
    }
  }
  commitRetries.delete(prepared);
  if (currentTurns.get(sessionId) === prepared) {
    currentTurns.delete(sessionId);
    toolObservations.delete(sessionId);
  }
  return transferredUnknown === undefined ? {} : { transferredUnknown };
}

function hostCompletionIdentity(
  messages: readonly OpencodeMessageWithParts[],
  sessionId: string,
  hostUserMessageId: string,
): HostCompletionIdentity | undefined {
  const assistants = messages.filter(({ info }) => info.role === "assistant" &&
    info.parentID === hostUserMessageId && info.sessionID === sessionId && !info.summary);
  const last = assistants.at(-1);
  if (last?.info.role !== "assistant" || last.info.error !== undefined ||
      last.info.time.completed === undefined || last.info.finish !== "stop" ||
      assistants.some(({ parts }) => parts.some((part) => part.type === "tool" &&
        (part.state.status === "pending" || part.state.status === "running")))) return undefined;
  return {
    hostUserMessageId,
    assistantMessageId: last.info.id,
    completedAt: last.info.time.completed,
    finishReason: "complete",
  };
}

function reportError(
  options: OpencodeMemoryPluginOptions,
  error: unknown,
  operation: string,
): void {
  if (options.onError !== undefined) {
    options.onError(error, operation);
    return;
  }
  const errorType = error instanceof Error ? error.name : "UnknownError";
  const detail = error instanceof TurnPreparationError ? ` ${JSON.stringify(error.diagnostic)}` : "";
  console.error(`[mem-module] ${operation} failed (${errorType})${detail}`);
}

export type OpencodeHostMessage = { info: Message; parts: Part[] };
export type OpencodeHostEvent = Event;
