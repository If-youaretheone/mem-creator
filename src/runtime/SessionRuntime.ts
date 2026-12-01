import type { PromptFlowController } from "../prompt-flow/PromptFlowController.js";
import type {
  PreparedTurn,
  InvocationInput,
  PromptProjection,
  TurnInput,
  TurnOutput,
  TurnResult,
  TransferredCommitReconciliation,
} from "../prompt-flow/types.js";
import type { InvocationMemoryRead, Observation, TurnContext } from "../core/types.js";

export class SessionRuntime {
  constructor(private readonly controller: PromptFlowController) {}

  prepare(input: TurnInput): Promise<PreparedTurn> {
    return this.controller.prepareTurn(input);
  }

  refresh(prepared: PreparedTurn, transcript: TurnInput["transcript"]): Promise<PreparedTurn> {
    return this.controller.refreshTurn(prepared, transcript);
  }

  finish(prepared: PreparedTurn, output: TurnOutput): Promise<TurnResult> {
    return this.controller.finishTurn(prepared, output);
  }

  recover(prepared: PreparedTurn, output: TurnOutput): Promise<TurnResult> {
    return this.controller.recoverTurn(prepared, output);
  }

  reconcileTransferredCommit(prepared: PreparedTurn): Promise<TransferredCommitReconciliation> {
    return this.controller.reconcileTransferredCommit(prepared);
  }

  hasPendingTransferredCommitReconciliation(prepared: PreparedTurn): boolean {
    return this.controller.hasPendingTransferredCommitReconciliation(prepared);
  }

  revokeTransferredCommitReconciliation(prepared: PreparedTurn): void {
    this.controller.revokeTransferredCommitReconciliation(prepared);
  }

  registerClarification(prepared: PreparedTurn, callId: string, question: string) {
    return this.controller.registerClarification(prepared, callId, question);
  }

  registerHostClarification(prepared: PreparedTurn, callId: string, question: string) {
    return this.controller.registerHostClarification(prepared, callId, question);
  }

  consumeClarification(prepared: PreparedTurn, answer: Observation): Promise<void> {
    return this.controller.consumeClarification(prepared, answer);
  }

  operationNotification(prepared: PreparedTurn, status?: "delivered" | "failed"): Promise<boolean> {
    return this.controller.operationNotification(prepared, status);
  }

  abort(prepared: PreparedTurn, error: unknown): Promise<void> {
    return this.controller.abortTurn(prepared, error);
  }

  abortInput(input: TurnInput, error: unknown): Promise<void> {
    return this.controller.abortInput(input, error);
  }

  getPrepared(sessionId: string, messageId: string): Promise<PreparedTurn> | undefined {
    return this.controller.getPreparedTurn(sessionId, messageId);
  }

  prepareInvocation(input: InvocationInput): Promise<PromptProjection | undefined> {
    return this.controller.prepareInvocation(input);
  }

  awaitPendingCommit(sessionId: string): Promise<void> {
    return this.controller.awaitPendingCommit(sessionId);
  }

  awaitConsolidation(segmentId: string): Promise<void> {
    return this.controller.awaitConsolidation(segmentId);
  }

  recordObservation(prepared: PreparedTurn, observation: Observation): Promise<string[]> {
    return this.controller.recordObservation(prepared, observation);
  }

  closeSegment(
    prepared: PreparedTurn,
    status: "suspended" | "completed" | "compressed" = "completed",
  ): Promise<string | undefined> {
    return this.controller.closeSegment(prepared, status);
  }

  closeSessionSegment(
    context: TurnContext,
    status: "suspended" | "completed" | "compressed" = "suspended",
  ): Promise<string | undefined> {
    return this.controller.closeSessionSegment(context, status);
  }

  rotateEpoch(prepared: PreparedTurn): Promise<PreparedTurn> {
    return this.controller.rotateEpoch(prepared);
  }

  recordPromptInjection(
    prepared: PreparedTurn,
    input: {
      invocationId?: string;
      visibilityKey?: string;
      frameIds: string[];
      promptHash: string;
      estimatedTokens: number;
      visibleTaskIds?: string[];
      contextTaskIds?: string[];
      historyTaskIds?: string[];
      messageProjection?: {
        inputMessageIds: string[];
        projectedMessageIds: string[];
        removedMessageIds: string[];
      };
      memoryRead?: InvocationMemoryRead;
    },
  ): Promise<void> {
    return this.controller.recordPromptInjection(prepared, input);
  }
}
