export class MemoryError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = new.target.name;
  }
}

export class DocumentValidationError extends MemoryError {
  constructor(message: string, options?: ErrorOptions, readonly validationPath?: string) {
    super(message, options);
  }
}
export class UnsupportedSchemaVersionError extends DocumentValidationError {}
export class EntityMismatchError extends DocumentValidationError {}
export class MemoryNotFoundError extends MemoryError {}
export class PersistenceError extends MemoryError {}
export class InvalidMemoryOperationError extends MemoryError {}
export class TurnCancelledError extends MemoryError {}

export type TurnPreparationPhase =
  | "host_input" | "open" | "await_commit" | "save_observation"
  | "understand" | "resolve_references" | "apply_decision" | "route"
  | "linked_task" | "ground_comparison" | "build_view" | "compose"
  | "save_turn" | "audit";

export type TurnPreparationFailureCategory =
  | "model_timeout"
  | "model_transport"
  | "model_response"
  | "cancelled"
  | "internal";

export interface TurnPreparationDiagnostic {
  phase: TurnPreparationPhase;
  sessionId: string;
  turnId: string;
  userObservationId: string;
  spaceId?: string;
  errorType: string;
  validationPath?: string;
}

/** Deliberately excludes original messages, causes, Raw and provider responses. */
export class TurnPreparationError extends MemoryError {
  constructor(readonly diagnostic: TurnPreparationDiagnostic) {
    super(`Memory turn preparation failed (${diagnostic.phase}, ${diagnostic.errorType}` +
      `${diagnostic.validationPath === undefined ? "" : `, ${diagnostic.validationPath}`})`);
  }
}

export function preparationError(
  error: unknown,
  identity: Omit<TurnPreparationDiagnostic, "errorType" | "validationPath">,
): TurnPreparationError {
  if (error instanceof TurnPreparationError) return error;
  const knownTypes = new Set([
    "Error", "TypeError", "RangeError", "DocumentValidationError",
    "UnsupportedSchemaVersionError", "EntityMismatchError", "MemoryNotFoundError",
    "PersistenceError", "InvalidMemoryOperationError", "LlmTransportError", "LlmTimeoutError",
    "LlmResponseError", "LlmEmptyResponseError", "LlmInvalidJsonError", "LlmSchemaError", "TurnCancelledError",
  ]);
  const errorType = error instanceof Error && knownTypes.has(error.name) ? error.name : "UnknownError";
  const validationPath = error instanceof DocumentValidationError &&
    error.validationPath !== undefined &&
    error.validationPath.length <= 512 &&
    /^[A-Za-z][A-Za-z0-9_]*(?:\[\d*\]|\.[A-Za-z][A-Za-z0-9_]*)*$/u.test(error.validationPath)
    ? error.validationPath : undefined;
  return new TurnPreparationError({
    ...identity,
    errorType,
    ...(validationPath === undefined ? {} : { validationPath }),
  });
}

/** Stable, user-facing grouping for diagnostics. Keep provider details out of prompts. */
export function preparationFailureCategory(errorType: string): TurnPreparationFailureCategory {
  if (errorType === "LlmTimeoutError") return "model_timeout";
  if (errorType === "LlmTransportError") return "model_transport";
  if (errorType === "LlmResponseError" || errorType === "LlmEmptyResponseError" ||
      errorType === "LlmInvalidJsonError" || errorType === "LlmSchemaError") return "model_response";
  if (errorType === "TurnCancelledError" || errorType === "AbortError") return "cancelled";
  return "internal";
}

export function preparationFailureGuidance(errorType: string): string {
  switch (preparationFailureCategory(errorType)) {
    case "model_timeout":
      return "The memory model did not answer before the request deadline. Retry the original request later; do not claim memory processing succeeded.";
    case "model_transport":
      return "The memory model or network connection failed. Retry the original request when the service is available; do not claim memory processing succeeded.";
    case "model_response":
      return "The memory model returned an unusable response. Do not retry a confirmation or invent a memory result; the user may resend the original request.";
    case "cancelled":
      return "Memory processing was cancelled for this turn. Do not claim a new memory effect.";
    case "internal":
      return "Memory processing stopped because of an internal error. Do not claim a new memory effect; the user may retry the original request.";
  }
}
