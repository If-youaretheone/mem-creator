import { hashContent } from "./memory-tape.js";

export function structuralTaskId(sessionId: string, observationId: string): string {
  return `task_${hashContent(`${sessionId}\0${observationId}`).slice(0, 24)}`;
}

export function initialTaskEpochId(taskId: string): string {
  return `epoch_${hashContent(`${taskId}\0initial`).slice(0, 24)}`;
}
