import type { DshSessionEvent } from "./event-bridge.js";

export interface DshSessionQueryLike {
  readSurface(sessionId: string): Promise<{
    session: { id: string; origin?: string };
    events: readonly DshSessionEvent[];
  }>;
}
