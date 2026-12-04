import { z } from "zod";
import type { HostClarificationResolution } from "./MemoryProtocol.js";

/** Shared by the model adapter and controller, including custom protocols. */
export function validateHostClarificationResolution(value: unknown, allowedIds: ReadonlySet<string>): HostClarificationResolution {
  const parsed = z.object({ binding: z.enum(["bound", "unbound"]), entryIds: z.array(z.string().min(1)),
    reason: z.string().trim().min(1) }).strict().parse(value);
  if (parsed.binding === "unbound") {
    if (parsed.entryIds.length > 0) throw new Error("unbound host clarification cannot name entries");
    return { binding: "unbound", entryIds: [], reason: parsed.reason };
  }
  if (parsed.entryIds.length === 0) throw new Error("bound host clarification requires entryIds");
  if (parsed.entryIds.some((id) => !allowedIds.has(id))) throw new Error("host clarification returned an unknown or ineligible entryId");
  if (new Set(parsed.entryIds).size !== parsed.entryIds.length) throw new Error("host clarification returned duplicate entryIds");
  return { binding: "bound", entryIds: parsed.entryIds, reason: parsed.reason };
}
