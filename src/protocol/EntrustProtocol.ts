import type { MemoryProtocol } from "./MemoryProtocol.js";
import {
  createLlmMemoryProtocol,
  PLAIN_PROTOCOL_DRIVER,
  type LlmMemoryProtocolOptions,
} from "./LlmMemoryProtocol.js";
import {
  NarrativeProtocolRegistry,
  type NarrativeProtocolDriver,
} from "./NarrativeProtocolDriver.js";

export interface EntrustProtocolOptions extends Omit<LlmMemoryProtocolOptions, "driverRegistry"> {
  drivers?: readonly NarrativeProtocolDriver[];
}

/** Stage 2's protocol-driven cognition gateway over the single proven LLM path. */
export function createEntrustProtocol(options: EntrustProtocolOptions): MemoryProtocol {
  const { drivers = [], ...llmOptions } = options;
  const driverRegistry = new NarrativeProtocolRegistry([
    PLAIN_PROTOCOL_DRIVER,
    ...drivers,
  ]);
  const protocol = createLlmMemoryProtocol({ ...llmOptions, driverRegistry });
  return { ...protocol, id: "entrust-v1" };
}
