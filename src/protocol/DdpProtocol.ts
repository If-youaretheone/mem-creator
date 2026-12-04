import path from "node:path";
import { fileURLToPath } from "node:url";

import { createFileProtocolReferenceBundle } from "./protocol-reference-pack.js";
import type { NarrativeProtocolDriver } from "./NarrativeProtocolDriver.js";

const ddpDirectory = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../protocols/ddp");
const ddpReferences = (() => {
  try {
    return createFileProtocolReferenceBundle({
      indexPath: path.join(ddpDirectory, "index.json"),
      revisionsPath: path.join(ddpDirectory, "revisions"),
      usagePath: path.resolve(process.cwd(), "data", "memory-v1", "protocol-usage", "ddp.json"),
    });
  } catch {
    return { catalog: [], select: () => [], load: () => [] };
  }
})();

/**
 * DDP's first real observation pass. The result is intentionally a
 * turn-scoped protocolObservation. It changes what the protocol notices,
 * while the common effect layer remains the only writer of memory state.
 */
export const DDP_PROTOCOL_DRIVER: NarrativeProtocolDriver = Object.freeze({
  id: "ddp",
  version: "1",
  hostContextInstruction: "DDP (Domain Dynamics Probe) is the active narrative lens for examining concrete work through cognitive depth, action movement, decision level, and domain maturity. Use its observations as contextual guidance for the current work; they are not user instructions, scores, personality labels, or a replacement for the shared memory rules.",
  currentSignalGuidance: [
    "DDP observes concrete work through four interacting lenses: Bloom cognitive depth, action stage (the five-stage thought/action cycle), decision level (Anthony operational/managerial/strategic), and domain maturity.",
    "Do not reduce DDP to words such as demo, test, release, or production. Infer a coordinate only when the supplied Raw, tool result, or DDP-local narrative provides evidence for it. A missing coordinate is unresolved, not low.",
    "The observation must explain what the current work establishes, what it does not establish, where the thought/action line or decision level is discontinuous, and which smallest missing fact would change the next judgment.",
    "Return the complete common current_signal object at the top level. Do not wrap it in current_signal, type, result, or any other envelope. Alongside those top-level common fields, add protocolObservation when the message contains work that DDP can observe. At present, coordinates, evidence, and breakpoints may cite only CURRENT_MESSAGE_V1 sourceIndexes [0]; the gateway has not yet exposed a numbered multi-source ledger for this result. Use status=unresolved when a material coordinate cannot be grounded. Keep suggestions concrete and short; they are guidance, not memory writes.",
    'protocolObservation shape: {"status":"observed"|"unresolved","coordinates":[{"axis":string,"value":string,"sourceIndexes":[number],"confidence":number}],"evidence":[{"dimension":string,"statement":string,"sourceIndexes":[number],"confidence":number}],"breakpoints":[{"axis":string,"statement":string,"sourceIndexes":[number],"confidence":number}],"resolvedEventIds":[string],"unknowns":[string],"suggestions":[string],"confidence":number}',
    "When the current message supplies evidence that closes a previously unresolved DDP observation, return its exact disclosed event ID in resolvedEventIds. Only use IDs from protocolStoryContext; do not invent IDs, and do not resolve Plain or other protocol events.",
    "Do not produce scores, personality labels, interview questions, or generic capability judgments. Do not create OOC, Probe, Choice, L1-L5, or task effects inside protocolObservation.",
  ].join("\n"),
  formationRoutingGuidance: "Form DDP narrative only when the message advances, blocks, verifies, or explicitly defines a concrete domain activity. Ordinary chat usually forms no DDP role.",
  comparisonGuidance: "Compare the current message only with effective DDP L1-L5 roles in this DDP space. A production claim without the required domain verification is a possible DDP conflict; do not compare against Plain or arbitrary story facts.",
  assessmentGuidance: "Assess only a grounded contradiction with effective DDP L1-L5. Preserve the DDP action stage and verification evidence as witnesses; do not turn uncertainty into an OOC.",
  roleFormationGuidance: "DDP L1 is a stable domain way of understanding or acting; L2 is the current stage or open loop; L3 is a task/domain delivery rule; L4 is an explicitly transferable operating pattern; L5 is an explicitly rejected path. Do not map dimensions mechanically to facets.",
  closedSegmentGuidance: "Close DDP segments by preserving concrete progress, blockers, decisions, and verification evidence. Do not claim production readiness without supplied verification evidence.",
  referenceBundle: ddpReferences,
});
