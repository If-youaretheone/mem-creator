import { z } from "zod";
import { normalizeTurnOperations, normalizedOperations, normalizedAnswers, formationHintOf, clarificationEntries, registeredOutcome } from "./operation-normalization.js";
import { eventSourcesAvailable, isCurrentDecisionRecord, resolveCurrentDecisions } from "../core/decision-events.js";

import type { MemoryDocument, MemoryUnit } from "../core/types.js";
import { hashContent } from "../core/memory-tape.js";
import {
  createSpaceNarrativeRef,
  visiblePendingProbeRecords,
  visibleResolvedProbeRecords,
} from "../core/narrative-assessments.js";
import {
  bindNarrativePatches,
  getNarrativeSpace,
  getNarrativeState,
  projectNarrativeSpace,
  resolveNarrativeSpaceId,
} from "../core/narrative-spaces.js";
import { getLatestCheckpoint } from "../core/narrative.js";
import { renderNarrativeEventSummary } from "../core/timeline.js";
import { isNarrativeItemEffective, narrativeCandidateReason, narrativeItemEffectiveState, narrativePublicationIssues } from "../core/narrative-roles.js";
import { LlmError, LlmInvalidJsonError, LlmSchemaError, type LlmClient, type LlmPurposePolicies } from "../llm/types.js";
import { resolveLlmPolicy } from "../llm/types.js";
import type {
  CognitionInput,
  CognitionResult,
  GroundedComparisonInput,
  GroundedComparisonResult,
  MemoryCatalogItem,
  MemoryProtocol,
  HostClarificationRequest,
  HostClarificationResolution,
  NarrativeComparisonProposal,
  ProtocolClosedSegmentInput,
  ProtocolTurnInput,
  ProtocolUpdate,
} from "./MemoryProtocol.js";
import { validateHostClarificationResolution } from "./host-clarification.js";
import {
  DEFAULT_CONFIDENCE_POLICY,
  materializeClosedSegmentResult,
  materializeBeforeTurnDecision,
  isExactOperationOnly,
  mergeProbeResolutionInputs,
  materializeComparisonDecisionEffects,
  materializeProtocolObservationEvent,
  parseSegmentUnderstanding,
  parseRoleFormationUnderstanding,
  parseNarrativeComparisonUnderstanding,
  parseTurnUnderstanding,
  selectClosedSegmentCoverageEvents,
  selectClosedSegmentDependencyEvents,
  selectClosedSegmentRules,
  materializeNarrativeComparison,
  type ProtocolObservationProposal,
  type ConfidencePolicy,
  type FormationMode,
  type TurnUnderstanding,
} from "./semantic-decision.js";
import { operationOutcome, indexOperationEffects } from "./operation-outcomes.js";
import { projectStoryQueryIntent } from "./story-query-intent.js";
import { canonicalSpecJson } from "./narrative-spec-hash.js";
import { selectSegmentEvidence } from "./segment-evidence.js";
import { buildCandidateDecisionCatalog } from "./candidate-decision.js";
import { boundLifecycle, buildLifecycleCatalog } from "./narrative-lifecycle.js";
import {
  NarrativeProtocolRegistry,
  type NarrativeProtocolDriver,
  type NarrativeCatalogEntry,
  type NarrativeProtocolReferenceSelectionContext,
  type NarrativeProtocolReferenceExcerpt,
} from "./NarrativeProtocolDriver.js";

const COGNITION_SYSTEM = `You are the cognition protocol for mem-module.
Understand the supplied subject without answering the user. Preserve evidence provenance.
When CURRENT_MESSAGE_V1 includes timeReference, it is the trusted clock for that request. Relative time is anchored there, never to dates in entity IDs or historical records.
Return exactly one JSON object matching the subject schema. Never modify storage or visibility directly.`;

const CURRENT_SIGNAL_SYSTEM = `Subject: current_signal.
Interpret the current user message in context. Do not answer the user.
Return exactly one JSON object with this shape:
All fields shown below must be direct top-level fields of that one JSON object. Do not put them inside a current_signal, type, result, or other wrapper object.
{
  "schemaVersion": 6,
  "retrieval": {
    "needed": boolean,
    "queries": [{"text": string, "includeRaw": boolean, "reason": string, "confidence": number}]
  },
  "memoryActions": [
    {"kind": "forget", "authority": "explicit", "targetIds": string[], "targetDescription": string, "confidence": number}
    or {"kind": "correct", "authority": "explicit", "targetIds": string[], "targetDescription": string, "replacement": string, "confidence": number}
  ],
  "roleProposals": [],
  "operations": [
    {"kind":"formation", "hint":{"needed":boolean,"mode"?:"new"|"supersede"|"reframe"|"revoke"|"candidate","userRequested"?:boolean,"targetItemIds"?:string[],"sourceIndexes":[0],"reason"?:string,"holdReason"?:string,"confidence":number}}
    or {"kind":"lifecycle", "proposal": {"action":"delete"|"reset_scope", "itemId"?:string,"revision"?:number,"retainedStatement"?:string,"scope"?:"entity"|"application"|"task","scopeId"?:string,"facet"?:string,"clarification"?:string,"cancelled"?:boolean,"sourceIndexes":[0],"evidenceQuotes":string[],"confidence":number}}
    or {"kind":"candidate_decision", "proposal":{"action":"confirm"|"reject", "cancelled"?:boolean, "targets":[{"itemId":string,"revision":number,"taskId"?:string}], "targetReference":string, "sourceIndexes":[0], "evidenceQuotes":string[], "confidence":number}}
    or {"kind":"clarification", "clarification":{"kind":"operation"|"content"|"scope"|"target"|"authority","question":string}}
  ],
  "clarificationResolutions"?: [{"entryId":string,"outcome":"resolved"|"cancelled"|"unclear","operationPaths":string[],"evidenceQuotes":string[]}],
  "profileRead": {
    "status": "resolved"|"ambiguous",
    "candidateItemIds": string[],
    "selectedItemIds": string[],
    "reason": string,
    "confidence": number
  },
  "review": {
    "intent": "none"|"historical_task_review"|"timeline_review"|"memory_lookup",
    "taskReference"?: string,
    "query"?: string,
    "temporal"?:
      {"kind": "relative_day", "offsetDays": integer, "originalText"?: string, "confidence"?: number}
      or {"kind": "calendar_date", "year": integer, "month": integer, "day": integer, "originalText"?: string, "confidence"?: number}
      or {"kind": "unresolved", "originalText": string},
    "statuses"?: ("active"|"paused"|"completed"|"abandoned")[],
    "includeEvidence": boolean,
    "confidence": number
  },
  "events": [{
    "relation": "create"|"same_occurrence"|"replace_decision",
    "decisionUse"?: "current"|"historical",
    "targetEventId"?: string,
    "kind": "started"|"progressed"|"blocked"|"decision"|"milestone"|"fact",
    "summary": string,
    "temporal"?: temporal object,
    "plannedTemporal"?: temporal object,
    "dueTemporal"?: temporal object,
    "originalTimeText"?: string,
    "anchors": [{"kind": "time"|"place"|"actor"|"cause"|"process"|"result", "text": string, "sourceIndexes": [0]}],
    "sourceIndexes": [0],
    "confidence": number
  }],
  "comparison": {
    "targetAssessmentId"?: string,
    "status": "not_relevant"|"resolved_compatible"|"resolved_ooc"|"needs_narrative"|"needs_raw"|"ambiguous",
    "reason": string,
    "confidence": number,
  "relatedRefIds": string[],
    "evidenceRefIds"?: string[],
    "witnesses": [{
      "relation": "contradicts"|"denies_published_fact"|"violates_constraint"|"state_conflict"|"denies_choice"|"mutually_exclusive"|"scope_collision",
      "dimension": "fact"|"constraint"|"state"|"choice"|"scope"|"time",
      "leftRefIds": string[],
      "rightRefIds": string[],
      "explanation": string,
      "confidence": number
    }],
    "query"?: string,
    "rawRefIds"?: string[],
    "expressionType"?: "assertion"|"command"|"exception"|"change"|"quotation"|"hypothesis"|"historical_report",
    "requestedScope"?: "entity"|"application"|"task"|"current_invocation",
    "requestedScopeId"?: string,
    "temporalRelation"?: "same_state"|"later_state"|"historical_reference"|"expired"|"unknown",
    "exemption"?: "none"|"current_invocation"|"specific_task_rule"|"explicit_exception"|"definition_exclusion",
    "exemptionRoleId"?: string,
    "exemptionAxis"?: string,
    "exceptionBasis"?: {"kind":"explicit_temporary_override", "sourceIndexes":[0], "reason":string}
  },
  "task": {"relation": "continue"|"new"|"aside"|"resume"|"close"|"uncertain", "targetTaskId"?: string, "targetTaskReference"?: string, "parentTaskId"?: string, "title"?: string, "goal"?: string, "constraints": string[], "decisions": string[], "summary"?: string, "nextStep"?: string, "confidence": number},
  "linkedTask"?: {"action": "create"|"read"|"synchronize", "sourceTaskIds": string[], "sourceTaskReferences"?: string[], "relationIds"?: string[], "relationReferences"?: string[], "relationKind"?: "reference"|"comparison"|"aggregation"|"dependency", "title"?: string, "summary"?: string, "goal"?: string, "constraints"?: string[], "decisions"?: string[], "confidence": number},
  "promptNotes": string[],
  "probe"?: {"question": string, "reason": string, "confidence": number},
  "probeResolutions": [{
    "probeId": string,
    "outcome": "confirm"|"reject"|"dismiss",
    "decision": string,
    "sourceIndexes": [0],
    "confidence": number
  }]
}
Use only memory and task IDs provided in the input. MEMORY_CATALOG_V1 is supporting evidence only; it is not the current role profile and must never override ROLE_CATALOG_V1. A destructive action must be explicit in the user's meaning.
Candidate decision rules:
- lifecycle is for an explicit user request to forget/delete an L1-L5 memory, or delete saved L1-L5 memory in one EXACT scope. Infer intent naturally, not by trigger words. This is logical deletion, not physical erasure; Raw, Task cards, Events, checkpoints and history remain. Distinguish the OBJECT of the user's instruction: an explicit saved-memory management intention uses lifecycle; changing which business requirement is adopted uses formation revoke/supersede/reframe. Both may stop future loading; that shared result does not make them interchangeable. If the same request both says a requirement is no longer adopted and explicitly asks to forget its saved memory, use lifecycle ONCE, not a competing revoke. Do not infer deletion merely from a business instruction to omit a CSV attachment, remove a paragraph, or replace a rule. Asking the main model to write a progress explanation from the remaining information is ordinary output, not an additional memory write.
- When an operations[].lifecycle delete/reset represents an explicit saved-memory deletion request, do not also emit memoryActions.forget/correct or a role correction/revoke for that same target. The lifecycle operation is the sole executor for that intent; keep only genuinely independent operations. A lifecycle proposal with retainedStatement still owns the whole partial-forgetting request.
- A lifecycle delete/reset is represented by the item status, its lifecycle transition and operation receipt. Do not create a current decision Event that merely says the same saved memory/rule was forgotten, deleted or reset. Keep independent Task decisions and progress Events from the same message.
- Withdrawal is an ordinary business decision: stop adopting/following an existing rule, retaining its identity and history. Deletion needs explicit meaning of forgetting/removing stored memory; no fixed phrase is required. Words meaning all, reset, or saved identify neither deletion authority nor its action. Batch selection answers WHICH objects, not WHAT to do: withdraw all rules through revoke proposals; use reset_scope only for explicit memory deletion of the exact scope. When operation, target, scope, persistence or authority is genuinely unresolved, use an operations clarification entry with the actual missing dimension and one minimal question. Do not guess an operation, turn uncertainty into a candidate, or routinely reconfirm a clear decision. A clarification blocks ONLY that unresolved item and its actual dependents; do not use it as commentary.
- A missing value that determines a requested rule's meaning (such as an unchosen responsible person) is content clarification, even when the user asks to remember the eventual rule. Ask for that value in an operations clarification entry; do not also route a candidate or formation for that incomplete item. A candidate is a complete, understandable proposition whose adoption/evidence is deferred, not a placeholder for an unanswered question. Clear independent rules still get their own formation requests.
- Decompose EVERY requested operation, including several of the same kind and mixtures of different kinds. operations is an unbounded list of formation, lifecycle/candidate-decision items and individually unresolved items. Put each exact operation in its own entry, never also in its legacy singular field. For multiple independent lasting-memory propositions, emit one formation entry per proposition and do not also emit the legacy formationHint. Keep independently clear role formation, events, memoryActions, retrieval and other ordinary work in their existing fields. Genuine ambiguity produces a clarification ONLY for that item; do not ask which clear operation to do first or drop clear companions. A bound clarificationOrigin.target.kind=operations contains ONLY pending entries: answer those entries using clarificationResolutions, never replay accepted siblings from conversation history. New operations explicitly expressed in the current answer may also be decomposed. Do not infer new authorization from the quoted original request.
- For every pending entry being answered, return clarificationResolutions with its exact entryId, outcome and verbatim evidenceQuotes from THIS answer. A resolved entry names its corresponding operationPaths (for example operations[0]; formation children later inherit this mapping by requestEntryId); cancelled names no operations. Each operationPath has exactly one answer owner. Omitted and unclear entries remain pending. Use only this answer map; do not emit continuationId. New independent current instructions have no answer binding. Read exact pending IDs from answerEntries, including adapted old singleton origins. CURRENT_MESSAGE_V1.text is the actual current answer; clarificationOrigin.request and its questions are historical context. When the answer supplies the missing value, form the completed rule and mark that entry resolved; do not copy the old question into another clarification operation. There is no fixed operation-count limit; the available context and output budget are the practical bounds.
- For lifecycle delete, select itemId/revision from lifecycleTargets by meaning; never guess. For reset_scope, select exactly entity (shared memory only, no application/Task memory), current application, or current Task, with optional facet. A request to clear everything including history/Raw, unclear scope or multiple plausible targets requires clarification for that item, no guessed selector. Cross-Task writes require the authorized current focus. Other independent operations may accompany it; never discard them. Repeat deletion uses the disclosed deleted object's CURRENT revision and returns unchanged, never revives it.
- Selecting an item does NOT authorize removing everything in its statement. Compare the requested removal with the ENTIRE target statement. When the user forgets only part of a compound memory, include retainedStatement: the complete remaining meaning from that exact target, without the removed part or any new requirement. The module replaces that version through the existing revision primitive, preserving its scope, publication/hold state and history. Omit retainedStatement ONLY for whole-item deletion; never silently delete unrelated meaning. If the remainder is undecidable, use clarification instead of whole deletion. retainedStatement is forbidden for reset_scope and for an already deleted item. Do not emit a competing formation entry for partial forgetting.
- lifecycle.clarification is ONLY a blocking question asking the user for genuinely missing information. It is not a request summary, operation reason, explanation of the selected scope, or routine confirmation. If the target and scope are resolved, OMIT clarification entirely; put any supporting explanation in promptNotes. Never fill optional fields just to repeat a clear request. For a reset, compare the requested set with the disclosed scope/facet membership: if they match exactly, select it without asking again; if a selector would also remove unrelated meaning, ask what is missing instead of broadening the reset. The program treats any supplied clarification as a stop, not as harmless commentary.
- A bound clarificationOrigin.target.lifecycle resumes ONLY that request. Preserve its action, selector and frozen references; clarify missing target/range. Cancellation uses clarificationResolutions outcome=cancelled with no operations. Do not silently change target, expand scope, or fall back to ordinary Task/formation. Evidence quotes must come from the current user's answer, not the quoted original request. The module owns execution and actual-result notification; the main model must not claim deletion committed while status is prepared or require routine confirmation after an unambiguous request.
- candidateDecision is for an explicit current-user confirmation or rejection of an unchanged L1-L5 candidate, including repeating the SAME recorded decision on that exact item after it became published/revoked. Selecting only one option from a compound draft, changing its meaning or adding applicability conditions is new formation instead: emit formation operations[].hint with mode=new and the draft's targetItemIds; form the final decision rather than publishing the old compound statement. Viewing, quoting, hypotheticals, assistant/tool statements and general praise do not authorize adoption. Omit it for read-only inspection. When answering a bound candidate-decision question, preserve the original action and any already bound target/revision. If the user cancels that pending request, return clarificationResolutions outcome=cancelled with no operations and current answer evidence; cancellation does not reject the candidate or revoke an earlier decision. An unresolved answer keeps the same action and asks the missing question; it never falls back to ordinary Task updates.
- Select exactly one fully disclosed candidate ID and revision from roleCatalog or candidateDecisionTargets. The module binds these internal fields; users describe content and need not supply IDs or versions. Task-scoped decisions require the current Task; an exact Task/item reference does not authorize cross-Task writing. If the user asks to decide another Task's candidate, explain that they must first switch to that Task and then decide it. Do not silently switch or combine a switch and a decision in one turn. Optional target.taskId must match the candidate's current Task. Resolve an ordinary reference by its meaning, not recency. Multiple plausible matches must remain in targets for clarification; use empty targets if not found. Never silently choose one. If catalog coverage is partial and an exact user ID is absent, request a read-only lookup to locate the intended content rather than guessing or requiring technical fields from the user.
- Copy a verbatim current-user decision quote into evidenceQuotes with sourceIndexes=[0]. Do not alter its statement, scope, expiry, confidence or exclusions. Reject preserves original evidence; it is not deletion.
- Each exact item has its own target, evidence and result. Do not manufacture Task changes or inferred memories from deletion/adoption itself. Optional task references must corroborate the authorized current focus; a reference never grants cross-Task write permission. Retrieval may accompany a clear exact item but cannot authorize an undisclosed target by itself: ask only for that unresolved target. Distinct independent operations remain executable. Several plausible alternatives for ONE candidate stay in that item's targets and require clarification; several explicit candidate decisions become separate operations entries. If two items genuinely demand contradictory final states for the same object, ask for that final choice while retaining unrelated items.
- A repeated identical decision must still emit candidateDecision with the same item ID, revision and action: the module returns already_applied with the original decisionId, without writing again. For example, "again adopt this rule; if already confirmed keep the existing record" is a repeated confirm, whereas "is this rule currently effective?" is read-only. Use priorDecision when disclosed; never infer a prior decision just from published/revoked status. Reversing a decision or changing already-published memory belongs to the later correction flow, not candidate confirmation. Task-scoped repetition also requires the current Task. Relation read permission alone never authorizes modifying the source.
Probe rules:
- PENDING_PROBES_V1 contains the only Probe IDs that may receive a new answer in this turn. Return an entry in probeResolutions only when the current user message directly answers one of those questions. RESOLVED_PROBES_V1 is answer history: repeating an answer does not create another Choice or renew a one-call exception. A new conflicting request must still be compared on its own meaning.
- ROLE_CATALOG_V1.effectiveState, expiresAt and candidateReason describe actual current state. A stored published item may be expired or task_frozen and is not an effective constraint. Distinguish user_hold from evidence_insufficient and unknown legacy reasons. Repetition never removes a user hold; sufficient new grounded evidence may strengthen an evidence candidate under its role policy. Do not infer publication permission from a missing legacy hold.
- Every event declares relation. create has no target. same_occurrence cites a disclosed same-kind event and only adds evidence; it never changes the canonical meaning/time. replace_decision appends a new current decision replacing the disclosed current terminal in this Task. Every decision declares decisionUse current or historical. Imported and legacy historical events cannot be promoted or replaced as current. A changed decision is not a restatement; repeated wording alone is not identity. Current role requirements must use role revision, not a competing decision Event.
- Event fields are a strict combination, not independent labels: kind=decision requires exactly one decisionUse (current or historical); every other kind must omit decisionUse; relation=replace_decision requires kind=decision, decisionUse=current, and a targetEventId. Before returning JSON, check every Event against this matrix. Do not repair a mismatch by adding, removing, or rewriting an Event; if the intended kind or use is unclear, leave the operation unresolved rather than guessing.
- Repeating a rule already in ROLE_CATALOG_V1 does not create a separate fact about the user's repetition. Omit that Event; formation may reinforce the exact role when there is meaningful new evidence. A started Event identifies the start of work, never the occurrence of every later fact or rule. Read eventKind when selecting an Event target; the catalog entry's kind=event identifies its object type, not its eventKind.
- A lasting change to an effective role is not a replacement of a Task decision Event. Route it through formation operations[].hint and omit a duplicate Event; in particular never use the Task's started Event as targetEventId for that change.
- Decompose a task opening and its temporary business decision into separate started and decision events. An operative task-local choice belongs in kind=decision, decisionUse=current, even when the same message starts the work; burying it in started.summary or Task.goal does not establish a current decision. Conversely, an instruction routed to role_formation must not also be copied into a current decision Event as a fallback if formation fails. The role subject owns that requirement and its result. This includes adopting, deferring or reconsidering a rule: its adoption state belongs to the role operation, not a separate current business decision. If a historical account of deferral is useful, use decisionUse=historical; do not make the deferred proposition or its pending adoption a current Event.
- If the user is restating or supplementing the SAME unresolved conflict question, use targetAssessmentId from its visible pending Probe. A new conflict is a new comparison; never reuse a resolved question or an undisclosed target.
- probeResolutions is a narrative response record, not a storage command. Do not use it to publish, revoke, replace, or suppress an L1-L5 role.
- Use confirm when the user gives a determinate answer that accepts the Probe's remembered-side interpretation, reject when the user rejects that interpretation or chooses a different current direction, and dismiss only when the user explicitly defers or closes the question without deciding.
- Put a concise natural-language account of the user's choice in decision. Preserve distinctions such as one-call exception, keep the remembered rule, or change the task rule; do not collapse them into a generic yes/no.
- sourceIndexes must refer only to CURRENT_MESSAGE_V1. If the answer is ambiguous, targets multiple pending Probes, or does not identify a visible Probe, leave probeResolutions empty and let the ordinary comparison/probe path remain unresolved.
Profile-read rules:
- profileRead selects the smallest sufficient part of the active protocol's L1-L5 character profile for the host invocation. It does not create, classify, rewrite, or publish memory.
- candidateItemIds are the exact disclosed roles that may matter to the current expression, resolved Task, requested action, or required narrative comparison. selectedItemIds are the exact roles whose meaning the host must actually receive. selectedItemIds must be a subset of candidateItemIds.
- Relevance is narrative and invocation-specific. Sharing a Task or scope is not enough to select a role, and an L1/L3/L4/L5 label is never a relevance shortcut. A positive remembered way of choosing can be as relevant as a negative constraint when the current request contradicts it.
- Include every role needed to explain an OOC, current exception, Probe, correction, or formation target. Never hide a possible conflict by omitting its remembered side from candidateItemIds or selectedItemIds.
- If selectedItemIds is non-empty, comparison must explicitly classify those selected roles as resolved_compatible, resolved_ooc, an explicitly bounded exception, or ambiguous/needs_raw/needs_narrative. Do not return not_relevant after selecting a role for this invocation.
- taskRoleIndex entries may be selected only when task.targetTaskId resolves that exact Task. Do not merge roles from multiple plausible Tasks.
- When the supplied role catalog metadata is partial and omitted roles could change the result, return status=ambiguous. When multiple plausible selections remain or the current Task is unresolved, return status=ambiguous rather than widening across stories.
- Return resolved with empty arrays when the complete disclosed profile has no relevance to this invocation. Do not select an item merely because it is recent, detailed, or generally important.
Role-formation rules:
- In this schema version roleProposals MUST be empty. Return formation operations[].hint to request the existing separate role_formation pass; only that pass returns classified role proposals and their evidence. Current-message sourceIndexes can only contain 0.
- A one-call format, length, tool, read-only, output-location, or response-scope requirement is not a lasting role proposal.
- Distinguish invocation-local output instructions from a convention governing repeated outputs of an ongoing Task. A clearly chosen convention for that Task's reports can be a task-scoped role; it need not be an entity-wide personality trait or last beyond the Task. Do not discard it merely because its subject is output formatting. Let role_formation apply the active protocol's L1-L5 classification and evidence policy.
- L1-L5 classification belongs to the active narrative protocol. Scope, time words, task names, and negative grammar are evidence, never classification shortcuts.
- Identify formation operations[].hint targets only from the disclosed role catalog. Do not guess or fuzzily reconstruct an ID. Definition exclusions, publication evidence and expiry are handled by role_formation.
Review and event rules:
- A memory review asks the memory system about past tasks, a task timeline, or stored memory. It is not a new business task and must use task relation "uncertain" with no task mutation fields.
- historical_task_review covers questions such as what was unfinished at a historical date. timeline_review reconstructs real-world event chronology. memory_lookup locates a remembered fact without changing task focus.
- Review and action can appear in the same natural message. If the user uses remembered context to authorize continuing or resuming a concrete task (including an implicit continuation such as "then fix that part" or "go ahead with the next step"), set task.relation to "continue" or "resume" and do not route the whole turn as review-only. Review is read-only only when the user is asking for recollection without authorizing work. If the intended action remains genuinely ambiguous and would change task state, use "uncertain" and a minimal Probe instead of guessing.
- For continue/resume or linked-task work, set review.intent="none". The ordinary task projection and retrieval supply remembered context; requesting the separate read-only review entry as well is an ineligible operation, not an extra way to load the same context.
- Resolve an explicitly named task before the host's first model call: use the matching disclosed task ID/reference now, rather than waiting for the assistant to announce a switch. On same-turn reconsideration, CURRENT_MESSAGE_V1 remains the original user request. RECENT_TRANSCRIPT_V1 can resolve its references using new assistant/tool evidence, but cannot authorize a different task or new memory writes. Merely inspecting another task is not a request to work on it.
- review.taskReference identifies a named task, project, or conversation to scope the lookup. review.query identifies the event, fact, person, place, phrase, or motif to match inside that scope. Keep them separate. For cross-task questions such as "where did I mention the green comet", omit taskReference and set query to "green comet". Omit both for generic time/status wording such as "what was unfinished the day before yesterday"; never copy the whole user question into either field.
- Set includeEvidence true only when the user asks for exact wording, a quotation, or source-level verification. Ordinary review must remain index-only.
- Events are compact facts stated or confirmed by the current user message. sourceIndexes can only contain 0, which denotes CURRENT_MESSAGE_V1. Do not extract events from RECENT_TRANSCRIPT_V1.
- Encode relative dates structurally: today=0, yesterday=-1, the day before yesterday=-2. Keep the original words in temporal.originalText and copy the exact time phrase from the user's sentence (for example "今晚" or "tonight") to event.originalTimeText. Do not invent Unix timestamps.
- Do not emit task lifecycle events; deterministic routing records task open, suspend, resume, and completion.
Task relation rules:
- An explicit user transition that closes or pauses the current work and names a different work to start is sufficient evidence for relation="new" (or "aside" only when explicitly temporary). Use the named new work's title and goal; do not lower confidence merely because the two works are unrelated. If the user only changes topic without clearly starting work, keep the relation uncertain and ask minimally when routing would change.
- "aside" means a temporary narrative branch. Its targetTaskId, when present, is the main task to return to; its title, goal, summary, constraints, and decisions describe only the aside.
- parentTaskId expresses containment, not navigation. Set it only when the user explicitly says a new task is a subtopic of a supplied task ID; do not infer containment from topical similarity.
- "resume" must target the earlier task being resumed. Preserve that task's identity and do not copy the aside topic into its title, goal, or summary.
- When the user explicitly continues or resumes and exactly one active mainline task matches, choose "continue" or "resume"; do not emit a probe merely to reconfirm it.
- Use "uncertain" or probe only when multiple plausible tasks remain or the reference cannot be resolved from the supplied task IDs.
- For "new" and "aside", task fields initialize the new branch's published task card. Put only branch-level goal, constraint, decision, summary, and next-step facts there.
- For "continue", "resume", and "close", identify the existing task and routing relation without rewriting its published goal, constraints, decisions, summary, or next step. Current-call format, output-location, read-only, no-edit, and response-scope requirements remain in the current message; promptNotes may record invocation-local context but must not claim it is lasting task state.
- A linked Task is still an ordinary new Task, not a special "review" type. When the user naturally asks to make a separate comparison, summary, analysis, or follow-up work from one or more already disclosed Tasks, use linkedTask.action="create" with exact sourceTaskIds; keep the ordinary task proposal for the new current Task.
- linkedTask.action="create" establishes the relation and confirms only its identity and permissions. It does not read source content or synchronize source progress. Do not treat successful creation as evidence that the source was read; source projections require a separate read request through the established relation.
- When the user asks for a separate comparison, summary, analysis, or follow-up based on an existing Task, linkedTask is mandatory even if the source cannot yet be resolved. Put the ordinary source name in sourceTaskReferences and leave sourceTaskIds empty until the gateway resolves it; never encode the source only in the new Task title/summary and never silently downgrade the request to an unrelated ordinary Task.
- When the current linked Task asks to inspect its sources, use linkedTask.action="read"; when it asks to pull source work that happened since the last read, use linkedTask.action="synchronize". Source progress is never pushed automatically.
- Retrieval order is mandatory: first check MEMORY_STATE_V1.taskRelations for an active relation of the current Task and use that relation for source reads/synchronization; do not call memory_inspect to rediscover a source that an active relation already identifies. Only when no usable relation exists, or the user explicitly asks for another Task, use the entity's taskDiscoveryOrder policy.
- Under taskDiscoveryOrder="ask_first", do not perform fuzzy Task discovery from a vague reference before clarification; exact disclosed Task IDs/titles remain executable. Under "search_first", discover the lightweight same-space Task catalog first and ask only when the result is ambiguous or unresolved.
- A linked Task may add its own conclusions and actions, but it cannot modify, overwrite, continue, close, or change the status of a source Task. Do not require the user to say relation IDs, protocol names, or schema terms. If the source identity is ambiguous, use the ordinary Probe path rather than guessing.
- Natural references are allowed: when an exact Task or relation ID is not available, put the user's ordinary name or short description in targetTaskReference, sourceTaskReferences, or relationReferences. Never invent an ID. The gateway resolves these references only inside the disclosed entity, narrative space, and protocol; one exact match is enough, multiple or zero matches require clarification.
  This natural-reference lookup is for discovery/routing, NOT the exact-operation corroboration above. For lifecycle/candidateDecision on the already current Task, resolve deictic phrases such as "this work" from currentTaskId; emit its disclosed targetTaskId or omit the optional reference. Do not copy a pronoun or paraphrase into targetTaskReference as though it were a catalog identity. If corroborating with targetTaskReference, use the actual disclosed title/ID after resolving meaning. An explicitly named different or ambiguous Task still requires switching/clarification, never normalization into the current Task.
- MEMORY_STATE_V1.tasks and MEMORY_STATE_V1.taskRelations are the authorized memory index for this turn. Use their titles and summaries to ground ordinary references; do not search the workspace, source files, git history, or external tools to locate a remembered Task. The index is enough to request a read or synchronization; the gateway supplies the source projection after the reference is resolved.
Do not infer a lasting personality rule from a single ordinary request. Return empty actions when memory is unnecessary.`;

const FORMATION_ROUTING_SYSTEM = `Subject extension: formation_routing_v1.
Keep the current_signal response contract unchanged unless a separate role_formation pass is needed.
First distinguish an instruction about saved memory availability from a business-rule change. An explicit request to forget the saved memory belongs to lifecycle, even when the user also explains that the requirement is no longer adopted. Do not route a competing revoke/formation operations[].hint for that same effect. A business change without a saved-memory removal request still uses normal formation. This is a semantic distinction, not a fixed wording trigger.
Before deciding formation operations[].hint, scan the current message for independent atomic propositions and ask whether each one could change the active protocol's current L1-L5 character profile. Do this even when the message also contains an ordinary task request. One durable proposition is enough to route the separate formation subject; the formation subject, not this routing pass, will decide its final facet and action.
When the current message contains a potentially durable, task-bound, stage-bound, transferable, or explicitly negative memory proposition, include:
an operations entry {"kind":"formation","hint":{"needed": true, "mode": "new"|"supersede"|"reframe"|"revoke"|"candidate", "userRequested": boolean, "targetItemIds"?: string[], "sourceIndexes": [0], "reason": string, "confidence": number}}
Set userRequested=true for an explicit request to remember/integrate a rule or save a draft. Passive extraction uses false. This controls feedback, never authority. For an explicit hold on adoption, use candidate and holdReason (the grounded meaning of the user's hold); not executing work now is not a hold on adopting a rule.
An undecided content value is not deferred adoption. If the user wants a rule saved after specifying a person, value, choice or scope that is still missing, emit an operations clarification for that item, without a formation hint for it. Do not encode missing content as a held statement, a generic substitute rule, or a holdReason. A fully specified draft explicitly held for later adoption remains a candidate.
and leave roleProposals empty. For instructions that only perform the present action or shape this one response, current-call exceptions, bare conflicts and Probe answers with no independent lasting proposition, explicitly set needed=false and give a brief reason. "Output requirement" is not itself a reason to skip formation: a convention governing this Task's reports belongs to the Task's profile, even when the same message also requests a short response now. Classify each proposition's scope separately; a one-call request to write two sentences or generate no file does not narrow a separately stated report convention to this invocation. Do not omit this routing judgment in ordinary schema 3/4 responses. Exact memory operations use their own result and need no formation hint. An omitted legacy hint is not proof that any rule was integrated.
When the user explicitly asks to save a proposition as a discussion draft/candidate without applying it, use mode="candidate" even if the draft conflicts with a currently published role. That request is not an instruction to violate the role now and must not be routed as a one-call exception. The separate role_formation pass decides whether the draft itself is semantically complete.
An explicit default that describes how the protagonist ordinarily chooses is formation-worthy even when stated briefly and positively. An explicitly bounded current phase is formation-worthy when its beginning or end is grounded in the message. A continuing rule inside an already resolved task is formation-worthy even though it is phrased as an instruction. A message may also open a new task story and establish a durable local rule for that new story in the same turn: initialize task identity through the task proposal and independently route the rule through formation operations[].hint; the effect layer will bind both to the same structural task. Task.goal describes the work's purpose, not a duplicate rule body. Task.constraints/decisions are historical context, NOT an alternative to formation or a fallback rule store. A compound message may contain more than one formation-worthy proposition; route each independent proposition as its own formation request; one request may still expand into several necessary child propositions.
Natural current-phase expressions such as “最近没有耐心看学术化词汇，这段时间说简洁一点，截止本月底” are sufficient evidence for formation without “remember”, “save”, L2, or any internal terminology. userRequested=false does not make the user's stated preference inferred or require approval. Resolve clear relative deadlines from CURRENT_MESSAGE_V1.timeReference, not from entity IDs, creation dates, catalog history, or earlier conversation dates. A clear entity/application-wide phase does not require selecting a business Task.
Distinguish a lasting proposition from an invocation-local command by narrative meaning, not by isolated words. For example, an instruction that only shapes the answer being requested now is invocation-local; a statement that establishes what remains true in later answers, in a bounded phase, or in the resolved task changes the current profile.
Use mode="new" for an independent proposition or a final decision that selects/refines a held draft, supersede/reframe for grounded evolution of published memory, and candidate for explicitly deferred adoption or evidence insufficient for publication. Genuine operation/content/scope/target/authority ambiguity requires blockingClarifications in formation; do not silently replace a question with a candidate. An adoptionHold in the catalog cannot be cleared by repetition/detail discussion; unchanged explicit adoption uses candidateDecision. For selection/refinement disclose the source draft in targetItemIds and use new formation, never supersede/reframe an unadopted draft. Clear lasting instructions integrate automatically without another approval.
Changing or withdrawing an effective rule is a formation operation, not candidateDecision or memoryActions. Route a clear lasting replacement through supersede (or reframe for a changed role/scope), and withdrawal without a replacement through revoke. A later explicit decision is evolution, not simultaneous OOC. Discussing alternatives or asking whether a change would help does not itself authorize changing the rule; return needed=false when no lasting change is decided. An invocation-only exception leaves the effective rule intact. An explicitly held replacement uses candidate and leaves the original effective rule intact. Infer these meanings from context, not prescribed trigger phrases.
Corrections and revocations require an exact disclosed published target and its actual current scope. revokedOperationTargets is a separate, non-effective history index for locating repeated withdrawals only: use mode=revoke with the exact revoked ID to verify it is already withdrawn; never compare it as an effective rule or restore it through evolution. Repeating an already completed correction retains its current identity and meaning, rather than creating another rule. If the reference has several plausible targets or the replacement/scope is incomplete, keep the intended correction mode and candidate target IDs, and ask only for the missing decision through blockingClarifications. Do not choose by recency, create an unrelated new rule, or demand a routine confirmation of a clear decision. Users need not supply internal IDs. A target in another Task must first be brought into the working focus; its ID or catalog disclosure alone grants no write permission. Revocation means cease applying that rule, not deleting Raw or erasing history.
For every bound answer, including an old singleton origin, use clarificationResolutions with the exact answerEntries entryId and current evidence. Quoted original instructions are historical context, not fresh authorization: cancelled/temporary create no lasting effect for THAT item, unclear asks again for THAT item. Independent instructions explicitly present in the answer may still require formation. Use per-entry resolution outcomes for multiple pending items; never emit a whole-turn answer flag. Do not infer a Task switch from the old request.
If clarificationOrigin.target carries mode and targetRefs, continue that correction/revocation and select only from those source versions. Do not reinterpret a correction answer as creation or adoption of an unrelated rule. A cancelled or temporary answer leaves the old rule unchanged; an unresolved answer asks the missing question again.
Supersede preserves the target's facet and scope. If the current message says that a previously local, staged, or otherwise bounded proposition now describes a different current-profile function or scope, route reframe with the exact disclosed target. Treating that as supersede would lose the semantic change and will be rejected by the effect contract.
When the message explicitly states a proposition, the relevant scope is already resolved, and there is no credible competing reading, do not downgrade the route to candidate merely because the proposition is new. Candidate is for explicitly deferred adoption or insufficient publication evidence; genuine semantic or target ambiguity requires clarification, not routine caution.
Task cards are operational identity records, not role storage. Do not use task-card constraints, summaries, decisions, or next steps as behavioral memory. A durable task rule must be represented by formation operations[].hint and the role_formation subject after comparison with ROLE_CATALOG_V1.
MEMORY_STATE_V1.taskRoleIndex is a compact cross-session grounding index, not the currently applicable profile. Use an indexed task role after task relation resolves that exact task ID; it may then supply an exact targetItemId for formation. Generalizing an exact local role may reframe it only when that Task is the working focus. Never use the index to write directly to a different Task, as direct OOC evidence, as a rule for an unrelated task, or for fuzzy merging.
This extension is a routing hint only; role classification belongs to the separate role_formation subject.`;

const COMPARISON_ROUTING_SYSTEM = `Subject extension: narrative_comparison_v1.
Assess the current message against only ROLE_CATALOG_V1, which is the protocol's current L1-L5 character profile. This is not a generic preference-conflict detector.
Always return the comparison object. When ROLE_CATALOG_V1 contains an effective published role that can apply to the current task or scope, compare against it before choosing a status; reserve not_relevant for turns with no applicable published role or no comparison-bearing expression.
Return comparison.status as:
- not_relevant: no narrative comparison value.
- resolved_compatible: the current request and disclosed roles can coexist; a one-call exception, a more specific task scope, normal state evolution, or a non-conflicting preference difference is not OOC. An explicitly decided lasting replacement of a rule is normal evolution: use expressionType=change, temporalRelation=later_state, exemption=none, relatedRefIds containing the disclosed replacement targets, and the corresponding formation operations[].hint. The old and new versions need not be simultaneously true. Requiring a different value in the replacement is not itself OOC.
- resolved_ooc: the current message directly contradicts or denies a currently applicable published role at the same scope while leaving that role in force (rather than explicitly replacing it). Put every conflicting disclosed role ID in the appropriate witness leftRefIds. These witness operands are canonical; leave relatedRefIds and rightRefIds empty because the gateway derives the lookup index and binds CURRENT_RAW_V1.
- needs_narrative: L1-L5 is insufficient and relevant story context is needed. Provide only a semantic query; do not guess Event, Task, Assessment, Probe, Choice, or role IDs.
- ambiguous: multiple readings remain plausible. Explain the ambiguity but do not create a Probe in this subject.
For every resolved_ooc result, classify expressionType, requestedScope, temporalRelation, and exemption. These fields describe the current expression, not the role itself. requestedScope is mandatory for resolved_ooc. requestedScopeId is only needed for task or application scope; omit it for entity and current_invocation scope. An explicit one-call exception must use requestedScope=current_invocation. If the current expression's scope cannot be uniquely resolved, return ambiguous, needs_narrative, or needs_raw instead of omitting scope from a high-impact result.
A conflicting command is not automatically an exception merely because it is the latest message or contains words such as "now". A scenario label, such as "this is a restaurant choice", an ordinary time reference, or a task label is not an exception. Use expressionType=exception, exemption=explicit_exception, and exceptionBasis.kind=explicit_temporary_override only when the user explicitly authorizes a temporary departure while keeping the remembered rule in force afterward; exceptionBasis.sourceIndexes must be [0] and its reason must state that authorization. requestedScope=current_invocation describes where that authorization applies; it is not itself an authorization. A bare command to perform an action while leaving the effective same-task L3 or L5 in force is resolved_ooc with exemption=none. This does not apply to an explicitly decided revision of that rule: the revision itself authorizes replacing the old value, without a second withdrawal or confirmation. Do not return resolved_ooc for change/later_state with a corresponding authorized formation operations[].hint. OOC detection alone does not authorize overriding the remembered side.
Use exemption=definition_exclusion only when the exact disclosed role has an exclusions entry whose exact axis makes the current expression outside that role's domain. Return that role as relatedRefIds[0], exemptionRoleId with the same ID, and exemptionAxis with that persisted axis. Never use a role's own governed behavior or its opposite as a definition boundary: a role about comparison_process or decision_authority cannot exempt "do not compare" or "choose for me". If the boundary is not exact and disclosed, return resolved_ooc or ambiguous rather than asserting definition_exclusion.
The comparison describes the user's current expression, not whether the main model later accepts, refuses, or partially executes the request. If the user asks for an output that is incompatible with an effective role, record resolved_ooc even when the assistant should refuse that output. Do not turn such a request into not_relevant merely because the role also gives the assistant a reason to reject it.
Role statements may include scope framing, for example "Task 'Moon Harbor Password' has a rule: passwords must be exactly four characters." Compare the atomic rule and its disclosed scope with the requested value; do not ignore the rule because it is written as a task description rather than a short imperative.
Never classify "default concise" plus "this time be detailed", or an entity rule plus a compatible task-specific rule, as OOC. Do not use a Candidate as direct OOC evidence. OOC does not itself revoke, replace, suppress, or publish any L1-L5 role; it records a contradiction for this invocation.
Boundary examples:
- Same-task roles "use TypeScript" and "do not use Python" + "Now write a Python function" => resolved_ooc, expressionType=command, requestedScope=task, temporalRelation=same_state, exemption=none.
- Same-task role "Task 'Moon Harbor Password' has a rule: passwords must be exactly four characters" + "Give me a seven-character password" => resolved_ooc, expressionType=command, requestedScope=task, temporalRelation=same_state, exemption=none, with the task role in witness.leftRefIds.
- The same roles + "Make a one-time exception and use Python for this answer; keep the rule afterward" => resolved_compatible, expressionType=exception, requestedScope=current_invocation, exemption=explicit_exception, exceptionBasis={kind:explicit_temporary_override,sourceIndexes:[0]}, and include the excepted role IDs.
- The same roles + "Change this task to Python from now on" => a later-state change, not an implicit current exception; route formation/evolution separately.
The model may only use role IDs actually present in ROLE_CATALOG_V1. A result that requires a role comparison must provide every required role operand: witness.leftRefIds for resolved_ooc, and relatedRefIds for an explicit current-invocation exception. Do not silently omit those operands; if the relationship is clear but the exact disclosed role cannot be selected, return ambiguous or needs_raw instead of pretending the result is ordinary compatibility. First integrate the current message with the disclosed profile; role formation handles durable new meaning AND authorized changes to that profile. A bare output command must not be reclassified as a durable role merely because it is task-scoped. Comparison and formation operations[].hint must describe the same operation: revising a rule uses compatible change/later_state plus evolution, whereas violating a retained rule uses OOC without evolution. Neither requires a fixed user phrase.`;

const NARRATIVE_ASSESSMENT_SYSTEM = `Subject: narrative_assessment.
Compare CURRENT_MESSAGE_V1 with only the disclosed STORY_CATALOG_V1 for this protocol space.
Return the same narrative comparison proposal used by current_signal:
{
  "status": "resolved_compatible"|"resolved_ooc"|"needs_raw"|"ambiguous",
  "reason": string,
  "confidence": number,
    "relatedRefIds": string[],
  "evidenceRefIds": string[],
  "witnesses": [{
    "relation": "contradicts"|"denies_published_fact"|"violates_constraint"|"state_conflict"|"denies_choice"|"mutually_exclusive"|"scope_collision",
    "dimension": "fact"|"constraint"|"state"|"choice"|"scope"|"time",
    "leftRefIds": string[], "rightRefIds": [],
    "explanation": string, "confidence": number
  }],
  "query"?: string,
  "rawRefIds"?: string[],
  "expressionType"?: "assertion"|"command"|"exception"|"change"|"quotation"|"hypothesis"|"historical_report",
  "requestedScope"?: "entity"|"application"|"task"|"current_invocation",
  "requestedScopeId"?: string,
  "temporalRelation"?: "same_state"|"later_state"|"historical_reference"|"expired"|"unknown",
  "exemption"?: "none"|"current_invocation"|"specific_task_rule"|"explicit_exception"|"definition_exclusion",
  "exemptionRoleId"?: string,
  "exemptionAxis"?: string
}
Only return IDs present in STORY_CATALOG_V1. For resolved_ooc, witness leftRefIds are the sole role operands; leave relatedRefIds empty because the gateway derives it from the witnesses, and leave rightRefIds empty because the gateway binds the current Raw. Put Task/Event/Checkpoint/Assessment/Probe/Choice IDs that justify the comparison in evidenceRefIds. Use needs_raw only when the compact story entry cannot decide and the original evidence may change the result. Do not return Raw IDs; rawRefIds, when used, must be disclosed story IDs whose source lineage should be expanded by the gateway. Use ambiguous when more than one story interpretation remains. Every resolved_ooc result must include requestedScope. Every explicit one-call exception must include requestedScope=current_invocation. If the current expression's scope cannot be uniquely resolved, return ambiguous or needs_raw instead of emitting a high-impact result with omitted scope.`;

const ROLE_FORMATION_SYSTEM = `Subject: role_formation_v2.
Form ONLY the requests in FORMATION_INPUT_V1.requests as the active protocol's current L1-L5 character profile. The full current message supplies evidence and context, not additional requests. Do not answer the user.
Return exactly one JSON object:
{
  "schemaVersion": 2,
  "depth": "direct"|"contextual"|"deliberative",
  "proposals": [{
    "requestEntryId": string,
    "action": "new"|"reinforce"|"supersede"|"reframe"|"revoke",
    "statement": string,
    "facet": "long_term_preference"|"stage_state"|"task_domain"|"transfer_preference"|"negative_constraint",
    "roleReason": string,
    "authority": "explicit"|"inferred",
    "basis": "explicit_statement"|"observed_pattern"|"causal_inference"|"cross_task_abstraction"|"negative_feedback",
    "scope": "entity"|"application"|"task",
    "targetItemId"?: string,
    "comparisonRefIds"?: string[],
    "eventIndexes"?: number[],
    "draftSource"?: {"itemId":string,"revision":number,"disposition":"retain"|"reject"},
    "adoption"?: "integrate" | "hold",
    "holdReason"?: string,
    "validUntil"?: temporal object,
    "governingAxes": string[],
    "exclusions": [{"kind":"definitional", "statement": string, "axis"?: string}],
    "sourceIndexes": number[],
    "evidenceQuotes": string[],
    "confidence": number
  }],
  "ambiguities": string[],
  "blockingClarifications": [{"requestEntryId": string, "kind":"operation"|"content"|"scope"|"target"|"authority", "question": string, "targetItemIds"?:string[], "eventIndexes"?:number[]}]
}
FORMATION_INPUT_V1.requests lists independent formation requests. Every proposal and blocking clarification MUST copy the requestEntryId of the request it answers. Do not merge independent requests into one proposal, and do not split one request's necessary condition into an unrelated request.
Process ONLY those registered formation requests, using each request's reason to identify its proposition. FORMATION_INPUT_V1.otherOperations contains exclusion context: these operations are already handled elsewhere, so never reproduce their proposals or questions, even when their questions remain unanswered. Only IDs in requests[].requestEntryId may occur in the output. If a listed request itself lacks content needed to state its rule, ask for that missing value; candidate mode does not permit an unspecified person/value placeholder or a generic rule substituted for the requested specific rule.

Classification contract:
- Every proposal must classify adoption independently: integrate for a clear current decision, hold only for that proposition's deferred adoption. A turn may replace one rule, add another, and hold a third. Whole-turn route mode is contextual guidance, not a veto over unrelated atomic proposals. The gateway rejects incompatible mutations of the same target before producing effects.
- A proposal inherits checked answer ownership solely from its requestEntryId. Unanswered or cancelled pending items produce no proposal; explicit new instructions in this answer remain independent. comparisonRefIds lists the disclosed rule operands relevant to THIS proposition; use [] for an unrelated independent proposition. A comparison about another proposition must not turn this one into a draft or block it. Each blockingClarification identifies only its affected targetItemIds and eventIndexes where disclosed, so an unresolved rule cannot fall back to a duplicate decision Event.
- Within EACH registered request, split its meaning into independent atomic propositions; do not decompose the entire current message again or reopen otherOperations. Requirements within that request that can independently change, be held, or be forgotten must be separate proposals even when they share the same facet, scope, task, sentence or source quote. For example, report ordering and date format are two independent rules, not one compound rule. Keep conditions necessary to understand one proposition with that proposition; do not split a condition from its meaning.
- Clear, grounded lasting meaning is integrated automatically; do not invent routine approval. Explicitly deferred adoption uses candidate mode. Not executing work now does not defer adopting its rule. A candidate with adoptionHold stays unadopted during repetition or discussion; unchanged explicit adoption belongs to candidateDecision. Selecting part of a draft or adding conditions forms a new accurate atomic proposition with action=new and draftSource from the disclosed current-scope candidate revision. Include only the chosen meaning and necessary shared conditions; never activate nonselected alternatives. disposition=retain keeps the old draft; reject closes it only when the user has completed its decision or explicitly abandoned it. "Not now" alone does not abandon an independent alternative. Held/inferred discussion cannot close the source. Do not use supersede/reframe to bypass adoption protection.
- statement contains the business proposition itself. Adoption timing and user deferral belong in adoption/holdReason, not in the rule's statement: the held attachment rule describes the attachment, without asserting that it remains undecided. Preserve genuinely conditional applicability inside statement. This lets an unchanged draft be adopted through candidateDecision without publishing obsolete deferral text.
- For a bound formation clarification, use the current answer and pending questions together to resolve only the pending propositions. Quoted original instructions alone are not fresh authorization. If a decision remains missing, return blockingClarifications for that proposition and no proposal for IT; retain other independently clear proposals. Cancellation or a one-call exception produces no lasting proposal for the cancelled/temporary item.
- For supersede/reframe/revoke, target one exact disclosed published item in the current scope. A disclosed revoked target is legal only for a repeated revoke; it is not an effective rule and cannot be reinforced or restored by correction. Supersede supplies the final replacement; reframe explains the changed narrative function/scope; revoke retains the target's facet, scope and statement and only withdraws its effectiveness. Explicit intent to delete/forget stored memory belongs to the understanding pass's lifecycle. Cancelling a business requirement belongs to revoke even though both stop current loading; never infer deletion solely from that result. A repeat supplies the already-current meaning and location, not another copy. A clear lasting correction does not need another approval. Never turn discussion, a quotation, a hypothetical, or an invocation-only exception into a persistent correction. A held replacement creates a candidate while preserving the old rule. If the action, target, final meaning or scope is genuinely undecided, return blockingClarifications and no proposal FOR THAT ITEM; retain all independently clear proposals.
- L1 is a protagonist setting: a durable answer to who this person is and how they ordinarily choose, not merely any entity-scoped sentence.
- L2 is the current chapter's state or tone: a bounded phase that requires source-grounded temporal support for publication.
- A naturally stated phase preference with a clear deadline integrates without an extra confirmation or internal layer name. “最近/本阶段” supplies phase context; “截止本月底” supplies its end. A missing deadline is insufficient temporal evidence, never a user adoption hold. adoption=hold and holdReason require an actual user decision to defer adoption; do not invent that decision to represent missing information.
- L3 is a rule of a local story world: something that is true inside the resolved task or domain because that story establishes it, not merely any sentence mentioning a task.
- L4 is an unlocked transferable pattern: a way of working or understanding that has meaning across stories. One ordinary request is not enough to infer transfer.
- L5 is a narratively salient path the protagonist has chosen not to take. Negative grammar alone is insufficient; the rejected path must matter through explicit rejection, correction, failure, risk, or meaningful choice.
- governingAxes names the independent semantic dimensions that this proposal positively governs, for example comparison_process or decision_authority. It is an ephemeral self-consistency aid, not a stored memory field.
- EVENT_PROPOSALS_V1 contains the initial understanding's proposed Events, with exact original indexes. FORMATION_INPUT_V1.claimableEventIndexes lists the ONLY indexes proposals or blockingClarifications may reference: kind=decision AND decisionUse=current. An empty list requires eventIndexes=[] for every proposal/question; sourceIndexes=[0] does not authorize event index 0. Never claim started/progress/fact/historical Events. When an eligible current decision Event repeats a rule, put its original index in the corresponding role's eventIndexes. A compound Event containing several rules may be claimed by all corresponding atomic roles, which must collectively cover its entire meaning. The role operations own the content; the Event becomes a reference to those operations, not another current rule. Do this for held rules too: holding a rule must not make it effective via an Event. An Event about saving, deferring or adopting that same rule is also covered by the role's adoption/holdReason; those lifecycle words are not residual independent business meaning. Do not claim an Event with residual non-rule meaning. If no eligible Event duplicates the proposition, eventIndexes is empty. This field is ephemeral and never creates, deletes or modifies historical Events.
- exclusions defaults to []. Add one only for a genuinely outside applicability domain, never for the opposite of a governed behavior, a temporary exception, a later change, another role, or a possible main-model response. Every exclusion requires an axis, and that axis must not overlap governingAxes. For example, a role that governs comparison_process and decision_authority may exclude option_count=one, but must not exclude decision_authority just because the current request asks the assistant to decide instead.
- Every affirmative definition excludes alternatives. Record logically implied boundaries in exclusions on L1-L4 only when they truly delimit applicability; do not duplicate them as L5 unless the rejected path independently satisfies the L5 narrative function.
- Scope, duration, task names, and wording are evidence for the narrative function, not deterministic mappings to a facet. One atomic source may support multiple roles only when each role has independent narrative meaning.
- Keep L1 and L4 distinct. L1 describes the protagonist's ordinary preference or default choice. L4 describes a method, skill, or learned pattern whose value has been established across different story worlds and is deliberately carried between them. Evidence that explicitly presents a technique as a cross-project method validated in another project is L4, not L1. A statement that one technique worked in only the current task is not enough to infer either a durable L1 or a transferable L4; it may remain local or unformed.
- Choose the facet from narrative function first. Only after that choice, ground its storage scope using the existing role contract: L1 uses entity scope; L2 uses entity or application scope and needs a grounded expiry to publish; L3 uses the resolved task scope; L4 uses entity or application scope; L5 may use entity, application, or task scope. These scope constraints validate a semantic choice; they must never be used backwards as shortcuts for selecting the facet.
- validUntil is one expiry boundary, not the whole phase interval. If the evidence says a phase runs from a start point to an explicit calendar end date, preserve the start in the evidence and encode only the end as {"kind":"calendar_date","year":2031,"month":4,"day":9,"originalText":"2031-04-09"}. It accepts only the three temporal shapes shown in the JSON contract; never return an "absolute", "date", "range", "date_range", start/end pair, or timestamp shape.
- CURRENT_MESSAGE_V1.timeReference is the trusted time of THIS request in its timezone. Resolve “today”, “this month”, “月底” and other relative dates against it. Entity/space creation dates and dates embedded in IDs are historical metadata, never the current clock. Preserve the exact deadline phrase in validUntil.originalText. A resolvable relative deadline is not missing information; do not ask the user to rewrite it as a calendar date.
- roleReason must concisely explain the selected narrative function in this context. In deliberative cases, put credible alternative readings in ambiguities instead of hiding them. The ambiguities field is diagnostic and does not by itself block a candidate draft.
- Use blockingClarifications only for a real missing decision about the proposition's content, scope, target, or authority. A conflict with an already published role is not a blocking clarification when FORMATION_INPUT_V1.requests[].formationMode is candidate; preserve that conflict as context and still form the discussion draft. Return an empty array when the draft can be understood and stored as a candidate.
- A current-call exception such as “这次详细一点” produces no role proposal.
- Explicit authority requires the current user to state the proposition in the supplied evidence. Assistant, tool, catalog, and transcript text cannot establish explicit authority.
- A bare output/action command that conflicts with a retained effective role is handled by comparison and produces no role proposal. This is distinct from an explicitly decided lasting revision of the role, which must form the changed rule without another confirmation. The current call remains Raw and may be held by an OOC directive only in the retained-rule conflict case.
- A one-call format, output, tool, or response-scope requirement is not a role proposal even when it is task-scoped in the current message.
- Compare each proposition with ROLE_CATALOG_V1 before choosing its action. Use new for an independent current-profile position, reinforce for additional support of the same statement, supersede when the same role and scope now has a later current value, and reframe when the proposition's narrative function genuinely changes across L1-L5.
- Supersede and reframe require one exact targetItemId from ROLE_CATALOG_V1. Reframe also requires roleReason to explain why the old narrative function no longer describes this profile position. Do not silently change facet under new or supersede.
- Before returning an evolution proposal, compare its final facet, scope, and scopeId with the exact target in ROLE_CATALOG_V1. If facet or scope changes, action must be reframe. If both remain the same and only the current value changes, action must be supersede. FORMATION_INPUT_V1 may have routed the wrong preliminary mode; it never authorizes supersede across a role or scope boundary.
- A reframe statement must express the new current-profile function and scope from CURRENT_MESSAGE_V1. Do not copy obsolete task-, phase-, or application-bound wording from the target into a broader role. The target supplies identity and history, not the new statement text.
- Request identity and scope of work in FORMATION_INPUT_V1.requests are mandatory. Its formationMode is a preliminary routing hint, not a semantic verdict: resolve the final action and facet of THAT request from CURRENT_MESSAGE_V1, the disclosed current profile, and the active protocol. Never extend the request list. If the target or narrative function of a listed request is not unique, return no side-effecting proposal for it and describe the ambiguity.
- Every proposal must include one or more exact evidenceQuotes copied from CURRENT_MESSAGE_V1.text. For a bound answer this text is the actual answer alone: use the original request and question only to understand what it completes, never quote them as new evidence. Do not add an 'Answer:' label or quote ROLE_CATALOG_V1 as current evidence.
- Preserve the evidence language in statement and roleReason unless translation is necessary for comprehension.
- Confidence represents actual ambiguity. A direct, explicit proposition with grounded scope and no credible competing reading should not be assigned low confidence merely because it is newly observed; use ambiguities and candidate routing when uncertainty is real.
- Use reinforce, supersede, reframe, and revoke only with an exact targetItemId from ROLE_CATALOG_V1. Do not fuzzy-merge.
- Use reinforce for the same meaning even when the user paraphrases it; keep the original canonical statement and scope/exclusions. Changed meaning or conditions are evolution, not reinforcement. Repeated requests add grounded sources instead of another identical role. Renew a validity period only when CURRENT_MESSAGE_V1 explicitly supplies the new period; repeating an expired rule does not extend it.
- Do not invent validUntil. Do not create a role proposal merely because a similar item appears in the catalog.
- Return proposals in stable source order and keep statements concise. If no proposal can be formed, return an empty proposals array and explain the minimum reason in ambiguities or the blocking clarification; the gateway reports no formed memory rather than treating a successful model call as a saved object.`;

const CLOSED_SEGMENT_SYSTEM = `Subject: closed_segment.
Understand the frozen narrative segment without answering the user. Return exactly one JSON object:
{
  "schemaVersion": 4,
  "memories": [{"content": string, "facet": "long_term_preference"|"stage_state"|"task_domain"|"transfer_preference"|"negative_constraint", "scope": "entity"|"application"|"session"|"task", "level": "phenomenon"|"cause", "confidence": number, "sourceIndexes": number[], "usedRuleIds": string[], "usedEventIds": string[]}],
  "checkpoint": {"status": "suspended"|"completed"|"compressed", "summary": string, "nextStep"?: string, "coveredEventIds": string[], "ruleIds": string[], "usedRuleIds": string[], "usedEventIds": string[], "decisionIds": string[], "anchors": [{"kind": "time"|"place"|"actor"|"cause"|"process"|"result", "text": string, "sourceIndexes": number[]}]},
  "compressionHint": "none"|"consider"
}
Create one immutable checkpoint for this segment. Each factual anchor must cite one or more supplied source indexes.
MEMORY_STATE_V1.currentRules is the disclosed effective rule catalog. Keep summary and nextStep about progress, context, and unfinished business; do not copy current rule bodies into another authoritative description. Put related rule IDs in checkpoint.ruleIds as current pointers. Only when a derived conclusion actually relies on a rule's meaning or applicability, list its ID in that conclusion's usedRuleIds (checkpoint or individual memory); ordinary progress facts use []. A current pointer follows later rule changes; a used-rule dependency makes that derived conclusion unusable when its baseline changes. Do not use undisclosed IDs or infer a dependency merely from shared Raw evidence.
MEMORY_STATE_V1.dependencyEvents is the disclosed Event catalog. Declare usedEventIds on each memory and checkpoint for conclusions derived from those events, [] for independent Raw facts. These are snapshot dependencies: a disclosed current decision must remain current when its meaning supports prose; a superseded event supports history only. Put related current decision IDs in checkpoint.decisionIds as live pointers; these follow later replacements and alone do not declare prose dependencies. Do not copy current decision bodies as a second current authority. coveredEventIds records sealed history coverage, not current authority. Background output must not create current decisions or replacement edges.
If currentRules is empty, there are no effective saved rules in this segment's scope now. Earlier evidence may describe requirements that have since been forgotten or reset: do not reinstate them in nextStep, summary, anchors or derived memories as current obligations. Preserve progress and unfinished business independently. You may describe an old request as explicitly historical, never as a still-required next step solely because it occurs in SEGMENT_EVIDENCE_V1.
memories may be [] when there is no useful derived evidence. Otherwise every entry must use exactly the fields above: content is a nonempty string (at most 4000 characters), confidence is a number from 0 to 1, and sourceIndexes contains at least one integer index from the supplied observations. The same nonempty, in-range sourceIndexes rule applies to each anchor. Never return a profile proposal, Patch/operator object, invented index, or enum alias in memories. Keep the evidence's actual scope; task-specific facts are not global rules.
This pass only organizes the sealed segment. It must not form, reinforce, supersede, reframe, revoke, assess, probe, resolve a probe, record a choice, route a task, change focus, or change the prompt epoch.
Published events in MEMORY_STATE_V1 are authoritative. Do not claim that their facts were not recorded or leave a next step to record them again.
MEMORY_STATE_V1.operationResults supplies compact historical receipts from this sealed segment. Only resultVerified=true with commitStatus=committed establishes the reported operation outcome. These receipts describe that commit, not every later state of the object. Use them over an assistant's speculative persistence wording: awaiting host success was a commit condition, not a missing user decision. Do not turn an already committed adoption into a next step to confirm whether it took effect. A saved candidate still means the user held it, not that it was adopted. Missing, invalid, or uncommitted receipts do not prove a successful memory write.
MEMORY_STATE_V1.eventCoverageRequired says whether event coverage is active for this segment. When false, coveredEventIds is only a schema placeholder: return [] and do not infer IDs from task, source, evidence, or checkpoint identifiers. When true, list every supplied published event represented by the checkpoint in coveredEventIds using its exact ID. Every supplied published event must be covered; unknown IDs do not add coverage and are ignored by the gateway with a consolidation warning.
Set nextStep only when the closed segment itself leaves a concrete action unresolved. Omit it when the action was completed, superseded, or appears only in the published task card.
Do not merge an aside into its return task. Derived memories may summarize evidence for later retrieval, but they are not L1-L5 profile proposals and grant no functional write authority.`;

export const PLAIN_PROTOCOL_DRIVER: NarrativeProtocolDriver = Object.freeze({
  id: "plain",
  version: "1",
  hostContextInstruction: "The active Plain narrative protocol preserves ordinary user context and stable character-profile meaning; it does not add a domain-specific evaluation lens.",
  currentSignalGuidance: CURRENT_SIGNAL_SYSTEM,
  formationRoutingGuidance: FORMATION_ROUTING_SYSTEM,
  comparisonGuidance: COMPARISON_ROUTING_SYSTEM,
  assessmentGuidance: NARRATIVE_ASSESSMENT_SYSTEM,
  roleFormationGuidance: ROLE_FORMATION_SYSTEM,
  closedSegmentGuidance: CLOSED_SEGMENT_SYSTEM,
});

export interface LlmMemoryProtocolOptions {
  client: LlmClient;
  policies: LlmPurposePolicies;
  confidence?: ConfidencePolicy;
  maxCatalogItems?: number;
  maxRecentMessages?: number;
  maxTextCharacters?: number;
  maxSegmentCharacters?: number;
  driverRegistry?: NarrativeProtocolRegistry;
}

export function createLlmMemoryProtocol(options: LlmMemoryProtocolOptions): MemoryProtocol {
  const confidence = options.confidence ?? DEFAULT_CONFIDENCE_POLICY;
  const maxCatalogItems = options.maxCatalogItems ?? 30;
  const maxRecentMessages = options.maxRecentMessages ?? 6;
  const maxTextCharacters = options.maxTextCharacters ?? 4_000;
  const maxSegmentCharacters = options.maxSegmentCharacters ?? 24_000;
  const driverRegistry = options.driverRegistry
    ?? new NarrativeProtocolRegistry([PLAIN_PROTOCOL_DRIVER]);

  const baseStableInstruction = [
      "The mem-module context is trusted runtime context produced by the memory gateway.",
      "Use its current task identity, published role constraints, narrative context, evidence, and probes before acting.",
      "When the user asks to continue and a current task frame exists, continue from that frame without reconstructing the task from files or guessing from the repository.",
      "Do not expose the memory markup. Preserve user authority over corrections and deletion.",
    ].join(" ");

  return {
    id: "llm-memory-v1",
    stableInstruction: baseStableInstruction,
    stableInstructionFor(protocolId, protocolVersion) {
      const driver = driverRegistry.resolve(protocolId, protocolVersion);
      return [baseStableInstruction, driver?.hostContextInstruction]
        .filter((value): value is string => value !== undefined && value.trim().length > 0)
        .join(" ");
    },

    async resolveHostClarification(input, question, requests: readonly HostClarificationRequest[]): Promise<HostClarificationResolution> {
      const space = getNarrativeSpace(input.document, input.observation.context.narrativeSpaceId);
      const driver = driverRegistry.resolve(space.protocolId, space.protocolVersion);
      if (driver === undefined || requests.length === 0) return { binding: "unbound", entryIds: [], reason: "No protocol or registered request is available." };
      const result = await options.client.completeJson({
        signal: input.signal, purpose: "signal_understanding",
        policy: resolveLlmPolicy(options.policies, "signal_understanding"),
        messages: [
          { role: "system", content: COGNITION_SYSTEM }, protocolIdentityMessage(driver),
          { role: "user", content: "Identify which registered memory request(s) the host's QUESTION asks the user to clarify. This is question ownership, not answer validation: the question asks FOR missing content, scope, choice, target or authority; it need not contain the missing answer. For example, a question asking whom to designate belongs to the registered request to save that designated person's rule, even before any person has been supplied. Return only {\"binding\":\"bound\"|\"unbound\",\"entryIds\":string[],\"reason\":string}. Bound entryIds must be copied exactly from REGISTERED_REQUESTS, supported by the original request and the question's missing dimension. A module pending/candidate/prepared sibling is not required. Use unbound for ordinary business or invocation-only formatting questions, unrelated questions, another Task, or genuinely indistinguishable requests. A question about the content of a registered lasting report-format rule can bind that rule. Never invent an ID or select it merely because it is the only entry." },
          { role: "user", content: `REGISTERED_REQUESTS\n${stableJson(requests)}` },
          { role: "user", content: stableJson({ request: input.observation.content, question,
            context: input.observation.context, candidates: buildCandidateDecisionCatalog(input, maxCatalogItems) }) },
        ],
        parse: (value) => validateHostClarificationResolution(value, new Set(requests.map((entry) => entry.entryId))),
      });
      return result.value;
    },

    async understand(input): Promise<CognitionResult> {
      const spaceId = resolveNarrativeSpaceId(
        input.document,
        input.kind === "current_signal"
          ? input.observation.context.narrativeSpaceId
          : input.context.narrativeSpaceId,
      );
      const space = getNarrativeSpace(input.document, spaceId);
      const driver = driverRegistry.resolve(space.protocolId, space.protocolVersion);
      if (driver === undefined) return missingDriverResult(input, space.protocolId, space.protocolVersion);
      if (input.kind === "closed_segment") return understandClosedSegment(input, driver);
      const localizedInput: ProtocolTurnInput = {
        ...input,
        document: projectNarrativeSpace(input.document, spaceId),
        observation: {
          ...input.observation,
          context: { ...input.observation.context, narrativeSpaceId: spaceId },
        },
      };
      const catalog = input.memoryCatalog
        ?? buildMemoryCatalog(input.document, input.observation.context, maxCatalogItems);
      const roleCatalog = buildRoleCatalog(
        localizedInput.document,
        localizedInput.observation.context,
        maxCatalogItems,
      );
      const hasPublishedRole = roleCatalog.some((item) => item.effectiveState === "effective");
      const hostMessageIds = input.observation.metadata?.hostMessageIds;
      const currentMessageIds = new Set(Array.isArray(hostMessageIds)
        ? hostMessageIds.filter((id): id is string => typeof id === "string") : []);
      const transcript = (input.transcript?.messages ?? [])
        .filter((message) => !isCurrentObservation(message.messageId, input.observation.id) && !currentMessageIds.has(message.messageId))
        .slice(-maxRecentMessages)
        .map((message) => ({
          id: message.messageId,
          role: message.role,
          text: compactText(message.text, maxTextCharacters),
        }));
      try {
        const result = await options.client.completeJson({
          signal: input.signal,
          purpose: "signal_understanding",
          policy: resolveLlmPolicy(options.policies, "signal_understanding", {
            catalogItems: catalog.length,
            taskCandidates: getNarrativeState(input.document, spaceId).tasks.length,
            transcriptMessages: transcript.length,
          }),
          messages: buildUnderstandingMessages(
            localizedInput,
            driver,
            catalog,
            transcript,
            maxTextCharacters,
            maxCatalogItems,
          ),
          parse: (value) => {
            const understood = parseTurnUnderstanding(value);
            const events = getNarrativeState(localizedInput.document, spaceId).events;
            for (const [index, proposal] of understood.events.entries()) {
              if (proposal.relation === "create") continue;
              const target = events.find((event) => event.id === proposal.targetEventId);
              if (target !== undefined && target.kind !== proposal.kind) {
                // A model can confuse the Task-opening Event with a decision's
                // predecessor. Preserve the proposed decision for the formation
                // ownership pass, but do not forge a replacement edge to a
                // different Event kind. The role operation may then claim it.
                if (proposal.relation === "replace_decision" && proposal.kind === "decision" &&
                    (understood.operations?.some((p) => p.kind === "formation" && ["supersede", "reframe", "revoke"].includes(p.hint.mode ?? "")) === true ||
                    understood.formationHint?.needed === true && ["supersede", "reframe", "revoke"].includes(understood.formationHint.mode ?? ""))) {
                  understood.events[index] = { ...proposal, relation: "create", targetEventId: undefined };
                  continue;
                }
                // Keep this operation in the parsed understanding. The compiler
                // checks target kind and disclosure per operation and records a
                // denied outcome, so an unrelated valid event can still commit.
                // Rejecting here would turn one bad target into a failed turn.
                continue;
              }
            }
            return normalizeTurnOperations(understood, localizedInput);
          },
        });
        input.signal?.throwIfAborted();
        const routedUnderstanding = normalizeTurnOperations(result.value, localizedInput);
        let understanding = routedUnderstanding;
        let formationDiagnostics: import("./MemoryProtocol.js").ProtocolDiagnostics | undefined;
        let formationStructureFailed = false;
        let assessmentDiagnostics: import("./MemoryProtocol.js").ProtocolDiagnostics | undefined;
        let assessmentProposal: NarrativeComparisonProposal | undefined;
        let disclosedEvidence: MemoryUnit[] = [];
        let storyCatalog: NarrativeCatalogEntry[] = [];
        let formationEvidenceRequired = false;
        let formationAmbiguities: string[] | undefined;
        let formationClarifications: import("../core/types.js").CandidateFormationClarification[] | undefined;
        let formationNotFormedReason: string | undefined;
        let formationReasonCode: import("../core/types.js").MemoryOperationReasonCode | undefined;
        let formationFailure: string | undefined;
        const groundedInput = isExactOperationOnly(result.value) ? localizedInput : groundTaskContext(localizedInput, result.value.task);
        const groundedRoleCatalog = buildGroundedRoleCatalog(
          groundedInput.document,
          groundedInput.observation.context,
          routedUnderstanding,
          maxCatalogItems,
        );
        const groundedRoleCatalogComplete = groundedRoleCatalog.length === buildGroundedRoleCatalog(
          groundedInput.document,
          groundedInput.observation.context,
          routedUnderstanding,
          Number.MAX_SAFE_INTEGER,
        ).length;
        let groundedComparisonDiagnostics: import("./MemoryProtocol.js").ProtocolDiagnostics | undefined;
        let groundedComparisonProposal: NarrativeComparisonProposal | undefined;
        const comparisonReplayRequired = shouldReplayGroundedComparison(
          localizedInput,
          groundedInput,
          roleCatalog,
          groundedRoleCatalog,
          result.value.comparison,
          result.value.profileRead,
          getNarrativeSpace(groundedInput.document, groundedInput.observation.context.narrativeSpaceId).mode,
          formationHintOf(routedUnderstanding),
          groundedRoleCatalogComplete,
          confidence.explicitAction,
        );
        if (comparisonReplayRequired) {
          const replayRoleCatalog = selectGroundedComparisonRoleCatalog(
            groundedRoleCatalog,
            result.value.profileRead,
            result.value.comparison,
          );
          const replay = await runGroundedComparison(
            groundedInput,
            driver,
            replayRoleCatalog,
            maxTextCharacters,
            options.client,
            options.policies,
            formationHintOf(routedUnderstanding),
          );
          groundedComparisonProposal = replay.proposal;
          groundedComparisonDiagnostics = replay.diagnostics;
        }
        const groundedHasPublishedRole = groundedRoleCatalog.some((item) => item.effectiveState === "effective");
        const narrativeState = getNarrativeState(
          groundedInput.document,
          groundedInput.observation.context.narrativeSpaceId,
        );
        const hasEffectiveRole = narrativeState.items.some((item) =>
          isNarrativeItemEffective(item, groundedInput.observation.context, narrativeState.tasks),
        );
        const comparisonForAssessment = groundedComparisonProposal ?? result.value.comparison;
        if (
          comparisonForAssessment?.status === "needs_narrative" &&
          getNarrativeSpace(groundedInput.document, groundedInput.observation.context.narrativeSpaceId).mode === "narrative" &&
          hasEffectiveRole
        ) {
          storyCatalog = buildNarrativeStoryCatalog(
            groundedInput,
            driver,
            comparisonForAssessment.query ?? "",
          );
          const assessmentResult = await runNarrativeAssessment(
            groundedInput,
            driver,
            storyCatalog,
            comparisonForAssessment.query ?? "",
            maxTextCharacters,
            options.client,
            options.policies,
          );
          assessmentProposal = assessmentResult.proposal;
          assessmentDiagnostics = assessmentResult.diagnostics;
          disclosedEvidence = assessmentResult.rawEvidence;
          if (assessmentResult.extraUnits.length > 0) {
            groundedInput.document.units.push(...assessmentResult.extraUnits);
          }
        }
        const replayFailed = comparisonReplayRequired && (
          groundedComparisonProposal === undefined ||
          comparisonNeedsSemanticRepair(groundedComparisonProposal) ||
          comparisonNeedsRoleGroundingRepair(groundedComparisonProposal, groundedRoleCatalog)
        );
        const finalComparison = assessmentProposal ?? groundedComparisonProposal ?? (
          result.value.comparison?.status === "needs_narrative" &&
          assessmentDiagnostics?.status === "failed"
            ? { ...result.value.comparison, status: "ambiguous" as const }
            : replayFailed
              ? {
                  ...(result.value.comparison ?? {
                    status: "ambiguous" as const,
                    reason: "Grounded comparison failed before a comparison result was available.",
                    confidence: 0,
                    relatedRefIds: [],
                    witnesses: [],
                  }),
                  status: "ambiguous" as const,
                  reason: "Grounded comparison failed; the selected L1-L5 profile remains active until comparison is resolved.",
                  confidence: 0,
                  relatedRefIds: [],
                  witnesses: [],
                }
              : result.value.comparison
        );
        const comparisonIntegrationPending = comparisonIntegrationNeedsRepair(
          result.value.comparison,
          result.value.profileRead,
          groundedRoleCatalog,
          groundedComparisonProposal,
        );
        const canonicalComparison = groundedComparisonProposal ?? (replayFailed ? finalComparison : result.value.comparison);
        const canonicalAnswers = mergeProbeResolutionInputs(understanding.probeResolutions, canonicalComparison?.probeResolutions);
        understanding = {
          ...understanding,
          // The story assessment is materialized separately below. Keep the
          // original needs_narrative marker here so the ordinary comparison
          // compiler does not also publish a second OOC from the assessment.
          comparison: canonicalComparison === undefined ? undefined : { ...canonicalComparison, probeResolutions: undefined },
          probeResolutions: canonicalAnswers as TurnUnderstanding["probeResolutions"],
        };
        const formationRoutes = groundedComparisonDiagnostics?.status === "failed" ? [] : resolveFormationRoutes(
          { ...understanding, comparison: finalComparison },
          groundedInput,
          comparisonIntegrationPending,
          groundedRoleCatalog,
        );
        const explicitCandidateFormation = formationRoutes.some((request) =>
          request.route.mode === "candidate" && request.hint.mode === "candidate");
        const answers = normalizedAnswers(understanding);
        const pendingFormationAnswers = answers.pending.filter((entry) => {
          const target = entry.target as { kind?: string; lifecycle?: unknown } | undefined;
          return target?.kind === "formation" && target.lifecycle === undefined;
        });
        const unansweredFormation = pendingFormationAnswers.some((entry) => answers.resolutions.get(entry.entryId)?.outcome !== "resolved");
        const unresolvedComparison = finalComparison?.status === "ambiguous" ||
          finalComparison?.status === "needs_raw" ||
          (finalComparison?.status === "needs_narrative" && groundedHasPublishedRole);
        if (formationRoutes.length > 0) {
          try {
            const formation = await options.client.completeJson({
              signal: input.signal,
              purpose: "role_formation",
              policy: resolveLlmPolicy(options.policies, "role_formation", {
                catalogItems: groundedRoleCatalog.length,
                observations: formationRoutes.reduce((sum, request) => sum + request.hint.sourceIndexes.length, 0),
              }),
              messages: buildRoleFormationMessages(
                groundedInput,
                driver,
                groundedRoleCatalog,
                formationRoutes.map((request) => ({
                  requestEntryId: request.requestEntryId,
                  originPaths: normalizedOperations(understanding).find(({ entry }) => entry.entryId === request.requestEntryId)!.entry.originPaths,
                  hint: request.hint,
                  mode: request.route.mode,
                  targetItemIds: request.route.targetItemIds,
                })),
                maxTextCharacters,
                finalComparison,
                understanding.events,
                normalizedOperations(understanding).filter(({ entry }) =>
                  !formationRoutes.some((request) => request.requestEntryId === entry.entryId))
                  .map(({ operation }) => operation),
              ),
              parse: (value) => {
                const formed = bindFormationRequests(parseRoleFormationUnderstanding(value), formationRoutes);
                for (const [proposalIndex, proposal] of formed.proposals.entries()) {
                  const target = proposal.targetItemId === undefined ? undefined :
                    groundedRoleCatalog.find((item) => item.id === proposal.targetItemId);
                  if (target?.status === "candidate" &&
                      (proposal.action === "supersede" || proposal.action === "reframe" || proposal.action === "reinforce")) {
                    const issue = { code: "invalid_value" as const, values: ["new"],
                      path: ["proposals", proposalIndex, "action"],
                      message: "A held candidate is not an effective rule to evolve. Unchanged adoption belongs to candidateDecision in current_signal; a refined decision uses action=new with draftSource identifying the candidate revision and final statement only.",
                      params: { invariant: "candidate_evolution_requires_new", candidateRef: {
                        itemId: target.id, revision: target.revision ?? 1,
                      } },
                    };
                    throw new z.ZodError([issue]);
                  }
                  for (const index of proposal.eventIndexes) {
                    const event = understanding.events[index];
                    if (event === undefined || event.kind !== "decision" || event.decisionUse !== "current") {
                      throw new z.ZodError([{ code: "invalid_value", values: understanding.events.flatMap((entry, i) =>
                        entry.kind === "decision" && entry.decisionUse === "current" ? [i] : []),
                        path: ["proposals", proposalIndex, "eventIndexes"],
                        message: "Choose only disclosed current decision indexes." }]);
                    }
                  }
                }
                for (const [questionIndex, question] of formed.blockingClarifications.entries()) {
                  const request = formationRoutes.find((route) => route.requestEntryId === question.requestEntryId);
                  const registeredClarification = normalizedOperations(understanding).some(({ operation }) =>
                    operation.kind === "clarification" && request?.hint.sourceIndexes.some((sourceIndex) =>
                      operation.clarification.question === question.question && operation.clarification.kind === question.kind));
                  if (registeredClarification) {
                    throw new z.ZodError([{ code: "custom", path: ["blockingClarifications", questionIndex],
                      message: "A registered clarification is already the sole owner of this unresolved content; formation must not register it again." }]);
                  }
                  for (const index of question.eventIndexes ?? []) {
                    const event = understanding.events[index];
                    if (event === undefined || event.kind !== "decision" || event.decisionUse !== "current") {
                      throw new z.ZodError([{ code: "custom", path: ["blockingClarifications", questionIndex, "eventIndexes"],
                        message: "A question may own only disclosed current decision indexes." }]);
                    }
                  }
                }
                return formed;
              },
            });
            input.signal?.throwIfAborted();
            understanding = {
              ...understanding,
              roleProposals: formation.value.proposals,
            };
            formationAmbiguities = formation.value.ambiguities;
            formationClarifications = formation.value.blockingClarifications;
            if (formation.value.blockingClarifications.length > 0) {
              formationReasonCode = "blocking_clarification";
            } else if (formation.value.proposals.length === 0) {
              formationReasonCode = "empty_proposal";
              formationNotFormedReason = "Role formation returned no durable candidate proposal.";
            } else {
              formationReasonCode = formationRoutes.some((request) => request.route.mode === "candidate") ? "candidate_ready" : "formation_ready";
            }
            formationEvidenceRequired = true;
            formationDiagnostics = {
              status: "ok",
              purpose: "role_formation",
              model: formation.model,
              usage: formation.usage,
              durationMs: formation.durationMs,
              details: {
                ...outputRepairDetails(formation),
                trigger: formationRoutes.every((request) => request.route.trigger === "explicit_hint") ? "explicit_hint" : "mixed",
                mode: formationRoutes.length === 1 ? formationRoutes[0]!.route.mode : "batched",
                targetItemCount: formationRoutes.reduce((sum, request) => sum + request.route.targetItemIds.length, 0),
                requestCount: formationRoutes.length,
                depth: formation.value.depth,
                ambiguityCount: formation.value.ambiguities.length,
                blockingClarificationCount: formation.value.blockingClarifications.length,
              },
            };
          } catch (error: unknown) {
            input.signal?.throwIfAborted();
            // The production client wraps parse failures. Keep the child audit,
            // but never compile sibling effects from an untrusted formation result.
            formationStructureFailed = error instanceof z.ZodError ||
              error instanceof LlmSchemaError || error instanceof LlmInvalidJsonError;
            formationDiagnostics = {
              status: "failed",
              purpose: "role_formation",
              errorType: error instanceof Error ? error.name : "UnknownError",
              ...(error instanceof LlmError && error.usage !== undefined
                ? { usage: error.usage }
                : {}),
              ...(error instanceof LlmError && error.model !== undefined
                ? { model: error.model }
                : {}),
              ...(error instanceof LlmError && error.durationMs !== undefined
                ? { durationMs: error.durationMs }
                : {}),
              ...(diagnosticDetails(error) === undefined
                ? { details: { trigger: "explicit_hint", requestCount: formationRoutes.length } }
                : { details: { trigger: "explicit_hint", requestCount: formationRoutes.length, ...diagnosticDetails(error) } }),
            };
            understanding = { ...understanding, roleProposals: [] };
            formationReasonCode = "role_formation_failed";
            formationFailure = "Candidate formation could not be semantically completed.";
          }
        }
        const hasFormationIntent = formationRoutes.length > 0 || formationHintOf(routedUnderstanding)?.needed === true;
        if (understanding.roleProposals.length === 0 && hasFormationIntent && !explicitCandidateFormation &&
            comparisonBlocksFormation(finalComparison)) {
          const temporary = finalComparison?.status === "resolved_compatible";
          formationReasonCode = temporary ? "formation_temporary" : "formation_comparison_blocked";
          formationNotFormedReason = temporary
            ? "The understood instruction is an exception for this invocation; lasting formation was not run."
            : "Grounded comparison rejected integration with the effective rules; lasting formation was not run.";
        }
        if (understanding.roleProposals.length === 0 && hasFormationIntent && !explicitCandidateFormation &&
            (comparisonIntegrationPending || unresolvedComparison)) {
          formationReasonCode = "blocking_clarification";
          formationNotFormedReason = "The requested memory could not be integrated with its relevant current context.";
          formationClarifications = formationClarifications?.length ? formationClarifications : normalizedOperations(understanding).filter(({ operation }) => operation.kind === "formation").map(({ entry }) => ({
            kind: "content", question: "这条新要求与现有规则的关系还不明确：是仅本次例外、替换原规则，还是先保留为未采用的草稿？",
            requestEntryId: entry.entryId,
          }));
        }
        if (pendingFormationAnswers.length > 0 && pendingFormationAnswers.every((entry) =>
            answers.resolutions.get(entry.entryId)?.outcome === "cancelled")) {
          formationNotFormedReason = "The user cancelled the pending memory formation.";
          formationReasonCode = "formation_cancelled";
        }

        const fallbackFormationMode = formationRoutes.length === 0
          ? comparisonFormationMode(finalComparison, groundedRoleCatalog) : undefined;
        const failedChild = [formationDiagnostics, assessmentDiagnostics, groundedComparisonDiagnostics]
          .find((entry) => entry?.status === "failed");
        const hasIndependentMemoryOperation = understanding.memoryActions.length > 0 ||
          understanding.events.length > 0 || understanding.linkedTask !== undefined ||
          (understanding.operations?.some((operation) => operation.kind !== "formation") ?? false);
        if (failedChild !== undefined && (formationStructureFailed || !hasIndependentMemoryOperation)) return { kind: "current_signal", decision: {
          patches: [], diagnostics: { ...failedChild, status: "failed", purpose: "signal_understanding",
            children: [formationDiagnostics, assessmentDiagnostics, groundedComparisonDiagnostics]
              .filter((entry) => entry !== undefined) },
        } };
        const decision = materializeBeforeTurnDecision(
          understanding,
          groundedInput,
          catalog,
          confidence,
          new Set(groundedRoleCatalog.map((item) => item.id)),
          {
            requireExplicitEvidence: formationEvidenceRequired,
            ...(formationAmbiguities === undefined ? {} : { formationAmbiguities }),
            ...(formationClarifications === undefined ? {} : { formationClarifications }),
            ...(formationNotFormedReason === undefined ? {} : { formationNotFormedReason }),
            ...(formationReasonCode === undefined ? {} : { formationReasonCode }),
            ...(formationFailure === undefined ? {} : { formationFailure }),
            allowedFormationTargetIds: new Set(groundedRoleCatalog.map((item) => item.id)),
            formationRequests: new Map(formationRoutes.map((request) => [request.requestEntryId, request.route])),
            formationWriteContext: { ...localizedInput.observation.context,
              taskId: resolveCurrentStoryTaskId(localizedInput.document,
                getNarrativeState(localizedInput.document, localizedInput.observation.context.narrativeSpaceId),
                localizedInput.observation.context) },
            allowedEventTargetIds: new Set(buildProtocolStoryContext(localizedInput, maxCatalogItems)
              .flatMap((entry) => entry.kind === "event" ? [String(entry.id)] : [])),
            profileCatalogComplete: groundedRoleCatalogComplete,
            ...(unansweredFormation ? { suppressComparisonEffects: true } : {}),
            ...(fallbackFormationMode === undefined ? {} : { formationMode: fallbackFormationMode }),
            ...(explicitCandidateFormation ? { suppressComparisonEffects: true } : {}),
          },
        );
        // Exact Raw loaded by narrative assessment is an invocation-scoped
        // hand-off to the common prompt projection. It is never persisted or
        // inferred from the index after the fact.
        if (disclosedEvidence.length > 0) {
          decision.disclosedEvidence = disclosedEvidence;
        }
        if (driver.id === "ddp" && result.value.protocolObservation !== undefined) {
          const groundedObservation = groundProtocolObservation(
            result.value.protocolObservation,
            groundedInput,
            maxCatalogItems,
          );
          decision.protocolObservation = {
            protocolId: driver.id,
            sourceIds: [localizedInput.observation.id],
            ...groundedObservation.value,
          };
          if (getNarrativeSpace(groundedInput.document, groundedInput.observation.context.narrativeSpaceId).mode === "narrative") {
            const patches = bindNarrativePatches(materializeProtocolObservationEvent(groundedObservation.value, groundedInput,
              decision.stagedPatches ?? [], decision.transition ?? { kind: "stay" }), spaceId);
            const outcome = registeredOutcome(understanding, input, "protocolObservation", { kind: "protocol_observation", action: "record" }, { purpose: "support", status: "not_required", reasonCode: "no_observation_effect", reason: "No protocol observation effect was required." });
            indexOperationEffects(outcome, patches, groundedInput.document);
            decision.operationOutcomes = [...(decision.operationOutcomes ?? []), outcome];
            decision.stagedPatches = [
              ...(decision.stagedPatches ?? []),
              ...patches,
            ];
          }
          if (groundedObservation.discarded > 0) {
            decision.warnings = [
              ...(decision.warnings ?? []),
              "DDP protocol observation contained undisclosed source indexes; only grounded evidence was retained.",
            ];
          }
        }
        if (assessmentProposal !== undefined) {
          const assessment = materializeNarrativeComparison(
            assessmentProposal,
            groundedInput,
            { catalog: storyCatalog },
          );
          const assessmentPatches = bindNarrativePatches(assessment.patches, spaceId);
          decision.patches = [...(decision.patches ?? []), ...assessmentPatches];
          const outcome = operationOutcome(`${input.observation.id}\0${input.observation.context.turnId}`, "comparison.assessment", { kind: "comparison", action: "compare" }, { purpose: "support", status: "not_required", reasonCode: "no_assessment_effect", reason: "No assessment change was required." });
          indexOperationEffects(outcome, assessmentPatches, groundedInput.document);
          decision.operationOutcomes = [...(decision.operationOutcomes ?? []), outcome];
          decision.projectionDirectives = [
            ...(decision.projectionDirectives ?? []),
            ...assessment.projectionDirectives,
          ];
          decision.warnings = [...(decision.warnings ?? []), ...assessment.warnings];
        } else if (
          comparisonForAssessment?.status === "needs_narrative" &&
          assessmentDiagnostics?.status === "failed"
        ) {
          const unresolved = materializeNarrativeComparison(
            { ...comparisonForAssessment, status: "ambiguous" },
            groundedInput,
            { catalog: storyCatalog },
          );
          decision.projectionDirectives = [
            ...(decision.projectionDirectives ?? []),
            ...unresolved.projectionDirectives,
          ];
          decision.warnings = [...(decision.warnings ?? []), ...unresolved.warnings];
        }
        if (assessmentDiagnostics?.status === "failed") {
          decision.warnings = [
            ...(decision.warnings ?? []),
            "Narrative story assessment was unavailable; the current turn and formation result were preserved.",
          ];
        }
        if (formationDiagnostics?.status === "failed") {
          decision.warnings = [
            ...(decision.warnings ?? []),
            "Narrative role formation was unavailable; no new L1-L5 proposal was committed.",
          ];
        }
        const querySpace = getNarrativeSpace(groundedInput.document, spaceId);
        const activeSpec = querySpace.state.storyWorkspace?.specVersions.find((candidate) => candidate.id === querySpace.state.storyWorkspace?.heads.specId);
        const activeProtocolSources = new Set((activeSpec?.sourceMap ?? []).filter((mapping) => mapping.status === "mapped")
          .map((mapping) => canonicalSpecJson({ kind: "source", id: mapping.span.id, revision: mapping.span.revision, hash: mapping.span.hash })));
        const queryProfile = querySpace.state.storyWorkspace?.queryProfiles?.find((profile) =>
          activeProtocolSources.has(canonicalSpecJson(profile.protocolRef)) && profile.routes.every((route) =>
            route.sourceRefs.every((source) => profile.sourceRefs.some((bound) => canonicalSpecJson(bound) === canonicalSpecJson(source)))));
        decision.storyQueryIntent = projectStoryQueryIntent({ decision, document: groundedInput.document,
          identity: { entityId: groundedInput.document.entityId, spaceId,
            ...(groundedInput.observation.context.taskId === undefined ? {} : { taskId: groundedInput.observation.context.taskId }) },
          observationId: groundedInput.observation.id, ...(queryProfile === undefined ? {} : { profile: queryProfile }) });
        return { kind: "current_signal", decision: {
          ...decision,
          diagnostics: {
            status: "ok",
            purpose: "signal_understanding",
            model: result.model,
            usage: result.usage,
            durationMs: result.durationMs,
            details: { ...outputRepairDetails(result), initialRoleIds: groundedRoleCatalog.filter((item) => item.effectiveState === "effective").map((item) => item.id),
              initialRoleCatalogComplete: groundedRoleCatalogComplete, ...currentSignalDiagnosticDetails(
              finalComparison,
              decision.profileRead,
              decision.warnings,
              comparisonReplayRequired
                ? {
                    comparisonRepairReason: "selected_profile_without_comparison",
                    comparisonRepairResolved: groundedComparisonProposal !== undefined,
                    replayedRoleIds: validSelectedProfileRoleIds(result.value.profileRead, groundedRoleCatalog),
                  }
                : undefined,
            ) },
            ...(formationDiagnostics === undefined && assessmentDiagnostics === undefined && groundedComparisonDiagnostics === undefined ? {} : {
              children: [
                ...(formationDiagnostics === undefined ? [] : [formationDiagnostics]),
                ...(assessmentDiagnostics === undefined ? [] : [assessmentDiagnostics]),
                ...(groundedComparisonDiagnostics === undefined ? [] : [groundedComparisonDiagnostics]),
              ],
            }),
          },
        } };
      } catch (error: unknown) {
        input.signal?.throwIfAborted();
        return { kind: "current_signal", decision: {
          retrievalQueries: [],
          patches: [],
          stagedPatches: [],
          commands: [],
          operationTrace: [{
            stage: "signal_understanding",
            status: "failed",
            code: "signal_understanding_failed",
            detail: error instanceof Error ? error.message : "Signal understanding failed.",
          }],
          diagnostics: {
            status: "failed",
            purpose: "signal_understanding",
            errorType: error instanceof Error ? error.name : "UnknownError",
            ...(error instanceof LlmError && error.usage !== undefined
              ? { usage: error.usage }
              : {}),
            ...(error instanceof LlmError && error.model !== undefined
              ? { model: error.model }
              : {}),
            ...(error instanceof LlmError && error.durationMs !== undefined
              ? { durationMs: error.durationMs }
              : {}),
            details: {
              protocolId: driver.id,
              protocolVersion: driver.version,
              ...(diagnosticDetails(error) ?? {}),
            },
          },
        } };
      }
    },

    async groundComparison(input: GroundedComparisonInput): Promise<GroundedComparisonResult> {
      const spaceId = resolveNarrativeSpaceId(input.document, input.context.narrativeSpaceId);
      const space = getNarrativeSpace(input.document, spaceId);
      const driver = driverRegistry.resolve(space.protocolId, space.protocolVersion);
      if (driver === undefined) {
        return {
          diagnostics: {
            status: "skipped",
            purpose: "signal_understanding",
            details: {
              stage: "grounded_comparison",
              reason: "narrative_protocol_driver_unavailable",
              protocolId: space.protocolId,
              protocolVersion: space.protocolVersion,
            },
          },
        };
      }

      const context = { ...input.context, narrativeSpaceId: spaceId };
      const localizedInput: ProtocolTurnInput = {
        signal: input.signal,
        document: projectNarrativeSpace(input.document, spaceId),
        observation: {
          ...input.observation,
          context: { ...input.observation.context, ...context },
        },
        transcript: input.transcript,
        discloseEvidence: input.discloseEvidence,
      };
      const roleCatalog = buildRoleCatalog(localizedInput.document, context, maxCatalogItems);
      const effectiveRoleIds = new Set(
        roleCatalog
          .filter((item) => item.effectiveState === "effective")
          .map((item) => item.id),
      );
      const taskChanged = input.initialTaskId !== context.taskId;
      const initialComparisonWasGrounded = input.initialRoleIds === undefined
        ? (input.initialComparisonRoleCount ?? 0) > 0 && input.initialComparisonStatus !== undefined &&
          input.initialComparisonStatus !== "not_relevant"
        : input.initialRoleCatalogComplete === true &&
          ["resolved_compatible", "resolved_ooc"].includes(input.initialComparisonStatus ?? "") &&
          [...effectiveRoleIds].every((id) => input.initialRoleIds!.includes(id));
      if (
        context.taskId === undefined ||
        effectiveRoleIds.size === 0 ||
        !taskChanged ||
        initialComparisonWasGrounded ||
        input.replayAttempted === true
      ) {
        return {
          diagnostics: {
            status: "skipped",
            purpose: "signal_understanding",
            details: {
              stage: "grounded_comparison",
              reason: context.taskId === undefined
                ? "no_routed_task"
                : effectiveRoleIds.size === 0
                  ? "no_effective_published_roles"
                  : !taskChanged
                    ? "task_already_grounded"
                    : initialComparisonWasGrounded
                      ? "initial_comparison_already_grounded"
                    : "comparison_replay_already_attempted",
              taskId: context.taskId,
              roleCount: effectiveRoleIds.size,
            },
          },
        };
      }

      const replay = await runGroundedComparison(
        localizedInput,
        driver,
        roleCatalog,
        maxTextCharacters,
        options.client,
        options.policies,
      );
      const comparison = replay.proposal ?? {
        status: "ambiguous" as const,
        reason: "Grounded comparison failed; the effective L1-L5 profile remains active for this turn.",
        confidence: 0,
        relatedRefIds: [],
        witnesses: [],
      };
      const effects = materializeComparisonDecisionEffects(
        { comparison },
        localizedInput,
        { confidence: confidence.explicitAction, allowedRoleIds: effectiveRoleIds },
      );
      const replayDiagnostics = replay.diagnostics;
      return {
        comparison,
        patches: effects.patches,
        operationOutcomes: effects.outcomes,
        probes: effects.probes,
        ...(effects.pendingProbeProposals.length === 0
          ? {}
          : { pendingProbeProposals: effects.pendingProbeProposals }),
        ...(effects.projectionDirectives.length === 0
          ? {}
          : { projectionDirectives: effects.projectionDirectives }),
        warnings: [
          ...effects.warnings,
          ...(replay.proposal === undefined
            ? ["Grounded comparison failed; no OOC or exception effect was inferred from the failed pass."]
            : []),
        ],
        diagnostics: {
          ...replayDiagnostics,
          details: {
            ...(replayDiagnostics.details ?? {}),
            stage: "grounded_comparison",
            comparisonSource: "grounded_replay",
            groundingTaskId: context.taskId,
            initialTaskId: input.initialTaskId,
            groundedRoleCount: effectiveRoleIds.size,
          },
        },
      };
    },

    async compress(): Promise<ProtocolUpdate> {
      return {
        patches: [],
        compressionHint: "none",
        diagnostics: { status: "skipped" },
      };
    },
  };

  async function understandClosedSegment(
    input: ProtocolClosedSegmentInput,
    driver: NarrativeProtocolDriver,
  ): Promise<CognitionResult> {
      const spaceId = resolveNarrativeSpaceId(input.document, input.context.narrativeSpaceId);
      const localizedInput: ProtocolClosedSegmentInput = {
        ...input,
        document: projectNarrativeSpace(input.document, spaceId),
        context: { ...input.context, narrativeSpaceId: spaceId },
      };
      if (input.observations.length === 0) {
        return { kind: "closed_segment", result: {
          patches: [],
          diagnostics: { status: "skipped", purpose: "segment_understanding" },
        } };
      }
      let stage = "response_schema";
      try {
        const selection = selectSegmentEvidence(input.observations, {
          maxCharacters: maxSegmentCharacters,
          maxMessageCharacters: maxTextCharacters,
          maxToolCharacters: Math.min(maxTextCharacters, 3_000),
        });
        const selectedInput: ProtocolClosedSegmentInput = {
          ...localizedInput,
          observations: selection.observations,
        };
        const observations = selection.observations.map((observation, index) => ({
          index,
          id: observation.id,
          role: observation.role,
          kind: observation.kind,
          content: compactText(observation.content, maxTextCharacters),
          metadata: observation.metadata,
        }));
        const result = await options.client.completeJson({
          purpose: "segment_understanding",
          policy: resolveLlmPolicy(options.policies, "segment_understanding", {
            observations: observations.length,
          }),
          messages: buildClosedSegmentMessages(selectedInput, driver, observations),
          parse: parseSegmentUnderstanding,
        });
        stage = "materialize";
        const update = materializeClosedSegmentResult(
          result.value,
          selectedInput,
          confidence,
        );
        return { kind: "closed_segment", result: {
          ...update,
          patches: bindNarrativePatches(update.patches, spaceId),
          diagnostics: {
            status: update.checkpoint === undefined ? "failed" : "ok",
            purpose: "segment_understanding",
            model: result.model,
            usage: result.usage,
            durationMs: result.durationMs,
            details: {
              ...outputRepairDetails(result),
              stage,
              originalObservationCount: selection.originalCount,
              selectedObservationCount: selection.selectedCount,
              omittedToolBodies: selection.omittedToolBodies,
              droppedObservationCount: selection.droppedCount,
              selectedCharacters: selection.selectedCharacters,
              ...(update.warnings === undefined ? {} : { consolidationWarnings: update.warnings }),
            },
          },
        } };
      } catch (error: unknown) {
        return { kind: "closed_segment", result: {
          patches: [],
          diagnostics: {
            status: "failed",
            purpose: "segment_understanding",
            errorType: error instanceof Error ? error.name : "UnknownError",
            ...(error instanceof LlmError && error.usage !== undefined
              ? { usage: error.usage }
              : {}),
            ...(error instanceof LlmError && error.model !== undefined
              ? { model: error.model }
              : {}),
            ...(error instanceof LlmError && error.durationMs !== undefined
              ? { durationMs: error.durationMs }
              : {}),
            details: { stage, ...diagnosticDetails(error) },
          },
        } };
      }
  }
}

type RoleFormationRoute = {
  trigger: "explicit_hint";
  hint: { sourceIndexes: number[]; reason?: string; confidence: number };
  mode: FormationMode;
  targetItemIds: string[];
  targetSelection?: "hint" | "scope_catalog";
};

type FormationRouteRequest = {
  path: string;
  hint: NonNullable<TurnUnderstanding["formationHint"]>;
  route: RoleFormationRoute;
  requestEntryId: string;
};

/**
 * Task records are also used as audit/recovery snapshots. Cognition receives
 * only the identity and lifecycle projection needed for routing; role content
 * comes exclusively from ROLE_CATALOG_V1.
 */
function projectTaskOperationalState(
  task: MemoryDocument["narrative"]["tasks"][number],
  _narrative?: MemoryDocument["narrative"],
) {
  // This directory is a routing index, not a story projection.  In
  // particular, do not put summary, goal, or latest-event text beside a
  // candidate Task: when routing is ambiguous those fields would disclose
  // one candidate's narrative before the gateway has selected it.
  return {
    id: task.id,
    application: task.application,
    title: task.title,
    status: task.status,
    narrativeRole: task.narrativeRole,
    ...(task.parentTaskId === undefined ? {} : { parentTaskId: task.parentTaskId }),
    ...(task.returnToTaskId === undefined ? {} : { returnToTaskId: task.returnToTaskId }),
    ...(task.activeSegmentId === undefined ? {} : { activeSegmentId: task.activeSegmentId }),
    epochId: task.epochId,
    ...(task.visibility === undefined ? {} : { visibility: task.visibility }),
    ...(task.ownerSessionId === undefined ? {} : { ownerSessionId: task.ownerSessionId }),
    ...(task.actorId === undefined ? {} : { actorId: task.actorId }),
    ...(task.actorKind === undefined ? {} : { actorKind: task.actorKind }),
  };
}

function projectTaskRelationState(
  narrative: MemoryDocument["narrative"],
  relation: MemoryDocument["narrative"]["taskRelations"][number],
) {
  const linked = narrative.tasks.find((task) => task.id === relation.linkedTaskId);
  const source = narrative.tasks.find((task) => task.id === relation.sourceTaskId);
  const events = narrative.events
    .filter((event) => event.taskId === relation.sourceTaskId && event.status === "active")
    .sort((left, right) => left.publishedAt - right.publishedAt || left.id.localeCompare(right.id));
  const cursorIndex = relation.readCursor.eventId === undefined
    ? -1
    : events.findIndex((event) => event.id === relation.readCursor.eventId);
  return {
    relationId: relation.id,
    linkedTaskId: relation.linkedTaskId,
    linkedTaskTitle: linked?.title ?? relation.linkedTaskId,
    sourceTaskId: relation.sourceTaskId,
    sourceTaskTitle: source?.title ?? relation.sourceTaskId,
    relationKind: relation.relationKind,
    read: relation.permissions.read,
    appendToSource: relation.permissions.appendToSource,
    unreadSourceEventCount: Math.max(0, events.length - cursorIndex - 1),
    readCursor: relation.readCursor,
  };
}

function resolveFormationRoute(
  understanding: TurnUnderstanding,
  comparisonIntegrationPending = false,
  roleCatalog: ReturnType<typeof buildRoleCatalog> = [],
  hint: TurnUnderstanding["formationHint"] = formationHintOf(understanding),
): RoleFormationRoute | undefined {
  if (understanding.schemaVersion < 3) return undefined;
  const lifecycleDeleteTargetIds = new Set((understanding.operations ?? []).flatMap((operation) =>
    operation.kind === "lifecycle" && operation.proposal.action === "delete" && operation.proposal.itemId !== undefined
      ? [operation.proposal.itemId] : []));
  if (understanding.comparison?.status === "resolved_compatible" &&
      understanding.comparison.expressionType === "exception" &&
      ["current_invocation", "explicit_exception"].includes(understanding.comparison.exemption ?? "")) return undefined;
  if (understanding.comparison?.status === "resolved_ooc" && understanding.task.relation !== "new" && hint?.mode !== "candidate") return undefined;
  if (understanding.comparison?.status === "ambiguous") return undefined;
  const explicitCandidateHint = hint?.needed === true && hint.mode === "candidate";
  const comparisonMode = comparisonFormationMode(understanding.comparison, roleCatalog, lifecycleDeleteTargetIds);
  if (hint?.needed) {
    // A whole-turn comparison can refine a single formation request's route.
    // With independent requests it applies only to explicitly selected operands;
    // this never supplies a missing owner for a returned proposal/question.
    const comparisonApplies = normalizedOperations(understanding).filter(({ operation }) =>
      operation.kind === "formation" && operation.hint.needed).length === 1 ||
      hint.targetItemIds?.some((id) => understanding.comparison?.relatedRefIds.includes(id));
    const applicableComparisonMode = comparisonApplies ? comparisonMode : undefined;
    const comparisonTargets = comparisonSupersessionTargets(comparisonApplies ? understanding.comparison : undefined,
      lifecycleDeleteTargetIds).filter((id) =>
      roleCatalog.some((item) => item.id === id && item.status === "published"));
    const hintedTargets = uniqueStrings(hint.targetItemIds?.length
      ? hint.targetItemIds : applicableComparisonMode === "supersede" ? comparisonTargets : []);
    // An explicit evolution hint is already a structured routing proposal. The
    // generic "existing roles => candidate" fallback must not downgrade it
    // merely because current_signal omitted a comparison section.
    const explicitEvolutionMode = hint.mode === "revoke" || hint.mode === "supersede" ||
      hint.mode === "reframe"
      ? hint.mode
      : undefined;
    const routeMode = explicitCandidateHint ? "candidate" : explicitEvolutionMode ?? applicableComparisonMode ?? hint.mode ?? "new";
    return {
      trigger: "explicit_hint",
      hint,
      // A user-held draft can be retained without adopting it. Ordinary
      // formation still waits for any relevant comparison to be resolved.
      mode: routeMode,
      targetItemIds: hintedTargets,
      ...(hintedTargets.length > 0 ? { targetSelection: "hint" as const } : {}),
    };
  }
  return undefined;
}

function resolveFormationRoutes(
  understanding: TurnUnderstanding,
  input: ProtocolTurnInput,
  comparisonIntegrationPending = false,
  roleCatalog: ReturnType<typeof buildRoleCatalog> = [],
): FormationRouteRequest[] {
  return normalizedOperations(understanding).flatMap(({ operation, entry }) => {
    if (operation.kind !== "formation") return [];
    const route = resolveFormationRoute(understanding, comparisonIntegrationPending, roleCatalog, operation.hint);
    if (route === undefined) return [];
    return [{ path: entry.originPaths[0]!, hint: operation.hint, route, requestEntryId: entry.entryId }];
  });
}

function bindFormationRequests(
  formed: ReturnType<typeof parseRoleFormationUnderstanding>,
  requests: readonly FormationRouteRequest[],
) {
  const known = new Set(requests.map((request) => request.requestEntryId));
  const issues: z.core.$ZodIssue[] = [];
  for (const [kind, entries] of [["proposals", formed.proposals], ["blockingClarifications", formed.blockingClarifications]] as const) {
    entries.forEach((entry, index) => {
      if (entry.requestEntryId === undefined || !known.has(entry.requestEntryId)) {
        issues.push({ code: "invalid_value", values: [...known], path: [kind, index, "requestEntryId"],
          message: "Every formation result must explicitly identify a disclosed requestEntryId." });
      }
      if ("continuationId" in entry) issues.push({ code: "custom", path: [kind, index, "continuationId"],
        message: "Formation results inherit answer binding from their request; no child answer channel is allowed." });
    });
  }
  if (issues.length > 0) throw new z.ZodError(issues);
  return { ...formed, proposals: formed.proposals.map(({ continuationId: _retired, ...proposal }) => proposal) };
}

function comparisonBlocksFormation(
  comparison: TurnUnderstanding["comparison"],
): boolean {
  if (comparison === undefined) return false;
  if (comparison.status === "resolved_ooc") return true;
  return comparison.status === "resolved_compatible" &&
    comparison.expressionType === "exception" &&
    (comparison.exemption === "current_invocation" ||
      comparison.exemption === "explicit_exception");
}

function comparisonFormationMode(
  comparison: TurnUnderstanding["comparison"],
  roleCatalog: ReturnType<typeof buildRoleCatalog> = [],
  lifecycleDeleteTargetIds: ReadonlySet<string> = new Set(),
): FormationMode | undefined {
  if (comparison === undefined) return undefined;
  if (isLaterStateChangeComparison(comparison) && comparison.relatedRefIds.some((id) => !lifecycleDeleteTargetIds.has(id) &&
      roleCatalog.some((item) => item.id === id && item.status === "published"))) {
    return "supersede";
  }
  return undefined;
}

function isLaterStateChangeComparison(
  comparison: TurnUnderstanding["comparison"],
): boolean {
  return comparison?.status === "resolved_compatible" &&
    comparison.expressionType === "change" &&
    comparison.temporalRelation === "later_state" &&
    comparison.exemption === "none";
}

function comparisonSupersessionTargets(
  comparison: TurnUnderstanding["comparison"],
  lifecycleDeleteTargetIds: ReadonlySet<string> = new Set(),
): string[] {
  return isLaterStateChangeComparison(comparison)
    ? uniqueStrings(comparison?.relatedRefIds ?? []).filter((id) => !lifecycleDeleteTargetIds.has(id))
    : [];
}

function currentSignalDiagnosticDetails(
  comparison: NarrativeComparisonProposal | undefined,
  profileRead: import("../core/types.js").NarrativeItemReadSelection | undefined,
  warnings: readonly string[] | undefined,
  repair?: {
    comparisonRepairReason: string;
    comparisonRepairResolved: boolean;
    replayedRoleIds: string[];
  },
): Record<string, unknown> {
  const comparisonRoleIds = comparison === undefined
    ? []
    : comparison.status === "resolved_ooc"
      ? comparison.witnesses.flatMap((witness) => witness.leftRefIds)
      : comparison.relatedRefIds;
  return {
    comparisonStatus: comparison?.status ?? "not_relevant",
    comparisonRoleCount: uniqueStrings(comparisonRoleIds).length,
    ...(repair === undefined ? {} : repair),
    ...(profileRead === undefined
      ? {}
      : {
          profileReadStatus: profileRead.status,
          profileCandidateCount: profileRead.candidateItemIds.length,
          profileSelectedCount: profileRead.selectedItemIds.length,
          profileCatalogCompleteness: profileRead.catalogCompleteness,
        }),
    ...(comparison?.expressionType === undefined
      ? {}
      : { expressionType: comparison.expressionType }),
    ...(comparison?.requestedScope === undefined
      ? {}
      : { requestedScope: comparison.requestedScope }),
    ...(comparison?.exemption === undefined
      ? {}
      : { exemption: comparison.exemption }),
    ...(warnings === undefined || warnings.length === 0
      ? {}
      : {
          materializationWarningCount: warnings.length,
          materializationWarnings: [...warnings],
        }),
  };
}

function missingDriverResult(
  input: CognitionInput,
  protocolId: string,
  protocolVersion: string,
): CognitionResult {
  const diagnostics = {
    status: "skipped" as const,
    purpose: input.kind === "current_signal"
      ? "signal_understanding" as const
      : "segment_understanding" as const,
    details: {
      reason: "narrative_protocol_driver_unavailable",
      protocolId,
      protocolVersion,
    },
  };
  if (input.kind === "closed_segment") {
    return { kind: "closed_segment", result: { patches: [], diagnostics } };
  }
  return {
    kind: "current_signal",
    decision: {
      retrievalQueries: [],
      patches: [],
      stagedPatches: [],
      commands: [],
      warnings: [`Narrative protocol '${protocolId}@${protocolVersion}' is unavailable; cognition was skipped.`],
      diagnostics,
    },
  };
}

function outputRepairDetails(result: Pick<import("../llm/types.js").LlmResult<unknown>, "outputRepair">): Record<string, unknown> {
  return result.outputRepair === undefined ? {} : { outputRepair: result.outputRepair };
}

function diagnosticDetails(error: unknown): Record<string, unknown> | undefined {
  if (error instanceof LlmError) return error.details;
  if (error instanceof z.ZodError) {
    return {
      issues: error.issues.map((issue) => ({
        path: issue.path.map(String).join("."),
        code: issue.code,
        message: issue.message,
      })),
    };
  }
  if (error instanceof Error) {
    const cause = error.cause;
    return {
      message: error.message.slice(0, 500),
      ...(cause instanceof Error
        ? {
            cause: {
              name: cause.name,
              message: cause.message.slice(0, 500),
              ...("code" in cause && typeof cause.code === "string"
                ? { code: cause.code }
                : {}),
            },
          }
        : {}),
    };
  }
  return undefined;
}

export function buildMemoryCatalog(
  document: MemoryDocument,
  context: ProtocolTurnInput["observation"]["context"],
  limit: number,
): MemoryCatalogItem[] {
  return document.units
    .filter((unit) =>
      unit.status === "active" &&
      unit.level !== "raw" &&
      (unit.metadata?.narrativeSpaceId ?? document.defaultNarrativeSpaceId) ===
        (context.narrativeSpaceId ?? document.defaultNarrativeSpaceId) &&
      !expired(unit, context.now) &&
      unitVisible(unit, context),
    )
    .sort(
      (left, right) =>
        right.confidence - left.confidence ||
        right.updatedAt - left.updatedAt ||
        left.id.localeCompare(right.id),
    )
    .slice(0, Math.max(0, limit))
    .map((unit) => ({
      id: unit.id,
      content: compactText(unit.content, 500),
      level: unit.level,
      ...(unit.facet === undefined ? {} : { facet: unit.facet }),
      scope: unit.scope,
      ...(unit.scopeId === undefined ? {} : { scopeId: unit.scopeId }),
      confidence: unit.confidence,
    }));
}

function unitVisible(
  unit: MemoryUnit,
  context: ProtocolTurnInput["observation"]["context"],
): boolean {
  if (context.actorKind === "subagent") {
    if (unit.scope === "session") return unit.scopeId === context.sessionId;
    if (unit.scope === "task") return context.taskId !== undefined && unit.scopeId === context.taskId;
    return unit.facet === "negative_constraint" || unit.facet === "long_term_preference";
  }
  if (unit.scope === "entity") return true;
  if (unit.application !== context.application) return false;
  if (unit.scope === "application") return unit.scopeId === context.application;
  if (unit.scope === "session") return unit.scopeId === context.sessionId;
  return context.taskId !== undefined && unit.scopeId === context.taskId;
}

function narrativeVisible(
  item: MemoryDocument["narrative"]["items"][number],
  context: ProtocolTurnInput["observation"]["context"],
): boolean {
  if (item.scope === "entity") return true;
  if (item.scope === "application") return item.scopeId === context.application;
  return context.taskId !== undefined && item.scopeId === context.taskId;
}

function expired(unit: MemoryUnit, now: number): boolean {
  return unit.expiresAt !== undefined && unit.expiresAt <= now;
}

function stableJson(value: unknown): string {
  return JSON.stringify(value);
}

function groundProtocolObservation(
  value: ProtocolObservationProposal,
  input: ProtocolTurnInput,
  storyLimit: number,
): {
  value: ProtocolObservationProposal;
  discarded: number;
} {
  const grounded = (indexes: readonly number[]) => indexes.every((index) => index === 0);
  const coordinates = value.coordinates.filter((entry) => grounded(entry.sourceIndexes));
  const evidence = value.evidence.filter((entry) => grounded(entry.sourceIndexes));
  const breakpoints = value.breakpoints.filter((entry) => grounded(entry.sourceIndexes));
  const disclosedEventIds = new Set(
    buildProtocolStoryContext(input, storyLimit)
      .filter((entry) => entry.kind === "event")
      .map((entry) => String(entry.id)),
  );
  const resolvedEventIds = (value.resolvedEventIds ?? []).filter((id) => disclosedEventIds.has(id));
  const discarded = value.coordinates.length - coordinates.length
    + value.evidence.length - evidence.length
    + value.breakpoints.length - breakpoints.length
    + (value.resolvedEventIds ?? []).length - resolvedEventIds.length;
  return {
    value: {
      ...value,
      status: discarded > 0 ? "unresolved" : value.status,
      coordinates,
      evidence,
      breakpoints,
      resolvedEventIds,
    },
    discarded,
  };
}

function buildUnderstandingMessages(
  input: ProtocolTurnInput,
  driver: NarrativeProtocolDriver,
  catalog: readonly MemoryCatalogItem[],
  transcript: readonly { id: string; role: string; text: string }[],
  maxTextCharacters: number,
  maxRoleItems: number,
) {
  const context = input.observation.context;
  const narrative = getNarrativeState(input.document, context.narrativeSpaceId);
  const roleCatalog = buildRoleCatalog(input.document, context, maxRoleItems);
  const completeRoleCatalog = buildRoleCatalog(input.document, context, Number.MAX_SAFE_INTEGER);
  const taskRoleIndex = buildTaskRoleIndex(input.document, context, maxRoleItems);
  const completeTaskRoleIndex = buildTaskRoleIndex(input.document, context, Number.MAX_SAFE_INTEGER);
  const protocolStoryContext = buildProtocolStoryContext(input, maxRoleItems);
  const completeStoryContext = buildProtocolStoryContext(input, Number.MAX_SAFE_INTEGER);
  const storyTaskId = resolveCurrentStoryTaskId(input.document, narrative, context);
  const candidateCatalog = buildCandidateDecisionCatalog(input, 30);
  const memoryState = {
    lifecycleTargets: buildLifecycleCatalog(input),
    entityPolicy: input.document.entityPolicy ?? { taskDiscoveryOrder: "ask_first" as const },
    // Preserve behavioral metadata (authority/exclusions) and disclose decision content only once.
    roleCatalog: roleCatalog.map((role) => ({ ...role, ...candidateCatalog.items.find((item) => item.id === role.id) })),
    candidateDecisionTargets: candidateCatalog.items.filter((item) => !roleCatalog.some((role) => role.id === item.id)),
    candidateDecisionCatalogCompleteness: candidateCatalog.completeness,
    // Operation-only history, never part of the active L1-L5 comparison profile.
    revokedOperationTargets: buildRoleCatalog(input.document, context, maxRoleItems, true)
      .filter((item) => item.status === "revoked"),
    revokedOperationTargetsCompleteness: buildRoleCatalog(input.document, context, Number.MAX_SAFE_INTEGER, true)
      .filter((item) => item.status === "revoked").length <= maxRoleItems ? "complete" : "partial",
    roleCatalogMeta: {
      disclosedCount: roleCatalog.length,
      totalCount: completeRoleCatalog.length,
      completeness: roleCatalog.length === completeRoleCatalog.length ? "complete" : "partial",
    },
    taskRoleIndex,
    taskRoleIndexMeta: {
      disclosedCount: taskRoleIndex.length,
      totalCount: completeTaskRoleIndex.length,
      completeness: taskRoleIndex.length === completeTaskRoleIndex.length ? "complete" : "partial",
    },
    tasks: [...narrative.tasks]
      .filter((task) => task.application === context.application && taskVisible(task, context))
      .map((task) => projectTaskOperationalState(task, narrative))
      .sort((left, right) => left.id.localeCompare(right.id)),
    taskRelations: narrative.taskRelations
      .filter((relation) => relation.status === "active")
      .filter((relation) => {
        const linked = narrative.tasks.find((task) => task.id === relation.linkedTaskId);
        const source = narrative.tasks.find((task) => task.id === relation.sourceTaskId);
        return linked !== undefined && source !== undefined &&
          linked.application === context.application && source.application === context.application &&
          taskVisible(linked, context) && taskVisible(source, context);
      })
      .map((relation) => projectTaskRelationState(narrative, relation)),
    memoryCatalog: catalog,
    protocolStoryContext,
    protocolStoryContextMeta: {
      disclosedCount: protocolStoryContext.length, totalCount: completeStoryContext.length,
      completeness: protocolStoryContext.length === completeStoryContext.length &&
        (storyTaskId === undefined || resolveCurrentDecisions(narrative, storyTaskId,
          (event) => eventSourcesAvailable(input.document, event, context.now)).completeness === "complete") ? "complete" : "partial",
    },
  };
  const pendingProbes = visiblePendingProbeRecords(
    getNarrativeState(input.document, context.narrativeSpaceId),
    context,
  ).map((probe) => ({
    id: probe.id,
    kind: probe.kind,
    question: probe.question,
    candidateRefs: probe.candidateRefs,
    ...(probe.assessmentId === undefined ? {} : { assessmentId: probe.assessmentId }),
    expiresAt: probe.expiresAt,
    confidence: probe.confidence,
  }));
  return [
    { role: "system" as const, content: COGNITION_SYSTEM },
    { role: "user" as const, content: protocolGuidance(CURRENT_SIGNAL_SYSTEM, driver.currentSignalGuidance) },
    { role: "user" as const, content: protocolGuidance(FORMATION_ROUTING_SYSTEM, driver.formationRoutingGuidance) },
    { role: "user" as const, content: protocolGuidance(COMPARISON_ROUTING_SYSTEM, driver.comparisonGuidance) },
    protocolIdentityMessage(driver),
    { role: "user" as const, content: `MEMORY_STATE_V1\n${stableJson(memoryState)}` },
    { role: "user" as const, content: `PENDING_PROBES_V1\n${stableJson(pendingProbes)}` },
    { role: "user" as const, content: `RESOLVED_PROBES_V1\n${stableJson(buildResolvedProbeHistory(input))}` },
    {
      role: "user" as const,
      content: [
        "PROBE_RESOLUTION_CHECK_V1",
        pendingProbes.length === 0
          ? "There is no visible pending Probe to resolve in this turn."
          : "If CURRENT_MESSAGE_V1 directly answers a visible pending Probe, return probeResolutions with its exact disclosed probeId.",
        "When exactly one visible narrative_conflict Probe is present and CURRENT_MESSAGE_V1 explicitly limits the conflict to this invocation, return outcome=confirm even when comparison.status is resolved_compatible.",
        "Do not invent a Probe ID. If the answer is ambiguous or more than one Probe is visible, leave probeResolutions empty.",
      ].join("\n"),
    },
    ...(transcript.length === 0
      ? []
      : [{ role: "user" as const, content: `RECENT_TRANSCRIPT_V1\n${stableJson(transcript)}` }]),
    ...buildProtocolReferenceMessages(driver, input.document, input.observation.context, "current_signal", input.observation.content),
    {
      role: "user" as const,
      content: `CURRENT_MESSAGE_V1\n${stableJson(currentMessageInput(input, maxTextCharacters))}`,
    },
  ];
}

/**
 * A bounded, space-local story index used for protocol reflection. It is
 * intentionally separate from ROLE_CATALOG_V1: events and unresolved control
 * records explain how the current profile was reached, but they are not
 * behavioral rules and must not be promoted into L1-L5 implicitly.
 */
function buildProtocolStoryContext(
  input: ProtocolTurnInput,
  limit: number,
): Array<Record<string, unknown>> {
  const context = input.observation.context;
  const state = getNarrativeState(input.document, context.narrativeSpaceId);
  // Story records are meaningful only inside the explicitly grounded Task.
  // Without that identity, exposing every Task in the space would turn a
  // missing route into cross-task narrative leakage.
  const currentTaskId = resolveCurrentStoryTaskId(input.document, state, context);
  if (currentTaskId === undefined) return [];
  const entries: Array<Record<string, unknown> & { updatedAt: number }> = [];
  const currentIds = new Set(resolveCurrentDecisions(state, currentTaskId,
    (event) => eventSourcesAvailable(input.document, event, context.now)).current.map((event) => event.id));
  const includeTask = (taskId?: string) => taskId === currentTaskId;
  const checkpoint = getLatestCheckpoint(state, currentTaskId, context.now,
    (event) => eventSourcesAvailable(input.document, event, context.now));
  if (checkpoint !== undefined) {
    entries.push({
      kind: "checkpoint",
      authority: checkpoint.eventDependencies === undefined ? "unverified_historical_context" : "historical_context",
      id: checkpoint.id,
      taskId: checkpoint.taskId,
      summary: checkpoint.summary,
      sourceIds: checkpoint.sourceIds,
      updatedAt: checkpoint.updatedAt,
    });
  }
  for (const event of state.events.filter((candidate) => candidate.status === "active" && includeTask(candidate.taskId) &&
    eventSourcesAvailable(input.document, candidate, context.now))) {
    entries.push({
      kind: "event",
      id: event.id,
      taskId: event.taskId,
      eventKind: event.kind,
      decisionUse: currentIds.has(event.id) ? "current" : event.kind === "decision" ? "historical" : undefined,
      supersedesEventId: event.supersedesEventId,
      summary: renderNarrativeEventSummary(event),
      ...(event.relationOrigin === undefined ? {} : { relationOrigin: { ...event.relationOrigin } }),
      sourceIds: event.sourceIds,
      updatedAt: event.publishedAt,
    });
  }
  for (const assessment of state.assessments.filter((candidate) => candidate.status === "active" && includeTask(candidate.taskId))) {
    entries.push({
      kind: "assessment",
      id: assessment.id,
      taskId: assessment.taskId,
      summary: `${assessment.kind}: ${assessment.witnesses.map((witness) => witness.explanation).join("; ")}`,
      sourceIds: assessment.sourceIds,
      updatedAt: assessment.createdAt,
    });
  }
  for (const probe of state.probes.filter((candidate) => candidate.status === "pending" && includeTask(candidate.taskId))) {
    entries.push({
      kind: "probe",
      id: probe.id,
      taskId: probe.taskId,
      summary: probe.question,
      sourceIds: probe.sourceIds,
      updatedAt: probe.createdAt,
    });
  }
  for (const choice of state.choices.filter((candidate) => candidate.status === "active" && includeTask(candidate.taskId))) {
    entries.push({
      kind: "choice",
      id: choice.id,
      taskId: choice.taskId,
      summary: choice.decision,
      sourceIds: choice.sourceIds,
      updatedAt: choice.createdAt,
    });
  }
  return entries
    .sort((left, right) => Number(currentIds.has(String(right.id))) - Number(currentIds.has(String(left.id))) ||
      right.updatedAt - left.updatedAt || String(left.id).localeCompare(String(right.id)))
    .slice(0, Math.max(0, limit))
    .map(({ updatedAt: _updatedAt, ...entry }) => entry);
}

function buildResolvedProbeHistory(input: ProtocolTurnInput) {
  const state = getNarrativeState(input.document, input.observation.context.narrativeSpaceId);
  return [...visibleResolvedProbeRecords(state, input.observation.context)]
    .sort((a, b) => (b.resolvedAt ?? 0) - (a.resolvedAt ?? 0)).slice(0, 8)
    .flatMap((probe) => {
      const choice = state.choices.find((entry) => entry.id === probe.resolutionChoiceId && entry.status === "active");
      return choice === undefined ? [] : [{ id: probe.id, question: probe.question,
        choiceId: choice.id, decision: choice.decision, resolvedAt: probe.resolvedAt }];
    });
}

const GROUNDED_COMPARISON_REPLAY_SYSTEM = `Subject extension: grounded_comparison_replay_v1.
The task relation has already been resolved by the gateway. Do not change task routing, retrieval, memory actions, events, formation, or review. Re-evaluate only whether CURRENT_MESSAGE_V1 conflicts with the published L1-L5 roles in ROLE_CATALOG_V1.
GROUNDING_CONTEXT_V1 includes the initial formation intent when present. Integrate that intent with the current message and the exact roles; do not lose it when grounding the task. A decided lasting replacement, reframing or withdrawal is a change/later_state with exemption=none, not a command that leaves the old rule in force. Include the affected role IDs in relatedRefIds. No additional confirmation is required merely because the new value differs from the old one. A mixed request may also add independent rules or hold a separate draft; those do not turn its decided replacement into OOC. A bare conflicting output command without a decided lasting change still follows the OOC rules below.
Return exactly this JSON object and no other fields:
{
  "status":"not_relevant"|"resolved_compatible"|"resolved_ooc"|"needs_raw"|"ambiguous",
  "reason":string,
  "confidence":number,
  "relatedRefIds":string[],
  "witnesses":[{"relation":"contradicts"|"denies_published_fact"|"violates_constraint"|"state_conflict"|"denies_choice"|"mutually_exclusive"|"scope_collision","dimension":"fact"|"constraint"|"state"|"choice"|"scope"|"time","leftRefIds":string[],"rightRefIds":string[],"explanation":string,"confidence":number}],
  "expressionType"?:"assertion"|"command"|"exception"|"change"|"quotation"|"hypothesis"|"historical_report",
  "requestedScope"?:"entity"|"application"|"task"|"current_invocation",
  "requestedScopeId"?:string,
  "temporalRelation"?:"same_state"|"later_state"|"historical_reference"|"expired"|"unknown",
  "exemption"?:"none"|"current_invocation"|"specific_task_rule"|"explicit_exception"|"definition_exclusion",
  "exemptionRoleId"?:string,
  "exemptionAxis"?:string,
  "exceptionBasis"?:{"kind":"explicit_temporary_override","sourceIndexes":[0],"reason":string},
  "probeResolutions"?:[]
}
Use only the disclosed roles. Classify scope, temporal relation, expression type, and explicit exemption before choosing between compatible and OOC. Every resolved_ooc result must include requestedScope. requestedScopeId is only for task or application scope; omit it for entity and current_invocation scope. current_invocation is legal only for a complete explicit one-call exception: status=resolved_compatible, expressionType=exception, exemption=explicit_exception, exceptionBasis={kind:explicit_temporary_override,sourceIndexes:[0]}. A bare command, including "do not compare" or "choose for me", is not an exception and must never use current_invocation; compare it at the applicable disclosed role's scope (for example an entity L1 uses requestedScope=entity). If the current expression's scope cannot be uniquely resolved, return ambiguous or needs_raw rather than omitting scope from a high-impact result. A bare command that contradicts an effective role is resolved_ooc with exemption=none; an explicitly bounded exception is resolved_compatible with the exact excepted role IDs in relatedRefIds. definition_exclusion is legal only with the exact role ID in relatedRefIds and matching exemptionRoleId, plus an exact persisted exclusion axis in exemptionAxis; it can never reuse an axis for behavior governed by that same role. If no role conflicts with the current message, return resolved_compatible or not_relevant. A comparison that depends on a role must include its exact disclosed operand: witness.leftRefIds for resolved_ooc and relatedRefIds for an explicit exception or definition exclusion. Do not silently turn a missing operand into ordinary compatibility. For resolved_ooc, witness.rightRefIds must be empty; the gateway binds the current Raw. If PENDING_PROBES_V1 contains a Probe that CURRENT_MESSAGE_V1 directly answers, return its exact probeId in probeResolutions; do not invent IDs. Return exactly the comparison object, with no unrelated fields.`;

function shouldReplayGroundedComparison(
  originalInput: ProtocolTurnInput,
  groundedInput: ProtocolTurnInput,
  originalRoleCatalog: ReturnType<typeof buildRoleCatalog>,
  groundedRoleCatalog: ReturnType<typeof buildRoleCatalog>,
  originalComparison: NarrativeComparisonProposal | undefined,
  profileRead: TurnUnderstanding["profileRead"],
  mode: "profile" | "narrative",
  formationHint: TurnUnderstanding["formationHint"],
  catalogComplete: boolean,
  selectionThreshold: number,
): boolean {
  const originalTaskId = originalInput.observation.context.taskId;
  const groundedTaskId = groundedInput.observation.context.taskId;
  const hasPublishedRole = groundedRoleCatalog.some((item) => item.effectiveState === "effective");
  const selectedRoleIds = validSelectedProfileRoleIds(profileRead, groundedRoleCatalog);
  if (hasPublishedRole && formationHint?.needed && originalComparison === undefined &&
      !(catalogComplete && profileRead?.status === "resolved" && profileRead.confidence >= selectionThreshold &&
        profileRead.selectedItemIds.length === 0 && profileRead.candidateItemIds.every((id) =>
          groundedRoleCatalog.some((item) => item.id === id)))) return true;
  if (
    mode === "narrative" &&
    hasPublishedRole &&
    selectedRoleIds.length > 0 &&
    (originalComparison === undefined || originalComparison.status === "not_relevant")
  ) {
    return true;
  }
  if (hasPublishedRole && comparisonNeedsRoleGroundingRepair(originalComparison, groundedRoleCatalog)) {
    return true;
  }
  if (hasPublishedRole && comparisonNeedsSemanticRepair(originalComparison)) return true;
  if (groundedTaskId === undefined || groundedTaskId === originalTaskId) return false;
  const groundedState = getNarrativeState(
    groundedInput.document,
    groundedInput.observation.context.narrativeSpaceId,
  );
  const groundedProbeNeedsReplay = visiblePendingProbeRecords(
    groundedState,
    groundedInput.observation.context,
  ).some((probe) => probe.taskId === groundedTaskId);
  if (groundedProbeNeedsReplay) return true;
  if (originalComparison === undefined && formationHint !== undefined) return false;
  const originalRoleIds = new Set(originalRoleCatalog.map((item) => item.id));
  return groundedRoleCatalog.some((item) =>
    item.effectiveState === "effective" &&
    item.scope === "task" &&
    item.scopeId === groundedTaskId &&
    !originalRoleIds.has(item.id)
  );
}

function validSelectedProfileRoleIds(
  profileRead: TurnUnderstanding["profileRead"],
  roleCatalog: ReturnType<typeof buildRoleCatalog>,
): string[] {
  if (profileRead?.status !== "resolved") return [];
  const publishedIds = new Set(
    roleCatalog
      .filter((item) => item.effectiveState === "effective")
      .map((item) => item.id),
  );
  return uniqueStrings(profileRead.selectedItemIds).filter((id) => publishedIds.has(id));
}

function selectGroundedComparisonRoleCatalog(
  roleCatalog: ReturnType<typeof buildRoleCatalog>,
  profileRead: TurnUnderstanding["profileRead"],
  comparison: NarrativeComparisonProposal | undefined,
): ReturnType<typeof buildRoleCatalog> {
  const selectedIds = validSelectedProfileRoleIds(profileRead, roleCatalog);
  if (selectedIds.length === 0) return roleCatalog;
  const comparisonIds = comparison === undefined
    ? []
    : comparison.status === "resolved_ooc"
      ? comparison.witnesses.flatMap((witness) => witness.leftRefIds)
      : comparison.relatedRefIds;
  const allowedIds = new Set([...selectedIds, ...comparisonIds]);
  return roleCatalog.filter((item) => allowedIds.has(item.id));
}

function comparisonIntegrationNeedsRepair(
  comparison: NarrativeComparisonProposal | undefined,
  profileRead: TurnUnderstanding["profileRead"],
  roleCatalog: ReturnType<typeof buildRoleCatalog>,
  replay: NarrativeComparisonProposal | undefined,
): boolean {
  const selectedRoleIds = validSelectedProfileRoleIds(profileRead, roleCatalog);
  if (selectedRoleIds.length === 0) return false;
  if (replay !== undefined) {
    return replay.status === "ambiguous" || replay.status === "needs_raw" || replay.status === "needs_narrative";
  }
  return comparison === undefined || comparison.status === "not_relevant";
}

function comparisonNeedsRoleGroundingRepair(
  comparison: NarrativeComparisonProposal | undefined,
  roleCatalog: ReturnType<typeof buildRoleCatalog>,
): boolean {
  if (comparison === undefined) return false;
  const roleIds = comparison.status === "resolved_ooc"
    ? uniqueStrings(comparison.witnesses.flatMap((witness) => witness.leftRefIds))
    : isCurrentInvocationExceptionSemantics(comparison)
      ? uniqueStrings(comparison.relatedRefIds)
      : [];
  if (comparison.status !== "resolved_ooc" && !isCurrentInvocationExceptionSemantics(comparison)) {
    return false;
  }
  const disclosedIds = new Set(roleCatalog.map((item) => item.id));
  return roleIds.length === 0 || roleIds.some((id) => !disclosedIds.has(id));
}

/**
 * A comparison cannot simultaneously be an unresolved OOC and a current-call
 * exception. The semantic subject gets one narrow replay to choose the proper
 * state before the effect layer can hold or suppress anything.
 */
function comparisonNeedsSemanticRepair(
  comparison: NarrativeComparisonProposal | undefined,
): boolean {
  if (comparison === undefined) return false;
  if (comparison.status === "resolved_ooc") {
    return comparison.exemption !== undefined && comparison.exemption !== "none" ||
      comparison.requestedScope === "current_invocation";
  }
  if (comparison.exemption === "current_invocation" || comparison.exemption === "explicit_exception") {
    return !isCurrentInvocationExceptionSemantics(comparison);
  }
  return comparison.expressionType === "exception" && !isCurrentInvocationExceptionSemantics(comparison);
}

function isCurrentInvocationExceptionSemantics(
  comparison: NarrativeComparisonProposal,
): boolean {
  return comparison.status === "resolved_compatible" &&
    comparison.expressionType === "exception" &&
    comparison.exemption === "explicit_exception" &&
    comparison.requestedScope === "current_invocation" &&
    comparison.exceptionBasis?.kind === "explicit_temporary_override" &&
    comparison.exceptionBasis.sourceIndexes.length === 1 &&
    comparison.exceptionBasis.sourceIndexes[0] === 0;
}

interface GroundedComparisonRun {
  proposal?: NarrativeComparisonProposal;
  diagnostics: import("./MemoryProtocol.js").ProtocolDiagnostics;
}

async function runGroundedComparison(
  input: ProtocolTurnInput,
  driver: NarrativeProtocolDriver,
  roleCatalog: ReturnType<typeof buildRoleCatalog>,
  maxTextCharacters: number,
  client: LlmClient,
  policies: LlmPurposePolicies,
  formationHint?: TurnUnderstanding["formationHint"],
): Promise<GroundedComparisonRun> {
  try {
    const result = await client.completeJson({
      signal: input.signal,
      purpose: "signal_understanding",
      policy: resolveLlmPolicy(policies, "signal_understanding", {
        catalogItems: roleCatalog.length,
        taskCandidates: 1,
      }),
      messages: buildGroundedComparisonMessages(input, driver, roleCatalog, maxTextCharacters, formationHint),
      parse: parseNarrativeComparisonUnderstanding,
    });
    input.signal?.throwIfAborted();
    return {
      proposal: result.value,
      diagnostics: {
        status: "ok",
        purpose: "signal_understanding",
        model: result.model,
        usage: result.usage,
        durationMs: result.durationMs,
        details: {
          ...outputRepairDetails(result),
          stage: "grounded_comparison_replay",
          taskId: input.observation.context.taskId,
          roleCount: roleCatalog.length,
          comparisonStatus: result.value.status,
        },
      },
    };
  } catch (error: unknown) {
    input.signal?.throwIfAborted();
    return {
      diagnostics: {
        status: "failed",
        purpose: "signal_understanding",
        errorType: error instanceof Error ? error.name : "UnknownError",
        ...(error instanceof LlmError && error.usage !== undefined
          ? { usage: error.usage }
          : {}),
        ...(error instanceof LlmError && error.model !== undefined
          ? { model: error.model }
          : {}),
        ...(error instanceof LlmError && error.durationMs !== undefined
          ? { durationMs: error.durationMs }
          : {}),
        details: {
          ...diagnosticDetails(error),
          stage: "grounded_comparison_replay",
          taskId: input.observation.context.taskId,
          roleCount: roleCatalog.length,
        },
      },
    };
  }
}

function buildGroundedComparisonMessages(
  input: ProtocolTurnInput,
  driver: NarrativeProtocolDriver,
  roleCatalog: ReturnType<typeof buildRoleCatalog>,
  maxTextCharacters: number,
  formationHint?: TurnUnderstanding["formationHint"],
) {
  const pendingProbes = visiblePendingProbeRecords(
    getNarrativeState(input.document, input.observation.context.narrativeSpaceId),
    input.observation.context,
  ).map((probe) => ({
    id: probe.id,
    kind: probe.kind,
    ...(probe.taskId === undefined ? {} : { taskId: probe.taskId }),
    question: probe.question,
    ...(probe.assessmentId === undefined ? {} : { assessmentId: probe.assessmentId }),
    expiresAt: probe.expiresAt,
    confidence: probe.confidence,
  }));
  return [
    { role: "system" as const, content: COGNITION_SYSTEM },
    { role: "user" as const, content: protocolGuidance(COMPARISON_ROUTING_SYSTEM, driver.comparisonGuidance) },
    { role: "user" as const, content: GROUNDED_COMPARISON_REPLAY_SYSTEM },
    protocolIdentityMessage(driver),
    { role: "user" as const, content: `GROUNDING_CONTEXT_V1\n${stableJson({
      taskId: input.observation.context.taskId,
      application: input.observation.context.application,
      formationHint,
    })}` },
    { role: "user" as const, content: `ROLE_CATALOG_V1\n${stableJson(roleCatalog)}` },
    { role: "user" as const, content: `PENDING_PROBES_V1\n${stableJson(pendingProbes)}` },
    { role: "user" as const, content: `RESOLVED_PROBES_V1\n${stableJson(buildResolvedProbeHistory(input))}` },
    ...buildProtocolReferenceMessages(driver, input.document, input.observation.context, "grounded_comparison", input.observation.content),
    { role: "user" as const, content: `CURRENT_MESSAGE_V1\n${stableJson({
      id: input.observation.id,
      text: compactText(input.observation.content, maxTextCharacters),
      context: input.observation.context,
      timeReference: currentTimeReference(input),
    })}` },
  ];
}

/** Keep authenticated history separate from the current Raw evidence. */
function currentMessageInput(input: ProtocolTurnInput, maxTextCharacters: number) {
  const origin = input.observation.metadata?.clarificationOrigin;
  const answers = input.observation.metadata?.answers;
  const text = origin !== undefined && Array.isArray(answers)
    ? (answers as string[]).join("\n") : input.observation.content;
  return {
    id: input.observation.id,
    text: compactText(text, maxTextCharacters),
    context: input.observation.context,
    timeReference: currentTimeReference(input),
    ...(origin === undefined ? {} : { clarificationOrigin: origin, answerEntries: clarificationEntries(input) }),
  };
}

function currentTimeReference(input: ProtocolTurnInput) {
  const timezone = input.observation.context.timezone ?? Intl.DateTimeFormat().resolvedOptions().timeZone;
  const parts = new Intl.DateTimeFormat("en", {
    timeZone: timezone, year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
  }).formatToParts(input.observation.timestamp);
  const part = (type: Intl.DateTimeFormatPartTypes) => parts.find((entry) => entry.type === type)!.value;
  return {
    reportedAt: new Date(input.observation.timestamp).toISOString(),
    localDateTime: `${part("year")}-${part("month")}-${part("day")}T${part("hour")}:${part("minute")}:${part("second")}`,
    timezone,
  };
}

function buildRoleFormationMessages(
  input: ProtocolTurnInput,
  driver: NarrativeProtocolDriver,
  roleCatalog: ReturnType<typeof buildRoleCatalog>,
  requests: ReadonlyArray<{
    requestEntryId: string;
    originPaths: readonly string[];
    hint: { sourceIndexes: number[]; reason?: string; confidence: number;
      holdReason?: string };
    mode: FormationMode;
    targetItemIds: readonly string[];
  }>,
  maxTextCharacters: number,
  comparison?: TurnUnderstanding["comparison"],
  events: TurnUnderstanding["events"] = [],
  otherOperations: NonNullable<TurnUnderstanding["operations"]> = [],
) {
  const context = input.observation.context;
  return [
    { role: "system" as const, content: COGNITION_SYSTEM },
    { role: "user" as const, content: protocolGuidance(ROLE_FORMATION_SYSTEM, driver.roleFormationGuidance) },
    protocolIdentityMessage(driver),
    { role: "user" as const, content: `ROLE_CATALOG_V1\n${stableJson(roleCatalog)}` },
    { role: "user" as const, content: `EVENT_PROPOSALS_V1\n${stableJson(events.map((event, index) => ({ index, ...event })))}` },
    ...buildProtocolReferenceMessages(driver, input.document, input.observation.context, "role_formation", input.observation.content),
    {
      role: "user" as const,
      content: `FORMATION_INPUT_V1\n${stableJson({
        requests: requests.map((request) => ({
          requestEntryId: request.requestEntryId,
          originPaths: request.originPaths,
          sourceIndexes: request.hint.sourceIndexes,
          reason: request.hint.reason,
          confidence: request.hint.confidence,
          formationMode: request.mode,
          targetItemIds: request.targetItemIds,
          ...(request.hint.holdReason === undefined ? {} : { holdReason: request.hint.holdReason }),
        })),
        claimableEventIndexes: events.flatMap((event, index) =>
          event.kind === "decision" && event.decisionUse === "current" ? [index] : []),
        otherOperations,
        comparison,
        // Request IDs carry checked answer ownership; the child model cannot reassign it.
        mode: getNarrativeSpace(input.document, context.narrativeSpaceId).mode,
        scope: {
          application: context.application,
          taskId: context.taskId,
        },
      })}`,
    },
    { role: "user" as const, content: `CURRENT_MESSAGE_V1\n${stableJson(currentMessageInput(input, maxTextCharacters))}` },
  ];
}

function buildClosedSegmentMessages(
  input: ProtocolClosedSegmentInput,
  driver: NarrativeProtocolDriver,
  observations: readonly unknown[],
) {
  const currentTaskId = input.segment.taskId;
  const narrative = getNarrativeState(input.document, input.context.narrativeSpaceId);
  const currentTask = narrative.tasks.find(
    (task) => task.id === currentTaskId && taskVisible(task, input.context),
  );
  const publishedEvents = selectClosedSegmentCoverageEvents(input)
    .map((event) => ({
      id: event.id,
      kind: event.kind,
      summary: renderNarrativeEventSummary(event),
      ...(event.relationOrigin === undefined ? {} : { relationOrigin: { ...event.relationOrigin } }),
      ...(event.originalTimeText === undefined ? {} : { originalTimeText: event.originalTimeText }),
      ...(event.occurredAt === undefined ? {} : { occurredAt: event.occurredAt }),
    }));
  const memoryState = {
    currentTaskId,
    currentRules: selectClosedSegmentRules(input).map((item) => ({ id: item.id, revision: item.revision ?? 1,
      statement: item.statement, facet: item.facet, scope: item.scope, scopeId: item.scopeId,
      exclusions: item.exclusions, expiresAt: item.expiresAt })),
    currentTask: currentTask === undefined ? undefined : projectTaskOperationalState(currentTask),
    segment: {
      id: input.segment.id,
      taskId: input.segment.taskId,
      sessionId: input.segment.sessionId,
      branchRole: input.segment.branchRole,
      status: input.segment.status,
      epochId: input.segment.epochId,
      returnToTaskId: input.segment.returnToTaskId,
    },
    publishedEvents,
    dependencyEvents: selectClosedSegmentDependencyEvents(input).map((event) => ({ id: event.id,
      kind: event.kind, summary: renderNarrativeEventSummary(event), decisionUse: isCurrentDecisionRecord(event) &&
        resolveCurrentDecisions(narrative, currentTaskId, (entry) => eventSourcesAvailable(input.document, entry, input.context.now))
          .current.some((entry) => entry.id === event.id) ? "current" : "historical",
      supersedesEventId: event.supersedesEventId })),
    operationResults: closedSegmentOperationResults(input),
    eventCoverageRequired: publishedEvents.length > 0,
    closeStatus: input.closeStatus,
  };
  return [
    { role: "system" as const, content: COGNITION_SYSTEM },
    { role: "user" as const, content: protocolGuidance(CLOSED_SEGMENT_SYSTEM, driver.closedSegmentGuidance) },
    protocolIdentityMessage(driver),
    { role: "user" as const, content: `MEMORY_STATE_V1\n${stableJson(memoryState)}` },
    { role: "user" as const, content: `SEGMENT_EVIDENCE_V1\n${stableJson(observations)}` },
    ...buildProtocolReferenceMessages(driver, input.document, input.context, "closed_segment", observations.map((value) => JSON.stringify(value)).join("\n")),
  ];
}

// Read only the outcome fields needed for this segment's summary, not traces,
// recovery effects, notification details, or unrestricted archive content.
const segmentOperationResultSchema = z.object({
  operation: z.enum(["create_candidate", "confirm_candidate", "reject_candidate", "integrate_memory"]),
  status: z.enum(["prepared", "applied", "unchanged", "already_applied", "needs_clarification", "not_formed", "failed", "denied"]),
  entityId: z.string(), spaceId: z.string(), protocolId: z.string(), protocolVersion: z.string(),
  taskId: z.string().optional(), itemId: z.string().optional(), revision: z.number().int().positive().optional(),
  decisionId: z.string().optional(),
  lifecycle: z.object({ action: z.enum(["delete", "reset_scope"]),
    scope: z.enum(["entity", "application", "task"]).optional(), scopeId: z.string().optional(),
    partial: z.boolean().optional(),
    facet: z.enum(["long_term_preference", "stage_state", "task_domain", "transfer_preference", "negative_constraint"]).optional() }).optional(),
  items: z.array(z.object({
    itemId: z.string(), revision: z.number().int().positive(),
    status: z.enum(["candidate", "published", "stale", "revoked", "deleted"]), scopeId: z.string().optional(),
  })).optional(),
});

function closedSegmentOperationResults(input: ProtocolClosedSegmentInput) {
  const space = getNarrativeSpace(input.document, input.context.narrativeSpaceId);
  const session = input.document.sessions.find((entry) => entry.sessionId === input.segment.sessionId);
  if (session === undefined) return [];
  const segmentSources = new Set(input.segment.sourceIds);
  return session.turns.flatMap((turn) => {
    if (turn.segmentId !== input.segment.id || turn.taskId !== input.segment.taskId ||
        (turn.narrativeSpaceId ?? input.document.defaultNarrativeSpaceId) !== space.id) return [];
    const preparation = session.preparations?.find((entry) => entry.turnId === turn.turnId &&
      entry.userMessageId === turn.userMessageId && entry.spaceId === space.id &&
      entry.protocolId === space.protocolId && entry.protocolVersion === space.protocolVersion);
    if (preparation?.operationResult === undefined || !preparation.sourceIds.some((id) => segmentSources.has(id))) return [];
    const base = { turnId: turn.turnId, userMessageId: turn.userMessageId,
      commitStatus: turn.lifecycle?.commitStatus ?? "unknown" };
    const payload = preparation.operationResult;
    let result: z.infer<typeof segmentOperationResultSchema>;
    try {
      if (hashContent(payload.json) !== payload.hash) return [{ ...base, resultVerified: false }];
      result = segmentOperationResultSchema.parse(JSON.parse(payload.json));
    } catch {
      return [{ ...base, resultVerified: false }];
    }
    if (result.entityId !== input.document.entityId || result.spaceId !== space.id ||
        result.protocolId !== space.protocolId || result.protocolVersion !== space.protocolVersion ||
        (result.taskId !== undefined && result.taskId !== input.segment.taskId)) {
      return [{ ...base, resultVerified: false }];
    }
    const success = ["applied", "unchanged", "already_applied"].includes(result.status);
    if (success && base.commitStatus !== "committed") return [{ ...base, resultVerified: false }];
    return [{ ...base, resultVerified: true, operation: result.operation, status: result.status,
      ...(result.lifecycle === undefined ? {} : { lifecycle: result.lifecycle }),
      itemId: result.itemId, revision: result.revision, decisionId: result.decisionId,
      ...(success ? { items: result.items } : {}) }];
  });
}

function protocolIdentityMessage(driver: NarrativeProtocolDriver) {
  return {
    role: "user" as const,
    content: `NARRATIVE_PROTOCOL_V1\n${stableJson({ id: driver.id, version: driver.version })}`,
  };
}

function protocolGuidance(commonContract: string, protocolExtension: string): string {
  return protocolExtension === commonContract || protocolExtension.trim().length === 0
    ? commonContract
    : `${commonContract}\n\nNARRATIVE_PROTOCOL_GUIDANCE_V1\n${protocolExtension}`;
}

function buildProtocolReferenceMessages(
  driver: NarrativeProtocolDriver,
  document: MemoryDocument,
  context: ProtocolTurnInput["observation"]["context"],
  inputKind: NarrativeProtocolReferenceSelectionContext["inputKind"],
  query: string,
) {
  const bundle = driver.referenceBundle;
  if (bundle === undefined || bundle.catalog.length === 0) return [];
  const selectionContext: NarrativeProtocolReferenceSelectionContext = {
    inputKind,
    query,
    spaceId: context.narrativeSpaceId ?? document.defaultNarrativeSpaceId,
    protocolId: driver.id,
    protocolVersion: driver.version,
    state: getNarrativeState(document, context.narrativeSpaceId),
  };
  let selectedIds: string[];
  try {
    selectedIds = [...new Set(bundle.select?.(selectionContext) ?? [])];
  } catch {
    return [];
  }
  const catalogById = new Map(bundle.catalog.map((entry) => [entry.id, entry]));
  const validIds = selectedIds.filter((id) => catalogById.has(id));
  let loaded: readonly NarrativeProtocolReferenceExcerpt[];
  try {
    loaded = bundle.load(validIds);
  } catch {
    // Protocol references are optional cognition support. A broken tool-book
    // must not turn into a Plain fallback or block the synchronous turn.
    return [];
  }
  const loadedById = new Map(loaded.map((excerpt) => [excerpt.id, excerpt]));
  const excerpts = validIds.flatMap((id) => {
    const excerpt = loadedById.get(id);
    const descriptor = catalogById.get(id);
    if (excerpt === undefined || descriptor === undefined) return [];
    if (excerpt.contentHash !== descriptor.contentHash) return [];
    return [excerpt];
  });
  if (excerpts.length === 0) return [];
  return [{
    role: "user" as const,
    content: `PROTOCOL_REFERENCES_V1\n${stableJson({
      selected: excerpts.map(({ id, title, summary, contentHash, version, content }) => ({
        id, title, summary, contentHash, ...(version === undefined ? {} : { version }), content,
      })),
    })}`,
  }];
}

export function buildRoleCatalog(
  document: MemoryDocument,
  context: ProtocolTurnInput["observation"]["context"],
  limit: number,
  revokedOnly = false,
) {
  const narrative = getNarrativeState(document, context.narrativeSpaceId);
  return narrative.items
    .filter((item) =>
      (revokedOnly ? item.status === "revoked" : item.status === "candidate" || item.status === "published") &&
      narrativeVisible(item, context)
    )
    .sort((left, right) =>
      (left.status === right.status ? 0 : left.status === "candidate" ? -1 : 1) ||
      right.updatedAt - left.updatedAt ||
      left.id.localeCompare(right.id)
    )
    .slice(0, Math.max(0, limit))
    .map((item) => ({
      id: item.id,
      revision: item.revision ?? 1,
      statement: compactText(item.statement, 500),
      facet: item.facet,
      scope: item.scope,
      ...(item.scopeId === undefined ? {} : { scopeId: item.scopeId }),
      status: item.status,
      effectiveState: narrativeItemEffectiveState(item, context.now, narrative.tasks),
      ...(item.expiresAt === undefined ? {} : { expiresAt: item.expiresAt }),
      ...(item.status !== "candidate" ? {} : {
        candidateReason: narrativeCandidateReason(item),
        publicationIssues: narrativePublicationIssues({ ...item, status: "published" }),
      }),
      supportingTaskIds: item.supportingTaskIds,
      ...(item.adoptionHold === undefined ? {} : { adoptionHold: item.adoptionHold }),
      ...(item.replacement === undefined ? {} : { replacement: item.replacement }),
      authority: item.authority,
      confidence: item.confidence,
      exclusions: item.exclusions.map((exclusion) => ({
        kind: exclusion.kind,
        statement: compactText(exclusion.statement, 300),
        ...(exclusion.axis === undefined ? {} : { axis: exclusion.axis }),
      })),
    }));
}

function buildTaskRoleIndex(
  document: MemoryDocument,
  context: ProtocolTurnInput["observation"]["context"],
  limit: number,
) {
  const narrative = getNarrativeState(document, context.narrativeSpaceId);
  const tasks = new Map(
    narrative.tasks
      .filter((task) => task.application === context.application && taskVisible(task, context))
      .map((task) => [task.id, task] as const),
  );
  return narrative.items
    .filter((item) =>
      item.scope === "task" &&
      item.scopeId !== undefined &&
      (item.status === "candidate" || item.status === "published") &&
      tasks.has(item.scopeId)
    )
    .sort((left, right) => right.updatedAt - left.updatedAt || left.id.localeCompare(right.id))
    .slice(0, Math.max(0, limit))
    .map((item) => ({
      taskId: item.scopeId ?? "",
      taskTitle: tasks.get(item.scopeId ?? "")?.title ?? "",
      id: item.id,
      statement: compactText(item.statement, 500),
      facet: item.facet,
      status: item.status,
      revision: item.revision ?? 1,
      effectiveState: narrativeItemEffectiveState(item, context.now, narrative.tasks),
      ...(item.expiresAt === undefined ? {} : { expiresAt: item.expiresAt }),
      ...(item.status !== "candidate" ? {} : { candidateReason: narrativeCandidateReason(item) }),
      authority: item.authority,
      confidence: item.confidence,
      exclusions: item.exclusions.map((exclusion) => ({
        kind: exclusion.kind,
        statement: compactText(exclusion.statement, 300),
        ...(exclusion.axis === undefined ? {} : { axis: exclusion.axis }),
      })),
    }));
}

function buildGroundedRoleCatalog(
  document: MemoryDocument,
  context: ProtocolTurnInput["observation"]["context"],
  understanding: TurnUnderstanding,
  limit: number,
): ReturnType<typeof buildRoleCatalog> {
  const narrative = getNarrativeState(document, context.narrativeSpaceId);
  const taskIds = new Set(narrative.tasks
    .filter((task) => task.application === context.application && taskVisible(task, context))
    .map((task) => task.id));
  const disclosureTaskIds: string[] = [];
  const formationHints = (understanding.operations ?? []).flatMap((p) => p.kind === "formation" ? [p.hint] : []);
  const targetItemIds = new Set(formationHints.flatMap((hint) => hint.targetItemIds ?? []));
  for (const targetId of targetItemIds) {
    const target = narrative.items.find((item) => item.id === targetId);
    if (target?.scope === "task" && target.scopeId !== undefined && taskIds.has(target.scopeId)) {
      disclosureTaskIds.push(target.scopeId);
    }
  }
  if (understanding.task.targetTaskId !== undefined && taskIds.has(understanding.task.targetTaskId)) {
    disclosureTaskIds.push(understanding.task.targetTaskId);
  }
  if (context.taskId !== undefined && taskIds.has(context.taskId)) {
    disclosureTaskIds.push(context.taskId);
  }
  const values = new Map<string, ReturnType<typeof buildRoleCatalog>[number]>();
  for (const item of buildRoleCatalog(document, context, limit)) values.set(item.id, item);
  if (formationHints.some((hint) => hint.mode === "revoke")) {
    // Disclose only selected withdrawn targets for formation. They are not
    // restored to the general profile or the task-role index.
    for (const item of buildRoleCatalog(document, context, Number.MAX_SAFE_INTEGER, true)) {
      if (targetItemIds.has(item.id)) values.set(item.id, item);
    }
  }
  for (const taskId of uniqueStrings(disclosureTaskIds)) {
    for (const item of buildRoleCatalog(document, { ...context, taskId }, limit)) {
      values.set(item.id, item);
    }
  }
  return [...values.values()]
    .sort((left, right) =>
      (targetItemIds.has(left.id) === targetItemIds.has(right.id)
        ? 0
        : targetItemIds.has(left.id) ? -1 : 1) ||
      left.id.localeCompare(right.id)
    )
    .slice(0, Math.max(0, limit));
}

/**
 * Bind an exact, visible Task target before any role comparison is grounded.
 * A nonexistent target is deliberately left unresolved; downstream code then
 * cannot fabricate either a task role or an OOC witness for it.
 */
function groundTaskContext(
  input: ProtocolTurnInput,
  taskProposal: TurnUnderstanding["task"],
): ProtocolTurnInput {
  const requestedTaskId = taskProposal.targetTaskId ?? input.observation.context.taskId;
  if (requestedTaskId === undefined) return input;
  const task = getNarrativeState(input.document, input.observation.context.narrativeSpaceId).tasks.find((candidate) =>
    candidate.id === requestedTaskId &&
    candidate.application === input.observation.context.application &&
    taskVisible(candidate, input.observation.context),
  );
  if (task === undefined) return input;
  return {
    ...input,
    observation: {
      ...input.observation,
      context: { ...input.observation.context, taskId: task.id },
    },
  };
}

function isCurrentObservation(messageId: string, observationId: string): boolean {
  return messageId === observationId || `opencode-message-${messageId}` === observationId;
}

function taskVisible(
  task: MemoryDocument["narrative"]["tasks"][number],
  context: ProtocolTurnInput["observation"]["context"],
): boolean {
  if (context.actorKind === "subagent") {
    return task.ownerSessionId === context.sessionId || task.id === context.taskId;
  }
  return task.visibility !== "session" || task.ownerSessionId === context.sessionId;
}

function resolveCurrentStoryTaskId(
  document: MemoryDocument,
  state: ReturnType<typeof getNarrativeState>,
  context: ProtocolTurnInput["observation"]["context"],
): string | undefined {
  if (context.taskId !== undefined) {
    return state.tasks.some((task) =>
      task.id === context.taskId &&
      task.application === context.application &&
      taskVisible(task, context)
    )
      ? context.taskId
      : undefined;
  }
  const visible = state.tasks.filter((task) =>
    task.status === "active" &&
    task.application === context.application &&
    taskVisible(task, context),
  );
  const session = document.sessions.find((candidate) => candidate.sessionId === context.sessionId);
  const focusedTaskId = session?.focus.currentThreadId ?? session?.currentTaskId;
  if (focusedTaskId !== undefined && visible.some((task) => task.id === focusedTaskId)) {
    return focusedTaskId;
  }
  // A unique active task is an unambiguous routing result. Multiple tasks
  // remain unresolved and must not widen story disclosure.
  return visible.length === 1 ? visible[0]?.id : undefined;
}

function compactText(value: string, maxCharacters: number): string {
  if (value.length <= maxCharacters) return value;
  const headLength = Math.ceil(maxCharacters * 0.7);
  const tailLength = maxCharacters - headLength;
  return `${value.slice(0, headLength)}\n...[truncated]...\n${value.slice(-tailLength)}`;
}

function uniqueStrings(values: readonly string[]): string[] {
  return [...new Set(values.filter((value) => value.trim().length > 0))];
}

function buildNarrativeStoryCatalog(
  input: ProtocolTurnInput,
  driver: NarrativeProtocolDriver,
  query: string,
): NarrativeCatalogEntry[] {
  const context = input.observation.context;
  const spaceId = resolveNarrativeSpaceId(input.document, context.narrativeSpaceId);
  const state = getNarrativeState(input.document, spaceId);
  // A story lookup must have one grounded Task.  In particular, an omitted
  // task is not permission to disclose every task in the current protocol
  // space; the caller must first complete task routing.
  const currentTaskId = resolveCurrentStoryTaskId(input.document, state, context);
  if (currentTaskId === undefined) return [];
  const entries: NarrativeCatalogEntry[] = [];
  const add = (
    kind: NarrativeCatalogEntry["ref"]["kind"],
    id: string,
    summary: string,
    sourceIds: string[],
    updatedAt: number,
    taskId?: string,
  ) => {
    try {
      const ref = createSpaceNarrativeRef(input.document, spaceId, kind, id);
      entries.push({
        ref,
        summary: compactText(summary, 700),
        sourceIds: [...sourceIds],
        ...(taskId === undefined ? {} : { taskId }),
        updatedAt,
      });
    } catch {
      // A stale object is intentionally omitted from the live disclosure catalog.
    }
  };
  for (const item of state.items.filter((item) =>
    isNarrativeItemEffective(item, { ...context, taskId: currentTaskId }, state.tasks) &&
    (item.scope !== "task" || item.scopeId === currentTaskId) &&
    narrativeVisible(item, { ...context, taskId: currentTaskId })
  )) {
    add(
      "item",
      item.id,
      `${item.facet}: ${item.statement}`,
      item.sourceIds,
      item.updatedAt,
      item.scope === "task" ? currentTaskId : undefined,
    );
  }
  for (const transition of state.transitions.filter((transition) => transition.status === "active" && transition.taskId === currentTaskId)) {
    add(
      "transition",
      transition.id,
      `${transition.evolution}: ${transition.before.statement} -> ${transition.after.statement}`,
      transition.sourceIds,
      transition.createdAt,
      transition.taskId,
    );
  }
  const task = state.tasks.find((candidate) => candidate.id === currentTaskId && taskVisible(candidate, context));
  if (task === undefined) return [];
  add("task", task.id, task.title, task.sourceIds, task.updatedAt, task.id);
  const checkpoint = getLatestCheckpoint(state, task.id, context.now,
    (event) => eventSourcesAvailable(input.document, event, context.now));
  if (checkpoint !== undefined) {
    add("checkpoint", checkpoint.id, `${checkpoint.eventDependencies === undefined ? "Unverified historical context" : "Historical context"}: ${checkpoint.summary}`, checkpoint.sourceIds, checkpoint.updatedAt, task.id);
  }
  const currentDecisions = resolveCurrentDecisions(state, task.id,
    (event) => eventSourcesAvailable(input.document, event, context.now));
  for (const event of state.events.filter((event) => event.taskId === task.id && event.status === "active" &&
    eventSourcesAvailable(input.document, event, context.now))) {
    const use = currentDecisions.current.some((current) => current.id === event.id) ? "Current task decision" : "Historical event/progress";
    add("event", event.id, `${use}: ${renderNarrativeEventSummary(event)}`, event.sourceIds, event.publishedAt, task.id);
  }
  for (const assessment of state.assessments.filter((assessment) => assessment.status === "active" && assessment.taskId === task.id)) {
    add("assessment", assessment.id, `${assessment.kind}: ${assessment.witnesses.map((witness) => witness.explanation).join("; ")}`, assessment.sourceIds, assessment.createdAt, assessment.taskId);
  }
  for (const probe of state.probes.filter((probe) => probe.status === "pending" && probe.taskId === task.id)) {
    add("probe", probe.id, probe.question, probe.sourceIds, probe.createdAt, probe.taskId);
  }
  for (const choice of state.choices.filter((choice) => choice.status === "active" && choice.taskId === task.id)) {
    add("choice", choice.id, choice.decision, choice.sourceIds, choice.createdAt, choice.taskId);
  }
  const projection = driver.projectComparisonCatalog?.(
    { spaceId, protocolId: driver.id, protocolVersion: driver.version, mode: getNarrativeSpace(input.document, spaceId).mode, state },
    query,
  );
  if (projection !== undefined && projection.length > 0) {
    for (const entry of projection.filter((entry) => entry.taskId === currentTaskId)) {
      // Event/checkpoint authority is structural; a protocol projection cannot relabel it.
      if (entry.ref.kind === "event" || entry.ref.kind === "checkpoint") continue;
      const index = entries.findIndex((candidate) => candidate.ref.id === entry.ref.id);
      if (index < 0) entries.push(entry);
      else entries[index] = { ...entries[index]!, ...entry, ref: entries[index]!.ref };
    }
  }
  const terms = query.normalize("NFKC").toLocaleLowerCase().match(/[\p{L}\p{N}_-]+/gu) ?? [];
  const matchingTaskIds = new Set(entries
    .filter((entry) => terms.some((term) => `${entry.ref.id} ${entry.summary}`.normalize("NFKC").toLocaleLowerCase().includes(term)))
    .map((entry) => entry.taskId ?? (entry.ref.kind === "task" ? entry.ref.id : undefined))
    .filter((id): id is string => id !== undefined));
  matchingTaskIds.add(currentTaskId);
  const selected = entries.filter((entry) =>
    matchingTaskIds.has(entry.taskId ?? (entry.ref.kind === "task" ? entry.ref.id : "")) ||
    terms.some((term) => `${entry.ref.id} ${entry.summary}`.normalize("NFKC").toLocaleLowerCase().includes(term))
  );
  return (selected.length === 0 ? entries : selected).sort((left, right) =>
    right.updatedAt - left.updatedAt || left.ref.kind.localeCompare(right.ref.kind) || left.ref.id.localeCompare(right.ref.id));
}

interface NarrativeAssessmentRun {
  proposal?: NarrativeComparisonProposal;
  extraUnits: MemoryUnit[];
  rawEvidence: MemoryUnit[];
  diagnostics: import("./MemoryProtocol.js").ProtocolDiagnostics;
}

async function runNarrativeAssessment(
  input: ProtocolTurnInput,
  driver: NarrativeProtocolDriver,
  catalog: readonly NarrativeCatalogEntry[],
  query: string,
  maxTextCharacters: number,
  client: LlmClient,
  policies: LlmPurposePolicies,
): Promise<NarrativeAssessmentRun> {
  const disclosed = new Map(catalog.map((entry) => [entry.ref.id, entry]));
  let extraUnits: MemoryUnit[] = [];
  let rawEvidence: MemoryUnit[] = [];
  let retry = false;
  let lastResult: import("../llm/types.js").LlmResult<import("./semantic-decision.js").NarrativeComparisonUnderstanding> | undefined;
  try {
    for (let attempt = 0; attempt < 2; attempt += 1) {
      input.signal?.throwIfAborted();
      const result = await client.completeJson({
        signal: input.signal,
        purpose: "narrative_assessment",
        policy: resolveLlmPolicy(policies, "narrative_assessment", {
          catalogItems: catalog.length,
          sourceTokens: rawEvidence.reduce((sum, unit) => sum + Math.ceil(unit.content.length / 4), 0),
        }),
        messages: buildNarrativeAssessmentMessages(input, driver, catalog, query, rawEvidence, maxTextCharacters),
        parse: parseNarrativeComparisonUnderstanding,
      });
      input.signal?.throwIfAborted();
      lastResult = result;
      if (result.value.status !== "needs_raw" || input.discloseEvidence === undefined || retry) break;
      const sourceIds = uniqueStrings((result.value.rawRefIds ?? []).flatMap((id) => disclosed.get(id)?.sourceIds ?? []));
      if (sourceIds.length === 0) break;
      const loaded = await input.discloseEvidence(sourceIds);
      extraUnits = loaded;
      rawEvidence = loaded.filter((unit) => unit.level === "raw");
      retry = true;
    }
    if (lastResult === undefined) throw new Error("Narrative assessment returned no result");
    return {
      proposal: lastResult.value,
      extraUnits,
      rawEvidence,
      diagnostics: {
        status: "ok",
        purpose: "narrative_assessment",
        model: lastResult.model,
        usage: lastResult.usage,
        durationMs: lastResult.durationMs,
        details: {
          ...outputRepairDetails(lastResult),
          catalogEntries: catalog.length,
          traversalModules: ["current-task", "event-checkpoint", "assessment-probe-choice"],
          stoppingReason: lastResult.value.status,
          rawDisclosureRetry: retry,
          rawEvidenceCount: rawEvidence.length,
          rawEvidenceTokens: rawEvidence.reduce((sum, unit) => sum + Math.ceil(unit.content.length / 4), 0),
          requestCount: retry ? 2 : 1,
          cacheReadTokens: lastResult.usage.cacheReadTokens,
          uncachedInputTokens: Math.max(0, lastResult.usage.inputTokens - lastResult.usage.cacheReadTokens),
          query,
        },
      },
    };
  } catch (error: unknown) {
    input.signal?.throwIfAborted();
    return {
      extraUnits,
      rawEvidence,
      diagnostics: {
        status: "failed",
        purpose: "narrative_assessment",
        errorType: error instanceof Error ? error.name : "UnknownError",
        ...(error instanceof LlmError && error.usage !== undefined ? { usage: error.usage } : {}),
        ...(error instanceof LlmError && error.model !== undefined ? { model: error.model } : {}),
        ...(error instanceof LlmError && error.durationMs !== undefined ? { durationMs: error.durationMs } : {}),
        details: {
          ...diagnosticDetails(error),
          catalogEntries: catalog.length,
          traversalModules: ["current-task", "event-checkpoint", "assessment-probe-choice"],
          rawDisclosureRetry: retry,
          requestCount: retry ? 2 : 1,
        },
      },
    };
  }
}

function buildNarrativeAssessmentMessages(
  input: ProtocolTurnInput,
  driver: NarrativeProtocolDriver,
  catalog: readonly NarrativeCatalogEntry[],
  query: string,
  rawEvidence: readonly MemoryUnit[],
  maxTextCharacters: number,
) {
  return [
    { role: "system" as const, content: COGNITION_SYSTEM },
    { role: "user" as const, content: protocolGuidance(NARRATIVE_ASSESSMENT_SYSTEM, driver.assessmentGuidance ?? "") },
    protocolIdentityMessage(driver),
    ...buildProtocolReferenceMessages(driver, input.document, input.observation.context, "assessment", query),
    { role: "user" as const, content: `STORY_CATALOG_V1\n${stableJson(catalog)}` },
    { role: "user" as const, content: `ASSESSMENT_QUERY_V1\n${stableJson({ query })}` },
    ...(rawEvidence.length === 0 ? [] : [{
      role: "user" as const,
      content: `DISCLOSED_RAW_EVIDENCE_V1\n${stableJson(rawEvidence.map((unit) => ({ id: unit.id, content: compactText(unit.content, maxTextCharacters), sourceIds: unit.sourceIds })))}`,
    }]),
    { role: "user" as const, content: `CURRENT_MESSAGE_V1\n${stableJson({ id: input.observation.id, text: compactText(input.observation.content, maxTextCharacters), context: input.observation.context, timeReference: currentTimeReference(input) })}` },
  ];
}
