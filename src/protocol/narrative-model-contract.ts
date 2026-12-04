import { z } from "zod";
import { canonicalSpecJson } from "./narrative-spec-hash.js";
import type { SpecComponent, SpecExpression, SpecValue } from "./narrative-spec-types.js";

export class NarrativeContractError extends Error {
  override readonly name = "NarrativeContractError";
  constructor(readonly kind: "structure" | "reference" | "binding", message: string) { super(message); }
}
const id = z.string().min(1).refine((s) => s.trim() === s, "IDs must be nonblank and exact");
const text = z.string().refine((s) => !!s.trim(), "Text must be nonblank");
const ids = z.array(id).refine((s) => new Set(s).size === s.length, "IDs must be unique");
const value = z.union([z.string(), z.boolean()]);
const strings = z.array(text).refine((s) => new Set(s).size === s.length, "Values must be unique");
const finiteValue = (v: unknown): v is SpecValue => typeof v === "string" || typeof v === "boolean";
function finiteExpression(input: unknown): input is SpecExpression {
  const queue = [{ input, depth: 0 }];
  while (queue.length) {
    const { input: e, depth } = queue.pop()!;
    if (depth > 32 || !e || typeof e !== "object" || Array.isArray(e)) return false;
    const v = e as Record<string, unknown>;
    const keys = (allowed: string[]) => Object.keys(v).every((k) => allowed.includes(k));
    const variable = typeof v.variableId === "string" && !!v.variableId.trim() && v.variableId.trim() === v.variableId;
    if (v.op === "eq") { if (!keys(["op", "variableId", "value"]) || !variable || !finiteValue(v.value)) return false; }
    else if (v.op === "in") {
      if (!keys(["op", "variableId", "values"]) || !variable || !Array.isArray(v.values) || !v.values.length || v.values.length > 16 || !v.values.every(finiteValue)) return false;
    } else if (v.op === "all" || v.op === "any") {
      if (!keys(["op", "terms"]) || !Array.isArray(v.terms) || !v.terms.length || v.terms.length > 256) return false;
      queue.push(...v.terms.map((input) => ({ input, depth: depth + 1 })));
    } else if (v.op === "not" && keys(["op", "term"])) queue.push({ input: v.term, depth: depth + 1 });
    else return false;
  }
  return true;
}
const expression = z.custom<SpecExpression>(finiteExpression, "Expected a bounded eq/in/all/any/not expression");
const assignments = z.record(id, value);
const component = z.discriminatedUnion("kind", [
  z.object({ id, kind: z.literal("variable"), content: z.object({ domain: z.array(value).min(1).max(16).refine((s) => new Set(s).size === s.length) }).strict() }).strict(),
  z.object({ id, kind: z.literal("phase"), content: z.object({ order: z.number().int().nonnegative() }).strict() }).strict(),
  z.object({ id, kind: z.literal("rule"), content: z.object({ phaseId: id, when: expression, derive: assignments, actionIds: ids, priority: z.number().int().optional() }).strict() }).strict(),
  z.object({ id, kind: z.literal("action"), content: z.object({ object: text, nature: text, preconditions: ids, authorization: strings, changeConditions: strings,
    exit: z.enum(["action", "probe", "pending", "out_of_scope"]).optional(), probes: ids.optional() }).strict() }).strict(),
  z.object({ id, kind: z.literal("transition"), content: z.object({ actionId: id, when: expression, assign: assignments }).strict() }).strict(),
  z.object({ id, kind: z.literal("selection"), content: z.object({ when: expression, actionIds: ids.min(1), preferSuccessorActionIds: ids.min(1) }).strict() }).strict(),
  z.object({ id, kind: z.literal("principle"), content: z.unknown().refine((v) => v !== undefined) }).strict(),
]);
export const narrativeModelOutputSchema = z.object({
  components: z.array(component),
  mappings: z.array(z.object({ sourceId: id, status: z.enum(["mapped", "not_applicable", "unclear", "conflict", "unsupported", "example"]), componentIds: ids, rationale: text }).strict()),
  issues: z.array(text),
}).strict();
export type NarrativeModelOutput = z.infer<typeof narrativeModelOutputSchema>;

/** Internal machine contract only. The protocol author's source format remains unrestricted. */
export const NARRATIVE_MODEL_CONTRACT = `返回JSON对象，所有必填字段必须出现，不添加未定义字段：
{components:[{id,kind,content}],mappings:[{sourceId,status,componentIds:[],rationale}],issues:[]}。
组件ID全局唯一。每个输入sourceId恰好一个映射。status为mapped|not_applicable|unclear|conflict|unsupported|example；仅mapped可有componentIds且至少一个，其他必须显式为[]。所有组件须有来源支持。不要伪造批准或哈希。
variable.content={domain:[字符串或布尔，唯一，1至16项]}；phase.content={order:非负整数}；rule.content={phaseId,when,derive:{变量ID:值},actionIds:[],priority?:整数}。
when只支持{op:eq,variableId,value}、{op:in,variableId,values:[]}、{op:all或any,terms:[]}、{op:not,term}，嵌套最多32层。不要输出任意代码或算术算符。
action.content={object:非空文本,nature:非空文本,preconditions:[],authorization:[],changeConditions:[],exit?:action|probe|pending|out_of_scope,probes?:[]}。preconditions只能引用已声明的布尔变量；枚举前提写进when。exit=probe必须声明非空probes。principle.content为JSON说明。
transition.content={actionId,when,assign:{变量ID:值}}；selection.content={when,actionIds:[至少一个动作ID],preferSuccessorActionIds:[至少一个动作ID]}。只在原文有依据时使用，不预造未来。
所有phaseId、variableId、probes、actionIds、componentIds及赋值都必须引用实际声明的组件及其域值。
若提供interfaceVocabulary，variable.id逐字使用variables的键，action.id逐字使用actionIds，phase.id及order逐字使用phases；不得自动加前缀、改连字符或添加未约定变量/动作/阶段。
原文缺标准标unclear，同权威冲突标conflict，确实需要有限语言以外的语义标unsupported，均返回componentIds:[]。字段缺失或引用拼错属于输出错误，不能冒充协议语义不支持。`;

/** Rejects malformed output; never inserts missing arrays, guesses IDs or authenticates meaning. */
export function parseNarrativeModelOutput(raw: unknown, sourceIds: readonly string[]): NarrativeModelOutput {
  try { canonicalSpecJson(raw); } catch { throw new NarrativeContractError("structure", "Model output must be lossless JSON"); }
  const result = narrativeModelOutputSchema.safeParse(raw);
  if (!result.success) throw new NarrativeContractError("structure", result.error.message);
  const parsed = result.data;
  const components = new Map(parsed.components.map((c) => [c.id, c]));
  if (components.size !== parsed.components.length) throw new NarrativeContractError("reference", "Duplicate component ID");
  const need = (name: string, kind?: SpecComponent["kind"]) => {
    const found = components.get(name);
    if (!found || (kind && found.kind !== kind)) throw new NarrativeContractError("reference", `Unresolved ${kind ?? "component"} reference: ${name}`);
    return found;
  };
  const domain = (name: string, values: readonly SpecValue[]) => {
    const found = need(name, "variable");
    if (found.kind !== "variable" || values.some((v) => !found.content.domain.includes(v))) throw new NarrativeContractError("reference", `Value outside variable domain: ${name}`);
  };
  const checkExpression = (e: SpecExpression): void => {
    if (e.op === "eq") domain(e.variableId, [e.value]);
    else if (e.op === "in") domain(e.variableId, e.values);
    else if (e.op === "not") checkExpression(e.term);
    else e.terms.forEach(checkExpression);
  };
  for (const c of parsed.components) {
    if (c.kind === "rule") {
      need(c.content.phaseId, "phase"); checkExpression(c.content.when);
      Object.entries(c.content.derive).forEach(([key, v]) => domain(key, [v]));
      c.content.actionIds.forEach((s) => need(s, "action"));
    } else if (c.kind === "action") {
      c.content.probes?.forEach((s) => need(s, "variable"));
      c.content.preconditions.forEach((s) => {
        const v = need(s, "variable");
        if (v.kind !== "variable" || !v.content.domain.includes(true) || v.content.domain.some((v) => typeof v !== "boolean")) throw new NarrativeContractError("reference", `Non-boolean precondition: ${s}`);
      });
      if (c.content.exit === "probe" && !c.content.probes?.length) throw new NarrativeContractError("structure", `Probe requires variables: ${c.id}`);
    } else if (c.kind === "transition") {
      need(c.content.actionId, "action"); checkExpression(c.content.when);
      Object.entries(c.content.assign).forEach(([key, v]) => domain(key, [v]));
    } else if (c.kind === "selection") {
      checkExpression(c.content.when);
      [...c.content.actionIds, ...c.content.preferSuccessorActionIds].forEach((s) => need(s, "action"));
    }
  }
  if (sourceIds.some((s) => !s.trim() || s !== s.trim()) || new Set(sourceIds).size !== sourceIds.length) throw new NarrativeContractError("binding", "Host source IDs must be unique, nonblank and exact");
  const seen = new Set<string>();
  const supported = new Set<string>();
  for (const m of parsed.mappings) {
    if (!sourceIds.includes(m.sourceId) || seen.has(m.sourceId)) throw new NarrativeContractError("reference", `Unknown or duplicate source mapping: ${m.sourceId}`);
    seen.add(m.sourceId);
    if ((m.status === "mapped") !== (m.componentIds.length > 0)) throw new NarrativeContractError("structure", `Invalid componentIds for ${m.status}: ${m.sourceId}`);
    m.componentIds.forEach((s) => { need(s); supported.add(s); });
  }
  if (seen.size !== sourceIds.length) throw new NarrativeContractError("reference", "Source mapping coverage is incomplete");
  if (supported.size !== components.size) throw new NarrativeContractError("reference", "Every component requires a mapped source");
  return parsed;
}

export interface NarrativeInterfaceVocabulary {
  variables: Readonly<Record<string, readonly SpecValue[]>>;
  actionIds: readonly string[];
  phases?: readonly { id: string; order: number }[];
}
export interface NarrativeInterfaceAliases {
  variables: Readonly<Record<string, string>>;
  actions: Readonly<Record<string, string>>;
  phases?: Readonly<Record<string, string>>;
}
/** Caller-supplied aliases bind the interface without rewriting the candidate or its hash. */
export function bindNarrativeInterface(components: readonly SpecComponent[], vocabulary: NarrativeInterfaceVocabulary, aliases?: NarrativeInterfaceAliases) {
  const fail = (message: string): never => { throw new NarrativeContractError("binding", message); };
  if (new Set(components.map((c) => c.id)).size !== components.length) fail("Duplicate candidate ID");
  const bind = (names: readonly string[], kind: SpecComponent["kind"], supplied?: Readonly<Record<string, string>>) => {
    if (names.some((s) => !s.trim() || s !== s.trim()) || new Set(names).size !== names.length) fail(`Invalid host ${kind} vocabulary`);
    if (supplied && (Object.keys(supplied).length !== names.length || Object.keys(supplied).some((s) => !names.includes(s)))) fail(`Incomplete or unknown ${kind} aliases`);
    const pairs = names.map((s) => [s, supplied ? supplied[s]! : s] as const);
    if (new Set(pairs.map(([, to]) => to)).size !== pairs.length) fail(`Ambiguous ${kind} aliases`);
    const actual = components.filter((c) => c.kind === kind);
    if (actual.length !== names.length || pairs.some(([, to]) => !actual.some((c) => c.id === to))) fail(`Candidate ${kind} IDs do not match the declared interface`);
    return new Map(pairs);
  };
  const variables = bind(Object.keys(vocabulary.variables), "variable", aliases?.variables);
  const actions = bind(vocabulary.actionIds, "action", aliases?.actions);
  for (const [name, target] of variables) {
    const content = components.find((c) => c.id === target)!.content as { domain?: SpecValue[] };
    const expected = vocabulary.variables[name]!;
    if (!expected.length || expected.length > 16 || !expected.every(finiteValue) || new Set(expected).size !== expected.length || !Array.isArray(content?.domain) || content.domain.length !== expected.length || new Set(content.domain).size !== expected.length || content.domain.some((v) => !expected.includes(v))) fail(`Variable domain mismatch: ${name}`);
  }
  if (vocabulary.phases) {
    const phases = bind(vocabulary.phases.map((p) => p.id), "phase", aliases?.phases);
    for (const p of vocabulary.phases) if ((components.find((c) => c.id === phases.get(p.id))!.content as { order?: number }).order !== p.order) fail(`Phase order mismatch: ${p.id}`);
  }
  return {
    facts<T>(facts: Readonly<Record<string, T>>): Record<string, T> {
      return Object.fromEntries(Object.entries(facts).map(([name, v]) => {
        const target = variables.get(name);
        if (!target) fail(`Unbound input fact: ${name}`);
        return [target!, v];
      }));
    },
    action(name: string): string { return actions.get(name) ?? fail(`Unbound expected action: ${name}`); },
  };
}
