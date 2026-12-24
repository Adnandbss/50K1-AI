// The project's own rule for figures (src/edrift/agent/report.py: numbers_in, corpus, traced), in TypeScript.
// tests/figure-rule.json holds what the Python rule says of hundreds of sentences; the tests replay it here. Keep the two identical,
// or do not call this the real rule.
import { type Address, RECORDS } from "./records";

export interface Cited {
  text: string;
  value: number;
  tolerance: number;
  percent: boolean;
  hour: boolean;
}
export interface Known {
  value: number;
  relative: boolean;
  hour: boolean;
  clock: boolean;
  check: number;
  path: string;
}

const ISO_DATE = () => /(?<![\d.,])\b((?:19|20)\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?:T(?=\d)|\b(?![.,]\d))/g;
const ISO_TIME = () => /\b((?:19|20)\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])[T ]([01]\d|2[0-3]):([0-5]\d)/g;
const CONSTANTS =
  /\bCO2\b|\/m[23]\b|\bm[23]\b|\bISO\s?50001\b|\b24\/7\b|\b24 hours a day\b|\b7 days a week\b|\bbelow 15\s?°\s?C\b|\bQ[1-4]\b/g;
const TIME = /(?<![\d.,])\b(?:([01]?\d|2[0-3]):([0-5]\d)(?:\s?(am|pm)\b)?|(1[0-2]|0?[1-9])\s?(am|pm)\b)/gi;
const NUMBER = /(?<!\d)(\.\d+|\d+(?:[.,]\d+)*)(\s?(?:%|％|percentage points?\b|per\s?cent\b|pp\b))?(\s?MWh\b)?/gi;

function parse(token: string): [number, number][] {
  const plain = (whole: string, fraction = ""): [number, number] => {
    const value = fraction ? Number(`${whole || 0}.${fraction}`) : Number(whole);
    if (fraction) return [value, 0.5 * 10 ** -fraction.length];
    const zeros = /[^0]/.test(whole) ? whole.length - whole.replace(/0+$/, "").length : 0;
    return [value, Math.max(0.5, Math.min(0.5 * 10 ** zeros, 0.05 * value))];
  };
  const grouped = (g: string[]) => g[0]!.length >= 1 && g[0]!.length <= 3 && g.slice(1).every((x) => x.length === 3);
  if (token.startsWith(".")) return [plain("0", token.slice(1))];
  if (token.includes(",") && token.includes(".")) {
    const decimal = token.lastIndexOf(",") > token.lastIndexOf(".") ? "," : ".";
    const at = token.lastIndexOf(decimal),
      whole = token.slice(0, at),
      fraction = token.slice(at + 1);
    const groups = whole.split(decimal === "," ? "." : ",");
    if (!whole.includes(decimal) && groups.length > 1 && grouped(groups)) return [plain(groups.join(""), fraction)];
  } else if (token.includes(",")) {
    const groups = token.split(",");
    if (groups.length > 1 && grouped(groups)) return [plain(groups.join(""))];
    if (groups.length === 2) return [plain(groups[0]!, groups[1])];
  } else if (token.split(".").length === 2) {
    const [whole, fraction] = token.split(".");
    return [plain(whole!, fraction)];
  } else if (token.includes(".")) {
    const groups = token.split(".");
    if (grouped(groups)) return [plain(groups.join(""))];
  }
  return token
    .split(/[.,]/)
    .filter(Boolean)
    .map((p) => plain(p));
}

export function numbersIn(text: string, known: string[] = []): Cited[] {
  const out: Cited[] = [];
  text = text
    .replace(ISO_DATE(), " ")
    .replace(CONSTANTS, " ")
    .replace(/\b[rdm]\d{1,3}\b/g, (m) => (known.includes(m) ? " " : m));
  text = text.replace(TIME, (m: string, h?: string, min?: string, half?: string, h2?: string, half2?: string) => {
    let hour = Number(h ?? h2);
    const minute = h === undefined ? 0 : Number(min),
      side = (h === undefined ? half2 : half)?.toLowerCase();
    if (side) hour = (hour % 12) + (side === "pm" ? 12 : 0);
    out.push({ text: m, value: hour + minute / 60, tolerance: h === undefined ? 0.5 : 1 / 120, percent: false, hour: true });
    return " ";
  });
  for (const m of text.matchAll(NUMBER))
    for (const [value, tolerance] of parse(m[1]!)) {
      const scale = m[3] === undefined ? 1 : 1000;
      out.push({
        text: m[0].trim(),
        value: value * scale,
        tolerance: tolerance * scale,
        percent: m[2] !== undefined,
        hour: false,
      });
    }
  return out;
}

const relative = (path: string) => {
  const parts = path.split("."),
    leaf = parts.at(-1)!;
  if (leaf.split("_").some((w) => ["share", "change", "ratio"].includes(w)) || leaf === "daily_error") return true;
  return parts.length > 1 && parts.at(-2)!.split("_").includes("relative") && ["value", "standard_error"].includes(leaf);
};
const hourField = (path: string) => {
  const leaf = path.split(".").at(-1)!;
  return leaf === "hour" || (leaf.endsWith("_hour") && !leaf.endsWith("per_hour"));
};

function fromText(text: string, check: number, path: string): Known[] {
  const out: Known[] = numbersIn(text).map((c) => ({
    value: c.percent ? c.value / 100 : c.value,
    relative: c.percent,
    hour: c.hour,
    clock: c.hour,
    check,
    path,
  }));
  const plain = { relative: false, hour: false, clock: false, check, path };
  for (const m of text.matchAll(ISO_DATE())) for (const k of [1, 2, 3]) out.push({ ...plain, value: Number(m[k]) });
  for (const m of text.matchAll(ISO_TIME()))
    out.push({ ...plain, value: Number(m[4]) + Number(m[5]) / 60, hour: true, clock: true });
  return out;
}

function leaves(value: unknown, check: number, path = ""): Known[] {
  if (Array.isArray(value)) return value.flatMap((v) => leaves(v, check, path));
  if (value && typeof value === "object")
    return Object.entries(value).flatMap(([k, v]) => leaves(v, check, path ? `${path}.${k}` : k));
  if (typeof value === "string") return fromText(value, check, path);
  if (typeof value !== "number" || !Number.isFinite(value)) return [];
  return [{ value: Math.abs(value), relative: relative(path), hour: hourField(path), clock: false, check, path }];
}

/** Every figure the report may use: from the question (check -1) and the results the recorded report cites (all of them if it cites none). */
export function corpus(question: string, results: unknown[]): Known[] {
  return [...fromText(question, -1, "question"), ...results.flatMap((r, i) => (r === undefined ? [] : leaves(r, i)))];
}
export function matches(c: Cited, known: Known[]): Known[] {
  const tolerance = c.tolerance + 1e-9;
  if (c.hour) return known.filter((k) => k.hour && Math.abs(k.value - c.value) <= tolerance);
  if (c.percent) return known.filter((k) => k.relative && Math.abs(100 * k.value - c.value) <= tolerance);
  return known.filter((k) => !k.clock && Math.abs(k.value - c.value) <= tolerance);
}

const cache = new Map<Address, Known[]>();
export function knownOf(address: Address): Known[] {
  if (!cache.has(address)) {
    const { question, checks, cited } = RECORDS[address];
    cache.set(
      address,
      corpus(
        question,
        checks.map((c, i) => (!cited.length || cited.includes(i + 1) ? c.result : undefined)),
      ),
    );
  }
  return cache.get(address)!;
}
export interface Judged extends Cited {
  ok: boolean;
  from: Known[];
  nearest?: Known;
}
/** Judge a sentence as the project's code judges the agent's: a figure passes only if a cited result holds it. */
export function judge(address: Address, sentence: string): Judged[] {
  const known = knownOf(address),
    names = RECORDS[address].checks.map((_, i) => `r${i + 1}`);
  return numbersIn(sentence, names).map((c) => {
    const from = matches(c, known);
    const same = known.filter((k) => (c.hour ? k.hour : c.percent ? k.relative : !k.clock));
    const gap = (k: Known) => Math.abs((c.percent ? 100 : 1) * k.value - c.value);
    const nearest = from.length
      ? undefined
      : same.reduce<Known | undefined>((a, b) => (!a || gap(b) < gap(a) ? b : a), undefined);
    return { ...c, ok: from.length > 0, from, nearest };
  });
}
