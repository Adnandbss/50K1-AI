// The hourly readings and the 60 answers, unpacked from the files written by tools/export_demo.py.
import exam from "./data/exam.json";

export type Kind = "working_day" | "saturday" | "sunday_holiday";
/** One local calendar day. a: measured kWh per hour, e: expected by the reference model (in the period only), c: outdoor temperature. null = no reading. */
export interface Day {
  d: string;
  k: Kind;
  c: number | null;
  a: (number | null)[];
  e: (number | null)[];
}
/** 52 weeks of days; the investigated period starts at red and runs to the end. */
export interface Book {
  days: Day[];
  red: number;
}
export interface Packed {
  start: string;
  period_from: number;
  kinds: string;
  kwh_tenths: (number | null)[];
  expected_tenths: (number | null)[];
  temp_c: (number | null)[];
}

const KIND: Record<string, Kind> = { w: "working_day", s: "saturday", h: "sunday_holiday" };
const NONE = Array<null>(24).fill(null);
const day = (tenths: (number | null)[], i: number) => tenths.slice(i * 24, i * 24 + 24).map((v) => (v === null ? null : v / 10));

export function unpack(p: Packed): Book {
  const first = Date.parse(p.start);
  const days = [...p.kinds].map((k, i): Day => {
    const j = i - p.period_from;
    return {
      d: new Date(first + i * 864e5).toISOString().slice(0, 10),
      k: KIND[k]!,
      c: j < 0 ? null : p.temp_c[j]!,
      a: day(p.kwh_tenths, i),
      e: j < 0 ? NONE : day(p.expected_tenths, j),
    };
  });
  return { days, red: p.period_from };
}

export interface Reply {
  said: string | null;
  right: boolean;
  /** only on the cases without a fault */ false_alarm: boolean | null;
}
/** The 60 practice cases. Replies in this order: the agent, machine learning, written rules. */
export const EXAM: { case_id: string; category: string; truth: string; replies: Reply[] }[] = exam;
