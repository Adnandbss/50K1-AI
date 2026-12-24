import { type Day, type EXAM, unpack } from "./data";
import packed from "./data/readings/weekends.json";
import { full, long, mday, num, pct, short, wday } from "./dates";
import { RECORDS, type Result as Any } from "./records";
/** The hourly readings of the case, day by day. */
export const BOOK = unpack(packed);
/** The recorded checks of the case, in the order the agent ran them. Every figure on a slip is read here, none is typed. */
const data = RECORDS.weekends,
  { checks } = data;
const of = (tool: string) => ({
  n: checks.findIndex((c) => c.tool === tool) + 1,
  r: checks.find((c) => c.tool === tool)!.result as Any,
});
export const total = checks.length,
  seconds = Math.round(data.seconds);
export interface Slip {
  tool: string;
  n: number;
  of: number;
  head?: string[];
  note?: string;
  rows: string[][];
}
const period = of("compare_period"),
  episodes = of("list_drifts"),
  weekdays = of("weekday_weekend"),
  hourly = of("gap_by_hour");
const kinds: Record<string, string> = { working_day: "Working day", saturday: "Saturday", sunday_holiday: "Sunday" };
export const drifts = (episodes.r.episodes as Any[]).filter(
  (e) => e.direction === "over" && e.start >= period.r.period.slice(0, 10),
);
export const SLIPS: Record<"month" | "days" | "weekends" | "hours", Slip> = {
  month: {
    tool: "compare_period",
    n: period.n,
    of: total,
    rows: [
      ["Measured", `${num(period.r.actual_kwh)} kWh`],
      ["Expected", `${num(period.r.expected_kwh)} kWh`],
      ["Gap", pct(period.r.gap_share)],
    ],
  },
  days: {
    tool: "list_drifts",
    n: episodes.n,
    of: total,
    rows: drifts.map((e) => [
      `${wday(e.start).slice(0, 3)} ${mday(e.start)} and ${wday(e.end).slice(0, 3)} ${short(e.end)}`,
      pct(e.gap_share),
    ]),
  },
  weekends: {
    tool: "weekday_weekend",
    n: weekdays.n,
    of: total,
    head: ["kWh a day", "Measured", "Expected"],
    rows: (weekdays.r.by_day_type as Any[]).map((t) => [
      kinds[t.day_type]!,
      t.actual_kwh_per_day.toFixed(1),
      t.expected_kwh_per_day.toFixed(1),
    ]),
  },
  hours: {
    tool: "gap_by_hour",
    n: hourly.n,
    of: total,
    head: [`Extra use over ${period.r.days_compared} days`, "kWh"],
    rows: [
      ["In opening hours", `${hourly.r.gap_kwh_occupied}`],
      ["Closed, weekends included", `${hourly.r.gap_kwh_unoccupied}`],
    ],
  },
};
const TYPES = weekdays.r.by_day_type as Any[],
  /** a daily mean of the check, or the days themselves, added up over some day types */
  sum = (field: string, kinds: string[]) =>
    TYPES.filter((t) => kinds.includes(t.day_type)).reduce((s, t) => s + t.days * (field === "days" ? 1 : t[field]), 0);
const gap = (w: string[]) => pct(sum("actual_kwh_per_day", w) / sum("expected_kwh_per_day", w) - 1);
export const GAPS = { all: pct(period.r.gap_share), work: gap(["working_day"]), free: gap(["saturday", "sunday_holiday"]) };

export const COUNT = {
  all: period.r.days_compared as number,
  work: sum("days", ["working_day"]),
  free: sum("days", ["saturday", "sunday_holiday"]),
};
/** The hours in which Saturdays and Sundays are both far above expected (over 3 kWh). */
const gaps = hourly.r.by_day_type as Record<string, number[]>,
  on = gaps.saturday!.map((v, h) => (v > 3 && gaps.sunday_holiday![h]! > 3 ? h : -1)).filter((h) => h >= 0);
const clock = (h: number) => `${h % 12 || 12} ${h < 12 ? "am" : "pm"}`;
export const HOURS_ON = `${clock(on[0]!)} to ${clock(on.at(-1)! + 1)}`;
if (drifts.some((e) => e.gap_share <= 1)) throw new Error("the weekends no longer more than doubled");
export const SINCE = long(drifts[0].start);
const meter = of("meter_checks").r,
  papers = of("read_context").r,
  night = of("night_baseload").r;
if (meter.issues.length || night.change_vs_reference !== 0) throw new Error("the sentence on the other checks no longer holds");
export const PAPERS = papers.total_documents as number;
export const UNDER = pct(sum("actual_kwh_per_day", ["working_day"]) / sum("expected_kwh_per_day", ["working_day"]) - 1).slice(1);

const CAUSE: Record<string, string> = {
  no_fault: "nothing broken",
  weather: "the weather",
  weekend_operation: "running at weekends",
  night_baseload: "a load left on at night",
  step_change: "a constant extra load",
  schedule_shift: "a timer moved",
  meter_fault: "a faulty meter",
  heating_sensitivity: "heating that costs more per degree",
  non_routine_event: "an unusual event",
  refuse: "cannot be answered from this data",
};
export const METHODS = ["AI agent", "Machine learning", "Written rules"];
export function verdict(x: (typeof EXAM)[number], m: number) {
  const r = x.replies[m]!;
  return { right: r.right, said: CAUSE[r.said ?? ""] ?? "no answer", truth: CAUSE[x.truth] ?? x.truth };
}
/** What a day's total leaves out, said beside it. */
const lack = (d: Day) => {
  const n = d.a.filter((v) => v == null).length,
    last = /-(03|10)-/.test(d.d) && wday(d.d) === "Sunday" && mday(d.d) > 24;
  return last && d.d.slice(5, 7) === "03"
    ? ", a 23-hour day"
    : last
      ? " in 24 of its 25 hours"
      : n > 1
        ? `, ${n} hours not recorded`
        : n
          ? ", 1 hour not recorded"
          : "";
};
export const dayName = (d: Day) => full(d.d),
  dayUse = (d: Day) => {
    const e = d.a.reduce<number>((p, v, h) => p + (v == null ? 0 : (d.e[h] ?? Number.NaN)), 0);
    return `${num(Math.round(d.a.reduce<number>((p, v) => p + (v ?? 0), 0)))} kWh${lack(d)}${Number.isNaN(e) ? "" : `, ${num(Math.round(e))} expected`}`;
  };
