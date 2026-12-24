// What we wrote ourselves must hold in the data. Most figures on the page are read in the records; the ones typed by hand,
// in digits or in words, are tied to their source here.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { CASES } from "../src/cases";
import { type Book, type Packed, unpack } from "../src/data";
import { METHOD_FACTS } from "../src/method";
import { type Address, RECORDS } from "../src/records";
import { BOOK, COUNT, drifts, HOURS_ON, UNDER } from "../src/words";

const readings = (a: Address): Book =>
  unpack(JSON.parse(readFileSync(new URL(`../src/data/readings/${a}.json`, import.meta.url), "utf8")) as Packed);
const check = (a: Address, tool: string, nth = 0) => RECORDS[a].checks.filter((c) => c.tool === tool)[nth]!.result;
const cases = (split: string) =>
  readFileSync(new URL(`../../benchmark/cases/${split}.jsonl`, import.meta.url), "utf8")
    .trim()
    .split("\n")
    .map((line) => JSON.parse(line) as { building: string });

describe("the first story", () => {
  it("has a normal first weekend, then three that more than doubled", () => {
    const weekends = BOOK.days.slice(BOOK.red).filter((d) => d.k !== "working_day");
    const total = (v: (number | null)[]) => v.reduce<number>((a, b) => a + (b ?? 0), 0);
    const ratio = [0, 2, 4, 6].map((i) => {
      const pair = weekends.slice(i, i + 2);
      return total(pair.flatMap((d) => d.a)) / total(pair.flatMap((d) => d.e));
    });
    expect(ratio[0]).toBeGreaterThan(0.8);
    expect(ratio[0]).toBeLessThan(1);
    for (const r of ratio.slice(1)) expect(r).toBeGreaterThan(2);
    expect([weekends.length, drifts.length, COUNT.all]).toEqual([8, 3, 28]);
  });

  it("names the added fault", () => {
    expect(RECORDS.weekends.truth.expected).toBe("weekend_operation");
    expect(RECORDS.weekends.report.hypotheses[0]!.cause).toBe("weekend_operation");
    expect(HOURS_ON).toBe("6 am to 5 pm");
    expect(UNDER).toBe("1%");
  });
});

describe.each(CASES)("$tab", (c) => {
  const book = readings(c.id);

  it("holds in the data, on a wide screen and on a phone", () => {
    // building the steps runs the page's own guards, which throw when a sentence stops being true
    for (const wide of [true, false])
      for (const s of c.steps(book, wide)) {
        const said = [s.title, ...s.text, ...(s.flat ?? []), s.alt, s.verdict?.text ?? "", ...(s.slip?.rows.flat() ?? [])].join(
          " ",
        );
        expect(said).not.toMatch(/undefined|NaN|null|Infinity/);
        if (s.verdict) expect(s.verdict.right).toBe(c.right);
      }
  });

  it("quotes the building's notes word for word", () => {
    const notes = RECORDS[c.id].checks
      .flatMap((k) => (k.ok ? (k.result.entries ?? []) : []))
      .map((e: { text: string }) => e.text);
    for (const s of c.steps(book, true)) if (s.note) expect(notes).toContain(s.note.text);
  });
});

it("keeps the words typed by hand", () => {
  // "Two weeks fell by half", "18 to 29 November"
  for (const e of check("closure", "list_drifts").episodes) expect(-e.gap_share).toBeCloseTo(0.5, 1);
  expect(RECORDS.closure.truth).toMatchObject({ start: "2019-11-18", last_day: "2019-11-29" });
  // "Nearly three degrees colder"
  const cold = check("missed", "weather_sensitivity");
  expect(cold.mean_temp_c_before - cold.mean_temp_c).toBeGreaterThan(2.5);
  expect(cold.mean_temp_c_before - cold.mean_temp_c).toBeLessThan(3);
  // "each degree costs no more than in the year before", "We had added no fault"
  expect(check("orders", "weather_sensitivity").period_slope.value).toBeLessThan(
    check("orders", "weather_sensitivity").reference_slope.value,
  );
  expect(["weather", "no_fault"]).toContain(RECORDS.orders.truth.expected);
  // "It tried two checks, got the same error twice"
  expect(RECORDS.refusal.checks.filter((k) => !k.ok)).toHaveLength(2);
});

it("describes the benchmark as it is in the repository", () => {
  const { groups, buildings, practice } = METHOD_FACTS;
  const splits = { build: cases("train"), try: cases("dev"), lock: cases("test") };
  for (const g of groups) expect(splits[g.id], g.id).toHaveLength(g.count);
  const all = Object.values(splits).map((s) => new Set(s.map((c) => c.building)));
  expect(new Set(all.flatMap((s) => [...s])).size).toBe(buildings);
  expect(all.reduce((n, s) => n + s.size, 0)).toBe(buildings); // no building in two groups
  expect(all[1]!.size).toBe(practice);
});
