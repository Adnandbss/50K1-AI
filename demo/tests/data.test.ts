// The files behind the page agree with one another, whoever wrote them.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { EXAM, type Packed, unpack } from "../src/data";
import results from "../src/data/results.json";
import { type Address, RECORDS } from "../src/records";

const ADDRESSES = Object.keys(RECORDS) as Address[];
const book = (a: Address) =>
  unpack(JSON.parse(readFileSync(new URL(`../src/data/readings/${a}.json`, import.meta.url), "utf8")) as Packed);
const sum = (v: (number | null)[]) => v.reduce<number>((a, b) => a + (b ?? 0), 0);

describe.each(ADDRESSES)("the readings of %s", (address) => {
  const { days, red } = book(address);
  const record = RECORDS[address];

  it("hold 52 weeks and end with the investigated period", () => {
    expect(days.length).toBeGreaterThanOrEqual(364);
    for (const d of days) expect([d.a.length, d.e.length]).toEqual([24, 24]);
    expect([days[red]!.d, days.at(-1)!.d]).toEqual(record.period);
    expect(
      days
        .slice(0, red)
        .flatMap((d) => d.e)
        .every((v) => v === null),
    ).toBe(true);
  });

  it("add up to what the agent's check returned", () => {
    const check = record.checks.find((c) => c.tool === "compare_period")!;
    if (!check.ok) return; // the refused question has no total to compare
    const period = days.slice(red);
    // to one decimal an hour, and without the hour that comes twice in autumn
    expect(sum(period.flatMap((d) => d.a)) / check.result.actual_kwh).toBeCloseTo(1, 2);
    expect(sum(period.flatMap((d) => d.e)) / check.result.expected_kwh).toBeCloseTo(1, 2);
  });
});

it("counts in the 60 answers what the benchmark counted", () => {
  results.methods.forEach((m, i) => {
    const replies = EXAM.map((x) => x.replies[i]!);
    expect(replies).toHaveLength(m.cases);
    expect(replies.filter((r) => r.right)).toHaveLength(m.right);
    expect(replies.filter((r) => r.false_alarm !== null)).toHaveLength(m.quiet_cases);
    expect(replies.filter((r) => r.false_alarm)).toHaveLength(m.false_alarms);
  });
  expect(results.methods.map((m) => m.method)).toEqual(["c5", "c2", "c1"]);
});

it("marks the five investigations as the benchmark did", () => {
  const right = (id: string) => EXAM.find((x) => x.case_id === id)!.replies[0]!.right;
  const ids = ["weekends", "closure", "orders", "missed", "refusal"].map(
    (a) => JSON.parse(readFileSync(new URL(`../src/data/${a}.json`, import.meta.url), "utf8")).case_id as string,
  );
  expect(ids.map(right)).toEqual([true, true, true, false, true]);
});
