// The page's copy of the figure rule says what the project's Python rule says.
import { expect, it } from "vitest";
import type { Address } from "../src/records";
import { judge } from "../src/rule";
import examples from "./figure-rule.json";

it("judges every example as the Python rule does", () => {
  expect(examples.length).toBeGreaterThan(600);
  for (const [address, sentence, expected] of examples as [Address, string, [string, number, boolean][]][]) {
    const got = judge(address, sentence).map((c) => [c.text, Math.round(c.value * 1e6) / 1e6, c.ok]);
    expect(got, sentence).toEqual(expected);
  }
});

it("has examples of both answers", () => {
  const answers = (examples as [string, string, [string, number, boolean][]][]).flatMap(([, , e]) => e.map((x) => x[2]));
  expect(answers.filter(Boolean).length).toBeGreaterThan(300);
  expect(answers.filter((x) => !x).length).toBeGreaterThan(300);
});
