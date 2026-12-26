// The page as the server sends it, before any script runs.
import { readdirSync, readFileSync } from "node:fs";
import { expect, it } from "vitest";
import results from "../src/data/results.json";
import { html } from "../src/server";

const page = html();
const text = page
  .replace(/<!--.*?-->/g, "")
  .replace(/<[^>]+>/g, " ")
  .replaceAll("&#x27;", "'")
  .replace(/\s+/g, " ");

it("tells the story without JavaScript", () => {
  const [agent, learning] = results.methods;
  expect(text).toContain("An AI agent finds out why a building wastes electricity");
  expect(text).toContain(
    `${agent!.right} of ${agent!.cases} practice cases right, after tuning on them: level with plain machine learning (${learning!.right})`,
  );
  expect(text).toContain("We hid a fault in the last four weeks");
  expect(text).toContain("The final test is still to come");
  // the four cases that load later in a browser
  for (const x of [
    "Closed for floor works",
    "Only the cold. Nothing is broken",
    "Wrong. We had added a constant extra load",
    "It cannot say, and it says so",
  ])
    expect(text).toContain(x);
});

it("says whose project it is, at the top and at the end", () => {
  expect(text.match(/by Adnan Ahali/g)).toHaveLength(2);
  expect(page.match(/href="https:\/\/adnandbss\.github\.io\/"/g)).toHaveLength(2);
});

it("says how to use the checks on another meter, and links to a heading the README has", () => {
  expect(text).toContain("another app that accepts MCP servers");
  const anchor = page.match(/50K1-AI#([\w-]+)"/)![1];
  const readme = readFileSync(new URL("../../README.md", import.meta.url), "utf8");
  const headings = [...readme.matchAll(/^## (.+)$/gm)].map((m) =>
    m[1]!
      .toLowerCase()
      .replace(/[^\w -]/g, "")
      .replaceAll(" ", "-"),
  );
  expect(headings).toContain(anchor);
});

it("calls the agent level with machine learning only while the interval says so", () => {
  expect(results.agent_minus_best_other.low).toBeLessThan(0);
  expect(results.agent_minus_best_other.high).toBeGreaterThan(0);
});

it("gives the time and the cost of the recorded run", () => {
  expect(text).toContain(
    `About ${Math.round(results.agent_median_seconds)} seconds and ${Math.round(results.agent_mean_usd * 100)} cents a case`,
  );
});

it("has one first title, and no level skipped", () => {
  const levels = [...page.matchAll(/<h(\d)/g)].map((m) => Number(m[1]));
  expect(levels.filter((l) => l === 1)).toHaveLength(1);
  levels.forEach((l, i) => expect(l - (levels[i - 1] ?? 0)).toBeLessThanOrEqual(1));
});

it("lets nothing private out", () => {
  const folder = new URL("../src/data/", import.meta.url);
  const files = readdirSync(folder, { recursive: true })
    .map(String)
    .filter((f) => f.endsWith(".json"));
  const all = page + files.map((f) => readFileSync(new URL(f, folder), "utf8")).join("\n");
  expect(files.length).toBe(12);
  expect(all).not.toMatch(/\/Users\/|@[\w-]+\.\w|sk-ant|toolu_|attributes|"thinking"/);
  expect(page).not.toMatch(/undefined|NaN/);
});
