// The five recorded investigations, as written by tools/export_demo.py. Never edited by hand.
import closure from "./data/closure.json";
import missed from "./data/missed.json";
import orders from "./data/orders.json";
import refusal from "./data/refusal.json";
import weekends from "./data/weekends.json";

export type Address = "weekends" | "closure" | "orders" | "missed" | "refusal";
/** What a check returned. Its fields depend on the tool: src/edrift/bench/demo.py lists them. */
export type Result = any;
export interface Check {
  tool: string;
  ok: boolean;
  result: Result;
}
export interface Investigation {
  question: string;
  period: string[];
  seconds: number;
  usd: number;
  checks: Check[];
  /** the checks the report rests on, counted from 1; none when the agent refused */ cited: number[];
  report: {
    status: string;
    summary: string;
    hypotheses: { cause: string; confidence: number }[];
    rejected: { cause: string; reason: string }[];
    site_checks: string[];
  };
  truth: {
    expected: string;
    start: string | null;
    last_day: string | null;
    share: number | null;
    background_share: number | null;
  };
}
export const RECORDS: Record<Address, Investigation> = { weekends, closure, orders, missed, refusal };
