// The page as text, for the HTML file. The four cases load their readings when they come into view, so without JavaScript they
// would be missing: here they are written out in full.
import { renderToString } from "react-dom/server";
import { App } from "./app";
import { CASES, type CaseId } from "./cases";
import { type Packed, unpack } from "./data";
import closure from "./data/readings/closure.json";
import missed from "./data/readings/missed.json";
import orders from "./data/readings/orders.json";
import refusal from "./data/readings/refusal.json";
import { MARK } from "./parts";

const READINGS: Record<CaseId, Packed> = { closure, orders, missed, refusal };

const plain = CASES.map((c) => (
  <article key={c.id}>
    <h3>
      {c.tab}: {c.where.toLowerCase()}
    </h3>
    {c.steps(unpack(READINGS[c.id]), true).map((s) => (
      <div key={s.title}>
        <p>
          <b>{s.title}</b>
        </p>
        {(s.flat ?? s.text).map((t) => (
          <p key={t}>{t}</p>
        ))}
        {s.note && (
          <p>
            Building note, {s.note.date}: “{s.note.text}”{s.note.ours && ` (${s.note.ours})`}
          </p>
        )}
        {s.verdict && (
          <p>
            <b>{s.verdict.right ? "Right." : "Wrong."}</b> {s.verdict.text}
          </p>
        )}
      </div>
    ))}
  </article>
));

export const html = () => renderToString(<App plain={plain} />);
export const mark = MARK;
