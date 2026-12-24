import { Fragment, useState } from "react";
import { EDGE } from "./parts";
import { RECORDS } from "./records";
import { type Cited, judge, type Known } from "./rule";

const record = RECORDS.orders;
const REPORT = record.report.summary.replace(/(\d) %/g, "$1%"),
  FALSE = REPORT.replace("rose 13%", "rose 31%");
/** A made-up count that the rule lets through: the page shows the weak spot as well as the catch. */
const LUCK = `${REPORT} This went on for 12 days in a row.`,
  MOST = 30;
if (judge("orders", LUCK).some((c) => !c.ok)) throw new Error("the made-up count no longer passes");
if (FALSE === REPORT) throw new Error("the figure to change is no longer in the report");
const where = (k: Known) => (k.check < 0 ? "the question" : `${record.checks[k.check]!.tool}.${k.path}`);

const off = (c: Cited, k: Known) => Math.abs((c.percent ? 100 : 1) * k.value - c.value);

/** A long field name may break after a dot or an underscore, not inside a word. */
const Path = ({ at }: { at: string }) => (
  <>
    {at.split(/(?<=[._])/).map((s, i) => (
      <Fragment key={i}>
        {s}
        <wbr />
      </Fragment>
    ))}
  </>
);

export function Rule() {
  const [text, setText] = useState(REPORT),
    all = judge("orders", text),
    lost = all.filter((c) => !c.ok).length;
  return (
    <section id="rule" className="rule">
      <div className="intro">
        <h2>No figure without a check</h2>
        <p>
          An AI can write a convincing figure that nobody measured. So our code, not the AI, looks up each figure of a report in
          the checks it cites. If one is missing, the report goes back once; if it fails again, it is thrown away.
        </p>
        <p>Here is the summary of the agent’s report on the nursing home. Change a figure and see.</p>
        <p className="small">
          The rule has limits. It checks that a figure exists, not its sign, nor that the sentence uses it well. And an invented
          figure can match a real one by luck: in our tests, 3% to 15% of invented percentages passed (more for round ones such as
          20%), and 25% to 80% of small whole numbers.
        </p>
      </div>
      <div className="desk">
        <div className="paper">
          <label htmlFor="report">The agent’s summary, yours to edit</label>
          <textarea
            id="report"
            value={text}
            onChange={(e) => setText(e.target.value)}
            spellCheck={false}
            rows={6}
            maxLength={1500}
            aria-describedby="found"
          />
          <div className="turn">
            <button type="button" onClick={() => setText(FALSE)} aria-disabled={text === FALSE}>
              Write 31% instead of 13%
            </button>
            <button type="button" onClick={() => setText(LUCK)} aria-disabled={text === LUCK}>
              Add a made-up 12 days
            </button>
            <button type="button" onClick={() => setText(REPORT)} aria-disabled={text === REPORT}>
              Put it back
            </button>
          </div>
        </div>
        <div className="slip found" style={{ clipPath: EDGE }}>
          <p id="found" role="status">
            <b>
              {!all.length
                ? "No figure to check"
                : lost
                  ? `${lost} not found: the report goes back`
                  : all.length === 1
                    ? "The figure is found"
                    : `All ${all.length} figures found`}
            </b>
          </p>
          {text === LUCK && (
            <p className="luck">
              Nothing went on for 12 days. The rule only sees that a 12 exists in a check, so this one gets through.
            </p>
          )}
          {all.length > 0 && (
            <table>
              <thead>
                <tr>
                  <th scope="col">Figure</th>
                  <th scope="col">Found in</th>
                </tr>
              </thead>
              <tbody>
                {all.slice(0, MOST).map((c, i) => (
                  <tr key={i} className={c.ok ? undefined : "lost"}>
                    <th scope="row">{c.text}</th>
                    <td>{c.ok ? <Path at={where(c.from.reduce((a, b) => (off(c, b) < off(c, a) ? b : a)))} /> : "no check"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {all.length > MOST && <p>and {all.length - MOST} more</p>}
        </div>
      </div>
    </section>
  );
}
