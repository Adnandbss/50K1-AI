import { useEffect, useRef, useState } from "react";
import { EXAM } from "./data";
import { month, short, wday } from "./dates";
import { Cards, type Hot, type Print } from "./engine";
import { Call, DayTip, EDGE, Flat, pointers, Stand } from "./parts";
import {
  BOOK,
  COUNT,
  dayName,
  dayUse,
  drifts,
  GAPS,
  HOURS_ON,
  METHODS,
  PAPERS,
  seconds,
  SINCE,
  SLIPS,
  total,
  UNDER,
  verdict,
} from "./words";

const { days } = BOOK,
  N = days.length;
const rows = METHODS.map((_, m) => EXAM.map((x) => (x.replies[m]!.right ? "1" : "0")).join(""));
const right = rows.map((r) => [...r].filter((c) => c === "1").length);
const quiet = EXAM.filter((x) => x.replies[0]!.false_alarm !== null),
  calm = quiet.length;
const alarms = METHODS.map((_, m) => quiet.filter((x) => x.replies[m]!.false_alarm).length);
const dayText = (i: number) => `${dayName(days[i]!)}, ${dayUse(days[i]!)}`;
const caseText = (i: number) => {
  const v = verdict(EXAM[i]!, 0);
  return `Case ${i + 1}, ${EXAM[i]!.category}. The agent said ${v.said}, ${v.right ? "right" : `wrong: it was ${v.truth}`}`;
};
const SCENE = [
  "A year of a kindergarten's electricity use as a block of cards, one card for each day, cut along the use of each hour.",
  `The last ${COUNT.all} cards pulled out of the year, with red above the expected use and blue below it.`,
  "The working days and the weekend days in two piles. Only the weekend pile is mostly red.",
  "The eight weekend days side by side. The first two are normal, the other six are red by day.",
  `The weekend days stacked and seen from the front. The red runs from ${HOURS_ON}.`,
  `Three groups of ${EXAM.length} cards, one group for each method. Fallen cards are wrong answers.`,
];
const STEPS = ["Year", "Month", "Days", "Weekends", "Answer", "60 cases"];

/** What is printed on the table around the cards. */
function printed(wide: boolean): Print[] {
  const zOf = (i: number) => (i - N + 1) * 0.06,
    gap = wide ? 3.9 : 3.4,
    out: Print[] = [];
  days.forEach((d, i) => {
    if (!d.d.endsWith("-01")) return;
    if (d.d.endsWith("01-01"))
      out.push({ text: d.d.slice(0, 4), x: wide ? -7 : -8.6, z: zOf(i), turn: true, size: wide ? 2 : 2.6, from: 0, to: 0 });
    if (!wide && (+d.d.slice(5, 7) - 1) % 3) return;
    out.push({
      text: month(d.d).slice(0, 3),
      x: wide ? -4.7 : -5.6,
      z: zOf(i),
      turn: true,
      size: wide ? 1.15 : 2,
      from: 0,
      to: 0,
    });
  });
  out.push({ text: GAPS.all, x: -3, z: 5, size: 3.2, from: 1, to: 1 });
  for (const [x, a, b] of [
    [-gap, GAPS.work, `${COUNT.work} working days`],
    [gap, GAPS.free, `${COUNT.free} weekend days`],
  ] as const)
    out.push(
      { text: a, x, z: 4.2, size: 2.8, align: 0.5, from: 2, to: 2 },
      { text: b, x, z: wide ? 5.7 : 5.8, tall: 1.3, size: wide ? 1 : 0.95, align: 0.5, from: 2, to: 2 },
    );
  days
    .slice(BOOK.red)
    .filter((d) => d.k !== "working_day")
    .forEach((d, i) =>
      out.push({
        text: `${wday(d.d).slice(0, 3)} ${short(d.d)}`,
        x: 3.3,
        z: (i - 7) * 1.15 + 2.25,
        size: wide ? 0.8 : 1,
        from: 3,
        to: 3,
      }),
    );
  for (const [h, t] of [
    [0, "midnight"],
    [12, "noon"],
    [24, "midnight"],
  ] as const)
    out.push({
      text: t,
      x: (h - 12) * 0.25,
      z: wide ? 1.95 : 2.2,
      tall: 1.6,
      size: wide ? 0.5 : 0.62,
      align: h / 24,
      from: 4,
      to: 4,
    });
  out.push({ text: HOURS_ON, x: -0.12, z: wide ? 4.3 : 4.6, tall: 2, size: 1.15, align: 0.5, from: 4, to: 4 });
  METHODS.forEach((t, m) => {
    const x = -7.3,
      z = 7.5 - m * 7.1;
    out.push({ text: `${right[m]}`, x, z, size: 1.75, from: 5, to: 5 }, { text: t, x: x + 1.7, z, size: 1.35, from: 5, to: 5 });
  });
  return out;
}

function Tip({ hot }: { hot: Hot }) {
  if (!hot) return null;
  if ("day" in hot) return <DayTip day={days[hot.day]!} />;
  const x = EXAM[hot.case]!,
    v = verdict(x, hot.method);
  return (
    <>
      <b>
        Case {hot.case + 1}, {x.category}: {v.right ? "right" : "wrong"}
      </b>
      <span>
        {METHODS[hot.method]} said: {v.said}
      </span>
      {!v.right && <span>True cause: {v.truth}</span>}
    </>
  );
}

export function Story() {
  const cv = useRef<HTMLCanvasElement>(null),
    tip = useRef<HTMLDivElement>(null),
    box = useRef<HTMLDivElement>(null),
    stage = useRef<HTMLDivElement>(null),
    eng = useRef<Cards | null>(null),
    go = useRef<(i: number) => void>(() => {}),
    held = useRef(() => {});
  const [hot, setHot] = useState<Hot>(null),
    [bad, setBad] = useState(false),
    [step, setStep] = useState(0),
    [life, setLife] = useState(0),
    [day, setDay] = useState(N - 1),
    [one, setOne] = useState(0);
  useEffect(() => {
    const c = cv.current!,
      still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    let e: Cards | null = null;
    if (!location.search.includes("flat"))
      try {
        e = new Cards(c, BOOK, { rows }, tip.current!, still);
      } catch {
        /* the flat version says the same */
      }
    setBad(!e);
    eng.current = e;
    if (e) {
      Object.assign(window, { cards: e });
      /* to measure the drawing from the console */ e.onHot = setHot;
    }
    const family = '"Sofia Sans Extra Condensed Variable"';
    let tops: number[] = [],
      vh = innerHeight,
      wide = innerWidth >= 860,
      alive = true,
      from = scrollY,
      kept = false;
    held.current = () => {
      kept = true;
      from = scrollY;
    };
    const measure = () =>
      [...box.current!.querySelectorAll<HTMLElement>("section")].map((s) => s.getBoundingClientRect().top + scrollY);
    // the places are measured once, then a scroll only compares numbers
    const read = () => {
      if (!e) tops = measure(); // the flat page changes height as it opens
      const y = scrollY + vh * (wide ? 0.5 : 0.78),
        span = vh * 0.62;
      let v = 0;
      for (let i = 1; i < tops.length; i++) v += Math.min(1, Math.max(0, (y + span * 0.55 - tops[i]!) / span));
      e?.scrollTo(v);
      setStep(
        e
          ? Math.round(v)
          : Math.max(
              0,
              tops.findLastIndex((t) => t <= scrollY + vh * 0.4),
            ),
      );
      if (kept && Math.abs(scrollY - from) > 24) {
        kept = false;
        e?.leave();
      } // a day or a case picked by hand is put back once the reader moves on
    };
    const size = () => {
      vh = innerHeight;
      const w = innerWidth >= 860;
      tops = measure();
      e?.resize();
      if (w !== wide) {
        wide = w;
        e?.print(printed(wide), family);
      }
      read();
    };
    go.current = (i) => {
      if (!e) tops = measure();
      scrollTo({
        top: i === 0 ? 0 : tops[i]! + (e ? (wide ? vh * 0.06 : -stage.current!.clientHeight) : -vh * 0.04),
        behavior: still ? "auto" : "smooth",
      });
    };
    const unbind = pointers(c, () => e, held.current);
    // a browser may take the 3D memory back; the scene is built again when it returns
    const lost = (x: Event) => {
        x.preventDefault();
        e?.stop();
      },
      again = () => setLife((n) => n + 1);
    c.addEventListener("webglcontextlost", lost);
    c.addEventListener("webglcontextrestored", again);
    addEventListener("scroll", read, { passive: true });
    addEventListener("resize", size);
    size();
    Promise.all([document.fonts.load(`820 100px ${family}`), document.fonts.ready]).then(() => {
      if (alive) {
        e?.print(printed(wide), family);
        size();
      }
    });
    return () => {
      alive = false;
      c.removeEventListener("webglcontextlost", lost);
      c.removeEventListener("webglcontextrestored", again);
      unbind();
      removeEventListener("scroll", read);
      removeEventListener("resize", size);
      e?.stop();
    };
  }, [life]);
  const pull = (i: number) => {
    held.current();
    eng.current?.hold(i);
  };
  return (
    <div className={bad ? "story flat" : "story"} ref={box}>
      <nav className="steps" aria-label="Steps">
        {STEPS.map((t, i) => (
          <button key={t} type="button" aria-current={i === step ? "step" : undefined} onClick={() => go.current(i)}>
            {t}
          </button>
        ))}
      </nav>
      <div className="stage" ref={stage}>
        <canvas ref={cv} role="img" aria-label={SCENE[step]} />
        <div ref={tip} className={`tip${hot ? " on" : ""}`} aria-hidden="true">
          <Tip hot={hot} />
        </div>
      </div>
      <div className="beats">
        <section className="hero">
          <h1>An AI agent finds out why a building wastes electricity</h1>
          <div className="lead">
            <p>
              {bad
                ? "A year of real meter readings from a kindergarten, hour by hour. We hid a fault in the last four weeks. Read on, and the agent finds it."
                : "Each card is one day of a real kindergarten, cut along its meter readings; the dark ones are weekends and holidays. We hid a fault in the last four weeks. Scroll, and the agent finds it."}
            </p>
            <p>
              <b className="num">{right[0]} of 60</b> practice cases right, after tuning on them: level with plain machine
              learning ({right[1]}). What the agent adds: it explains the cause, and our code checks every figure. The final test
              is still to come.
            </p>
            <label className="pick">
              Pick a day
              <input
                type="range"
                min={0}
                max={N - 1}
                value={day}
                onChange={(e) => {
                  setDay(+e.target.value);
                  pull(+e.target.value);
                }}
                onBlur={() => eng.current?.hold(-1)}
                aria-valuetext={dayText(day)}
              />
            </label>
          </div>
        </section>
        <section>
          <div>
            <h2>Is it really using more?</h2>
            <p>
              Yes. The last {COUNT.all} days are {GAPS.all.slice(1)} above what the year before and the weather lead us to expect.
            </p>
            <p className="key">
              <span>
                <i className="o" />
                Above expected
              </span>
              <span>
                <i className="u" />
                Below expected
              </span>
            </p>
            <Call slip={SLIPS.month} />
          </div>
        </section>
        <section>
          <div>
            <h2>Every day, or only some?</h2>
            <p>
              Only some. The {COUNT.work} working days are {UNDER} below expected: their red and blue hours cancel out. The{" "}
              {COUNT.free} weekend days are {GAPS.free.slice(1)} above, even with a first weekend that was normal.
            </p>
            <Call slip={SLIPS.weekends} />
            {bad && (
              <Flat
                of={days.slice(-COUNT.all)}
                label={`Four weeks of hourly use, Monday to Sunday. The last ${drifts.length} weekends are far above expected from ${HOURS_ON}.`}
              />
            )}
          </div>
        </section>
        <section>
          <div>
            <h2>The weekends more than doubled</h2>
            <p>All but the first, which is normal. From {SINCE}, the kindergarten uses electricity as if it were open.</p>
            <Call slip={SLIPS.days} />
          </div>
        </section>
        <section>
          <div>
            <h2>Something now runs by day, at weekends</h2>
            <p>
              That is the agent’s answer, after {total} checks and {seconds} seconds: at weekends the building now runs as on a
              working day. The extra use falls between {HOURS_ON.replace(" to ", " and ")}. It also looked at the meter (no
              fault), the load at night (unchanged) and {PAPERS} building documents (none explains it).
            </p>
            <p>It is right: this is the fault we had added to the real readings.</p>
            <Call slip={SLIPS.hours} />
          </div>
        </section>
        <section id="results" className="results">
          <div>
            <h2>Then we asked it 60 times</h2>
            <p>
              One card for each case; a fallen {bad ? "one" : "card"} is a wrong answer. The agent and machine learning are level:
              one case apart means nothing on 60. We tuned the agent on these cases, so its score flatters it. The final test, on
              unseen ones, has not been run yet.
            </p>
            <div className="slip" style={{ clipPath: EDGE }}>
              <p>
                <b>{EXAM.length} cases</b>
                <span>{calm} with nothing broken</span>
              </p>
              <table>
                <thead>
                  <tr>
                    <th scope="col">Method</th>
                    <th scope="col">Right</th>
                    <th scope="col">False alarms</th>
                  </tr>
                </thead>
                <tbody>
                  {METHODS.map((t, m) => (
                    <tr key={t}>
                      <th scope="row">{t}</th>
                      <td>{right[m]}</td>
                      <td>{alarms[m]}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {bad && (
              <div className="sixty">
                {METHODS.map((t, m) => (
                  <div key={t} role="img" aria-label={`${t}: ${right[m]} of ${EXAM.length} right`}>
                    <b>{t}</b>
                    <span>
                      {EXAM.map((x, i) => (
                        <Stand key={i} ok={x.replies[m]!.right} />
                      ))}
                    </span>
                  </div>
                ))}
              </div>
            )}
            {!bad && (
              <label className="pick">
                Pick a case
                <input
                  type="range"
                  min={0}
                  max={EXAM.length - 1}
                  value={one}
                  onChange={(e) => {
                    setOne(+e.target.value);
                    pull(N - 1 - +e.target.value);
                  }}
                  onBlur={() => eng.current?.hold(-1)}
                  aria-valuetext={caseText(one)}
                />
              </label>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
