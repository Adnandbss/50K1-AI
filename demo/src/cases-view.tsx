import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { CASES, type CaseId } from "./cases";
import type { Book } from "./data";
import { Cards } from "./engine";
import { Call, DayTip, EDGE, Flat, pointers, Stand } from "./parts";
const FAMILY = '"Sofia Sans Extra Condensed Variable"';

/** plain: the same cases as text, for a page without JavaScript. Given on the server only; the browser never reads it. */
export function Cases({ plain }: { plain?: ReactNode }) {
  const cv = useRef<HTMLCanvasElement>(null),
    tip = useRef<HTMLDivElement>(null),
    eng = useRef<Cards | null>(null);
  const [id, setId] = useState<CaseId>("closure"),
    [n, setN] = useState(0),
    [got, setGot] = useState<{ id: CaseId; book: Book } | null>(null),
    [near, setNear] = useState(false),
    [wide, setWide] = useState(true),
    [bad, setBad] = useState(false),
    /** the readings did not arrive */ [lost, setLost] = useState(false),
    [life, setLife] = useState(0),
    [hot, setHot] = useState(-1);
  const c = CASES.find((x) => x.id === id)!,
    book = got?.id === id ? got.book : null,
    steps = useMemo(() => (book ? c.steps(book, wide) : null), [book, c, wide]),
    step = steps?.[n];
  // the readings and the 3D scene wait until the section is about to be seen
  useEffect(() => {
    const size = () => {
        setWide(innerWidth >= 860);
        eng.current?.resize();
      },
      io = new IntersectionObserver(
        ([x]) => {
          if (x!.isIntersecting) {
            setNear(true);
            io.disconnect();
          }
        },
        { rootMargin: "120px" },
      );
    size();
    io.observe(cv.current!.parentElement!);
    addEventListener("resize", size);
    return () => {
      io.disconnect();
      removeEventListener("resize", size);
    };
  }, []);
  useEffect(() => {
    let on = true;
    setLost(false);
    if (near)
      c.load().then(
        (b) => {
          if (on) setGot({ id, book: b });
        },
        () => {
          if (on) setLost(true);
        },
      );
    return () => {
      on = false;
    };
  }, [near, c, id]);
  useEffect(() => {
    if (!book || !steps) return;
    let e = eng.current;
    if (e) e.load(book);
    else if (!location.search.includes("flat"))
      try {
        e = new Cards(cv.current!, book, { rows: [] }, tip.current!, matchMedia("(prefers-reduced-motion: reduce)").matches);
        e.onHot = (h) => setHot(h && "day" in h ? h.day : -1);
      } catch {
        /* the flat calendar takes over */
      }
    eng.current = e;
    setBad(!e);
    Object.assign(window, { cases: e }); /* to measure the drawing from the console */
  }, [book, life]);
  useEffect(() => {
    let on = true;
    if (steps)
      document.fonts.load(`820 100px ${FAMILY}`).then(() => {
        if (on)
          eng.current?.print(
            steps.flatMap((s) => s.prints.map((p) => ({ ...p, scene: s.scene.id }))),
            FAMILY,
          );
      });
    return () => {
      on = false;
    };
  }, [steps, life]);
  useEffect(() => {
    if (step) eng.current?.show(step.scene, true);
  }, [step, life]);
  useEffect(() => {
    const el = cv.current!,
      unbind = pointers(
        el,
        () => eng.current,
        () => {},
      ),
      lost = (x: Event) => {
        x.preventDefault();
        eng.current?.stop();
      },
      again = () => {
        eng.current = null;
        setLife((k) => k + 1);
      };
    el.addEventListener("webglcontextlost", lost);
    el.addEventListener("webglcontextrestored", again);
    return () => {
      unbind();
      el.removeEventListener("webglcontextlost", lost);
      el.removeEventListener("webglcontextrestored", again);
      eng.current?.stop();
    };
  }, []);
  const pick = (x: CaseId) => {
      setId(x);
      setN(0);
    },
    last = steps ? n === steps.length - 1 : false,
    after = CASES[CASES.indexOf(c) + 1];
  return (
    <section id="cases" className={bad ? "cases flat" : "cases"}>
      <div className="bench">
        <canvas
          ref={cv}
          role="img"
          aria-label={step?.alt ?? (lost ? "The cards of the case did not load." : "The cards of the case are loading.")}
        />
        <div ref={tip} className={`tip${hot >= 0 ? " on" : ""}`} aria-hidden="true">
          {book?.days[hot] && <DayTip day={book.days[hot]!} />}
        </div>
      </div>
      <div className="intro">
        <h2>Four more cases, and one is wrong</h2>
        <p>
          Recorded too, and chosen among the same 60 to show how the agent behaves. Two of them are about the kindergarten you
          have just seen.
        </p>
        <fieldset className="tabs">
          <legend>Pick a case</legend>
          {CASES.map((x) => (
            <button key={x.id} type="button" aria-pressed={x.id === id} onClick={() => pick(x.id)}>
              <Stand ok={x.right} />
              {x.tab}
            </button>
          ))}
        </fieldset>
      </div>
      <div className="panel">
        <div className="turn">
          <button type="button" onClick={() => setN(Math.max(0, n - 1))} aria-disabled={!steps || n === 0}>
            Back
          </button>
          <span>
            {n + 1} of {steps?.length ?? "…"}
          </span>
          <button
            type="button"
            onClick={() => {
              if (!steps) return;
              if (!last) setN(n + 1);
              else if (after) pick(after.id);
              else document.getElementById("rule")!.scrollIntoView();
            }}
            aria-disabled={!steps}
          >
            {!last ? "Next" : after ? "Next case" : "The figure rule"}
          </button>
        </div>
        <noscript>{plain}</noscript>
        <div className="told" aria-live="polite">
          {lost && !steps && <p>The readings of this case did not load. Check your connection, then reload the page.</p>}
          {step && (
            <>
              <h3>{step.title}</h3>
              {((bad && step.flat) || step.text).map((t) => (
                <p key={t}>{t}</p>
              ))}
              {step.verdict && (
                <p className="verdict">
                  <Stand ok={step.verdict.right} />
                  <span>
                    <b>{step.verdict.right ? "Right." : "Wrong."}</b> {step.verdict.text}
                  </span>
                </p>
              )}
              {step.note && (
                <figure className={step.note.ours ? "note ours" : "note"} style={{ clipPath: EDGE }}>
                  <blockquote>{step.note.text}</blockquote>
                  <figcaption>
                    Building note, {step.note.date}
                    {step.note.ours && <b>{step.note.ours}</b>}
                  </figcaption>
                </figure>
              )}
              {step.slip && <Call slip={step.slip} />}
              {bad && book && id !== "refusal" && (
                <Flat
                  of={book.days.slice(book.red)}
                  label="The days of the period, Monday to Sunday, red above the expected use and blue below it."
                />
              )}
            </>
          )}
        </div>
      </div>
    </section>
  );
}
