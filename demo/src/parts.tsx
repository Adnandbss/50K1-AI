// The pieces the sections share: the torn slip of a check, a flat calendar of days, and the pointer over a block of cards.
import type { Day } from "./data";
import type { Cards } from "./engine";
import { LOOK as L } from "./look";
import { BOOK, dayName, dayUse, type Slip } from "./words";
const days = BOOK.days,
  N = days.length;
/** The outline of a real day: the top edge of the agent's slips and the mark of the project. */
const cut = (i: number, depth: number) => {
  const a = days[i]!.a.map((v) => v ?? 0),
    m = Math.max(...a);
  return a
    .flatMap((v, h) =>
      [
        [h / 24, 1 - v / m],
        [(h + 1) / 24, 1 - v / m],
      ].map(([x, y]) => `${(x! * 100).toFixed(2)}% ${(y! * depth).toFixed(1)}px`),
    )
    .join(",");
};
export const EDGE = `polygon(${cut(N - 6, 26)},100% 100%,0 100%)`;
export const MARK = (() => {
  const a = days[N - 6]!.a.map((v) => v ?? 0),
    m = Math.max(...a);
  return `M0 24${a.map((v, h) => `V${(22 - (v / m) * 20).toFixed(1)}H${h + 1}`).join("")}V24Z`;
})();

export function Call({ slip }: { slip: Slip }) {
  return (
    <div className="slip" style={{ clipPath: EDGE }}>
      <p>
        <b>{slip.tool}</b>
        <span>
          check {slip.n} of {slip.of}
        </span>
      </p>
      <table>
        {slip.head && (
          <thead>
            <tr>
              {slip.head.map((h, i) =>
                h ? (
                  <th key={h} scope="col">
                    {h}
                  </th>
                ) : (
                  <td key={i} />
                ),
              )}
            </tr>
          </thead>
        )}
        <tbody>
          {slip.rows.map(([k, ...v]) => (
            <tr key={k}>
              <th scope="row" colSpan={v.length ? 1 : 2}>
                {k}
              </th>
              {v.map((x, i) => (
                <td key={i}>{x}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
/** A card that stands is a right answer, a card that has fallen a wrong one. */
export const Stand = ({ ok }: { ok: boolean }) => (
  <svg className={ok ? "stand" : "stand down"} viewBox="0 0 24 24" aria-hidden="true">
    <path d={MARK} />
  </svg>
);

/** Without 3D: the same days as a flat calendar of cards, red above expected and blue below. */
export function Flat({ of, label }: { of: Day[]; label: string }) {
  const max = Math.max(...of.flatMap((d) => [...d.a, ...d.e].map((v) => v ?? 0))),
    lead = (new Date(`${of[0]!.d}T12:00Z`).getUTCDay() + 6) % 7;
  return (
    <>
      <div className="weeks" role="img" aria-label={label}>
        {["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].map((t) => (
          <b key={t}>{t}</b>
        ))}
        {of.map((d, i) => (
          <svg
            key={d.d}
            style={i ? undefined : { gridColumnStart: lead + 1 }}
            viewBox="0 0 24 24"
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            {d.a.map((v, h) => {
              const a = ((v ?? 0) / max) * 24,
                e = v == null || d.e[h] == null ? a : (d.e[h]! / max) * 24,
                lo = Math.min(a, e),
                hi = Math.max(a, e);
              return (
                <g key={h}>
                  <rect x={h} y={24 - lo} width="1.05" height={lo} fill={d.k === "working_day" ? L.card : L.rest} />
                  <rect x={h} y={24 - hi} width="1.05" height={hi - lo} fill={a > e ? L.over : L.under} />
                </g>
              );
            })}
          </svg>
        ))}
      </div>
      <p>Each shape is one day, from midnight to midnight. The dark ones are weekends and holidays.</p>
    </>
  );
}
export const DayTip = ({ day }: { day: Day }) => (
  <>
    <b>{dayName(day)}</b>
    <span>{dayUse(day)}</span>
  </>
);

/** Mouse: hover names a card, a drag turns the block. Finger: a tap names a card until the next tap, a sideways drag turns the block. */
export function pointers(c: HTMLCanvasElement, e: () => Cards | null, kept: () => void) {
  let drag: number | null = null,
    press: readonly [number, number] = [0, 0];
  const at = (p: PointerEvent) => {
    const r = c.getBoundingClientRect();
    return [p.clientX - r.left, p.clientY - r.top] as const;
  };
  const on: Record<string, (p: PointerEvent) => void> = {
    pointermove: (p) => {
      if (drag != null) {
        e()?.turn((drag - p.clientX) * 0.004);
        drag = p.clientX;
      } else if (p.pointerType === "mouse") {
        const r = c.getBoundingClientRect();
        e()?.pointer(...at(p));
        e()?.glance(((p.clientX - r.left) / r.width) * 2 - 1, ((p.clientY - r.top) / r.height) * 2 - 1);
      }
    },
    pointerdown: (p) => {
      drag = p.clientX;
      press = [p.clientX, p.clientY];
      c.setPointerCapture(p.pointerId);
      if (p.pointerType === "mouse") e()?.pointer(...at(p));
    },
    pointerup: (p) => {
      if (drag == null) return;
      drag = null;
      e()?.release();
      if (p.type === "pointerup" && p.pointerType !== "mouse" && Math.hypot(p.clientX - press[0], p.clientY - press[1]) < 8) {
        kept();
        e()?.tap(...at(p));
      }
    },
    pointerleave: (p) => {
      if (p.pointerType === "mouse") e()?.leave();
    },
  };
  on.pointercancel = on.pointerup!;
  for (const k in on) c.addEventListener(k, on[k] as EventListener);
  return () => {
    for (const k in on) c.removeEventListener(k, on[k] as EventListener);
  };
}
