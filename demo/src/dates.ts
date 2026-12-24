// Dates are written by hand, not by the browser, so that the page built in advance and the one in the browser say the same thing.
const D = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"],
  M = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const of = (iso: string) => new Date(`${iso.slice(0, 10)}T12:00Z`);
export const wday = (iso: string) => D[of(iso).getUTCDay()]!;
export const month = (iso: string) => M[of(iso).getUTCMonth()]!;
export const mday = (iso: string) => of(iso).getUTCDate();
/** 12 Oct */
export const short = (iso: string) => `${mday(iso)} ${month(iso).slice(0, 3)}`;
/** Saturday 12 October */
export const long = (iso: string) => `${wday(iso)} ${mday(iso)} ${month(iso)}`;
export const full = (iso: string) => `${long(iso)} ${iso.slice(0, 4)}`;
export const thousands = (v: number) => `${Math.round(v)}`.replace(/\B(?=(\d{3})+$)/g, ",");
/** One decimal, with a thousands separator, and nothing after a whole number. */
export const num = (v: number) => {
  const [a, b] = Math.abs(v).toFixed(1).split(".");
  return `${v < 0 ? "−" : ""}${thousands(+a!)}${b === "0" ? "" : `.${b}`}`;
};
export const pct = (x: number, sign = true) => `${sign ? (x < 0 ? "−" : "+") : ""}${Math.round(Math.abs(x) * 100)}%`;
