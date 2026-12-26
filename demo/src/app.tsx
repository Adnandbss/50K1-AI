import type { CSSProperties, ReactNode } from "react";
import { Cases } from "./cases-view";
import { LOOK as L } from "./look";
import { Method } from "./method";
import { MARK } from "./parts";
import { Rule } from "./rule-view";
import { Story } from "./story";
const CODE = "https://github.com/Adnandbss/50K1-AI";
const PORTFOLIO = "https://adnandbss.github.io/";
export function App({ plain }: { plain?: ReactNode }) {
  const css = {
    "--bg": L.bg,
    "--ink": L.ink,
    "--soft": L.soft,
    "--card": L.card,
    "--over": L.over,
    "--under": L.under,
    "--wrong": L.wrong,
  } as CSSProperties;
  return (
    <div className="page" style={css}>
      <header id="top">
        <a className="brand" href="#top">
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d={MARK} />
          </svg>
          50K1 AI
        </a>
        <a className="by" href={PORTFOLIO}>
          by Adnan Ahali
        </a>
        <nav aria-label="Page">
          <a href="#cases">Cases</a>
          <a href="#rule">Figure rule</a>
          <a href="#method">Method</a>
          <a href={CODE}>
            Code<span> on GitHub</span>
          </a>
        </nav>
      </header>
      <main>
        <Story />
        <Cases plain={plain} />
        <Rule />
        <Method />
      </main>
      <footer>
        <p className="author">
          A project by <a href={PORTFOLIO}>Adnan Ahali</a>
        </p>
        <p>
          50K1 reads as ISO 50001, the standard for managing energy. The five investigations were recorded; no AI runs on this
          page. Only the figure rule runs here, in your browser.
        </p>
        <p>
          Readings: <a href="https://doi.org/10.5281/zenodo.14752397">COFACTOR Drammen</a>, by S. K. Lien, H. T. Walnum and Å. L.
          Sørensen (SINTEF), <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. This page shows about a year
          for each building, with the faults described above added.
        </p>
        <p>
          <a href={CODE}>Code and full method on GitHub</a>
          <a href="./licences.txt">Licences</a>
        </p>
      </footer>
    </div>
  );
}
