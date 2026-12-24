// Builds the page, then writes its text into the HTML so that it reads without JavaScript.
// SITE=https://... adds the public address and the picture shown when the link is shared; without it, search engines are
// asked not to list the page.
import { readFileSync, rmSync, writeFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import { build } from "vite";

const root = fileURLToPath(new URL("..", import.meta.url));
const site = process.env.SITE?.replace(/\/$/, "");

const { output } = await build({ root });
await build({
  root,
  publicDir: false,
  logLevel: "warn",
  build: { ssr: "src/server.tsx", outDir: ".prerender", emptyOutDir: true },
});
const { html, mark } = await import(pathToFileURL(`${root}.prerender/server.js`));
rmSync(`${root}.prerender`, { recursive: true });

// the project's mark is the outline of a real day, so the icon is drawn from the data too
writeFileSync(
  `${root}dist/icon.svg`,
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-4 -4 32 32"><rect x="-4" y="-4" width="32" height="32" fill="#F5BE1D"/><path d="${mark}" fill="#1C1808"/></svg>\n`,
);

const fonts = output
  .filter((o) => /sofia-sans(-extra-condensed)?-latin-wght/.test(o.fileName))
  .map((o) => `<link rel="preload" as="font" type="font/woff2" crossorigin href="./${o.fileName}" />`);
if (fonts.length !== 2) throw new Error(`expected two main fonts in the build, found ${fonts.length}`);
const address = site
  ? [
      `<link rel="canonical" href="${site}/" />`,
      `<meta property="og:url" content="${site}/" />`,
      `<meta property="og:image" content="${site}/share.png" />`,
      `<meta property="og:image:width" content="1200" />`,
      `<meta property="og:image:height" content="630" />`,
      `<meta property="og:image:alt" content="A year of electricity readings as a block of cut cards, one card a day." />`,
    ]
  : [`<meta name="robots" content="noindex" />`];

const file = `${root}dist/index.html`;
const page = readFileSync(file, "utf8");
for (const place of ["<!--head-->", "<!--page-->"]) if (!page.includes(place)) throw new Error(`no ${place} in index.html`);
writeFileSync(
  file,
  page.replace("<!--head-->", () => [...address, ...fonts].join("\n    ")).replace("<!--page-->", () => html()),
);

const shipped = [
  "react",
  "react-dom",
  "scheduler",
  "@fontsource-variable/sofia-sans",
  "@fontsource-variable/sofia-sans-extra-condensed",
];
const licences = shipped.map((name) => {
  const dir = `${root}node_modules/${name}`;
  const { version, license } = JSON.parse(readFileSync(`${dir}/package.json`, "utf8"));
  return `${name} ${version} (${license})\n\n${readFileSync(`${dir}/LICENSE`, "utf8").trim()}\n`;
});
writeFileSync(`${root}dist/licences.txt`, licences.join(`\n${"-".repeat(80)}\n\n`));
